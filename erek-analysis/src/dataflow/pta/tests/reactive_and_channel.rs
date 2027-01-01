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
            elapsed < std::time::Duration::from_secs(30),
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

#[test]
fn deep_35_class_hierarchy_resolves_prototype_static_and_escaped_getters_past_32_hops() {
    let (mut m, cid) = make_esm_module();
    let c_empty = m.consts.intern_object([]);
    let c_empty_arr = m.consts.push_array([]);
    let c_undef = m.consts.push(Const::Undefined);
    let s_proto = m.sym.intern("prototype");
    let s_inst_prop = m.sym.intern("deepInst");
    let s_stat_prop = m.sym.intern("deepStatic");
    let s_esc_global = m.sym.intern("__deepEscOut");
    let s_ext_sink = m.sym.intern("externalSink");

    let (ig_fn, ig_bb, _) = add_cls_fn(&mut m, cid, "get_deep_inst", FunctionKind::Getter, 0);
    let inst_payload_site = InstId::new(m.insts.len() as u32);
    let inst_payload = emit(&mut m, ig_bb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        ig_bb,
        Op::Return {
            value: Some(inst_payload),
        },
    );

    let (sg_fn, sg_bb, _) = add_cls_fn(&mut m, cid, "get_deep_stat", FunctionKind::Getter, 0);
    let stat_payload_site = InstId::new(m.insts.len() as u32);
    let stat_payload = emit(&mut m, sg_bb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        sg_bb,
        Op::Return {
            value: Some(stat_payload),
        },
    );

    let (eg_fn, eg_bb, _) = add_cls_fn(&mut m, cid, "get_deep_esc", FunctionKind::Getter, 0);
    let esc_payload_site = InstId::new(m.insts.len() as u32);
    let esc_payload = emit(&mut m, eg_bb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        eg_bb,
        Op::StoreGlobal {
            name: s_esc_global,
            value: esc_payload,
        },
    );
    emit_void(
        &mut m,
        eg_bb,
        Op::Return {
            value: Some(esc_payload),
        },
    );

    let mut ctors = Vec::with_capacity(35);
    for d in 0..35 {
        let (cf, cb, cparams) = add_cls_fn(
            &mut m,
            cid,
            &format!("DeepCls_{d}"),
            FunctionKind::Constructor,
            0,
        );
        emit_void(
            &mut m,
            cb,
            Op::Return {
                value: Some(cparams[2]),
            },
        );
        ctors.push(cf);
    }

    let (harness_fn, hb, _) = add_cls_fn(&mut m, cid, "__deep_harness", FunctionKind::Function, 0);
    m.functions[harness_fn.index()].role = erek_ir::FuncRole::SyntheticHarness;
    emit_void(&mut m, hb, Op::Return { value: None });

    let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let cls0 = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctors[0],
            heritage: None,
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let c0_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: cls0,
            name: s_proto,
        },
    );
    let ig_clos = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: ig_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let sg_clos = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: sg_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let eg_clos = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: eg_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let k_inst = load_string(&mut m, mb, "deepInst");
    let k_stat = load_string(&mut m, mb, "deepStatic");
    let k_esc = load_string(&mut m, mb, "deepEsc");
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: c0_proto,
            key: k_inst,
            getter: ig_clos,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: c0_proto,
            key: k_esc,
            getter: eg_clos,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: cls0,
            key: k_stat,
            getter: sg_clos,
            setter: undef_val,
            set_name: undef_val,
        },
    );

    let mut cur_cls = cls0;
    for &ctor in &ctors[1..] {
        cur_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: Some(cur_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
    }

    let inst34 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: cur_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let v_inst = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst34,
            name: s_inst_prop,
        },
    );
    let v_stat = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: cur_cls,
            name: s_stat_prop,
        },
    );
    let esc_inst34 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: cur_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let ext_sink = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_ext_sink,
            default: None,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: ext_sink,
            this: None,
            args: vec![esc_inst34],
            kind: CallKind::Dynamic,
        },
    );
    let v_esc = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_esc_global,
            default: None,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let reactive = ReactiveModelIndex::from_es_accessors(&m);
    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let cfg = PtaConfig {
        harness_func: Some(harness_fn),
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    assert_eq!(
        oracle.scanned_concrete_sites_at(v_inst),
        Some(AllocSiteSet::one(inst_payload_site))
    );
    assert_eq!(
        oracle.scanned_concrete_sites_at(v_stat),
        Some(AllocSiteSet::one(stat_payload_site))
    );
    assert_eq!(
        oracle.scanned_concrete_sites_at(v_esc),
        Some(AllocSiteSet::one(esc_payload_site))
    );
}

#[test]
fn deep_256_class_hierarchy_object_assign_resolves_getters_and_shadowing_in_single_pass() {
    const DEPTH: usize = 256;

    let (mut m, cid) = make_esm_module();
    let c_empty = m.consts.intern_object([]);
    let c_empty_arr = m.consts.push_array([]);
    let c_undef = m.consts.push(Const::Undefined);
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_assign = m.sym.intern("assign");

    let (noop_setter_fn, ns_bb, _) =
        add_cls_fn(&mut m, cid, "set_shadow_noop", FunctionKind::Setter, 1);
    emit_void(&mut m, ns_bb, Op::Return { value: None });

    let mut ctors = Vec::with_capacity(DEPTH);
    let mut keep_syms = Vec::with_capacity(DEPTH);
    let mut keep_fns = Vec::with_capacity(DEPTH);
    let mut keep_sites = Vec::with_capacity(DEPTH);
    let mut shadow_syms = Vec::with_capacity(DEPTH);
    let mut shadow_orig_fns = Vec::with_capacity(DEPTH);
    let mut shadow_orig_sites = Vec::with_capacity(DEPTH);
    let mut override_getter_fns = vec![None; DEPTH];
    let mut override_getter_sites = vec![None; DEPTH];

    for d in 0..DEPTH {
        let (cf, cb, cparams) = add_cls_fn(
            &mut m,
            cid,
            &format!("Chain256_{d}"),
            FunctionKind::Constructor,
            0,
        );
        emit_void(
            &mut m,
            cb,
            Op::Return {
                value: Some(cparams[2]),
            },
        );
        ctors.push(cf);

        keep_syms.push(m.sym.intern(&format!("keep_{d}")));
        let (kf, kb, _) = add_cls_fn(
            &mut m,
            cid,
            &format!("get_keep_{d}"),
            FunctionKind::Getter,
            0,
        );
        let k_site = InstId::new(m.insts.len() as u32);
        let k_obj = emit(&mut m, kb, Op::AllocObject { shape: c_empty });
        emit_void(&mut m, kb, Op::Return { value: Some(k_obj) });
        keep_fns.push(kf);
        keep_sites.push(k_site);

        shadow_syms.push(m.sym.intern(&format!("sub_shadow_{d}")));
        let (sf, sb, _) = add_cls_fn(
            &mut m,
            cid,
            &format!("get_orig_shadow_{d}"),
            FunctionKind::Getter,
            0,
        );
        let s_site = InstId::new(m.insts.len() as u32);
        let s_obj = emit(&mut m, sb, Op::AllocObject { shape: c_empty });
        emit_void(&mut m, sb, Op::Return { value: Some(s_obj) });
        shadow_orig_fns.push(sf);
        shadow_orig_sites.push(s_site);

        if d >= 1 && d % 3 == 1 {
            let (ovf, ovb, _) = add_cls_fn(
                &mut m,
                cid,
                &format!("get_ov_shadow_{}", d - 1),
                FunctionKind::Getter,
                0,
            );
            let ov_site = InstId::new(m.insts.len() as u32);
            let ov_obj = emit(&mut m, ovb, Op::AllocObject { shape: c_empty });
            emit_void(
                &mut m,
                ovb,
                Op::Return {
                    value: Some(ov_obj),
                },
            );
            override_getter_fns[d] = Some(ovf);
            override_getter_sites[d] = Some(ov_site);
        }
    }

    let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let noop_setter_clos = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: noop_setter_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );

    let mut proto_data_sites = vec![None; DEPTH];
    let mut prev_cls: Option<ValueId> = None;
    for d in 0..DEPTH {
        let cur_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctors[d],
                heritage: prev_cls,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let cur_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: cur_cls,
                name: s_proto,
            },
        );

        // 1. Distinct surviving prototype getter `keep_{d}` on `C_{d}`.
        let keep_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: keep_fns[d],
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let keep_key = load_string(&mut m, mb, &format!("keep_{d}"));
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: cur_proto,
                key: keep_key,
                getter: keep_clos,
                setter: undef_val,
                set_name: undef_val,
            },
        );

        // 2. Prototype getter `sub_shadow_{d}` on `C_{d}` (shadowed by `C_{d + 1}` for `d < 255`).
        let shadow_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: shadow_orig_fns[d],
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let shadow_key = load_string(&mut m, mb, &format!("sub_shadow_{d}"));
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: cur_proto,
                key: shadow_key,
                getter: shadow_clos,
                setter: undef_val,
                set_name: undef_val,
            },
        );

        // 3. Shadowing override on `C_{d}` for `C_{d - 1}`'s `sub_shadow_{d - 1}`:
        if d >= 1 {
            let prev_name = format!("sub_shadow_{}", d - 1);
            match d % 3 {
                1 => {
                    let ov_fn = override_getter_fns[d].expect("override getter fn");
                    let ov_clos = emit(
                        &mut m,
                        mb,
                        Op::DefineFunc {
                            body: ov_fn,
                            env: erek_ir::EnvBase::Current,
                            captures: Vec::new(),
                            length: 0,
                        },
                    );
                    let prev_key = load_string(&mut m, mb, &prev_name);
                    let _ = emit(
                        &mut m,
                        mb,
                        Op::DefineGetterSetterByValue {
                            obj: cur_proto,
                            key: prev_key,
                            getter: ov_clos,
                            setter: undef_val,
                            set_name: undef_val,
                        },
                    );
                }
                2 => {
                    let p_data_site = InstId::new(m.insts.len() as u32);
                    let p_data = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
                    proto_data_sites[d] = Some(p_data_site);
                    emit_void(
                        &mut m,
                        mb,
                        Op::StoreOwnPropName {
                            object: cur_proto,
                            name: shadow_syms[d - 1],
                            value: p_data,
                            kind: erek_ir::op::OwnStoreKind::OwnProp,
                        },
                    );
                }
                _ => {
                    let prev_key = load_string(&mut m, mb, &prev_name);
                    let _ = emit(
                        &mut m,
                        mb,
                        Op::DefineGetterSetterByValue {
                            obj: cur_proto,
                            key: prev_key,
                            getter: undef_val,
                            setter: noop_setter_clos,
                            set_name: undef_val,
                        },
                    );
                }
            }
        }

        prev_cls = Some(cur_cls);
    }

    let c255 = prev_cls.expect("C_255 defined");
    let inst255 = emit(
        &mut m,
        mb,
        Op::Call {
            callee: c255,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let dst = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    let setter_sentinel_site = InstId::new(m.insts.len() as u32);
    let setter_sentinel = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    for (d, &sym) in shadow_syms[..(DEPTH - 1)].iter().enumerate() {
        if (d + 1) % 3 == 0 {
            emit_void(
                &mut m,
                mb,
                Op::StoreProp {
                    object: dst,
                    name: sym,
                    value: setter_sentinel,
                },
            );
        }
    }
    let obj_g = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_object,
            default: None,
        },
    );
    let assign_fn = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_g,
            name: s_assign,
        },
    );
    let copied = emit(
        &mut m,
        mb,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![dst, inst255],
            kind: CallKind::Dynamic,
        },
    );

    let mut keep_loads = Vec::with_capacity(DEPTH);
    let mut shadow_loads = Vec::with_capacity(DEPTH);
    for d in 0..DEPTH {
        keep_loads.push(emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: copied,
                name: keep_syms[d],
            },
        ));
        shadow_loads.push(emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: copied,
                name: shadow_syms[d],
            },
        ));
    }
    emit_void(&mut m, mb, Op::Return { value: None });

    let t0 = std::time::Instant::now();
    let links = ModuleLinkTable::build(&m);
    let reactive = ReactiveModelIndex::from_es_accessors(&m);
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
    let elapsed = t0.elapsed();

    assert!(!stats.capped, "256-deep Object.assign PTA must not cap");
    assert!(
        elapsed < std::time::Duration::from_secs(30),
        "256-deep Object.assign PTA regressed to {elapsed:?}"
    );

    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    for d in 0..DEPTH {
        assert_eq!(
            oracle.scanned_concrete_sites_at(keep_loads[d]),
            Some(AllocSiteSet::one(keep_sites[d])),
            "mismatch on surviving inherited getter keep_{d}"
        );
    }
    for (d, &shadow_lv) in shadow_loads[..(DEPTH - 1)].iter().enumerate() {
        let child = d + 1;
        match child % 3 {
            1 => {
                let ov_site = override_getter_sites[child].expect("override getter site");
                assert_eq!(
                    oracle.scanned_concrete_sites_at(shadow_lv),
                    Some(AllocSiteSet::one(ov_site)),
                    "subclass getter override failed at sub_shadow_{d}"
                );
            }
            2 => {
                let p_site = proto_data_sites[child].expect("override proto data site");
                assert_eq!(
                    oracle.scanned_concrete_sites_at(shadow_lv),
                    Some(AllocSiteSet::one(p_site)),
                    "subclass own prototype member failed to shadow getter at sub_shadow_{d}"
                );
            }
            _ => {
                assert_eq!(
                    oracle.scanned_concrete_sites_at(shadow_lv),
                    Some(AllocSiteSet::one(setter_sentinel_site)),
                    "setter-only override failed to shadow getter at sub_shadow_{d}"
                );
            }
        }
    }
    assert_eq!(
        oracle.scanned_concrete_sites_at(shadow_loads[DEPTH - 1]),
        Some(AllocSiteSet::one(shadow_orig_sites[DEPTH - 1])),
        "leaf getter sub_shadow_255 must remain unshadowed"
    );
}

#[test]
fn factored_escaped_unknown_proto_overrides_shadow_inherited_getters_without_pair_materialization()
{
    use crate::callgraph::{ReactiveWrapperKind, WrapperCallSite};
    use std::collections::HashSet;

    let (mut m, cid) = make_esm_module();
    let c_empty = m.consts.intern_object([]);
    let c_empty_arr = m.consts.push_array([]);
    let c_undef = m.consts.push(Const::Undefined);
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_assign = m.sym.intern("assign");
    let s_shadowed = m.sym.intern("shadowedProp");
    let s_unshadowed = m.sym.intern("unshadowedProp");
    let s_bridged = m.sym.intern("bridgedProp");
    let s_backing = m.sym.intern("__bridged");
    let s_sub_own = m.sym.intern("subOwnProp");
    let s_def = m.sym.intern("definiteProp");

    let mk_getter = |m: &mut Module, name: &str| {
        let (gf, gb, _) = add_cls_fn(m, cid, name, FunctionKind::Getter, 0);
        let site = InstId::new(m.insts.len() as u32);
        let obj = emit(m, gb, Op::AllocObject { shape: c_empty });
        emit_void(m, gb, Op::Return { value: Some(obj) });
        (gf, site)
    };
    let (g_shadowed, shadowed_site) = mk_getter(&mut m, "get_shadowed");
    let (g_unshadowed, unshadowed_site) = mk_getter(&mut m, "get_unshadowed");
    let (g_bridged, _bridge_dummy_site) = mk_getter(&mut m, "get_bridged_stub");
    let (g_sub_own, sub_own_site) = mk_getter(&mut m, "get_sub_own");
    let (g_def, def_base_site) = mk_getter(&mut m, "get_def_base");

    let (wrap_helper, whb, _) = add_cls_fn(&mut m, cid, "mk_wrap_cell", FunctionKind::Function, 1);
    let wh_cell = emit(&mut m, whb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        whb,
        Op::Return {
            value: Some(wh_cell),
        },
    );

    let (base_ctor, bcb, bc_params) =
        add_cls_fn(&mut m, cid, "BaseEscCls", FunctionKind::Constructor, 0);
    let base_bridge_val_site = InstId::new(m.insts.len() as u32);
    let base_bridge_val = emit(&mut m, bcb, Op::AllocObject { shape: c_empty });
    let b_wrap_fn = emit(
        &mut m,
        bcb,
        Op::DefineFunc {
            body: wrap_helper,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    let base_wrap_call_iid = InstId::new(m.insts.len() as u32);
    let base_wrap_cell = emit(
        &mut m,
        bcb,
        Op::Call {
            callee: b_wrap_fn,
            this: None,
            args: vec![base_bridge_val],
            kind: CallKind::Direct,
        },
    );
    emit_void(
        &mut m,
        bcb,
        Op::StoreProp {
            object: bc_params[2],
            name: s_backing,
            value: base_wrap_cell,
        },
    );
    emit_void(
        &mut m,
        bcb,
        Op::Return {
            value: Some(bc_params[2]),
        },
    );

    let (sub_ctor, scb, sc_params) =
        add_cls_fn(&mut m, cid, "SubEscCls", FunctionKind::Constructor, 0);
    let sub_bridge_val_site = InstId::new(m.insts.len() as u32);
    let sub_bridge_val = emit(&mut m, scb, Op::AllocObject { shape: c_empty });
    let s_wrap_fn = emit(
        &mut m,
        scb,
        Op::DefineFunc {
            body: wrap_helper,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    let sub_wrap_call_iid = InstId::new(m.insts.len() as u32);
    let sub_wrap_cell = emit(
        &mut m,
        scb,
        Op::Call {
            callee: s_wrap_fn,
            this: None,
            args: vec![sub_bridge_val],
            kind: CallKind::Direct,
        },
    );
    emit_void(
        &mut m,
        scb,
        Op::StoreProp {
            object: sc_params[2],
            name: s_backing,
            value: sub_wrap_cell,
        },
    );
    emit_void(
        &mut m,
        scb,
        Op::Return {
            value: Some(sc_params[2]),
        },
    );

    let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let base_cls_site = InstId::new(m.insts.len() as u32);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let base_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_cls,
            name: s_proto,
        },
    );
    for (prop_str, gfid) in [
        ("shadowedProp", g_shadowed),
        ("unshadowedProp", g_unshadowed),
        ("definiteProp", g_def),
    ] {
        let clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: gfid,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k = load_string(&mut m, mb, prop_str);
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: base_proto,
                key: k,
                getter: clos,
                setter: undef_val,
                set_name: undef_val,
            },
        );
    }

    let sub_cls_site = InstId::new(m.insts.len() as u32);
    let sub_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_ctor,
            heritage: Some(base_cls),
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let sub_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_cls,
            name: s_proto,
        },
    );
    let sub_own_clos = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: g_sub_own,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let k_sub_own = load_string(&mut m, mb, "subOwnProp");
    let _ = emit(
        &mut m,
        mb,
        Op::DefineGetterSetterByValue {
            obj: sub_proto,
            key: k_sub_own,
            getter: sub_own_clos,
            setter: undef_val,
            set_name: undef_val,
        },
    );
    let sub_def_site = InstId::new(m.insts.len() as u32);
    let sub_def_val = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        mb,
        Op::StoreOwnPropName {
            object: sub_proto,
            name: s_def,
            value: sub_def_val,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );

    let obj_g = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_object,
            default: None,
        },
    );
    let assign_fn = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: obj_g,
            name: s_assign,
        },
    );

    // Non-escaped `BaseEscCls` instance: direct `LoadProp` and `Object.assign` + `LoadProp`.
    let base_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: base_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let b_direct_shadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_inst,
            name: s_shadowed,
        },
    );
    let b_direct_unshadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_inst,
            name: s_unshadowed,
        },
    );
    let b_direct_bridged = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_inst,
            name: s_bridged,
        },
    );
    let b_direct_def = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_inst,
            name: s_def,
        },
    );
    let base_dst = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    let base_copied = emit(
        &mut m,
        mb,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![base_dst, base_inst],
            kind: CallKind::Dynamic,
        },
    );
    let b_copy_shadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_copied,
            name: s_shadowed,
        },
    );
    let b_copy_unshadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_copied,
            name: s_unshadowed,
        },
    );
    let b_copy_bridged = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: base_copied,
            name: s_bridged,
        },
    );

    // Escaped `SubEscCls` instance: direct `LoadProp` and `Object.assign` + `LoadProp`.
    let sub_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let s_direct_shadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_shadowed,
        },
    );
    let s_direct_unshadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_unshadowed,
        },
    );
    let s_direct_bridged = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_bridged,
        },
    );
    let s_direct_sub_own = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_sub_own,
        },
    );
    let s_direct_def = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: sub_inst,
            name: s_def,
        },
    );

    let dst = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    let copied = emit(
        &mut m,
        mb,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![dst, sub_inst],
            kind: CallKind::Dynamic,
        },
    );
    let l_shadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: copied,
            name: s_shadowed,
        },
    );
    let l_unshadowed = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: copied,
            name: s_unshadowed,
        },
    );
    let l_bridged = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: copied,
            name: s_bridged,
        },
    );
    let l_sub_own = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: copied,
            name: s_sub_own,
        },
    );
    let l_def = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: copied,
            name: s_def,
        },
    );
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut base_rm = ReactiveModelIndex::from_es_accessors(&m);
    for (call_iid, owner_fn, init_val) in [
        (base_wrap_call_iid, base_ctor, base_bridge_val),
        (sub_wrap_call_iid, sub_ctor, sub_bridge_val),
    ] {
        base_rm.wrapper_calls.insert(
            call_iid,
            WrapperCallSite {
                func: owner_fn,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(init_val),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
    }
    base_rm.bridges_by_class_prop.insert(
        (base_cls_site, s_bridged),
        crate::callgraph::ReactiveAccessorBridge {
            class_site: base_cls_site,
            prop: s_bridged,
            backing_prop: s_backing,
            getter: g_bridged,
            setter: None,
            unwraps_observed: false,
        },
    );
    base_rm.rebuild_derived_tables();

    // 1. Named factored overrides (`SubEscCls × {shadowedProp, bridgedProp}`):
    let mut rm_named = ReactiveModelIndex::default();
    let mut child_rm = base_rm.clone();
    let heap_before = child_rm.approx_heap_bytes();
    child_rm.set_escaped_unknown_proto_overrides(
        HashSet::from([sub_cls_site]),
        HashSet::from([s_shadowed, s_bridged]),
        false,
    );
    assert!(child_rm.approx_heap_bytes() > heap_before);
    rm_named.merge(child_rm);
    assert!(
        !rm_named
            .own_non_bridge_inst_members
            .contains(&(sub_cls_site, s_shadowed))
    );
    assert!(
        rm_named
            .own_non_bridge_inst_members
            .contains(&(sub_cls_site, s_def))
    );
    let mut expected_definite_own = vec![s_sub_own, s_def];
    expected_definite_own.sort_unstable();
    assert_eq!(
        rm_named
            .build_own_non_bridge_inst_props_by_class()
            .get(&sub_cls_site)
            .map(|b| b.as_ref()),
        Some(expected_definite_own.as_slice())
    );
    assert!(rm_named.has_own_non_bridge_inst_member(sub_cls_site, s_shadowed));
    assert!(rm_named.has_own_non_bridge_inst_member(sub_cls_site, s_bridged));
    assert!(!rm_named.has_definite_own_non_bridge_inst_member(sub_cls_site, s_shadowed));
    assert!(!rm_named.has_definite_own_non_bridge_inst_member(sub_cls_site, s_bridged));
    assert!(rm_named.has_definite_own_non_bridge_inst_member(sub_cls_site, s_def));
    assert!(rm_named.may_override_inst_member(sub_cls_site, s_shadowed));
    assert!(rm_named.may_override_inst_member(sub_cls_site, s_bridged));
    assert!(!rm_named.may_override_inst_member(sub_cls_site, s_unshadowed));
    assert!(!rm_named.may_override_inst_member(base_cls_site, s_shadowed));
    assert!(!rm_named.has_own_non_bridge_inst_member(sub_cls_site, s_unshadowed));
    assert!(!rm_named.has_own_non_bridge_inst_member(base_cls_site, s_bridged));
    assert!(rm_named.bridge_on(base_cls_site, s_bridged).is_some());
    assert!(rm_named.bridge_on(sub_cls_site, s_bridged).is_some());
    assert!(rm_named.view_hierarchy_defines_member(sub_cls_site, s_shadowed));

    let cg_named = CallGraph::build_with_reactive(&m, &links, &rm_named);
    let parts_named = analyze(
        &m,
        &cg_named,
        &PtaConfig {
            reactive_model: Some(Arc::new(rm_named)),
            ..PtaConfig::default()
        },
    )
    .into_parts();
    let oracle_named = Rung2AliasOracle::new(&m, parts_named.tables, parts_named.stats);

    // Non-escaped `BaseEscCls` retains exact concrete points-to (`has_unknown == false`):
    for (v, site) in [
        (b_direct_shadowed, shadowed_site),
        (b_direct_unshadowed, unshadowed_site),
        (b_direct_bridged, base_bridge_val_site),
        (b_direct_def, def_base_site),
        (b_copy_shadowed, shadowed_site),
        (b_copy_unshadowed, unshadowed_site),
        (b_copy_bridged, base_bridge_val_site),
    ] {
        let ans = oracle_named.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(site));
        assert!(
            !ans.has_unknown,
            "unexpected unknown on non-escaped Base: {ans:?}"
        );
    }

    // Escaped `SubEscCls` under named overrides `{shadowedProp, bridgedProp}`:
    // - May-overridden `shadowedProp` and `bridgedProp` retain `Base`'s inherited
    //   getter/bridge targets alongside `has_unknown == true`.
    for (v, site) in [
        (s_direct_shadowed, shadowed_site),
        (l_shadowed, shadowed_site),
        (s_direct_bridged, sub_bridge_val_site),
        (l_bridged, sub_bridge_val_site),
    ] {
        let ans = oracle_named.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(site));
        assert!(
            ans.has_unknown,
            "missing unknown floor on may-overridden prop: {ans:?}"
        );
    }
    // - Unshadowed `unshadowedProp` and `Sub`'s own `subOwnProp` remain exact (`has_unknown == false`).
    for (v, site) in [
        (s_direct_unshadowed, unshadowed_site),
        (l_unshadowed, unshadowed_site),
        (s_direct_sub_own, sub_own_site),
        (l_sub_own, sub_own_site),
    ] {
        let ans = oracle_named.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(site));
        assert!(
            !ans.has_unknown,
            "unexpected unknown on unshadowed prop: {ans:?}"
        );
    }
    // - Definite `Sub` own member `definiteProp` definitely shadows `Base`'s `g_def` (`!sites.contains(def_base_site)`).
    for v in [s_direct_def, l_def] {
        let ans = oracle_named.query(v, ret_iid);
        assert!(
            !ans.sites.contains(def_base_site),
            "Base getter leaked past definite Sub own member: {ans:?}"
        );
        assert_eq!(ans.sites, AllocSiteSet::one(sub_def_site));
        assert!(!ans.has_unknown);
    }

    // 2. Opaque factored override (`escaped_unknown_proto_opaque = true` on `SubEscCls`):
    let mut rm_opaque = base_rm;
    rm_opaque.set_escaped_unknown_proto_overrides(
        HashSet::from([sub_cls_site]),
        HashSet::new(),
        true,
    );
    assert!(rm_opaque.has_opaque_inst_member(sub_cls_site));
    assert!(rm_opaque.has_escaped_unknown_proto_opaque());
    assert!(rm_opaque.may_override_inst_member(sub_cls_site, s_unshadowed));
    assert!(!rm_opaque.has_opaque_inst_member(base_cls_site));
    assert!(!rm_opaque.may_override_inst_member(base_cls_site, s_unshadowed));
    assert!(rm_opaque.bridge_on(sub_cls_site, s_bridged).is_some());

    let cg_opaque = CallGraph::build_with_reactive(&m, &links, &rm_opaque);
    let parts_opaque = analyze(
        &m,
        &cg_opaque,
        &PtaConfig {
            reactive_model: Some(Arc::new(rm_opaque)),
            ..PtaConfig::default()
        },
    )
    .into_parts();
    let oracle_opaque = Rung2AliasOracle::new(&m, parts_opaque.tables, parts_opaque.stats);

    // Non-escaped `BaseEscCls` stays 100% exact (`has_unknown == false`):
    for (v, site) in [
        (b_direct_unshadowed, unshadowed_site),
        (b_direct_bridged, base_bridge_val_site),
        (b_copy_unshadowed, unshadowed_site),
        (b_copy_bridged, base_bridge_val_site),
    ] {
        let ans = oracle_opaque.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(site));
        assert!(!ans.has_unknown);
    }
    // Escaped `SubEscCls` under opaque override retains `Base`'s inherited getter/bridge
    // targets alongside `has_unknown == true`:
    for (v, site) in [
        (s_direct_shadowed, shadowed_site),
        (l_shadowed, shadowed_site),
        (s_direct_unshadowed, unshadowed_site),
        (l_unshadowed, unshadowed_site),
        (s_direct_bridged, sub_bridge_val_site),
        (l_bridged, sub_bridge_val_site),
        (s_direct_sub_own, sub_own_site),
        (l_sub_own, sub_own_site),
    ] {
        let ans = oracle_opaque.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(site));
        assert!(
            ans.has_unknown,
            "missing unknown floor under opaque override: {ans:?}"
        );
    }
    // Definite `Sub` own member `definiteProp` still definitely shadows `Base`'s `g_def`
    // without injecting spurious `Obj::Unknown` (`lookup.resolved == None` delegates to
    // PTA's exact field/prototype edges):
    for v in [s_direct_def, l_def] {
        let ans = oracle_opaque.query(v, ret_iid);
        assert!(!ans.sites.contains(def_base_site));
        assert_eq!(ans.sites, AllocSiteSet::one(sub_def_site));
        assert!(!ans.has_unknown);
    }
}

#[test]
fn uncertain_prototype_writes_and_store_prop_preserve_inherited_getters_across_subclasses() {
    for use_own_define_on_multi_proto in [false, true] {
        let (mut m, cid) = make_esm_module();
        let s_proto = m.sym.intern("prototype");
        let s_title = m.sym.intern("title");
        let s_other = m.sym.intern("otherProp");
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.intern(Const::ArrayLiteral(Vec::new()));
        let c_undef = m.consts.intern(Const::Undefined);

        let (get_title_fn, gtb, _) = add_cls_fn(&mut m, cid, "getTitle", FunctionKind::Getter, 0);
        let secret_site = InstId::new(m.insts.len() as u32);
        let secret_val = emit(&mut m, gtb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            gtb,
            Op::Return {
                value: Some(secret_val),
            },
        );

        let (set_title_fn, stb, _) = add_cls_fn(&mut m, cid, "setTitle", FunctionKind::Setter, 1);
        emit_void(&mut m, stb, Op::Return { value: None });

        let (base_ctor, bcb, bcp) =
            add_cls_fn(&mut m, cid, "BaseTitleCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );
        let (sub_a_ctor, sacb, sacp) =
            add_cls_fn(&mut m, cid, "SubATitleCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            sacb,
            Op::Return {
                value: Some(sacp[2]),
            },
        );
        let (sub_b_ctor, sbcb, sbcp) =
            add_cls_fn(&mut m, cid, "SubBTitleCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            sbcb,
            Op::Return {
                value: Some(sbcp[2]),
            },
        );
        let (clean_sub_ctor, cscb, cscp) =
            add_cls_fn(&mut m, cid, "CleanSubCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            cscb,
            Op::Return {
                value: Some(cscp[2]),
            },
        );

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "entryMain", FunctionKind::Function, 1);
        m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
        let cond = mp[3];
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));

        let base_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let base_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: base_cls,
                name: s_proto,
            },
        );
        let get_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: get_title_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let set_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: set_title_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let title_key = load_string(&mut m, mb, "title");
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: base_proto,
                key: title_key,
                getter: get_clos,
                setter: set_clos,
                set_name: undef_val,
            },
        );

        let sub_a_site = InstId::new(m.insts.len() as u32);
        let sub_a_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_a_ctor,
                heritage: Some(base_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_b_site = InstId::new(m.insts.len() as u32);
        let sub_b_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_b_ctor,
                heritage: Some(base_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let clean_sub_site = InstId::new(m.insts.len() as u32);
        let clean_sub_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: clean_sub_ctor,
                heritage: Some(base_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        // `K = cond ? SubA : SubB`
        let b_left = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).unwrap().blocks.push(b_left);
        let b_right = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).unwrap().blocks.push(b_right);
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).unwrap().blocks.push(b_join);

        emit_void(
            &mut m,
            mb,
            Op::CondBranch {
                cond,
                true_dest: b_left,
                false_dest: b_right,
            },
        );
        m.block_mut(b_left).unwrap().preds.push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });
        m.block_mut(b_right).unwrap().preds.push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });
        emit_void(&mut m, b_left, Op::Branch { dest: b_join });
        m.block_mut(b_join).unwrap().preds.push(erek_ir::Edge {
            from: b_left,
            kind: erek_ir::EdgeKind::Normal,
        });
        emit_void(&mut m, b_right, Op::Branch { dest: b_join });
        m.block_mut(b_join).unwrap().preds.push(erek_ir::Edge {
            from: b_right,
            kind: erek_ir::EdgeKind::Normal,
        });

        let k_cls = emit(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    erek_ir::PhiInput {
                        edge: erek_ir::Edge {
                            from: b_left,
                            kind: erek_ir::EdgeKind::Normal,
                        },
                        value: sub_a_cls,
                    },
                    erek_ir::PhiInput {
                        edge: erek_ir::Edge {
                            from: b_right,
                            kind: erek_ir::EdgeKind::Normal,
                        },
                        value: sub_b_cls,
                    },
                ],
            },
        );
        let k_proto = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: k_cls,
                name: s_proto,
            },
        );
        let empty_str = load_string(&mut m, b_join, "");
        if use_own_define_on_multi_proto {
            emit_void(
                &mut m,
                b_join,
                Op::StoreOwnPropName {
                    object: k_proto,
                    name: s_title,
                    value: empty_str,
                    kind: erek_ir::OwnStoreKind::OwnProp,
                },
            );
        } else {
            emit_void(
                &mut m,
                b_join,
                Op::StoreProp {
                    object: k_proto,
                    name: s_title,
                    value: empty_str,
                },
            );
            // Even on a singleton `SubA.prototype`, `Op::StoreProp` invokes
            // `Base`'s inherited setter rather than overwriting the accessor!
            let sub_a_proto = emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: sub_a_cls,
                    name: s_proto,
                },
            );
            emit_void(
                &mut m,
                b_join,
                Op::StoreProp {
                    object: sub_a_proto,
                    name: s_title,
                    value: empty_str,
                },
            );
        }

        let sub_a_inst = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: sub_a_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let sub_a_title = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_a_inst,
                name: s_title,
            },
        );
        let clean_inst = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: clean_sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let clean_title = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: clean_inst,
                name: s_title,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, b_join, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        for cls in [sub_a_site, sub_b_site] {
            assert!(!reactive.has_definite_own_non_bridge_inst_member(cls, s_title));
            assert!(reactive.may_override_inst_member(cls, s_title));
            assert!(reactive.has_own_non_bridge_inst_member(cls, s_title));
        }
        assert!(!reactive.may_override_inst_member(clean_sub_site, s_title));
        assert!(!reactive.has_own_non_bridge_inst_member(clean_sub_site, s_title));

        // Verify explicit public sidecar mutators + `merge` + `approx_heap_bytes`.
        let mut sidecar = ReactiveModelIndex::default();
        sidecar.add_may_own_non_bridge_inst_member(sub_a_site, s_other);
        sidecar.extend_may_own_non_bridge_inst_members([(sub_b_site, s_other)]);
        assert!(sidecar.approx_heap_bytes() > 0);
        reactive.merge(sidecar);
        assert!(reactive.may_override_inst_member(sub_a_site, s_other));
        assert!(reactive.may_override_inst_member(sub_b_site, s_other));
        assert!(!reactive.has_definite_own_non_bridge_inst_member(sub_a_site, s_other));

        let cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &cg,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

        let ans_sub_a = oracle.query(sub_a_title, ret_iid);
        assert!(
            ans_sub_a.sites.contains(secret_site),
            "SubA.title lost Base getter secret (own_define={use_own_define_on_multi_proto}): {ans_sub_a:?}"
        );
        assert!(
            ans_sub_a.has_unknown,
            "SubA.title must include conservative Unknown floor under may-override: {ans_sub_a:?}"
        );

        let ans_clean = oracle.query(clean_title, ret_iid);
        assert_eq!(ans_clean.sites, AllocSiteSet::one(secret_site));
        assert!(
            !ans_clean.has_unknown,
            "Unrelated CleanSubCls.title gained spurious Unknown: {ans_clean:?}"
        );
    }
}

#[test]
fn uncertain_view_sdk_calls_execute_both_reactive_callback_and_user_method_dispatch() {
    let (mut m, cid) = make_esm_module();
    let s_dw = m.sym.intern("declareWatch");
    let s_watch_sink = m.sym.intern("watchFired");
    let s_override_cb = m.sym.intern("overrideCb");
    let s_override_payload = m.sym.intern("overridePayload");
    let s_ext_base = m.sym.intern("ExternalViewBase");
    let c_empty = m.consts.intern_object([]);

    // `@Watch` callback invoked via `DeclareWatch` with `this = component`:
    // allocates `watch_secret_site` and writes `this.watchFired = watch_secret`.
    let (watch_cb_fn, wcb, wc_params) =
        add_cls_fn(&mut m, cid, "onPropWatched", FunctionKind::Function, 0);
    let watch_secret_site = InstId::new(m.insts.len() as u32);
    let watch_secret = emit(&mut m, wcb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        wcb,
        Op::StoreProp {
            object: wc_params[2],
            name: s_watch_sink,
            value: watch_secret,
        },
    );
    emit_void(&mut m, wcb, Op::Return { value: None });

    // User-defined `SubView.prototype.declareWatch(a, b)` override:
    // stores formal `b` (`dw_params[4]`) into both `this.overrideCb` and `this.overridePayload`.
    let (sub_dw_fn, sdwb, dw_params) =
        add_cls_fn(&mut m, cid, "customDeclareWatch", FunctionKind::Function, 2);
    emit_void(
        &mut m,
        sdwb,
        Op::StoreProp {
            object: dw_params[2],
            name: s_override_cb,
            value: dw_params[4],
        },
    );
    emit_void(
        &mut m,
        sdwb,
        Op::StoreProp {
            object: dw_params[2],
            name: s_override_payload,
            value: dw_params[4],
        },
    );
    emit_void(&mut m, sdwb, Op::Return { value: None });

    // Shared `ViewA.prototype.setupWatches` invoked on both `new ViewA()` and `new SubView()`:
    // 1) `this.declareWatch("p", watchCb)` (callable callback -> fires BOTH `DeclareWatch` and `SubView.declareWatch`),
    // 2) `this.declareWatch("p2", sourcePayload)` (data payload -> reaches `SubView.declareWatch` parameter `b`).
    let (setup_fn, sb, s_params) =
        add_cls_fn(&mut m, cid, "setupWatches", FunctionKind::Function, 0);
    let recv_this = s_params[2];
    let p_str = load_string(&mut m, sb, "p");
    let watch_cb_df = emit(
        &mut m,
        sb,
        Op::DefineFunc {
            body: watch_cb_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let watch_cb_clos_site = InstId::new(m.insts.len() as u32);
    let watch_cb_clos = emit(&mut m, sb, Op::AllocClosure { func: watch_cb_df });
    let dw_callee_1 = emit(
        &mut m,
        sb,
        Op::LoadProp {
            object: recv_this,
            name: s_dw,
        },
    );
    let dw_cb_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        sb,
        Op::Call {
            callee: dw_callee_1,
            this: Some(recv_this),
            args: vec![p_str, watch_cb_clos],
            kind: CallKind::Dynamic,
        },
    );

    let p2_str = load_string(&mut m, sb, "p2");
    let source_payload_site = InstId::new(m.insts.len() as u32);
    let source_payload = emit(&mut m, sb, Op::AllocObject { shape: c_empty });
    let dw_callee_2 = emit(
        &mut m,
        sb,
        Op::LoadProp {
            object: recv_this,
            name: s_dw,
        },
    );
    let dw_payload_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        sb,
        Op::Call {
            callee: dw_callee_2,
            this: Some(recv_this),
            args: vec![p2_str, source_payload],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, sb, Op::Return { value: None });

    let (view_a_ctor, vacb, vacp) =
        add_cls_fn(&mut m, cid, "ViewACls", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        vacb,
        Op::Return {
            value: Some(vacp[2]),
        },
    );
    let (sub_view_ctor, svcb, svcp) =
        add_cls_fn(&mut m, cid, "SubViewCls", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        svcb,
        Op::Return {
            value: Some(svcp[2]),
        },
    );

    let (main_fn, mb, _) = add_cls_fn(&mut m, cid, "entryMain", FunctionKind::Function, 0);
    m.func_mut(main_fn).unwrap().role = erek_ir::FuncRole::ModuleInit;
    let ext_base = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_ext_base,
            default: None,
        },
    );
    let s_setup = m.sym.intern("setupWatches");
    let c_setup_k = m.consts.intern(Const::String(s_setup));
    let c_setup_m = m.consts.intern(Const::method_ref(setup_fn));
    let c_one = m.consts.intern(Const::Int32(1));
    let view_a_members = m.consts.push_array(vec![c_setup_k, c_setup_m, c_one]);
    let view_a_site = InstId::new(m.insts.len() as u32);
    let view_a_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: view_a_ctor,
            heritage: Some(ext_base),
            members: view_a_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );

    let c_dw_k = m.consts.intern(Const::String(s_dw));
    let c_dw_m = m.consts.intern(Const::method_ref(sub_dw_fn));
    let sub_members = m.consts.push_array(vec![c_dw_k, c_dw_m, c_one]);
    let sub_view_site = InstId::new(m.insts.len() as u32);
    let sub_view_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_view_ctor,
            heritage: Some(view_a_cls),
            members: sub_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );

    let inst_a = emit(
        &mut m,
        mb,
        Op::Call {
            callee: view_a_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let setup_a = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst_a,
            name: s_setup,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: setup_a,
            this: Some(inst_a),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let inst_sub = emit(
        &mut m,
        mb,
        Op::Call {
            callee: sub_view_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let setup_sub = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst_sub,
            name: s_setup,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: setup_sub,
            this: Some(inst_sub),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let read_a_watched = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst_a,
            name: s_watch_sink,
        },
    );
    let read_sub_cb = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst_sub,
            name: s_override_cb,
        },
    );
    let read_sub_payload = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: inst_sub,
            name: s_override_payload,
        },
    );
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, mb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.reactive_view_classes.insert(view_a_site);
    reactive.reactive_view_classes.insert(sub_view_site);
    reactive.declare_watch_calls.insert(
        dw_cb_call_iid,
        crate::callgraph::reactive::DeclareWatchCall {
            recv: recv_this,
            cb: watch_cb_clos,
        },
    );
    reactive.declare_watch_calls.insert(
        dw_payload_call_iid,
        crate::callgraph::reactive::DeclareWatchCall {
            recv: recv_this,
            cb: source_payload,
        },
    );
    reactive.mark_uncertain_view_sdk_call(dw_cb_call_iid);
    reactive.mark_uncertain_view_sdk_call(dw_payload_call_iid);
    assert!(reactive.is_uncertain_view_sdk_call(dw_cb_call_iid));
    assert!(reactive.is_uncertain_view_sdk_call(dw_payload_call_iid));

    let base = CallGraph::build_with_reactive(&m, &links, &reactive);
    let parts = analyze(
        &m,
        &base,
        &PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            ..PtaConfig::default()
        },
    )
    .into_parts();
    assert!(!parts.stats.capped);

    // 1. Call graph on `dw_cb_call_iid` contains BOTH `watch_cb_fn` (`DeclareWatch`)
    //    AND `sub_dw_fn` (ordinary `SubView.prototype.declareWatch` dispatch)!
    let cb_callees = parts.graph.callees_of_call_at(dw_cb_call_iid);
    assert!(
        cb_callees.contains(&watch_cb_fn),
        "missing DeclareWatch callback target: {cb_callees:?}"
    );
    assert!(
        cb_callees.contains(&sub_dw_fn),
        "missing user-defined declareWatch override target: {cb_callees:?}"
    );
    assert!(
        parts
            .graph
            .callees_of_call_at(dw_payload_call_iid)
            .contains(&sub_dw_fn)
    );

    let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

    // 2. `DeclareWatch` callback fired and wrote `watch_secret_site` onto `inst_a.watchFired`:
    let ans_watched = oracle.query(read_a_watched, ret_iid);
    assert!(
        ans_watched.sites.contains(watch_secret_site),
        "DeclareWatch callback did not run on ViewA: {ans_watched:?}"
    );

    // 3. Ordinary `SubView.prototype.declareWatch(a, b)` ALSO ran, receiving both
    //    `watch_cb_clos_site` and `source_payload_site` via formal `b`!
    let ans_override_cb = oracle.query(read_sub_cb, ret_iid);
    assert!(
        ans_override_cb.sites.contains(watch_cb_clos_site),
        "user declareWatch(a, b) missed callback arg: {ans_override_cb:?}"
    );
    let ans_override_payload = oracle.query(read_sub_payload, ret_iid);
    assert!(
        ans_override_payload.sites.contains(source_payload_site),
        "user declareWatch(a, b) missed source() payload arg: {ans_override_payload:?}"
    );
}

#[test]
fn conditional_and_post_call_prototype_own_definitions_preserve_inherited_getters_while_straight_line_shadows()
 {
    let (mut m, cid) = make_esm_module();
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_assign = m.sym.intern("assign");
    let s_x = m.sym.intern("x");
    let s_y = m.sym.intern("y");
    let s_z = m.sym.intern("z");
    let s_m = m.sym.intern("m");
    let s_prim = m.sym.intern("prim");
    let c_empty = m.consts.intern_object([]);
    let c_empty_arr = m.consts.intern(Const::ArrayLiteral(Vec::new()));
    let c_undef = m.consts.intern(Const::Undefined);
    let c_zero = m.consts.intern(Const::Int32(0));

    let mk_getter = |m: &mut Module, name: &str| {
        let (gf, gb, _) = add_cls_fn(m, cid, name, FunctionKind::Getter, 0);
        let site = InstId::new(m.insts.len() as u32);
        let obj = emit(m, gb, Op::AllocObject { shape: c_empty });
        emit_void(m, gb, Op::Return { value: Some(obj) });
        (gf, site)
    };
    let (a_get_x, secret_x_site) = mk_getter(&mut m, "a_get_x");
    let (a_get_y, secret_y_site) = mk_getter(&mut m, "a_get_y");
    let (a_get_z, secret_z_site) = mk_getter(&mut m, "a_get_z");
    let (a_get_m, secret_m_site) = mk_getter(&mut m, "a_get_m");
    let (a_get_prim, secret_prim_site) = mk_getter(&mut m, "a_get_prim");

    let (noop_setter_fn, nsb, _) = add_cls_fn(&mut m, cid, "b_set_prim", FunctionKind::Setter, 1);
    emit_void(&mut m, nsb, Op::Return { value: None });

    let (a_ctor, acb, acp) = add_cls_fn(&mut m, cid, "BaseGetCls", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        acb,
        Op::Return {
            value: Some(acp[2]),
        },
    );
    let (b_ctor, bcb, bcp) = add_cls_fn(&mut m, cid, "SubCondCls", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        bcb,
        Op::Return {
            value: Some(bcp[2]),
        },
    );
    let (bs_ctor, bscb, bscp) =
        add_cls_fn(&mut m, cid, "SubStraightCls", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        bscb,
        Op::Return {
            value: Some(bscp[2]),
        },
    );

    // Separate helper function loading singleton `B` from local module var `0`
    // and defining `B.prototype.m = helper_obj`.
    let (helper_fn, hb, _) = add_cls_fn(
        &mut m,
        cid,
        "attachProtoInHelper",
        FunctionKind::Function,
        0,
    );
    let helper_b_cls = emit(
        &mut m,
        hb,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::op::ModuleVarKind::Local,
        },
    );
    let helper_b_proto = emit(
        &mut m,
        hb,
        Op::LoadProp {
            object: helper_b_cls,
            name: s_proto,
        },
    );
    let helper_site = InstId::new(m.insts.len() as u32);
    let helper_obj = emit(&mut m, hb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        hb,
        Op::StoreOwnPropName {
            object: helper_b_proto,
            name: s_m,
            value: helper_obj,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );
    emit_void(&mut m, hb, Op::Return { value: None });

    let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let cond = mp[3];
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let zero_prim = emit(&mut m, mb, Op::LoadConst(c_zero));

    let a_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: a_ctor,
            heritage: None,
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let a_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: a_cls,
            name: s_proto,
        },
    );
    for (prop_str, gfid) in [
        ("x", a_get_x),
        ("y", a_get_y),
        ("z", a_get_z),
        ("m", a_get_m),
        ("prim", a_get_prim),
    ] {
        let g_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: gfid,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k = load_string(&mut m, mb, prop_str);
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: a_proto,
                key: k,
                getter: g_clos,
                setter: undef_val,
                set_name: undef_val,
            },
        );
    }

    // 1. `BStraight extends A`: straight-line same-block `StoreOwnPropName(BStraight.prototype, "x", ...)`
    //    before any call/branch definitely shadows `A.get x()`, while `DefineMethod` with
    //    `FunctionKind::Setter` on `"prim"` is NOT treated as a definite non-bridge own member.
    let b_straight_site = InstId::new(m.insts.len() as u32);
    let b_straight_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: bs_ctor,
            heritage: Some(a_cls),
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let b_straight_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: b_straight_cls,
            name: s_proto,
        },
    );
    let straight_x_site = InstId::new(m.insts.len() as u32);
    let straight_x_obj = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        mb,
        Op::StoreOwnPropName {
            object: b_straight_proto,
            name: s_x,
            value: straight_x_obj,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );
    let set_prim_df = emit(
        &mut m,
        mb,
        Op::DefineFunc {
            body: noop_setter_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
    );
    let set_prim_clos = emit(&mut m, mb, Op::AllocClosure { func: set_prim_df });
    let _ = emit(
        &mut m,
        mb,
        Op::DefineMethod {
            object: b_straight_proto,
            name: s_prim,
            func: set_prim_clos,
            length: 1,
        },
    );

    // 2. `B extends A`:
    //    - `"y"`: straight-line same-block before `helper_fn()` call -> definite shadow!
    //    - `"m"`: attached inside `helper_fn()` on singleton `B.prototype` -> may-override!
    //    - `"z"`: same-block AFTER `helper_fn()` call -> may-override!
    //    - `"x"` & `"prim"`: inside `if (cond)` branch -> may-override!
    let b_cls_site = InstId::new(m.insts.len() as u32);
    let b_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: b_ctor,
            heritage: Some(a_cls),
            members: c_empty_arr,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(
        &mut m,
        mb,
        Op::StoreModuleVar {
            index: 0,
            value: b_cls,
        },
    );
    let b_proto = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: b_cls,
            name: s_proto,
        },
    );
    let straight_y_site = InstId::new(m.insts.len() as u32);
    let straight_y_obj = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        mb,
        Op::StoreOwnPropName {
            object: b_proto,
            name: s_y,
            value: straight_y_obj,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );

    let helper_clos = closure_of(&mut m, mb, helper_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: helper_clos,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
    );

    let post_call_z_site = InstId::new(m.insts.len() as u32);
    let post_call_z_obj = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        mb,
        Op::StoreOwnPropName {
            object: b_proto,
            name: s_z,
            value: post_call_z_obj,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );

    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).expect("main_fn").blocks.push(b_then);
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

    emit_void(
        &mut m,
        mb,
        Op::CondBranch {
            cond,
            true_dest: b_then,
            false_dest: b_join,
        },
    );
    m.block_mut(b_then)
        .expect("b_then")
        .preds
        .push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });
    m.block_mut(b_join)
        .expect("b_join")
        .preds
        .push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });

    let zero_x_site = InstId::new(m.insts.len() as u32);
    let zero_x_obj = emit(&mut m, b_then, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        b_then,
        Op::StoreOwnPropName {
            object: b_proto,
            name: s_x,
            value: zero_x_obj,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );
    emit_void(
        &mut m,
        b_then,
        Op::StoreOwnPropName {
            object: b_proto,
            name: s_prim,
            value: zero_prim,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );
    emit_void(&mut m, b_then, Op::Branch { dest: b_join });
    m.block_mut(b_join)
        .expect("b_join")
        .preds
        .push(erek_ir::Edge {
            from: b_then,
            kind: erek_ir::EdgeKind::Normal,
        });

    let bs_inst = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: b_straight_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let read_bs_x = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: bs_inst,
            name: s_x,
        },
    );
    let read_bs_prim = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: bs_inst,
            name: s_prim,
        },
    );

    let b_inst = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: b_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let read_b_x = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: b_inst,
            name: s_x,
        },
    );
    let read_b_y = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: b_inst,
            name: s_y,
        },
    );
    let read_b_z = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: b_inst,
            name: s_z,
        },
    );
    let read_b_m = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: b_inst,
            name: s_m,
        },
    );
    let read_b_prim = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: b_inst,
            name: s_prim,
        },
    );

    let obj_g = emit(
        &mut m,
        b_join,
        Op::TryGetGlobal {
            name: s_object,
            default: None,
        },
    );
    let assign_fn = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: obj_g,
            name: s_assign,
        },
    );
    let dst = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
    let copied = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![dst, b_inst],
            kind: CallKind::Dynamic,
        },
    );
    let read_copy_x = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: copied,
            name: s_x,
        },
    );
    let read_copy_y = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: copied,
            name: s_y,
        },
    );
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_join, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let reactive = ReactiveModelIndex::from_es_accessors(&m);

    assert!(reactive.has_definite_own_non_bridge_inst_member(b_straight_site, s_x));
    assert!(!reactive.may_override_inst_member(b_straight_site, s_x));
    assert!(!reactive.has_definite_own_non_bridge_inst_member(b_straight_site, s_prim));
    assert!(reactive.may_override_inst_member(b_straight_site, s_prim));

    assert!(reactive.has_definite_own_non_bridge_inst_member(b_cls_site, s_y));
    assert!(!reactive.may_override_inst_member(b_cls_site, s_y));
    for sym in [s_x, s_z, s_m, s_prim] {
        assert!(
            !reactive.has_definite_own_non_bridge_inst_member(b_cls_site, sym),
            "non-dominating / post-call prototype store wrongly marked definite for {sym:?}"
        );
        assert!(
            reactive.may_override_inst_member(b_cls_site, sym),
            "non-dominating / post-call prototype store missing may-override for {sym:?}"
        );
    }

    let cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let parts = analyze(
        &m,
        &cg,
        &PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            ..PtaConfig::default()
        },
    )
    .into_parts();
    let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

    // Straight-line uninterrupted same-block `StoreOwnPropName` definitely shadows `A`'s getters:
    let ans_bs_x = oracle.query(read_bs_x, ret_iid);
    assert_eq!(ans_bs_x.sites, AllocSiteSet::one(straight_x_site));
    assert!(!ans_bs_x.sites.contains(secret_x_site));
    assert!(!ans_bs_x.has_unknown);

    for v in [read_b_y, read_copy_y] {
        let ans = oracle.query(v, ret_iid);
        assert_eq!(ans.sites, AllocSiteSet::one(straight_y_site));
        assert!(!ans.sites.contains(secret_y_site));
        assert!(!ans.has_unknown);
    }

    // `DefineMethod` with `FunctionKind::Setter` does not erase `A.get prim()`:
    let ans_bs_prim = oracle.query(read_bs_prim, ret_iid);
    assert!(ans_bs_prim.sites.contains(secret_prim_site));
    assert!(ans_bs_prim.has_unknown);

    // Conditional, post-call, and helper-function `StoreOwnPropName` all retain `A`'s getter
    // alongside the written value and conservative `Unknown` floor:
    for v in [read_b_x, read_copy_x] {
        let ans = oracle.query(v, ret_iid);
        assert!(
            ans.sites.contains(secret_x_site),
            "conditional StoreOwnPropName erased A.get x() secret: {ans:?}"
        );
        assert!(
            ans.sites.contains(zero_x_site),
            "conditional StoreOwnPropName missing written value: {ans:?}"
        );
        assert!(ans.has_unknown);
    }

    let ans_b_prim = oracle.query(read_b_prim, ret_iid);
    assert!(ans_b_prim.sites.contains(secret_prim_site));
    assert!(ans_b_prim.has_unknown);

    let ans_b_z = oracle.query(read_b_z, ret_iid);
    assert!(ans_b_z.sites.contains(secret_z_site));
    assert!(ans_b_z.sites.contains(post_call_z_site));
    assert!(ans_b_z.has_unknown);

    let ans_b_m = oracle.query(read_b_m, ret_iid);
    assert!(ans_b_m.sites.contains(secret_m_site));
    assert!(ans_b_m.sites.contains(helper_site));
    assert!(ans_b_m.has_unknown);
}

#[test]
fn deep_512_class_hierarchy_object_assign_with_escaped_leaf_scales_linearly() {
    use std::collections::HashSet;
    const DEPTH: usize = 512;

    let (mut m, cid) = make_esm_module();
    let c_empty = m.consts.intern_object([]);
    let c_empty_arr = m.consts.push_array([]);
    let c_undef = m.consts.push(Const::Undefined);
    let c_zero = m.consts.intern(Const::Int32(0));
    let s_proto = m.sym.intern("prototype");
    let s_object = m.sym.intern("Object");
    let s_assign = m.sym.intern("assign");

    let mut ctors = Vec::with_capacity(DEPTH);
    let mut g_syms = Vec::with_capacity(DEPTH);
    let mut g_fns = Vec::with_capacity(DEPTH);
    let mut g_sites = Vec::with_capacity(DEPTH);

    for d in 0..DEPTH {
        let (cf, cb, cparams) = add_cls_fn(
            &mut m,
            cid,
            &format!("Chain512_{d}"),
            FunctionKind::Constructor,
            0,
        );
        emit_void(
            &mut m,
            cb,
            Op::Return {
                value: Some(cparams[2]),
            },
        );
        ctors.push(cf);

        g_syms.push(m.sym.intern(&format!("prop512_{d}")));
        let (gf, gb, _) = add_cls_fn(
            &mut m,
            cid,
            &format!("get_prop512_{d}"),
            FunctionKind::Getter,
            0,
        );
        let site = InstId::new(m.insts.len() as u32);
        let obj = emit(&mut m, gb, Op::AllocObject { shape: c_empty });
        emit_void(&mut m, gb, Op::Return { value: Some(obj) });
        g_fns.push(gf);
        g_sites.push(site);
    }

    let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let cond = mp[3];
    let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
    let zero_val = emit(&mut m, mb, Op::LoadConst(c_zero));

    let mut prev_cls: Option<ValueId> = None;
    let mut cls_sites = Vec::with_capacity(DEPTH);
    let mut leaf_proto = undef_val;
    for d in 0..DEPTH {
        let cls_site = InstId::new(m.insts.len() as u32);
        let cur_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctors[d],
                heritage: prev_cls,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        cls_sites.push(cls_site);
        let cur_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: cur_cls,
                name: s_proto,
            },
        );
        let g_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: g_fns[d],
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let key_v = load_string(&mut m, mb, &format!("prop512_{d}"));
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: cur_proto,
                key: key_v,
                getter: g_clos,
                setter: undef_val,
                set_name: undef_val,
            },
        );
        leaf_proto = cur_proto;
        prev_cls = Some(cur_cls);
    }

    let leaf_cls = prev_cls.expect("leaf class C_511");
    let leaf_cls_site = cls_sites[DEPTH - 1];

    // Conditional prototype override on leaf `C_511.prototype.prop512_511`:
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).expect("main_fn").blocks.push(b_then);
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

    emit_void(
        &mut m,
        mb,
        Op::CondBranch {
            cond,
            true_dest: b_then,
            false_dest: b_join,
        },
    );
    m.block_mut(b_then)
        .expect("b_then")
        .preds
        .push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });
    m.block_mut(b_join)
        .expect("b_join")
        .preds
        .push(erek_ir::Edge {
            from: mb,
            kind: erek_ir::EdgeKind::Normal,
        });
    emit_void(
        &mut m,
        b_then,
        Op::StoreOwnPropName {
            object: leaf_proto,
            name: g_syms[DEPTH - 1],
            value: zero_val,
            kind: erek_ir::OwnStoreKind::OwnProp,
        },
    );
    emit_void(&mut m, b_then, Op::Branch { dest: b_join });
    m.block_mut(b_join)
        .expect("b_join")
        .preds
        .push(erek_ir::Edge {
            from: b_then,
            kind: erek_ir::EdgeKind::Normal,
        });

    let inst511 = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: leaf_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let dst = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
    let obj_g = emit(
        &mut m,
        b_join,
        Op::TryGetGlobal {
            name: s_object,
            default: None,
        },
    );
    let assign_fn = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: obj_g,
            name: s_assign,
        },
    );
    let copied = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: assign_fn,
            this: Some(obj_g),
            args: vec![dst, inst511],
            kind: CallKind::Dynamic,
        },
    );

    let probed = [0usize, 1, 255, 256, 510, 511];
    let mut probed_loads = Vec::with_capacity(probed.len());
    for &idx in &probed {
        probed_loads.push((
            idx,
            emit(
                &mut m,
                b_join,
                Op::LoadProp {
                    object: copied,
                    name: g_syms[idx],
                },
            ),
        ));
    }
    let ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(&mut m, b_join, Op::Return { value: None });

    let t0 = std::time::Instant::now();
    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.set_escaped_unknown_proto_overrides(
        HashSet::from([leaf_cls_site]),
        HashSet::from([g_syms[0], g_syms[255]]),
        false,
    );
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
    let elapsed = t0.elapsed();

    assert!(!stats.capped, "512-deep Object.assign PTA must not cap");
    assert!(
        elapsed < std::time::Duration::from_secs(30),
        "512-deep Object.assign PTA regressed to {elapsed:?}"
    );

    let oracle = Rung2AliasOracle::new(&m, tables, stats);
    for (idx, lv) in probed_loads {
        let ans = oracle.query(lv, ret_iid);
        assert_eq!(
            ans.sites,
            AllocSiteSet::one(g_sites[idx]),
            "mismatch on inherited getter prop512_{idx}: {ans:?}"
        );
        let expect_unknown = matches!(idx, 0 | 255 | 511);
        assert_eq!(
            ans.has_unknown, expect_unknown,
            "unexpected has_unknown on prop512_{idx}: {ans:?}"
        );
    }
}

#[test]
fn conditional_subclass_accessor_unions_with_superclass_bridge_and_getter_across_rebuild_and_merge()
{
    for via_merge in [false, true] {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_null = m.consts.push(Const::Null);
        let c_undef = m.consts.push(Const::Undefined);
        let c_one = m.consts.intern(Const::Int32(1));
        let s_proto = m.sym.intern("prototype");
        let s_object = m.sym.intern("Object");
        let s_assign = m.sym.intern("assign");
        let s_bridged = m.sym.intern("x");
        let s_backing = m.sym.intern("__x");
        let s_getter_prop = m.sym.intern("inheritedGet");
        let s_multi_prop = m.sym.intern("multiGet");
        let s_setter_sink = m.sym.intern("setterCaptured");

        let mk_getter = |m: &mut Module, name: &str| {
            let (gf, gb, _) = add_cls_fn(m, cid, name, FunctionKind::Getter, 0);
            let site = InstId::new(m.insts.len() as u32);
            let obj = emit(m, gb, Op::AllocObject { shape: c_empty });
            emit_void(m, gb, Op::Return { value: Some(obj) });
            (gf, site)
        };
        let (g_bridge_stub, _stub_site) = mk_getter(&mut m, "base_bridge_get_x");
        let (s_bridge_stub, sbs_b, _) =
            add_cls_fn(&mut m, cid, "base_bridge_set_x", FunctionKind::Setter, 1);
        emit_void(&mut m, sbs_b, Op::Return { value: None });

        let (g_base_get, alloc_base_get_site) = mk_getter(&mut m, "base_get_inherited");
        let (g_sub_bridge_cond, alloc_sub_bridge_cond_site) = mk_getter(&mut m, "sub_cond_get_x");
        let (g_sub_get_cond, alloc_sub_get_cond_site) = mk_getter(&mut m, "sub_cond_get_inherited");
        let (g_sub_multi_inline, alloc_inline_multi_site) = mk_getter(&mut m, "sub_inline_multi");
        let (g_sub_multi_cond, alloc_cond_multi_site) = mk_getter(&mut m, "sub_cond_multi");

        let (s_sub_cond, ssc_b, ssc_p) = add_cls_fn(
            &mut m,
            cid,
            "sub_cond_set_inherited",
            FunctionKind::Setter,
            1,
        );
        emit_void(
            &mut m,
            ssc_b,
            Op::StoreProp {
                object: ssc_p[2],
                name: s_setter_sink,
                value: ssc_p[3],
            },
        );
        emit_void(&mut m, ssc_b, Op::Return { value: None });

        let (wrap_helper, whb, _) =
            add_cls_fn(&mut m, cid, "mk_bridge_cell", FunctionKind::Function, 1);
        let wh_cell = emit(&mut m, whb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            whb,
            Op::Return {
                value: Some(wh_cell),
            },
        );

        let (base_ctor, bcb, bc_p) =
            add_cls_fn(&mut m, cid, "BaseBridgeCls", FunctionKind::Constructor, 0);
        let alloc_base_bridge_site = InstId::new(m.insts.len() as u32);
        let alloc_base_bridge = emit(&mut m, bcb, Op::AllocObject { shape: c_empty });
        let wrap_fn = emit(
            &mut m,
            bcb,
            Op::DefineFunc {
                body: wrap_helper,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let base_wrap_call_iid = InstId::new(m.insts.len() as u32);
        let base_wrap_cell = emit(
            &mut m,
            bcb,
            Op::Call {
                callee: wrap_fn,
                this: None,
                args: vec![alloc_base_bridge],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            bcb,
            Op::StoreProp {
                object: bc_p[2],
                name: s_backing,
                value: base_wrap_cell,
            },
        );
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bc_p[2]),
            },
        );

        let (sub_ctor, scb, sc_p) = add_cls_fn(
            &mut m,
            cid,
            "SubCondAccessorCls",
            FunctionKind::Constructor,
            0,
        );
        let sup_this = emit(
            &mut m,
            scb,
            Op::Call {
                callee: sc_p[0],
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        );
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(sup_this),
            },
        );

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
        let cond = mp[3];
        let null_val = emit(&mut m, mb, Op::LoadConst(c_null));
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));

        let base_cls_site = InstId::new(m.insts.len() as u32);
        let base_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let base_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: base_cls,
                name: s_proto,
            },
        );
        let base_get_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: g_base_get,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k_inherited = load_string(&mut m, mb, "inheritedGet");
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: base_proto,
                key: k_inherited,
                getter: base_get_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );

        // `Sub extends Base` defines inline getter `multiGet`, and conditionally attaches
        // `DefineGetterSetterByValue` on `"x"` (over `Base`'s bridge), `"inheritedGet"`
        // (over `Base`'s getter), and `"multiGet"` (second accessor on the same `(Sub, false, "multiGet")`).
        let c_multi_k = m.consts.intern(Const::String(s_multi_prop));
        let c_multi_m = m.consts.intern(Const::method_ref(g_sub_multi_inline));
        let sub_members = m.consts.push_array(vec![c_multi_k, c_multi_m, c_one]);
        let sub_cls_site = InstId::new(m.insts.len() as u32);
        let sub_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(base_cls),
                members: sub_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 0,
            })),
        );
        let sub_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: sub_cls,
                name: s_proto,
            },
        );

        let b_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_then);
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

        emit_void(
            &mut m,
            mb,
            Op::CondBranch {
                cond,
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        m.block_mut(b_then)
            .expect("b_then")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });

        let sub_bridge_get_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: g_sub_bridge_cond,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k_x = load_string(&mut m, b_then, "x");
        let cond_att_x = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: sub_proto,
                key: k_x,
                getter: sub_bridge_get_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );

        let sub_inh_get_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: g_sub_get_cond,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let sub_inh_set_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: s_sub_cond,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let k_inh_then = load_string(&mut m, b_then, "inheritedGet");
        let cond_att_inh = InstId::new(m.insts.len() as u32);
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: sub_proto,
                key: k_inh_then,
                getter: sub_inh_get_clos,
                setter: sub_inh_set_clos,
                set_name: undef_val,
            },
        );

        let sub_multi_cond_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: g_sub_multi_cond,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k_multi_then = load_string(&mut m, b_then, "multiGet");
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: sub_proto,
                key: k_multi_then,
                getter: sub_multi_cond_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: b_then,
                kind: erek_ir::EdgeKind::Normal,
            });

        let sub_inst = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let direct_x = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_inst,
                name: s_bridged,
            },
        );
        let direct_inh = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_inst,
                name: s_getter_prop,
            },
        );
        let direct_multi = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_inst,
                name: s_multi_prop,
            },
        );

        let dst = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
        let obj_g = emit(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let assign_fn = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: obj_g,
                name: s_assign,
            },
        );
        let copied = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: assign_fn,
                this: Some(obj_g),
                args: vec![dst, sub_inst],
                kind: CallKind::Dynamic,
            },
        );
        let copy_x = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: copied,
                name: s_bridged,
            },
        );
        let copy_inh = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: copied,
                name: s_getter_prop,
            },
        );
        let copy_multi = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: copied,
                name: s_multi_prop,
            },
        );

        // Also test `StoreProp` on a fresh `new Sub()` instance: both `Base`'s bridge setter
        // and `Sub`'s conditional setter fire while raw own-data-property fallback stays enabled.
        let sub_store_inst = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let written_x_site = InstId::new(m.insts.len() as u32);
        let written_x = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: sub_store_inst,
                name: s_bridged,
                value: written_x,
            },
        );
        let written_inh_site = InstId::new(m.insts.len() as u32);
        let written_inh = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: sub_store_inst,
                name: s_getter_prop,
                value: written_inh,
            },
        );
        let read_after_store_x = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_store_inst,
                name: s_bridged,
            },
        );
        let read_setter_captured = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_store_inst,
                name: s_setter_sink,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, b_join, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let mut built_rm = ReactiveModelIndex::from_es_accessors(&m);
        built_rm.wrapper_calls.insert(
            base_wrap_call_iid,
            WrapperCallSite {
                func: base_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(alloc_base_bridge),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
        built_rm.bridges_by_class_prop.insert(
            (base_cls_site, s_bridged),
            ReactiveAccessorBridge {
                class_site: base_cls_site,
                prop: s_bridged,
                backing_prop: s_backing,
                getter: g_bridge_stub,
                setter: Some(s_bridge_stub),
                unwraps_observed: false,
            },
        );
        built_rm.rebuild_derived_tables();

        let reactive = if via_merge {
            let mut merged = ReactiveModelIndex::default();
            merged.merge(built_rm);
            merged
        } else {
            built_rm
        };

        // Conditional `DefineGetterSetterByValue` on `Sub` must NOT promote `(Sub, "x")` or
        // `(Sub, "inheritedGet")` to definite `own_non_bridge_inst_members`, and must unseal
        // the conditional attach instructions while keeping `Base`'s bridge visible via `bridge_on`!
        assert!(!reactive.is_sealed_accessor_attach(cond_att_x));
        assert!(!reactive.is_sealed_accessor_attach(cond_att_inh));
        for sym in [s_bridged, s_getter_prop] {
            assert!(
                !reactive.has_definite_own_non_bridge_inst_member(sub_cls_site, sym),
                "conditional accessor promoted to definite own member (via_merge={via_merge}): {sym:?}"
            );
            assert!(
                reactive.may_override_inst_member(sub_cls_site, sym),
                "conditional accessor missing may_override_inst_member (via_merge={via_merge}): {sym:?}"
            );
        }
        assert!(reactive.bridge_on(sub_cls_site, s_bridged).is_some());
        assert!(reactive.has_definite_own_non_bridge_inst_member(base_cls_site, s_getter_prop));
        // `multiGet` has an unconditional inline getter on `Sub` + a conditional getter on `Sub`:
        assert!(reactive.has_definite_own_non_bridge_inst_member(sub_cls_site, s_multi_prop));
        assert!(reactive.may_override_inst_member(sub_cls_site, s_multi_prop));

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

        // 1. Both `LoadProp(new Sub(), "x")` and `Object.assign(dst, new Sub()).x`
        //    propagate BOTH `alloc_base_bridge_site` (inherited bridge) AND `alloc_sub_bridge_cond_site`!
        for v in [direct_x, copy_x] {
            let ans = oracle.query(v, ret_iid);
            assert!(
                ans.sites.contains(alloc_base_bridge_site),
                "lost Base PropertyBridge allocation across conditional Sub getter (via_merge={via_merge}): {ans:?}"
            );
            assert!(
                ans.sites.contains(alloc_sub_bridge_cond_site),
                "missing conditional Sub getter allocation (via_merge={via_merge}): {ans:?}"
            );
        }

        // 2. Both `LoadProp(new Sub(), "inheritedGet")` and `Object.assign(dst, new Sub()).inheritedGet`
        //    propagate BOTH `alloc_base_get_site` (inherited getter) AND `alloc_sub_get_cond_site`!
        for v in [direct_inh, copy_inh] {
            let ans = oracle.query(v, ret_iid);
            assert!(
                ans.sites.contains(alloc_base_get_site),
                "lost Base getter allocation across conditional Sub getter (via_merge={via_merge}): {ans:?}"
            );
            assert!(
                ans.sites.contains(alloc_sub_get_cond_site),
                "missing conditional Sub getter allocation (via_merge={via_merge}): {ans:?}"
            );
        }

        // 3. Multiple `AttachedClassAccessor`s on `(Sub, false, "multiGet")` propagate BOTH
        //    `alloc_inline_multi_site` and `alloc_cond_multi_site` without single-slot overwrite!
        for v in [direct_multi, copy_multi] {
            let ans = oracle.query(v, ret_iid);
            assert!(
                ans.sites.contains(alloc_inline_multi_site),
                "inline getter overwritten by conditional DefineGetterSetterByValue (via_merge={via_merge}): {ans:?}"
            );
            assert!(
                ans.sites.contains(alloc_cond_multi_site),
                "conditional getter missing on multiGet (via_merge={via_merge}): {ans:?}"
            );
        }

        // 4. Stores on `new Sub()` fire both `Base`'s bridge write-through / `Sub`'s conditional
        //    setter AND preserve ungoverned data-property fallback (`all_governed == false`):
        let ans_after_store_x = oracle.query(read_after_store_x, ret_iid);
        assert!(ans_after_store_x.sites.contains(written_x_site));
        assert!(ans_after_store_x.sites.contains(alloc_base_bridge_site));
        assert!(ans_after_store_x.sites.contains(alloc_sub_bridge_cond_site));

        let ans_setter_cap = oracle.query(read_setter_captured, ret_iid);
        assert!(ans_setter_cap.sites.contains(written_inh_site));
    }
}

#[test]
fn alternative_conditional_accessor_sharing_definite_bridge_key_fires_alongside_bridge() {
    for via_merge in [false, true] {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_null = m.consts.push(Const::Null);
        let c_undef = m.consts.push(Const::Undefined);
        let s_proto = m.sym.intern("prototype");
        let s_object = m.sym.intern("Object");
        let s_assign = m.sym.intern("assign");
        let s_x = m.sym.intern("x");
        let s_backing_x = m.sym.intern("__x");
        let s_y = m.sym.intern("y");
        let s_z = m.sym.intern("z");
        let s_backing_z = m.sym.intern("__z");

        let (bridge_get_x, bgx_b, bgx_p) =
            add_cls_fn(&mut m, cid, "bridge_get_x", FunctionKind::Getter, 0);
        let x_cell_v = emit(
            &mut m,
            bgx_b,
            Op::LoadProp {
                object: bgx_p[2],
                name: s_backing_x,
            },
        );
        emit_void(
            &mut m,
            bgx_b,
            Op::Return {
                value: Some(x_cell_v),
            },
        );

        let (bridge_get_z, bgz_b, bgz_p) =
            add_cls_fn(&mut m, cid, "bridge_get_z", FunctionKind::Getter, 0);
        let z_cell_v = emit(
            &mut m,
            bgz_b,
            Op::LoadProp {
                object: bgz_p[2],
                name: s_backing_z,
            },
        );
        emit_void(
            &mut m,
            bgz_b,
            Op::Return {
                value: Some(z_cell_v),
            },
        );

        // Conditional setter `set x(f) { this.y = f; }`:
        let (cond_set_x, csx_b, csx_p) =
            add_cls_fn(&mut m, cid, "cond_set_x", FunctionKind::Setter, 1);
        emit_void(
            &mut m,
            csx_b,
            Op::StoreProp {
                object: csx_p[2],
                name: s_y,
                value: csx_p[3],
            },
        );
        emit_void(&mut m, csx_b, Op::Return { value: None });

        // Conditional alternative getter `get z() { return alt_z; }` sharing `(V, "z")` bridge key:
        let (cond_get_z, cgz_b, _) = add_cls_fn(&mut m, cid, "cond_get_z", FunctionKind::Getter, 0);
        let alt_z_site = InstId::new(m.insts.len() as u32);
        let alt_z_obj = emit(&mut m, cgz_b, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            cgz_b,
            Op::Return {
                value: Some(alt_z_obj),
            },
        );

        let (wrap_helper, whb, _) =
            add_cls_fn(&mut m, cid, "mk_state_cell", FunctionKind::Function, 1);
        let wh_cell = emit(&mut m, whb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            whb,
            Op::Return {
                value: Some(wh_cell),
            },
        );

        let (v_ctor, vcb, vc_p) =
            add_cls_fn(&mut m, cid, "BridgedCompCls", FunctionKind::Constructor, 0);
        let wrapped_x_site = InstId::new(m.insts.len() as u32);
        let wrapped_x = emit(&mut m, vcb, Op::AllocObject { shape: c_empty });
        let wrapped_z_site = InstId::new(m.insts.len() as u32);
        let wrapped_z = emit(&mut m, vcb, Op::AllocObject { shape: c_empty });
        let wrap_fn = emit(
            &mut m,
            vcb,
            Op::DefineFunc {
                body: wrap_helper,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let wrap_x_call_iid = InstId::new(m.insts.len() as u32);
        let cell_x = emit(
            &mut m,
            vcb,
            Op::Call {
                callee: wrap_fn,
                this: None,
                args: vec![wrapped_x],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            vcb,
            Op::StoreProp {
                object: vc_p[2],
                name: s_backing_x,
                value: cell_x,
            },
        );
        let wrap_z_call_iid = InstId::new(m.insts.len() as u32);
        let cell_z = emit(
            &mut m,
            vcb,
            Op::Call {
                callee: wrap_fn,
                this: None,
                args: vec![wrapped_z],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            vcb,
            Op::StoreProp {
                object: vc_p[2],
                name: s_backing_z,
                value: cell_z,
            },
        );
        emit_void(
            &mut m,
            vcb,
            Op::Return {
                value: Some(vc_p[2]),
            },
        );

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
        let flag = mp[3];
        let null_val = emit(&mut m, mb, Op::LoadConst(c_null));
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));

        let v_cls_site = InstId::new(m.insts.len() as u32);
        let v_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: v_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let v_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: v_cls,
                name: s_proto,
            },
        );

        // Straight-line bridge getter attachments on `(V, "x")` and `(V, "z")`:
        let bgx_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: bridge_get_x,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let kx_init = load_string(&mut m, mb, "x");
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: v_proto,
                key: kx_init,
                getter: bgx_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );
        let bgz_clos = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: bridge_get_z,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let kz_init = load_string(&mut m, mb, "z");
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: v_proto,
                key: kz_init,
                getter: bgz_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );

        // Conditional `if (flag) { Object.defineProperty(V.prototype, "x", { set: cond_set_x }); ... }`
        let b_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_then);
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

        emit_void(
            &mut m,
            mb,
            Op::CondBranch {
                cond: flag,
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        m.block_mut(b_then)
            .expect("b_then")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });

        let csx_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: cond_set_x,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let kx_cond = load_string(&mut m, b_then, "x");
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: v_proto,
                key: kx_cond,
                getter: null_val,
                setter: csx_clos,
                set_name: undef_val,
            },
        );
        let cgz_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: cond_get_z,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let kz_cond = load_string(&mut m, b_then, "z");
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: v_proto,
                key: kz_cond,
                getter: cgz_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: b_then,
                kind: erek_ir::EdgeKind::Normal,
            });

        let v_inst = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: v_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let leak_site = InstId::new(m.insts.len() as u32);
        let leak_obj = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: v_inst,
                name: s_x,
                value: leak_obj,
            },
        );
        let read_y = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: v_inst,
                name: s_y,
            },
        );
        let read_x = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: v_inst,
                name: s_x,
            },
        );
        let read_z = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: v_inst,
                name: s_z,
            },
        );

        let dst = emit(&mut m, b_join, Op::AllocObject { shape: c_empty });
        let obj_g = emit(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_object,
                default: None,
            },
        );
        let assign_fn = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: obj_g,
                name: s_assign,
            },
        );
        let copied = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: assign_fn,
                this: Some(obj_g),
                args: vec![dst, v_inst],
                kind: CallKind::Dynamic,
            },
        );
        let copy_x = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: copied,
                name: s_x,
            },
        );
        let copy_z = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: copied,
                name: s_z,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, b_join, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let mut model = ReactiveModelIndex::from_es_accessors(&m);
        // Remove straight-line `(V, "x")` / `(V, "z")` from `own_non_bridge_inst_members` as
        // platform bridge builders do when promoting `(V, "x")` and `(V, "z")` to definite
        // `ReactiveAccessorBridge`s while keeping `(V, "x")` and `(V, "z")` in `may_own_non_bridge_inst_members`.
        model.own_non_bridge_inst_members.remove(&(v_cls_site, s_x));
        model.own_non_bridge_inst_members.remove(&(v_cls_site, s_z));
        for (w_iid, init_v) in [(wrap_x_call_iid, wrapped_x), (wrap_z_call_iid, wrapped_z)] {
            model.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: v_ctor,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(init_v),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        model.bridges_by_class_prop.insert(
            (v_cls_site, s_x),
            ReactiveAccessorBridge {
                class_site: v_cls_site,
                prop: s_x,
                backing_prop: s_backing_x,
                getter: bridge_get_x,
                setter: None,
                unwraps_observed: false,
            },
        );
        model.bridges_by_class_prop.insert(
            (v_cls_site, s_z),
            ReactiveAccessorBridge {
                class_site: v_cls_site,
                prop: s_z,
                backing_prop: s_backing_z,
                getter: bridge_get_z,
                setter: None,
                unwraps_observed: false,
            },
        );
        model.rebuild_derived_tables();

        let reactive = if via_merge {
            let mut merged = ReactiveModelIndex::default();
            merged.merge(model);
            merged
        } else {
            model
        };

        assert!(!reactive.has_definite_own_non_bridge_inst_member(v_cls_site, s_x));
        assert!(!reactive.has_definite_own_non_bridge_inst_member(v_cls_site, s_z));
        assert!(reactive.may_override_inst_member(v_cls_site, s_x));
        assert!(reactive.may_override_inst_member(v_cls_site, s_z));
        assert_eq!(
            reactive.non_bridge_accessor_on(v_cls_site, false, s_x),
            Some(crate::dataflow::const_strings::AccessorPair {
                getter: None,
                setter: Some(cond_set_x),
            }),
            "rebuild_derived_tables/merge discarded alternative setter on bridged key (via_merge={via_merge})"
        );
        assert_eq!(
            reactive.non_bridge_accessor_on(v_cls_site, false, s_z),
            Some(crate::dataflow::const_strings::AccessorPair {
                getter: Some(cond_get_z),
                setter: None,
            }),
            "rebuild_derived_tables/merge discarded alternative getter on bridged key (via_merge={via_merge})"
        );

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

        // `v.x = leak` invokes `cond_set_x(leak)`, propagating `leak` into `v.y`:
        let ans_y = oracle.query(read_y, ret_iid);
        assert!(
            ans_y.sites.contains(leak_site),
            "v.x = leak failed to fire conditional setter into this.y (via_merge={via_merge}): {ans_y:?}"
        );

        // `v.x` (and `Object.assign({}, v).x`) still unwraps `this.__x` via `bridge_get_x`:
        for vx in [read_x, copy_x] {
            let ans_x = oracle.query(vx, ret_iid);
            assert!(
                ans_x.sites.contains(wrapped_x_site),
                "v.x lost bridge unwrap allocation (via_merge={via_merge}): {ans_x:?}"
            );
        }

        // `v.z` (and `Object.assign({}, v).z`) propagates BOTH `this.__z` (`wrapped_z_site`) AND `cond_get_z` (`alt_z_site`):
        for vz in [read_z, copy_z] {
            let ans_z = oracle.query(vz, ret_iid);
            assert!(
                ans_z.sites.contains(wrapped_z_site),
                "v.z lost bridge unwrap allocation (via_merge={via_merge}): {ans_z:?}"
            );
            assert!(
                ans_z.sites.contains(alt_z_site),
                "v.z missed alternative conditional getter on bridged key (via_merge={via_merge}): {ans_z:?}"
            );
        }
    }
}

#[test]
fn multi_accessor_keyed_lookup_and_512_getter_class_property_reads_scale_linearly() {
    use crate::dataflow::const_strings::{AccessorKey, AccessorPair, Placement};

    // Part A: Keyed `non_bridge_multi_accessors_on` across direct-parts `accessor_lookup`,
    // multi-getter/multi-setter `class_accessors` (> 2 entries exercising inline + spilled
    // `SmallFuncVec`), bridged alternative filtering, `rebuild_derived_tables()`, and `merge()`.
    {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let s_multi = m.sym.intern("multiProp");
        let s_bridged = m.sym.intern("bridgedProp");
        let s_backing = m.sym.intern("__bridged");
        let s_direct_only = m.sym.intern("directOnlyProp");
        let s_sink_1 = m.sym.intern("sink1");
        let s_sink_2 = m.sym.intern("sink2");

        let mk_getter = |m: &mut Module, name: &str| {
            let (gf, gb, _) = add_cls_fn(m, cid, name, FunctionKind::Getter, 0);
            let site = InstId::new(m.insts.len() as u32);
            let obj = emit(m, gb, Op::AllocObject { shape: c_empty });
            emit_void(m, gb, Op::Return { value: Some(obj) });
            (gf, site)
        };
        let (g1, g1_site) = mk_getter(&mut m, "g_multi_1");
        let (g2, g2_site) = mk_getter(&mut m, "g_multi_2");
        let (g3, g3_site) = mk_getter(&mut m, "g_multi_3");
        let (bg, _bg_site) = mk_getter(&mut m, "g_bridge");
        let (alt_g, alt_g_site) = mk_getter(&mut m, "g_alt_bridge");
        let (direct_g, direct_g_site) = mk_getter(&mut m, "g_direct_lookup");

        let (bs, bsb, _) = add_cls_fn(&mut m, cid, "s_bridge", FunctionKind::Setter, 1);
        emit_void(&mut m, bsb, Op::Return { value: None });

        let (s1, s1b, s1p) = add_cls_fn(&mut m, cid, "s_multi_1", FunctionKind::Setter, 1);
        emit_void(
            &mut m,
            s1b,
            Op::StoreProp {
                object: s1p[2],
                name: s_sink_1,
                value: s1p[3],
            },
        );
        emit_void(&mut m, s1b, Op::Return { value: None });

        let (s2, s2b, s2p) = add_cls_fn(&mut m, cid, "s_multi_2", FunctionKind::Setter, 1);
        emit_void(
            &mut m,
            s2b,
            Op::StoreProp {
                object: s2p[2],
                name: s_sink_2,
                value: s2p[3],
            },
        );
        emit_void(&mut m, s2b, Op::Return { value: None });

        let (alt_s, asb, _) = add_cls_fn(&mut m, cid, "s_alt_bridge", FunctionKind::Setter, 1);
        emit_void(&mut m, asb, Op::Return { value: None });

        let (direct_s, dsb, _) =
            add_cls_fn(&mut m, cid, "s_direct_lookup", FunctionKind::Setter, 1);
        emit_void(&mut m, dsb, Op::Return { value: None });

        let (wrap_helper, whb, _) =
            add_cls_fn(&mut m, cid, "mk_bridge_box", FunctionKind::Function, 1);
        let wh_cell = emit(&mut m, whb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            whb,
            Op::Return {
                value: Some(wh_cell),
            },
        );

        let (ctor, cb, cp) = add_cls_fn(
            &mut m,
            cid,
            "KeyedMultiAccCls",
            FunctionKind::Constructor,
            0,
        );
        let wrapped_site = InstId::new(m.insts.len() as u32);
        let wrapped_obj = emit(&mut m, cb, Op::AllocObject { shape: c_empty });
        let wrap_fn = emit(
            &mut m,
            cb,
            Op::DefineFunc {
                body: wrap_helper,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let wrap_call_iid = InstId::new(m.insts.len() as u32);
        let cell = emit(
            &mut m,
            cb,
            Op::Call {
                callee: wrap_fn,
                this: None,
                args: vec![wrapped_obj],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            cb,
            Op::StoreProp {
                object: cp[2],
                name: s_backing,
                value: cell,
            },
        );
        emit_void(&mut m, cb, Op::Return { value: Some(cp[2]) });

        let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let cls_site = InstId::new(m.insts.len() as u32);
        let cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let r_multi = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_multi,
            },
        );
        let r_bridged = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_bridged,
            },
        );
        let r_direct_only = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_direct_only,
            },
        );
        let payload_site = InstId::new(m.insts.len() as u32);
        let payload = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::StoreProp {
                object: inst,
                name: s_multi,
                value: payload,
            },
        );
        let r_sink_1 = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_sink_1,
            },
        );
        let r_sink_2 = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_sink_2,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let mut parts_model = ReactiveModelIndex::default();
        parts_model.ctor_to_class_site.insert(ctor, cls_site);
        parts_model.wrapper_calls.insert(
            wrap_call_iid,
            WrapperCallSite {
                func: ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(wrapped_obj),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
        parts_model.bridges_by_class_prop.insert(
            (cls_site, s_bridged),
            ReactiveAccessorBridge {
                class_site: cls_site,
                prop: s_bridged,
                backing_prop: s_backing,
                getter: bg,
                setter: Some(bs),
                unwraps_observed: false,
            },
        );
        parts_model.class_accessors.extend([
            AttachedClassAccessor {
                attach_inst: None,
                class_site: cls_site,
                is_static: false,
                prop: s_multi,
                getter: Some(g1),
                setter: Some(s1),
            },
            AttachedClassAccessor {
                attach_inst: Some(cls_site),
                class_site: cls_site,
                is_static: false,
                prop: s_multi,
                getter: Some(g2),
                setter: Some(s2),
            },
            AttachedClassAccessor {
                attach_inst: Some(cls_site),
                class_site: cls_site,
                is_static: false,
                prop: s_multi,
                getter: Some(g3),
                setter: Some(s1), // duplicate `s1` must be deduplicated
            },
            AttachedClassAccessor {
                attach_inst: None,
                class_site: cls_site,
                is_static: false,
                prop: s_bridged,
                getter: Some(bg),
                setter: Some(bs),
            },
            AttachedClassAccessor {
                attach_inst: Some(cls_site),
                class_site: cls_site,
                is_static: false,
                prop: s_bridged,
                getter: Some(alt_g),
                setter: Some(alt_s),
            },
        ]);
        // Direct `accessor_lookup` entry without a corresponding `class_accessors` item:
        parts_model.accessor_lookup.insert(
            AccessorKey {
                class_site: cls_site,
                placement: Placement::Instance,
                prop: s_direct_only,
            },
            AccessorPair {
                getter: Some(direct_g),
                setter: Some(direct_s),
            },
        );
        parts_model.add_may_own_non_bridge_inst_member(cls_site, s_bridged);
        parts_model.rebuild_derived_tables();
        assert!(parts_model.approx_heap_bytes() > 0);

        let mut merged_model = ReactiveModelIndex::default();
        merged_model.merge(parts_model.clone());

        for rm in [&parts_model, &merged_model] {
            assert_eq!(
                rm.non_bridge_multi_accessors_on(cls_site, false, s_multi),
                (&[g1, g2, g3][..], &[s1, s2][..])
            );
            assert_eq!(
                rm.non_bridge_multi_accessors_on(cls_site, false, s_bridged),
                (&[alt_g][..], &[alt_s][..])
            );
            assert_eq!(
                rm.non_bridge_multi_accessors_on(cls_site, false, s_direct_only),
                (&[direct_g][..], &[direct_s][..])
            );
        }

        let links = ModuleLinkTable::build(&m);
        let base = CallGraph::build_with_reactive(&m, &links, &merged_model);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(merged_model)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);

        let ans_multi = oracle.query(r_multi, ret_iid);
        for site in [g1_site, g2_site, g3_site] {
            assert!(ans_multi.sites.contains(site));
        }
        let ans_bridged = oracle.query(r_bridged, ret_iid);
        assert!(ans_bridged.sites.contains(wrapped_site));
        assert!(ans_bridged.sites.contains(alt_g_site));
        let ans_direct = oracle.query(r_direct_only, ret_iid);
        assert_eq!(ans_direct.sites, AllocSiteSet::one(direct_g_site));
        assert_eq!(
            oracle.query(r_sink_1, ret_iid).sites,
            AllocSiteSet::one(payload_site)
        );
        assert_eq!(
            oracle.query(r_sink_2, ret_iid).sites,
            AllocSiteSet::one(payload_site)
        );
    }

    // Part B: 512 distinct getters on a single class + 512 distinct named `LoadProp` reads
    // execute in linear `O(N)` time via `O(1)` keyed `resolve_class_inst_prop`.
    {
        const COUNT: usize = 512;
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_undef = m.consts.push(Const::Undefined);
        let s_proto = m.sym.intern("prototype");

        let (ctor, cb, cp) = add_cls_fn(
            &mut m,
            cid,
            "Wide512GettersCls",
            FunctionKind::Constructor,
            0,
        );
        emit_void(&mut m, cb, Op::Return { value: Some(cp[2]) });

        let mut prop_syms = Vec::with_capacity(COUNT);
        let mut getter_fns = Vec::with_capacity(COUNT);
        let mut getter_sites = Vec::with_capacity(COUNT);
        for i in 0..COUNT {
            prop_syms.push(m.sym.intern(&format!("wideProp_{i}")));
            let (gf, gb, _) = add_cls_fn(
                &mut m,
                cid,
                &format!("get_wideProp_{i}"),
                FunctionKind::Getter,
                0,
            );
            let site = InstId::new(m.insts.len() as u32);
            let obj = emit(&mut m, gb, Op::AllocObject { shape: c_empty });
            emit_void(&mut m, gb, Op::Return { value: Some(obj) });
            getter_fns.push(gf);
            getter_sites.push(site);
        }

        let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
        let cls_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let proto_val = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: cls_val,
                name: s_proto,
            },
        );
        for (i, &gf) in getter_fns.iter().enumerate() {
            let g_clos = emit(
                &mut m,
                mb,
                Op::DefineFunc {
                    body: gf,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let key_v = load_string(&mut m, mb, &format!("wideProp_{i}"));
            let _ = emit(
                &mut m,
                mb,
                Op::DefineGetterSetterByValue {
                    obj: proto_val,
                    key: key_v,
                    getter: g_clos,
                    setter: undef_val,
                    set_name: undef_val,
                },
            );
        }
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let mut loads = Vec::with_capacity(COUNT);
        for &psym in &prop_syms {
            loads.push(emit(
                &mut m,
                mb,
                Op::LoadProp {
                    object: inst,
                    name: psym,
                },
            ));
        }
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let links = ModuleLinkTable::build(&m);
        let reactive = ReactiveModelIndex::from_es_accessors(&m);
        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let elapsed = t0.elapsed();

        assert!(!parts.stats.capped);
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "512-getter single-class property reads regressed to {elapsed:?}"
        );
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        for (i, &lv) in loads.iter().enumerate() {
            let ans = oracle.query(lv, ret_iid);
            assert_eq!(ans.sites, AllocSiteSet::one(getter_sites[i]));
            assert!(!ans.has_unknown);
        }
    }
}

#[test]
fn idempotent_multi_accessor_rebuild_and_1024_same_key_getters_dedup_linearly() {
    use crate::dataflow::const_strings::{AccessorKey, AccessorPair, Placement};

    // Part A: Calling `rebuild_derived_tables()` three consecutive times (plus `merge()`)
    // preserves direct `accessor_lookup` / `multi_accessor_lookup` alternatives alongside
    // `class_accessors`, and static multi-getters fire every alternative getter across
    // direct, inherited, and mega-channel canary reads.
    {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_null = m.consts.push(Const::Null);
        let c_undef = m.consts.push(Const::Undefined);
        let c_two = m.consts.intern(Const::Int32(2));
        let s_prop = m.sym.intern("sharedProp");
        let s_stat = m.sym.intern("statMulti");
        let s_chan = m.sym.intern("ChanDomain0");
        let s_set = m.sym.intern("set");
        let s_get = m.sym.intern("get");

        let mk_getter = |m: &mut Module, name: &str| {
            let (gf, gb, _) = add_cls_fn(m, cid, name, FunctionKind::Getter, 0);
            let site = InstId::new(m.insts.len() as u32);
            let obj = emit(m, gb, Op::AllocObject { shape: c_empty });
            emit_void(m, gb, Op::Return { value: Some(obj) });
            (gf, site)
        };
        let (g1, _) = mk_getter(&mut m, "g_cls_acc");
        let (g2, _) = mk_getter(&mut m, "g_direct_lookup_1");
        let (g3, _) = mk_getter(&mut m, "g_direct_lookup_2");
        let (s1, s1b, _) = add_cls_fn(&mut m, cid, "s_cls_acc", FunctionKind::Setter, 1);
        emit_void(&mut m, s1b, Op::Return { value: None });
        let (s2, s2b, _) = add_cls_fn(&mut m, cid, "s_direct_lookup", FunctionKind::Setter, 1);
        emit_void(&mut m, s2b, Op::Return { value: None });

        let (sg1, sg1_site) = mk_getter(&mut m, "stat_g1");
        let (sg2, sg2_site) = mk_getter(&mut m, "stat_g2");

        let (base_ctor, bcb, bcp) =
            add_cls_fn(&mut m, cid, "StatBaseCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );
        let (sub_ctor, scb, scp) =
            add_cls_fn(&mut m, cid, "StatSubCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );

        let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 2);
        let cond = mp[3];
        let dyn_key = mp[4];
        let null_val = emit(&mut m, mb, Op::LoadConst(c_null));
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));

        let c_stat_k = m.consts.intern(Const::String(s_stat));
        let c_sg1_m = m.consts.intern(Const::method_ref(sg1));
        let base_members = m.consts.push_array(vec![c_stat_k, c_sg1_m, c_two]);
        let base_cls_site = InstId::new(m.insts.len() as u32);
        let base_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: base_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Getter,
                }],
                count: 0,
            })),
        );
        let sub_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(base_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let b_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_then);
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);
        emit_void(
            &mut m,
            mb,
            Op::CondBranch {
                cond,
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        m.block_mut(b_then)
            .expect("b_then")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: mb,
                kind: erek_ir::EdgeKind::Normal,
            });

        let sg2_clos = emit(
            &mut m,
            b_then,
            Op::DefineFunc {
                body: sg2,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let k_stat = load_string(&mut m, b_then, "statMulti");
        let _ = emit(
            &mut m,
            b_then,
            Op::DefineGetterSetterByValue {
                obj: base_cls,
                key: k_stat,
                getter: sg2_clos,
                setter: null_val,
                set_name: undef_val,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        m.block_mut(b_join)
            .expect("b_join")
            .preds
            .push(erek_ir::Edge {
                from: b_then,
                kind: erek_ir::EdgeKind::Normal,
            });

        let read_base_stat = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: base_cls,
                name: s_stat,
            },
        );
        let read_sub_stat = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: sub_cls,
                name: s_stat,
            },
        );

        // Mega-channel canary read of `base_cls.statMulti` and `sub_cls.statMulti`:
        let c0 = emit(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_chan,
                default: None,
            },
        );
        let c0_set = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: c0,
                name: s_set,
            },
        );
        let c0_get = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: c0,
                name: s_get,
            },
        );
        let mut chan_writes = Vec::new();
        for (idx, val) in [base_cls, sub_cls, base_cls].into_iter().enumerate() {
            let ks = format!("stat_k_{idx}");
            let ksym = m.sym.intern(&ks);
            let kv = load_string(&mut m, b_join, &ks);
            let wiid = InstId::new(m.insts.len() as u32);
            let _ = emit(
                &mut m,
                b_join,
                Op::Call {
                    callee: c0_set,
                    this: Some(c0),
                    args: vec![kv, val],
                    kind: CallKind::Dynamic,
                },
            );
            chan_writes.push((wiid, ksym, val));
        }
        let dyn_read_iid = InstId::new(m.insts.len() as u32);
        let dyn_cls = emit(
            &mut m,
            b_join,
            Op::Call {
                callee: c0_get,
                this: Some(c0),
                args: vec![dyn_key],
                kind: CallKind::Dynamic,
            },
        );
        let read_canary_stat = emit(
            &mut m,
            b_join,
            Op::LoadProp {
                object: dyn_cls,
                name: s_stat,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, b_join, Op::Return { value: None });

        // Test 3 consecutive `rebuild_derived_tables()` calls + `merge()` idempotence:
        let mut rm1 = ReactiveModelIndex::default();
        rm1.class_accessors.push(AttachedClassAccessor {
            attach_inst: None,
            class_site: base_cls_site,
            is_static: false,
            prop: s_prop,
            getter: Some(g1),
            setter: Some(s1),
        });
        rm1.accessor_lookup.insert(
            AccessorKey {
                class_site: base_cls_site,
                placement: Placement::Instance,
                prop: s_prop,
            },
            AccessorPair {
                getter: Some(g2),
                setter: Some(s2),
            },
        );
        for round_idx in 0..3 {
            rm1.rebuild_derived_tables();
            assert_eq!(
                rm1.non_bridge_multi_accessors_on(base_cls_site, false, s_prop),
                (&[g1, g2][..], &[s1, s2][..]),
                "lost direct accessor_lookup alternative on rebuild iteration {round_idx}"
            );
        }

        let mut rm2 = ReactiveModelIndex::default();
        rm2.accessor_lookup.insert(
            AccessorKey {
                class_site: base_cls_site,
                placement: Placement::Instance,
                prop: s_prop,
            },
            AccessorPair {
                getter: Some(g3),
                setter: None,
            },
        );
        rm2.rebuild_derived_tables();
        rm1.merge(rm2);
        for _ in 0..2 {
            assert_eq!(
                rm1.non_bridge_multi_accessors_on(base_cls_site, false, s_prop),
                (&[g1, g2, g3][..], &[s1, s2][..])
            );
            rm1.rebuild_derived_tables();
        }

        // Verify static multi-getters fire both `sg1` and `sg2` across direct, inherited, and canary loads:
        let links = ModuleLinkTable::build(&m);
        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        for (wiid, ksym, val) in chan_writes {
            reactive.channel_api_calls.insert(
                wiid,
                ChannelApiCall::Write {
                    domain: ChannelDomain::DOMAIN_0,
                    key: Some(ksym),
                    value: val,
                },
            );
        }
        reactive.channel_api_calls.insert(
            dyn_read_iid,
            ChannelApiCall::Read {
                domain: ChannelDomain::DOMAIN_0,
                key: None,
            },
        );
        reactive.rebuild_derived_tables();
        assert_eq!(
            reactive.non_bridge_multi_accessors_on(base_cls_site, true, s_stat),
            (&[sg1, sg2][..], &[][..])
        );

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                canary_policy: ChannelCanaryPolicy {
                    max_exact_catchall_writes: 1,
                    max_exact_wildcard_writes: 1,
                },
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        for v in [read_base_stat, read_sub_stat, read_canary_stat] {
            let ans = oracle.query(v, ret_iid);
            assert!(ans.sites.contains(sg1_site), "missing sg1_site: {ans:?}");
            assert!(ans.sites.contains(sg2_site), "missing sg2_site: {ans:?}");
        }
    }

    // Part B: `1,024` distinct conditional getters on the SAME `(class_site, prop)` (plus
    // 512 + 512 superclass climb merge with cross-tier duplicates) exercise `SmallFuncVec::seen`
    // and `Pta::resolve_class_inst_prop` lazy hash deduplication in linear `O(N)` time.
    {
        const TOTAL: usize = 1024;
        const HALF: usize = TOTAL / 2;

        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let s_same = m.sym.intern("sameHotProp");

        let (single_ctor, scb, scp) =
            add_cls_fn(&mut m, cid, "Single1024Cls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );
        let (base_ctor, bcb, bcp) =
            add_cls_fn(&mut m, cid, "Base512Cls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );
        let (sub_ctor, subcb, subcp) =
            add_cls_fn(&mut m, cid, "Sub512Cls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            subcb,
            Op::Return {
                value: Some(subcp[2]),
            },
        );

        let mut getter_fns = Vec::with_capacity(TOTAL);
        let mut getter_sites = Vec::with_capacity(TOTAL);
        for i in 0..TOTAL {
            let (gf, gb, _) = add_cls_fn(
                &mut m,
                cid,
                &format!("get_same_{i}"),
                FunctionKind::Getter,
                0,
            );
            let site = InstId::new(m.insts.len() as u32);
            let obj = emit(&mut m, gb, Op::AllocObject { shape: c_empty });
            emit_void(&mut m, gb, Op::Return { value: Some(obj) });
            getter_fns.push(gf);
            getter_sites.push(site);
        }

        let (_main_fn, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let single_site = InstId::new(m.insts.len() as u32);
        let single_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: single_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let base_site = InstId::new(m.insts.len() as u32);
        let base_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_site = InstId::new(m.insts.len() as u32);
        let sub_cls = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(base_cls),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let single_inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: single_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let sub_inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: sub_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let read_single = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: single_inst,
                name: s_same,
            },
        );
        let read_sub = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: sub_inst,
                name: s_same,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let links = ModuleLinkTable::build(&m);
        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        for &gf in &getter_fns {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(single_site),
                class_site: single_site,
                is_static: false,
                prop: s_same,
                getter: Some(gf),
                setter: None,
            });
        }
        // Push duplicates across all `1,024` entries to verify `SmallFuncVec::seen` deduplication:
        for &gf in &getter_fns {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(single_site),
                class_site: single_site,
                is_static: false,
                prop: s_same,
                getter: Some(gf),
                setter: None,
            });
        }
        // `Sub512` gets `0..512`, `Base512` gets `256..1024` (overlapping `256..512` across climb!):
        for &gf in &getter_fns[..HALF] {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(sub_site),
                class_site: sub_site,
                is_static: false,
                prop: s_same,
                getter: Some(gf),
                setter: None,
            });
        }
        for &gf in &getter_fns[(HALF / 2)..TOTAL] {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(base_site),
                class_site: base_site,
                is_static: false,
                prop: s_same,
                getter: Some(gf),
                setter: None,
            });
        }
        reactive.add_may_own_non_bridge_inst_member(single_site, s_same);
        reactive.add_may_own_non_bridge_inst_member(sub_site, s_same);
        reactive.add_may_own_non_bridge_inst_member(base_site, s_same);
        reactive.rebuild_derived_tables();
        assert_eq!(
            reactive
                .non_bridge_multi_accessors_on(single_site, false, s_same)
                .0,
            getter_fns.as_slice()
        );
        assert!(reactive.approx_heap_bytes() > 0);

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let elapsed = t0.elapsed();
        assert!(!parts.stats.capped);
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "1,024 same-key multi-accessor resolution regressed to {elapsed:?}"
        );

        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        for v in [read_single, read_sub] {
            let ans = oracle.query(v, ret_iid);
            assert_eq!(ans.sites.len(), TOTAL);
            for &site in &getter_sites {
                assert!(ans.sites.contains(site));
            }
            assert!(ans.has_unknown);
        }
    }
}

#[test]
fn es_dominance_read_or_setter_interrupts_direct_only_accessor_seeding_and_512_copy_getters() {
    use crate::dataflow::const_strings::{AccessorKey, AccessorPair, Placement};
    use crate::dataflow::lex_env::StaticLexEnvIndex;

    // Part A1: `ReactiveModelIndex::from_es_accessors_only` — `const f = C.prototype.h`
    // (`LoadProp`) before `StoreOwnPropName(C.prototype, "h", zero)` in `C`'s own block
    // observes `C`'s inline getter before the overwrite, so `h` must survive in
    // `class_accessors` and both `f()` and `new C().h` reach `leak`.
    {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_two = m.consts.intern(Const::Int32(2));
        let s_proto = m.sym.intern("prototype");
        let s_h = m.sym.intern("h");

        let (leak_fn, lb, _) = add_cls_fn(&mut m, cid, "leak_fn", FunctionKind::Function, 0);
        let leak_site = InstId::new(m.insts.len() as u32);
        let leak_obj = emit(&mut m, lb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            lb,
            Op::Return {
                value: Some(leak_obj),
            },
        );

        let (get_h, ghb, _) = add_cls_fn(&mut m, cid, "get_h", FunctionKind::Getter, 0);
        let df_leak = emit(
            &mut m,
            ghb,
            Op::DefineFunc {
                body: leak_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let leak_clos_site = InstId::new(m.insts.len() as u32);
        let leak_clos = emit(&mut m, ghb, Op::AllocClosure { func: df_leak });
        emit_void(
            &mut m,
            ghb,
            Op::Return {
                value: Some(leak_clos),
            },
        );

        let (c_ctor, ccb, ccp) = add_cls_fn(&mut m, cid, "C", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            ccb,
            Op::Return {
                value: Some(ccp[2]),
            },
        );

        let (_, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let zero_val = emit(&mut m, mb, Op::LoadConst(c_zero));
        let c_h_key = m.consts.intern(Const::String(s_h));
        let c_gh_ref = m.consts.intern(Const::method_ref(get_h));
        let c_members = m.consts.push_array(vec![c_h_key, c_gh_ref, c_two]);
        let c_site = InstId::new(m.insts.len() as u32);
        let c_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: None,
                members: c_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let c_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_val,
                name: s_proto,
            },
        );
        let f_val = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_proto,
                name: s_h,
            },
        );
        emit_void(
            &mut m,
            mb,
            Op::StoreOwnPropName {
                object: c_proto,
                name: s_h,
                value: zero_val,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        let f_call_res = emit(
            &mut m,
            mb,
            Op::Call {
                callee: f_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let inst_h = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_h,
            },
        );
        let inst_call_res = emit(
            &mut m,
            mb,
            Op::Call {
                callee: inst_h,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        assert_eq!(
            reactive.non_bridge_multi_accessors_on(c_site, false, s_h).0,
            &[get_h]
        );
        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        assert!(oracle.query(f_call_res, ret_iid).sites.contains(leak_site));
        assert!(oracle.query(inst_h, ret_iid).sites.contains(leak_clos_site));
        assert!(
            oracle
                .query(inst_call_res, ret_iid)
                .sites
                .contains(leak_site)
        );
    }

    // Part A2: `ReactiveModelIndex::from_es_accessors_only` — setter-bearing `o.x = C.prototype`
    // (`StoreProp` on `o` with own setter, and also when `Object.prototype` carries a setter)
    // interrupts dominance before `StoreOwnPropName(C.prototype, "h", zero)`.
    for use_object_proto_setter in [false, true] {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_two = m.consts.intern(Const::Int32(2));
        let c_null = m.consts.push(Const::Null);
        let c_undef = m.consts.push(Const::Undefined);
        let s_proto = m.sym.intern("prototype");
        let s_obj_global = m.sym.intern("Object");
        let s_h = m.sym.intern("h");
        let s_x = m.sym.intern("x");
        let s_captured = m.sym.intern("captured");

        let (get_h, ghb, _) = add_cls_fn(&mut m, cid, "get_h", FunctionKind::Getter, 0);
        let leak_site = InstId::new(m.insts.len() as u32);
        let leak_obj = emit(&mut m, ghb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            ghb,
            Op::Return {
                value: Some(leak_obj),
            },
        );

        let (set_x, sxb, sxp) = add_cls_fn(&mut m, cid, "set_x", FunctionKind::Setter, 1);
        let proto_param = sxp[3];
        let observed = emit(
            &mut m,
            sxb,
            Op::LoadProp {
                object: proto_param,
                name: s_h,
            },
        );
        let box_from_lex = emit(
            &mut m,
            sxb,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            sxb,
            Op::StoreProp {
                object: box_from_lex,
                name: s_captured,
                value: observed,
            },
        );
        emit_void(&mut m, sxb, Op::Return { value: None });

        let (c_ctor, ccb, ccp) = add_cls_fn(&mut m, cid, "C", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            ccb,
            Op::Return {
                value: Some(ccp[2]),
            },
        );

        let (_, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let _ = emit(
            &mut m,
            mb,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let sink_box = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: sink_box,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let null_val = emit(&mut m, mb, Op::LoadConst(c_null));
        let undef_val = emit(&mut m, mb, Op::LoadConst(c_undef));
        let zero_val = emit(&mut m, mb, Op::LoadConst(c_zero));
        let o_val = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        let set_x_df = emit(
            &mut m,
            mb,
            Op::DefineFunc {
                body: set_x,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let set_x_clos = emit(&mut m, mb, Op::AllocClosure { func: set_x_df });
        let k_x = load_string(&mut m, mb, "x");
        let setter_target = if use_object_proto_setter {
            let obj_global = emit(
                &mut m,
                mb,
                Op::TryGetGlobal {
                    name: s_obj_global,
                    default: None,
                },
            );
            emit(
                &mut m,
                mb,
                Op::LoadProp {
                    object: obj_global,
                    name: s_proto,
                },
            )
        } else {
            o_val
        };
        let _ = emit(
            &mut m,
            mb,
            Op::DefineGetterSetterByValue {
                obj: setter_target,
                key: k_x,
                getter: null_val,
                setter: set_x_clos,
                set_name: undef_val,
            },
        );

        let c_h_key = m.consts.intern(Const::String(s_h));
        let c_gh_ref = m.consts.intern(Const::method_ref(get_h));
        let c_members = m.consts.push_array(vec![c_h_key, c_gh_ref, c_two]);
        let c_site = InstId::new(m.insts.len() as u32);
        let c_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: None,
                members: c_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let c_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_val,
                name: s_proto,
            },
        );
        emit_void(
            &mut m,
            mb,
            Op::StoreProp {
                object: o_val,
                name: s_x,
                value: c_proto,
            },
        );
        emit_void(
            &mut m,
            mb,
            Op::StoreOwnPropName {
                object: c_proto,
                name: s_h,
                value: zero_val,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        let captured_read = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: sink_box,
                name: s_captured,
            },
        );
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let inst_h = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_h,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        assert_eq!(
            reactive.non_bridge_multi_accessors_on(c_site, false, s_h).0,
            &[get_h],
            "inline getter lost (use_object_proto_setter={use_object_proto_setter})"
        );
        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        if !use_object_proto_setter {
            assert!(
                oracle
                    .query(captured_read, ret_iid)
                    .sites
                    .contains(leak_site)
            );
        }
        assert!(oracle.query(inst_h, ret_iid).sites.contains(leak_site));
    }

    // Part B: Direct-only `accessor_lookup` (`class_accessors` empty) for both
    // `Placement::Static` and `Placement::Instance`, across `rebuild_derived_tables()`
    // and `merge()`, fires on `C.h`, `Sub.h`, `C.prototype.h`, and `new C().h`.
    for via_merge in [false, true] {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let s_proto = m.sym.intern("prototype");
        let s_h = m.sym.intern("h");

        let (stat_g, sgb, _) = add_cls_fn(&mut m, cid, "direct_stat_g", FunctionKind::Getter, 0);
        let stat_site = InstId::new(m.insts.len() as u32);
        let stat_obj = emit(&mut m, sgb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            sgb,
            Op::Return {
                value: Some(stat_obj),
            },
        );

        let (inst_g, igb, _) = add_cls_fn(&mut m, cid, "direct_inst_g", FunctionKind::Getter, 0);
        let inst_site = InstId::new(m.insts.len() as u32);
        let inst_obj = emit(&mut m, igb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            igb,
            Op::Return {
                value: Some(inst_obj),
            },
        );

        let (c_ctor, ccb, ccp) = add_cls_fn(&mut m, cid, "DirectC", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            ccb,
            Op::Return {
                value: Some(ccp[2]),
            },
        );
        let (sub_ctor, scb, scp) =
            add_cls_fn(&mut m, cid, "DirectSub", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );

        let (_, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let c_site = InstId::new(m.insts.len() as u32);
        let c_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(c_val),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let read_c_stat = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_val,
                name: s_h,
            },
        );
        let read_sub_stat = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: sub_val,
                name: s_h,
            },
        );
        let c_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_val,
                name: s_proto,
            },
        );
        let read_proto_h = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_proto,
                name: s_h,
            },
        );
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: c_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let read_inst_h = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_h,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let mut model = ReactiveModelIndex::from_es_accessors(&m);
        assert!(model.class_accessors().is_empty());
        model.accessor_lookup.insert(
            AccessorKey {
                class_site: c_site,
                placement: Placement::Static,
                prop: s_h,
            },
            AccessorPair {
                getter: Some(stat_g),
                setter: None,
            },
        );
        model.accessor_lookup.insert(
            AccessorKey {
                class_site: c_site,
                placement: Placement::Instance,
                prop: s_h,
            },
            AccessorPair {
                getter: Some(inst_g),
                setter: None,
            },
        );
        let reactive = if via_merge {
            let mut dst = ReactiveModelIndex::default();
            dst.merge(model);
            dst
        } else {
            model.rebuild_derived_tables();
            model
        };
        assert!(reactive.class_accessors().is_empty());
        assert_eq!(reactive.accessors_of_class(c_site).len(), 2);

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        for sv in [read_c_stat, read_sub_stat] {
            let ans = oracle.query(sv, ret_iid);
            assert_eq!(ans.sites, AllocSiteSet::one(stat_site));
            assert!(!ans.has_unknown);
        }
        for iv in [read_proto_h, read_inst_h] {
            let ans = oracle.query(iv, ret_iid);
            assert_eq!(ans.sites, AllocSiteSet::one(inst_site));
            assert!(!ans.has_unknown);
        }
    }

    // Part C: `CopyDataProps` (`Object.assign`) on both a class (`Placement::Static`)
    // and a `ClassProto` (`Placement::Instance`) with `512` alternative getters on one
    // property executes linearly via `extend_unique_funcs`.
    {
        const COUNT: usize = 512;
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let s_proto = m.sym.intern("prototype");
        let s_shared = m.sym.intern("sharedCopyProp");

        let mut stat_fns = Vec::with_capacity(COUNT);
        let mut stat_sites = Vec::with_capacity(COUNT);
        let mut inst_fns = Vec::with_capacity(COUNT);
        let mut inst_sites = Vec::with_capacity(COUNT);
        for idx in 0..COUNT {
            let (sg, sgb, _) = add_cls_fn(
                &mut m,
                cid,
                &format!("copy_sg_{idx}"),
                FunctionKind::Getter,
                0,
            );
            let s_site = InstId::new(m.insts.len() as u32);
            let s_obj = emit(&mut m, sgb, Op::AllocObject { shape: c_empty });
            emit_void(&mut m, sgb, Op::Return { value: Some(s_obj) });
            stat_fns.push(sg);
            stat_sites.push(s_site);

            let (ig, igb, _) = add_cls_fn(
                &mut m,
                cid,
                &format!("copy_ig_{idx}"),
                FunctionKind::Getter,
                0,
            );
            let i_site = InstId::new(m.insts.len() as u32);
            let i_obj = emit(&mut m, igb, Op::AllocObject { shape: c_empty });
            emit_void(&mut m, igb, Op::Return { value: Some(i_obj) });
            inst_fns.push(ig);
            inst_sites.push(i_site);
        }

        let (c_ctor, ccb, ccp) =
            add_cls_fn(&mut m, cid, "CopyMultiCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            ccb,
            Op::Return {
                value: Some(ccp[2]),
            },
        );

        let (_, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
        let c_site = InstId::new(m.insts.len() as u32);
        let c_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let dst_stat = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::CopyDataProps {
                dst: dst_stat,
                src: c_val,
            },
        );
        let read_stat = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dst_stat,
                name: s_shared,
            },
        );

        let c_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: c_val,
                name: s_proto,
            },
        );
        let dst_proto = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            mb,
            Op::CopyDataProps {
                dst: dst_proto,
                src: c_proto,
            },
        );
        let read_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: dst_proto,
                name: s_shared,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let links = ModuleLinkTable::build(&m);
        let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
        for &sg in &stat_fns {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(c_site),
                class_site: c_site,
                is_static: true,
                prop: s_shared,
                getter: Some(sg),
                setter: None,
            });
        }
        for &ig in &inst_fns {
            reactive.class_accessors.push(AttachedClassAccessor {
                attach_inst: Some(c_site),
                class_site: c_site,
                is_static: false,
                prop: s_shared,
                getter: Some(ig),
                setter: None,
            });
        }
        reactive.add_may_own_non_bridge_inst_member(c_site, s_shared);
        reactive.rebuild_derived_tables();

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let elapsed = t0.elapsed();
        assert!(!parts.stats.capped);
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "512-getter CopyDataProps on class and ClassProto regressed to {elapsed:?}"
        );

        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        let ans_stat = oracle.query(read_stat, ret_iid);
        assert_eq!(ans_stat.sites.len(), COUNT);
        for &site in &stat_sites {
            assert!(ans_stat.sites.contains(site));
        }
        let ans_proto = oracle.query(read_proto, ret_iid);
        assert_eq!(ans_proto.sites.len(), COUNT);
        for &site in &inst_sites {
            assert!(ans_proto.sites.contains(site));
        }
    }
}

#[test]
fn es_dominance_to_property_key_coercion_and_512_phi_chain_memoization_scale_linearly() {
    use crate::dataflow::lex_env::StaticLexEnvIndex;

    // Part A: `UnaryOp(UnOp::ToPropertyKey, obj_with_toString)` (and `SetObjectWithProto`)
    // before `StoreOwnPropName(C.prototype, "h", zero)` interrupts ES dominance in
    // `from_es_accessors_only`, preserving `C`'s inline getter `h`, whereas
    // `UnaryOp(UnOp::ToPropertyKey, pure_const_str)` on a pure primitive keeps dominance intact.
    for mode in ["to_prop_key_obj", "set_proto", "to_prop_key_prim_control"] {
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_two = m.consts.intern(Const::Int32(2));
        let s_proto = m.sym.intern("prototype");
        let s_h = m.sym.intern("h");

        let (get_h, ghb, _) = add_cls_fn(&mut m, cid, "get_h", FunctionKind::Getter, 0);
        let leak_site = InstId::new(m.insts.len() as u32);
        let leak_obj = emit(&mut m, ghb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            ghb,
            Op::Return {
                value: Some(leak_obj),
            },
        );

        let (base_ctor, bcb, bcp) =
            add_cls_fn(&mut m, cid, "CoerceBase", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );
        let (sub_ctor, scb, scp) =
            add_cls_fn(&mut m, cid, "CoerceSub", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );

        let (_, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
        let obj_with_to_string = mp[3];
        let zero_val = emit(&mut m, mb, Op::LoadConst(c_zero));
        let c_h_key = m.consts.intern(Const::String(s_h));
        let c_gh_ref = m.consts.intern(Const::method_ref(get_h));
        let base_members = m.consts.push_array(vec![c_h_key, c_gh_ref, c_two]);

        let base_site = InstId::new(m.insts.len() as u32);
        let base_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: base_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let sub_site = InstId::new(m.insts.len() as u32);
        let sub_val = emit(
            &mut m,
            mb,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(base_val),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let target_cls_val = if mode == "to_prop_key_prim_control" {
            sub_val
        } else {
            base_val
        };
        let target_proto = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: target_cls_val,
                name: s_proto,
            },
        );
        match mode {
            "to_prop_key_obj" => {
                let _ = emit(
                    &mut m,
                    mb,
                    Op::UnaryOp {
                        op: erek_ir::UnOp::ToPropertyKey,
                        operand: obj_with_to_string,
                    },
                );
            }
            "set_proto" => {
                let fresh_o = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
                let fresh_p = emit(&mut m, mb, Op::AllocObject { shape: c_empty });
                emit_void(
                    &mut m,
                    mb,
                    Op::SetObjectWithProto {
                        proto: fresh_p,
                        obj: fresh_o,
                    },
                );
            }
            _ => {
                let pure_str = load_string(&mut m, mb, "pureKey");
                let _ = emit(
                    &mut m,
                    mb,
                    Op::UnaryOp {
                        op: erek_ir::UnOp::ToPropertyKey,
                        operand: pure_str,
                    },
                );
            }
        }
        emit_void(
            &mut m,
            mb,
            Op::StoreOwnPropName {
                object: target_proto,
                name: s_h,
                value: zero_val,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        let inst = emit(
            &mut m,
            mb,
            Op::Call {
                callee: target_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let read_h = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: inst,
                name: s_h,
            },
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        emit_void(&mut m, mb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        if mode == "to_prop_key_prim_control" {
            assert!(reactive.has_definite_own_non_bridge_inst_member(sub_site, s_h));
        } else {
            assert_eq!(
                reactive
                    .non_bridge_multi_accessors_on(base_site, false, s_h)
                    .0,
                &[get_h],
                "getter h wrongly pruned for mode={mode}"
            );
        }

        let base = CallGraph::build_with_reactive(&m, &links, &reactive);
        let parts = analyze(
            &m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        let ans = oracle.query(read_h, ret_iid);
        if mode == "to_prop_key_prim_control" {
            assert!(!ans.sites.contains(leak_site));
        } else {
            assert!(ans.sites.contains(leak_site), "missed leak for mode={mode}");
        }
    }

    // Part B: 512-deep non-`Object` `Phi` chain used 512 times in a module with a class
    // executes linearly (`O(|Values|)`) via `EsDominanceMemo`.
    {
        const DEPTH: usize = 512;
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);

        let (c_ctor, ccb, ccp) =
            add_cls_fn(&mut m, cid, "PhiMemoCls", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            ccb,
            Op::Return {
                value: Some(ccp[2]),
            },
        );
        let (noop_fn, nb, _) = add_cls_fn(&mut m, cid, "noop", FunctionKind::Function, 1);
        emit_void(&mut m, nb, Op::Return { value: None });

        let (main_fn, entry_b, mp) =
            add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 2);
        let cond = mp[3];
        let seed_param = mp[4];
        let _ = emit(
            &mut m,
            entry_b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            entry_b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: c_ctor,
                heritage: None,
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let df_noop = emit(
            &mut m,
            entry_b,
            Op::DefineFunc {
                body: noop_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let clos_noop = emit(&mut m, entry_b, Op::AllocClosure { func: df_noop });
        let alt_seed = emit(&mut m, entry_b, Op::AllocObject { shape: c_empty });

        let mut cur_b = entry_b;
        let mut cur_val = seed_param;
        for _ in 0..DEPTH {
            let b_left = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(main_fn).expect("main_fn").blocks.push(b_left);
            let b_join = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

            emit_void(
                &mut m,
                cur_b,
                Op::CondBranch {
                    cond,
                    true_dest: b_left,
                    false_dest: b_join,
                },
            );
            m.block_mut(b_left)
                .expect("b_left")
                .preds
                .push(erek_ir::Edge {
                    from: cur_b,
                    kind: erek_ir::EdgeKind::Normal,
                });
            let left_mov = emit(&mut m, b_left, Op::Mov { src: cur_val });
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });
            m.block_mut(b_join).expect("b_join").preds.extend([
                erek_ir::Edge {
                    from: cur_b,
                    kind: erek_ir::EdgeKind::Normal,
                },
                erek_ir::Edge {
                    from: b_left,
                    kind: erek_ir::EdgeKind::Normal,
                },
            ]);

            cur_val = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: erek_ir::Edge {
                                from: cur_b,
                                kind: erek_ir::EdgeKind::Normal,
                            },
                            value: alt_seed,
                        },
                        erek_ir::PhiInput {
                            edge: erek_ir::Edge {
                                from: b_left,
                                kind: erek_ir::EdgeKind::Normal,
                            },
                            value: left_mov,
                        },
                    ],
                },
            );
            cur_b = b_join;
        }

        for _ in 0..DEPTH {
            emit_void(
                &mut m,
                cur_b,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: cur_val,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let _ = emit(
                &mut m,
                cur_b,
                Op::Call {
                    callee: clos_noop,
                    this: None,
                    args: vec![cur_val],
                    kind: CallKind::Direct,
                },
            );
            let _ = emit(
                &mut m,
                cur_b,
                Op::UnaryOp {
                    op: erek_ir::UnOp::ToPropertyKey,
                    operand: cur_val,
                },
            );
        }
        emit_void(&mut m, cur_b, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let _reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "512-deep Phi chain dominance precollect regressed to {elapsed:?}"
        );
    }

    // Part C: 64-level shared cyclic `Phi` diamond lattice (both non-primitive/object and
    // pure-primitive cyclic `Phi` diamonds, plus single-clean-`AllocObject` cyclic `Phi`)
    // executes in `O(|V| + |E|)` (`< 1s`, instead of `2^64` under cycle-resetting DFS)
    // via monotone forward CSR propagation in `EsDominanceFacts`.
    {
        const LEVELS: usize = 64;
        let (mut m, cid) = make_esm_module();
        let c_empty = m.consts.intern_object([]);
        let c_empty_arr = m.consts.push_array([]);
        let c_zero = m.consts.intern(Const::Int32(0));
        let c_one = m.consts.intern(Const::Int32(1));
        let c_two = m.consts.intern(Const::Int32(2));
        let s_proto = m.sym.intern("prototype");
        let s_h = m.sym.intern("h");
        let s_clean = m.sym.intern("cleanField");

        let (get_h, ghb, _) = add_cls_fn(&mut m, cid, "get_h_cyc", FunctionKind::Getter, 0);
        let leak_site = InstId::new(m.insts.len() as u32);
        let leak_obj = emit(&mut m, ghb, Op::AllocObject { shape: c_empty });
        emit_void(
            &mut m,
            ghb,
            Op::Return {
                value: Some(leak_obj),
            },
        );
        let (base_ctor, bcb, bcp) =
            add_cls_fn(&mut m, cid, "CyclicBase", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            bcb,
            Op::Return {
                value: Some(bcp[2]),
            },
        );
        let (sub_ctor, scb, scp) =
            add_cls_fn(&mut m, cid, "CyclicSub", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            scb,
            Op::Return {
                value: Some(scp[2]),
            },
        );
        let (noop_fn, nb, _) = add_cls_fn(&mut m, cid, "noop_cyc", FunctionKind::Function, 1);
        emit_void(&mut m, nb, Op::Return { value: None });

        let (main_fn, entry_b, mp) =
            add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 2);
        let cond = mp[3];
        let obj_seed = mp[4];
        let _ = emit(
            &mut m,
            entry_b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let prim_seed = emit(&mut m, entry_b, Op::LoadConst(c_one));
        let zero_val = emit(&mut m, entry_b, Op::LoadConst(c_zero));
        let clean_alloc_seed = emit(&mut m, entry_b, Op::AllocObject { shape: c_empty });
        let df_noop = emit(
            &mut m,
            entry_b,
            Op::DefineFunc {
                body: noop_fn,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let clos_noop = emit(&mut m, entry_b, Op::AllocClosure { func: df_noop });

        let b_hdr = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_hdr);
        emit_void(&mut m, entry_b, Op::Branch { dest: b_hdr });
        m.block_mut(b_hdr)
            .expect("b_hdr")
            .preds
            .push(erek_ir::Edge {
                from: entry_b,
                kind: erek_ir::EdgeKind::Normal,
            });

        // Placeholder header `Phi`s patched with latch back-edges after building the 64 diamonds:
        let hdr_obj_iid = InstId::new(m.insts.len() as u32);
        let hdr_obj_phi = emit(
            &mut m,
            b_hdr,
            Op::Phi {
                entries: vec![erek_ir::PhiInput {
                    edge: erek_ir::Edge {
                        from: entry_b,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    value: obj_seed,
                }],
            },
        );
        let hdr_prim_iid = InstId::new(m.insts.len() as u32);
        let hdr_prim_phi = emit(
            &mut m,
            b_hdr,
            Op::Phi {
                entries: vec![erek_ir::PhiInput {
                    edge: erek_ir::Edge {
                        from: entry_b,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    value: prim_seed,
                }],
            },
        );
        let hdr_clean_iid = InstId::new(m.insts.len() as u32);
        let hdr_clean_phi = emit(
            &mut m,
            b_hdr,
            Op::Phi {
                entries: vec![erek_ir::PhiInput {
                    edge: erek_ir::Edge {
                        from: entry_b,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    value: clean_alloc_seed,
                }],
            },
        );

        let mut cur_b = b_hdr;
        let mut obj_a = hdr_obj_phi;
        let mut obj_b = hdr_obj_phi;
        let mut prim_a = hdr_prim_phi;
        let mut prim_b = hdr_prim_phi;
        let mut clean_a = hdr_clean_phi;
        let mut clean_b = hdr_clean_phi;

        for _ in 0..LEVELS {
            let b_left = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(main_fn).expect("main_fn").blocks.push(b_left);
            let b_right = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(main_fn).expect("main_fn").blocks.push(b_right);
            let b_join = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(main_fn).expect("main_fn").blocks.push(b_join);

            emit_void(
                &mut m,
                cur_b,
                Op::CondBranch {
                    cond,
                    true_dest: b_left,
                    false_dest: b_right,
                },
            );
            m.block_mut(b_left)
                .expect("b_left")
                .preds
                .push(erek_ir::Edge {
                    from: cur_b,
                    kind: erek_ir::EdgeKind::Normal,
                });
            m.block_mut(b_right)
                .expect("b_right")
                .preds
                .push(erek_ir::Edge {
                    from: cur_b,
                    kind: erek_ir::EdgeKind::Normal,
                });

            let ol = emit(&mut m, b_left, Op::Mov { src: obj_a });
            let pl = emit(&mut m, b_left, Op::Mov { src: prim_a });
            let cl = emit(&mut m, b_left, Op::Mov { src: clean_a });
            emit_void(&mut m, b_left, Op::Branch { dest: b_join });

            let or = emit(&mut m, b_right, Op::Mov { src: obj_b });
            let pr = emit(&mut m, b_right, Op::Mov { src: prim_b });
            let cr = emit(&mut m, b_right, Op::Mov { src: clean_b });
            emit_void(&mut m, b_right, Op::Branch { dest: b_join });

            let edge_l = erek_ir::Edge {
                from: b_left,
                kind: erek_ir::EdgeKind::Normal,
            };
            let edge_r = erek_ir::Edge {
                from: b_right,
                kind: erek_ir::EdgeKind::Normal,
            };
            m.block_mut(b_join)
                .expect("b_join")
                .preds
                .extend([edge_l, edge_r]);

            // Shared diamond + cycle reference back to `hdr_*_phi` at every level:
            obj_a = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: ol,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: or,
                        },
                    ],
                },
            );
            obj_b = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: or,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: hdr_obj_phi,
                        },
                    ],
                },
            );
            prim_a = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: pl,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: pr,
                        },
                    ],
                },
            );
            prim_b = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: pr,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: hdr_prim_phi,
                        },
                    ],
                },
            );
            clean_a = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: cl,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: cr,
                        },
                    ],
                },
            );
            clean_b = emit(
                &mut m,
                b_join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput {
                            edge: edge_l,
                            value: cr,
                        },
                        erek_ir::PhiInput {
                            edge: edge_r,
                            value: hdr_clean_phi,
                        },
                    ],
                },
            );
            cur_b = b_join;
        }

        let b_exit = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(main_fn).expect("main_fn").blocks.push(b_exit);
        let latch_edge = erek_ir::Edge {
            from: cur_b,
            kind: erek_ir::EdgeKind::Normal,
        };
        m.block_mut(b_hdr).expect("b_hdr").preds.push(latch_edge);
        m.block_mut(b_exit).expect("b_exit").preds.push(latch_edge);
        if let Some(Op::Phi { entries }) = m.inst_mut(hdr_obj_iid).map(|i| &mut i.op) {
            entries.push(erek_ir::PhiInput {
                edge: latch_edge,
                value: obj_a,
            });
        }
        if let Some(Op::Phi { entries }) = m.inst_mut(hdr_prim_iid).map(|i| &mut i.op) {
            entries.push(erek_ir::PhiInput {
                edge: latch_edge,
                value: prim_a,
            });
        }
        if let Some(Op::Phi { entries }) = m.inst_mut(hdr_clean_iid).map(|i| &mut i.op) {
            entries.push(erek_ir::PhiInput {
                edge: latch_edge,
                value: clean_a,
            });
        }
        emit_void(
            &mut m,
            cur_b,
            Op::CondBranch {
                cond,
                true_dest: b_hdr,
                false_dest: b_exit,
            },
        );

        // Exercise the cyclic object `Phi` across `PutLexVar` / `Call`, and verify that
        // `UnaryOp(ToPropertyKey, prim_a)` + `StoreProp(clean_a, "cleanField", zero)` on
        // cyclic pure-primitive and single-clean-`AllocObject` `Phi`s do NOT interrupt
        // straight-line dominance of `Sub extends Base` in `b_exit`!
        emit_void(
            &mut m,
            b_exit,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: obj_a,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b_exit,
            Op::Call {
                callee: clos_noop,
                this: None,
                args: vec![obj_a],
                kind: CallKind::Direct,
            },
        );

        let c_h_key = m.consts.intern(Const::String(s_h));
        let c_gh_ref = m.consts.intern(Const::method_ref(get_h));
        let base_members = m.consts.push_array(vec![c_h_key, c_gh_ref, c_two]);
        let base_val = emit(
            &mut m,
            b_exit,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: base_ctor,
                heritage: None,
                members: base_members,
                member_attrs: vec![erek_ir::op::MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let sub_site = InstId::new(m.insts.len() as u32);
        let sub_val = emit(
            &mut m,
            b_exit,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: sub_ctor,
                heritage: Some(base_val),
                members: c_empty_arr,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_proto = emit(
            &mut m,
            b_exit,
            Op::LoadProp {
                object: sub_val,
                name: s_proto,
            },
        );
        let _ = emit(
            &mut m,
            b_exit,
            Op::UnaryOp {
                op: erek_ir::UnOp::ToPropertyKey,
                operand: prim_a,
            },
        );
        emit_void(
            &mut m,
            b_exit,
            Op::StoreProp {
                object: clean_a,
                name: s_clean,
                value: zero_val,
            },
        );
        emit_void(
            &mut m,
            b_exit,
            Op::StoreOwnPropName {
                object: sub_proto,
                name: s_h,
                value: zero_val,
                kind: erek_ir::OwnStoreKind::OwnProp,
            },
        );
        emit_void(&mut m, b_exit, Op::Return { value: None });

        let t0 = std::time::Instant::now();
        let links = ModuleLinkTable::build(&m);
        let lex_env = StaticLexEnvIndex::build(&m, &links);
        let reactive = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_env);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(30),
            "64-level cyclic Phi diamond dominance precollect regressed to {elapsed:?}"
        );
        assert!(reactive.has_definite_own_non_bridge_inst_member(sub_site, s_h));
        let _ = leak_site;
    }
}

#[test]
fn shared_multi_accessor_group_scales_without_materializing_pairs_and_unions_inline_and_bridge() {
    use crate::dataflow::AccessorKey;
    use crate::dataflow::Placement::{Instance, Static};
    use crate::dataflow::ifds::CallGraphOracle;
    use erek_ir::CallKind::{Direct, Dynamic};
    use erek_ir::Dialect::DynamicEcma;
    use erek_ir::FunctionKind::{Constructor, Function, Getter, Setter};
    use erek_ir::build::FuncBuilder;
    use erek_ir::op::MemberAttrs;
    use erek_ir::{FrameAbi, LitMethodKind};

    fn fb<'a>(m: &'a mut Module, name: &str, k: FunctionKind, n: usize) -> FuncBuilder<'a> {
        let (s, tys) = (m.sym.intern(name), vec![Ty::Any; 1 + n]);
        FuncBuilder::new(m, s, k, DynamicEcma, FrameAbi::HERMES_DEFAULT, &tys)
    }
    fn end(mut b: FuncBuilder<'_>, v: Option<ValueId>) -> FuncId {
        let rv = v.unwrap_or_else(|| b.const_undefined());
        b.ret(Some(rv));
        b.finish()
    }
    let mref = |b: &mut FuncBuilder<'_>, f| {
        let c = b.module_mut().consts.push(Const::method_ref(f));
        b.emit_val(Op::LoadConst(c), Ty::Any)
    };
    let cp = |b: &mut FuncBuilder<'_>, obj, prop, args, kind| {
        let callee = b.load_prop(obj, prop);
        let iid = InstId::new(b.module().insts.len() as u32);
        (
            iid,
            b.emit_val(
                Op::Call {
                    callee,
                    this: None,
                    args,
                    kind,
                },
                Ty::Any,
            ),
        )
    };
    let cls_op = |ctor, members, member_attrs: Vec<MemberAttrs>| {
        let count = member_attrs.len() as u16;
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs,
            count,
        }))
    };

    const N: usize = 64;
    let (mut m, _) = make_esm_module();
    let c_arr = m.consts.push_array([]);
    let [s_h, s_m, s_back, s_og] = ["h", "m", "__h", "Object"].map(|s| m.sym.intern(s));
    let [(t0, g0_s), (t63, g63_s), (t_inl, inl_s), (t_br, b_s)] =
        ["t0", "t63", "ti", "tb"].map(|n| {
            let mut b = fb(&mut m, n, Function, 0);
            let site = InstId::new(b.module().insts.len() as u32);
            let o = b.alloc_empty_object();
            (end(b, Some(o)), site)
        });
    let [bg, bs] = [Getter, Setter].map(|k| end(fb(&mut m, "br", k, 0), None));
    let m_fns: Vec<_> = (0..16)
        .map(|i| end(fb(&mut m, &format!("m_{i}"), Function, 0), None))
        .collect();
    let mut this_m_call_iid = InstId::new(0);
    let (mut getters, mut setters, mut ctors) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..N {
        let mut gb = fb(&mut m, &format!("g_{i}"), Getter, 0);
        if i == 1 {
            let this_v = gb.param(0).unwrap();
            this_m_call_iid = cp(&mut gb, this_v, "m", Vec::new(), Dynamic).0;
        }
        let gv = (i == 0 || i == N - 1).then(|| mref(&mut gb, if i == 0 { t0 } else { t63 }));
        getters.push(end(gb, gv));
        let mut sb = fb(&mut m, &format!("s_{i}"), Setter, 1);
        if i == 0 || i == N - 1 {
            let (object, value) = (sb.param(0).unwrap(), sb.param(1).unwrap());
            sb.store_prop(object, if i == 0 { "o0" } else { "o63" }, value);
        }
        setters.push(end(sb, None));
        ctors.push(end(fb(&mut m, &format!("C_{i}"), Constructor, 0), None));
    }
    let mut igb = fb(&mut m, "gi", Getter, 0);
    let iv = mref(&mut igb, t_inl);
    let g_inl = end(igb, Some(iv));
    let m_mems: Vec<_> = m_fns
        .iter()
        .map(|&mf| {
            let ids = [
                Const::String(s_m),
                Const::method_ref(mf),
                Const::MethodAffiliate(0),
            ]
            .map(|c| m.consts.push(c));
            m.consts.push_array(ids)
        })
        .collect();

    let mut mb = fb(&mut m, "func_main_0", Function, 0);
    let (mut c_sites, mut c_vals) = (Vec::with_capacity(N), Vec::with_capacity(N));
    for (i, &ctor) in ctors.iter().enumerate() {
        c_sites.push(InstId::new(mb.module().insts.len() as u32));
        let (mem, attrs) = match m_mems.get(i) {
            Some(&mm) => (
                mm,
                vec![MemberAttrs {
                    is_static: false,
                    kind: Function,
                }],
            ),
            None => (c_arr, Vec::new()),
        };
        c_vals.push(mb.emit_val(cls_op(ctor, mem, attrs), Ty::Any));
    }
    let [i0, i1] = [0, 1].map(|j| mb.call_new(c_vals[j], Vec::new()));
    let p0 = mb.load_prop(c_vals[0], "prototype");
    let dst = mb.alloc_empty_object();
    let dst_proto = mb.alloc_empty_object();
    let obj_ctor = mb.emit_val(
        Op::TryGetGlobal {
            name: s_og,
            default: None,
        },
        Ty::Any,
    );
    let _ = cp(&mut mb, obj_ctor, "assign", vec![dst, i0], Direct);
    let _ = cp(&mut mb, obj_ctor, "assign", vec![dst_proto, p0], Direct);
    let val_site = InstId::new(mb.module().insts.len() as u32);
    let vo = mb.alloc_empty_object();
    let pval_site = InstId::new(mb.module().insts.len() as u32);
    let pvo = mb.alloc_empty_object();
    let br_fn = mref(&mut mb, t_br);
    mb.store_prop(i0, "h", vo);
    mb.store_prop(p0, "h", pvo);
    mb.store_prop(i1, "__h", br_fn);
    let (call_iid, c_inst) = cp(&mut mb, i0, "h", vec![vo], Dynamic);
    let [c_stat, c_copy, c_proto, c_pcopy, c_br] =
        [c_vals[0], dst, p0, dst_proto, i1].map(|o| cp(&mut mb, o, "h", Vec::new(), Dynamic).1);
    let [r_s0, r_s63] = ["o0", "o63"].map(|name| mb.load_prop(i0, name));
    let [rp_s0, rp_s63] = ["o0", "o63"].map(|name| mb.load_prop(p0, name));
    let ret_iid = InstId::new(mb.module().insts.len() as u32);
    let main_f = end(mb, None);
    m.func_mut(main_f).unwrap().role = erek_ir::FuncRole::ModuleInit;
    m.classes[0].methods = (0..m.functions.len() as u32).map(FuncId::new).collect();

    let [inst_keys, stat_keys] = [Instance, Static].map(|placement| {
        c_sites
            .iter()
            .map(|&class_site| AccessorKey {
                class_site,
                placement,
                prop: s_h,
            })
            .collect::<Vec<_>>()
    });
    let (g_arc, s_arc): (Arc<[FuncId]>, Arc<[FuncId]>) = (getters.into(), setters.into());
    let mut rm_a = ReactiveModelIndex::from_es_accessors(&m);
    assert!(rm_a.class_accessors().is_empty());
    rm_a.register_shared_multi_accessor_group(&inst_keys, Arc::clone(&g_arc), Arc::clone(&s_arc));
    rm_a.rebuild_derived_tables();
    let mut rm_b = ReactiveModelIndex::default();
    rm_b.register_shared_multi_accessor_group(&stat_keys, Arc::clone(&g_arc), Arc::clone(&s_arc));
    rm_a.merge(rm_b);
    assert!(rm_a.class_accessors().is_empty() && rm_a.accessors_of_class(c_sites[0]).is_empty());
    assert!(
        c_sites
            .iter()
            .all(|&cs| !rm_a.has_definite_own_non_bridge_inst_member(cs, s_h)
                && rm_a.may_override_inst_member(cs, s_h))
    );

    let solve = |m: &Module, rm: ReactiveModelIndex| {
        let base = CallGraph::build_with_reactive(m, &ModuleLinkTable::build(m), &rm);
        let p = analyze(
            m,
            &base,
            &PtaConfig {
                reactive_model: Some(Arc::new(rm)),
                ..PtaConfig::default()
            },
        )
        .into_parts();
        (base, p)
    };
    let (base, parts) = solve(&m, rm_a);
    assert_eq!(base.callees_of_call_at(call_iid), &[t0, t63][..]);
    assert_eq!(base.callees_of_call_at(this_m_call_iid), &m_fns[..]);
    assert!(base.callees_of_call_at(this_m_call_iid).contains(&m_fns[4]));
    let oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
    let has = |o: &Rung2AliasOracle<'_>, v, req: &[InstId]| {
        req.iter().all(|&s| o.query(v, ret_iid).sites.contains(s))
    };
    assert!(
        [c_inst, c_stat, c_copy, c_proto, c_pcopy]
            .into_iter()
            .all(|v| has(&oracle, v, &[g0_s, g63_s]))
    );
    assert!(has(&oracle, r_s0, &[val_site]) && has(&oracle, r_s63, &[val_site]));
    assert!(has(&oracle, rp_s0, &[pval_site]) && has(&oracle, rp_s63, &[pval_site]));

    let mut m_u = m.clone();
    let mems = [
        Const::String(s_h),
        Const::MethodRef {
            func: g_inl,
            kind: LitMethodKind::Getter,
        },
        Const::MethodAffiliate(0),
    ];
    let mem_ids = mems.map(|c| m_u.consts.push(c));
    let c0_mem = m_u.consts.push_array(mem_ids);
    m_u.inst_mut(c_sites[0]).unwrap().op = cls_op(
        ctors[0],
        c0_mem,
        vec![MemberAttrs {
            is_static: false,
            kind: Getter,
        }],
    );
    let mut rm_u = ReactiveModelIndex::from_es_accessors(&m_u);
    rm_u.bridges_by_class_prop.insert(
        (c_sites[1], s_h),
        ReactiveAccessorBridge {
            class_site: c_sites[1],
            prop: s_h,
            backing_prop: s_back,
            getter: bg,
            setter: Some(bs),
            unwraps_observed: false,
        },
    );
    rm_u.register_shared_multi_accessor_group(&inst_keys, g_arc, s_arc);
    rm_u.rebuild_derived_tables();
    assert!(!rm_u.has_definite_own_non_bridge_inst_member(c_sites[1], s_h));
    let (base_u, parts_u) = solve(&m_u, rm_u);
    assert_eq!(base_u.callees_of_call_at(call_iid), &[t0, t63, t_inl][..]);
    let oracle_u = Rung2AliasOracle::new(&m_u, parts_u.tables, parts_u.stats);
    assert!(
        has(&oracle_u, c_inst, &[inl_s, g0_s, g63_s]) && has(&oracle_u, c_br, &[b_s, g0_s, g63_s])
    );

    // Verify 3-state `toJSON` bridge shared-group stringify hook deduplication
    // (`Unvisited -> VisitedExcluding -> VisitedAll`) and multi-round Pass 2B
    // `shared_group_getter_returns` refresh across chained shared getters.
    let (mut m2, _) = make_esm_module();
    let c_arr2 = m2.consts.push_array([]);
    let [s_tj, s_b0, s_b1, s_s1, s_s2] =
        ["toJSON", "__tj0", "__tj1", "step1", "step2"].map(|s| m2.sym.intern(s));
    let late_t = end(fb(&mut m2, "late_t", Function, 0), None);
    let [tj_b0, tj_b1, tj_extra] =
        ["tj_b0", "tj_b1", "tj_ex"].map(|n| end(fb(&mut m2, n, Getter, 0), None));
    let [v0_ctor, v1_ctor] = ["V0", "V1"].map(|n| end(fb(&mut m2, n, Constructor, 0), None));
    // Declare `g_step2` BEFORE `g_step1` so `g_step2`'s return provenance (`v0.step1`)
    // depends on Round 0's `refresh_shared_group_getter_returns` feeding Round 1!
    let mut gb2 = fb(&mut m2, "g_step2", Getter, 0);
    let g2_this = gb2.param(0).unwrap();
    let g2_s1 = gb2.load_prop(g2_this, "step1");
    let g_step2 = end(gb2, Some(g2_s1));
    let mut gb1 = fb(&mut m2, "g_step1", Getter, 0);
    let g1_this = gb1.param(0).unwrap();
    let g1_seed = gb1.load_prop(g1_this, "seed");
    let g_step1 = end(gb1, Some(g1_seed));

    let mut f0_b = fb(&mut m2, "scan_v0", Function, 0);
    let v0_site = InstId::new(f0_b.module().insts.len() as u32);
    let v0_cls = f0_b.emit_val(cls_op(v0_ctor, c_arr2, Vec::new()), Ty::Any);
    let v0_inst = f0_b.call_new(v0_cls, Vec::new());
    let late_ref = mref(&mut f0_b, late_t);
    f0_b.store_prop(v0_inst, "seed", late_ref);
    let (step2_call_iid, _) = cp(&mut f0_b, v0_inst, "step2", Vec::new(), Dynamic);
    let f_v0 = end(f0_b, None);

    let mut f1_b = fb(&mut m2, "scan_v1", Function, 0);
    let v1_site = InstId::new(f1_b.module().insts.len() as u32);
    let _ = f1_b.emit_val(cls_op(v1_ctor, c_arr2, Vec::new()), Ty::Any);
    let f_v1 = end(f1_b, None);
    m2.func_mut(f_v0).unwrap().role = erek_ir::FuncRole::ModuleInit;
    m2.classes[0].methods = (0..m2.functions.len() as u32).map(FuncId::new).collect();

    let mut rm2 = ReactiveModelIndex::from_es_accessors(&m2);
    rm2.bridges_by_class_prop.insert(
        (v0_site, s_tj),
        ReactiveAccessorBridge {
            class_site: v0_site,
            prop: s_tj,
            backing_prop: s_b0,
            getter: tj_b0,
            setter: None,
            unwraps_observed: false,
        },
    );
    rm2.bridges_by_class_prop.insert(
        (v1_site, s_tj),
        ReactiveAccessorBridge {
            class_site: v1_site,
            prop: s_tj,
            backing_prop: s_b1,
            getter: tj_b1,
            setter: None,
            unwraps_observed: false,
        },
    );
    let tj_grp: Arc<[FuncId]> = Arc::from([tj_b0, tj_b1, tj_extra]);
    let empty_s: Arc<[FuncId]> = Arc::from([]);
    rm2.register_shared_multi_accessor_group(
        &[
            AccessorKey {
                class_site: v0_site,
                placement: Instance,
                prop: s_tj,
            },
            AccessorKey {
                class_site: v1_site,
                placement: Instance,
                prop: s_tj,
            },
        ],
        tj_grp,
        Arc::clone(&empty_s),
    );
    rm2.register_shared_multi_accessor_group(
        &[AccessorKey {
            class_site: v0_site,
            placement: Instance,
            prop: s_s1,
        }],
        Arc::from([g_step1]),
        Arc::clone(&empty_s),
    );
    rm2.register_shared_multi_accessor_group(
        &[AccessorKey {
            class_site: v0_site,
            placement: Instance,
            prop: s_s2,
        }],
        Arc::from([g_step2]),
        empty_s,
    );
    rm2.rebuild_derived_tables();

    let links2 = ModuleLinkTable::build(&m2);
    let base2 = CallGraph::build_with_reactive(&m2, &links2, &rm2);
    assert_eq!(base2.callees_of_call_at(step2_call_iid), &[late_t][..]);

    let mut env_steps = 0usize;
    let env2 = env::env_analysis(&m2, 8, usize::MAX, &mut env_steps);
    let mut pta2 = solver::Pta::new_boxed(
        &m2,
        &links2,
        &base2,
        PtaConfig {
            reactive_model: Some(Arc::new(rm2)),
            ..PtaConfig::default()
        },
        env2.env_stack_at,
        None,
        scan::ConstMethodRefMemo::default(),
    );
    pta2.note_scanned_func_stringify_hooks(f_v0);
    assert!(
        pta2.stringify_shared_groups_tj[0]
            == solver::StringifySharedGroupState::VisitedExcluding(tj_b0)
    );
    assert!(!pta2.stringify_to_json_getter_funcs.contains(&tj_b0));
    assert!(pta2.stringify_to_json_getter_funcs.contains(&tj_b1));
    assert!(pta2.stringify_to_json_getter_funcs.contains(&tj_extra));
    pta2.note_scanned_func_stringify_hooks(f_v1);
    assert!(pta2.stringify_shared_groups_tj[0] == solver::StringifySharedGroupState::VisitedAll);
    assert!(pta2.stringify_to_json_getter_funcs.contains(&tj_b0));
}

#[test]
fn mixed_channel_handle_and_js_method_call_marks_resolution_incomplete() {
    let (mut m, cid) = make_esm_module();
    let s_chan1 = m.sym.intern("ChanDomain1");
    let s_get = m.sym.intern("get");
    let s_key = m.sym.intern("sharedKey");

    let (fn_body, fb_b, _) = add_cls_fn(&mut m, cid, "customGet", FunctionKind::Function, 1);
    let ret_site = InstId::new(m.insts.len() as u32);
    let ret_obj = alloc_object(&mut m, fb_b);
    emit_void(
        &mut m,
        fb_b,
        Op::Return {
            value: Some(ret_obj),
        },
    );

    let (main_fn, mb, mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 1);
    let cond = mp[3];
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
    let fn_clos = closure_of(&mut m, mb, fn_body);
    let js_obj = alloc_object(&mut m, mb);
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: js_obj,
            name: s_get,
            value: fn_clos,
        },
    );

    let b_left = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).unwrap().blocks.push(b_left);
    let b_right = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).unwrap().blocks.push(b_right);
    let b_join = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(main_fn).unwrap().blocks.push(b_join);

    emit_void(
        &mut m,
        mb,
        Op::CondBranch {
            cond,
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    m.block_mut(b_left).unwrap().preds.push(erek_ir::Edge {
        from: mb,
        kind: erek_ir::EdgeKind::Normal,
    });
    m.block_mut(b_right).unwrap().preds.push(erek_ir::Edge {
        from: mb,
        kind: erek_ir::EdgeKind::Normal,
    });
    emit_void(&mut m, b_left, Op::Branch { dest: b_join });
    m.block_mut(b_join).unwrap().preds.push(erek_ir::Edge {
        from: b_left,
        kind: erek_ir::EdgeKind::Normal,
    });
    emit_void(&mut m, b_right, Op::Branch { dest: b_join });
    m.block_mut(b_join).unwrap().preds.push(erek_ir::Edge {
        from: b_right,
        kind: erek_ir::EdgeKind::Normal,
    });

    let mixed_recv = emit(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput {
                    edge: erek_ir::Edge {
                        from: b_left,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    value: h1,
                },
                erek_ir::PhiInput {
                    edge: erek_ir::Edge {
                        from: b_right,
                        kind: erek_ir::EdgeKind::Normal,
                    },
                    value: js_obj,
                },
            ],
        },
    );
    let k_val = load_string(&mut m, b_join, "sharedKey");
    let mixed_load_iid = InstId::new(m.insts.len() as u32);
    let mixed_callee = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: mixed_recv,
            name: s_get,
        },
    );
    let mixed_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: mixed_callee,
            this: Some(mixed_recv),
            args: vec![k_val],
            kind: CallKind::Dynamic,
        },
    );

    let pure_load_iid = InstId::new(m.insts.len() as u32);
    let pure_callee = emit(
        &mut m,
        b_join,
        Op::LoadProp {
            object: js_obj,
            name: s_get,
        },
    );
    let pure_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        b_join,
        Op::Call {
            callee: pure_callee,
            this: Some(js_obj),
            args: vec![k_val],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, b_join, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = ReactiveModelIndex::from_es_accessors(&m);
    reactive.channel_api_calls.insert(
        new_h_iid,
        ChannelApiCall::NewHandle {
            domain: ChannelDomain::DOMAIN_1,
            init_obj: None,
        },
    );
    reactive
        .cand_channel_handle_loads
        .insert(mixed_load_iid, mixed_recv);
    reactive.cand_channel_handle_calls.insert(
        mixed_call_iid,
        CandChannelHandleCall {
            func: main_fn,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: mixed_load_iid,
            recv: mixed_recv,
            method_sym: s_get,
            op: CandChannelOp::Read { key: Some(s_key) },
        },
    );
    reactive
        .cand_channel_handle_loads
        .insert(pure_load_iid, js_obj);
    reactive.cand_channel_handle_calls.insert(
        pure_call_iid,
        CandChannelHandleCall {
            func: main_fn,
            domain: ChannelDomain::DOMAIN_1,
            load_inst: pure_load_iid,
            recv: js_obj,
            method_sym: s_get,
            op: CandChannelOp::Read { key: Some(s_key) },
        },
    );
    reactive.rebuild_derived_tables();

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

    let mixed_edge = pta_cg
        .edge_at(mixed_call_iid)
        .expect("mixed call site edge");
    assert_eq!(mixed_edge.targets, CallTargets::Resolved(vec![fn_body]));
    assert!(
        !mixed_edge.resolution_complete,
        "mixed (ChannelHandle ∪ JSBody) call must have resolution_complete == false"
    );

    let pure_edge = pta_cg
        .edge_at(pure_call_iid)
        .expect("pure JS-body call site edge");
    assert_eq!(pure_edge.targets, CallTargets::Resolved(vec![fn_body]));
    assert!(
        pure_edge.resolution_complete,
        "pure JS-body call must keep resolution_complete == true"
    );

    let closed = oracle
        .closed_dispatch()
        .expect("whole-module closed dispatch");
    assert!(!closed.is_call_closed(mixed_call_iid));
    assert!(closed.is_call_closed(pure_call_iid));
    assert_eq!(oracle.site_may_escape_to_host(ret_site), Some(false));
}
