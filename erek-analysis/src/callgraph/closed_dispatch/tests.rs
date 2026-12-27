//! L1 synthetic unit tests for [`ReactiveModelIndex`], [`ClosedDispatchIndex`],
//! [`CallGraph::refine_with_closed_dispatch`], and Rung-2 PTA reactive state
//! resolution over engine-neutral monomorphic policy tables (`#97`).

use std::collections::BTreeMap;
use std::sync::Arc;

use erek_ir::op::{CmpOp, LexEnvKind, MemberAttrs};
use erek_ir::{
    BlockId, CallKind, ClassId, Const, DefineClassData, FuncId, FunctionData, FunctionKind, InstId,
    Modifiers, Module, Op, ValueDef, ValueId,
};

use crate::callgraph::reactive::{
    RecognizedReactiveGetter, ViewLifecycleEntry, recognize_reactive_getter_body,
    recognize_reactive_setter_body,
};
use crate::callgraph::{
    CallGraph, CallTargets, ChannelDomain, ClosedDispatchIndex, ContextProvideSite, NoAliasOracle,
    ReactiveAccessorBridge, ReactiveModelIndex, ReactiveWrapperKind, WrapperCallSite,
    WrapperMethodOp, WrapperMethodSite,
};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::dataflow::pta::{PtaConfig, PtaSession, Rung2AliasOracle, analyze_with_links_and_roots};
use crate::lifecycle::{
    EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarness, LifecycleHarnessConfig,
    LifecycleHookCall, SharedPreambleInit,
};
use crate::module_link::ModuleLinkTable;
use crate::testutil::*;

fn def_inst(m: &Module, v: ValueId) -> InstId {
    let ValueDef::Inst(iid) = m.value(v).unwrap().def else {
        panic!("expected ValueDef::Inst");
    };
    iid
}

/// Auto-detect reactive prototype/class getter & setter bridges over `reactive.class_accessors`.
fn populate_reactive_bridges(
    m: &Module,
    reactive: &mut ReactiveModelIndex,
    get_raw_object_calls: &BTreeMap<InstId, ValueId>,
) {
    let mut grouped: BTreeMap<(InstId, erek_ir::Sym), (Option<FuncId>, Option<FuncId>)> =
        BTreeMap::new();
    for acc in &reactive.class_accessors {
        if acc.is_static {
            continue;
        }
        let entry = grouped.entry((acc.class_site, acc.prop)).or_default();
        if let Some(g) = acc.getter {
            entry.0 = Some(g);
        }
        if let Some(s) = acc.setter {
            entry.1 = Some(s);
        }
    }
    for ((cls_site, prop_sym), (getter, setter)) in grouped {
        let Some(gf) = getter else {
            continue;
        };
        let Some(RecognizedReactiveGetter {
            backing_prop: gbp,
            unwraps_observed,
        }) = recognize_reactive_getter_body(m, gf, get_raw_object_calls)
        else {
            continue;
        };
        if let Some(sf) = setter
            && !recognize_reactive_setter_body(m, sf, gbp)
        {
            continue;
        }
        let bridge = ReactiveAccessorBridge {
            class_site: cls_site,
            prop: prop_sym,
            backing_prop: gbp,
            getter: gf,
            setter,
            unwraps_observed,
        };
        reactive
            .bridges_by_class_prop
            .insert((cls_site, prop_sym), bridge);
        reactive.reactive_view_setter_free_props.insert(gbp);
        reactive
            .bridges_by_class
            .entry(cls_site)
            .or_default()
            .push(bridge);
        for afid in [Some(gf), setter].into_iter().flatten() {
            if let Some(fd) = m.func(afid) {
                for &b in &fd.blocks {
                    if let Some(bb) = m.block(b) {
                        for &iid in &bb.insts {
                            if let Some(Op::Call { callee, args, .. }) = m.inst(iid).map(|i| &i.op)
                                && let Some(ValueDef::Inst(load_iid)) =
                                    m.value(*callee).map(|v| v.def)
                                && let Some(Op::LoadProp { object, name }) =
                                    m.inst(load_iid).map(|i| &i.op)
                            {
                                let op = match m.sym.resolve(*name) {
                                    Some("get" | "getUnmonitored") if args.is_empty() => {
                                        Some(WrapperMethodOp::Get)
                                    }
                                    Some("set" | "reset") if args.len() == 1 => {
                                        Some(WrapperMethodOp::Set(args[0]))
                                    }
                                    _ => None,
                                };
                                if let Some(op) = op {
                                    reactive.wrapper_method_calls.insert(
                                        iid,
                                        WrapperMethodSite {
                                            func: afid,
                                            load_inst: load_iid,
                                            recv: *object,
                                            op,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn new_reactive_for(
    m: &Module,
    links: &ModuleLinkTable,
    get_raw_object_calls: &BTreeMap<InstId, ValueId>,
) -> ReactiveModelIndex {
    let lex = StaticLexEnvIndex::build(m, links);
    let mut reactive = ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(m, links, &lex);
    populate_reactive_bridges(m, &mut reactive, get_raw_object_calls);
    reactive.get_raw_object_calls = get_raw_object_calls.clone();
    reactive
}

/// Create a Panda-convention function (`Modifiers::PUBLIC | STATIC`, `0xF` default
/// `[func, newTarget, this, formals...]`).
fn add_fn(
    m: &mut Module,
    name: &str,
    kind: FunctionKind,
    formals: u16,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let cid = ClassId::new(0);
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
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    let b = add_block(m, fid);
    let mut params = Vec::with_capacity((3 + formals) as usize);
    for i in 0..(3 + formals) {
        params.push(add_param(m, fid, i));
    }
    (fid, b, params)
}

fn emit_call(
    m: &mut Module,
    b: BlockId,
    callee: ValueId,
    this: Option<ValueId>,
    args: Vec<ValueId>,
    kind: CallKind,
) -> (InstId, ValueId) {
    let v = emit(
        m,
        b,
        Op::Call {
            callee,
            this,
            args,
            kind,
        },
    );
    (def_inst(m, v), v)
}

fn load_undef(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.intern(Const::Undefined);
    emit(m, b, Op::LoadConst(cid))
}

fn try_global(m: &mut Module, b: BlockId, name: &str) -> ValueId {
    let sym = intern(m, name);
    emit(
        m,
        b,
        Op::TryGetGlobal {
            name: sym,
            default: None,
        },
    )
}

fn load_prop(m: &mut Module, b: BlockId, object: ValueId, prop: &str) -> ValueId {
    let name = intern(m, prop);
    emit(m, b, Op::LoadProp { object, name })
}

fn store_prop(m: &mut Module, b: BlockId, object: ValueId, prop: &str, value: ValueId) {
    let name = intern(m, prop);
    emit_void(
        m,
        b,
        Op::StoreProp {
            object,
            name,
            value,
        },
    );
}

fn make_closure(m: &mut Module, b: BlockId, body: FuncId, length: u16) -> ValueId {
    let def = emit(
        m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body,
            captures: vec![],
            length,
        },
    );
    emit(m, b, Op::AllocClosure { func: def })
}

fn define_class(
    m: &mut Module,
    b: BlockId,
    ctor: FuncId,
    heritage: Option<ValueId>,
    methods: &[(&str, FuncId, FunctionKind, bool)],
) -> ValueId {
    let mut items = Vec::new();
    let mut attrs = Vec::new();
    let mut non_static = 0usize;
    for &(mname, mfid, fkind, is_static) in methods {
        if !is_static {
            non_static += 1;
        }
        let msym = intern(m, mname);
        items.push(m.consts.intern(Const::String(msym)));
        items.push(m.consts.intern(Const::method_ref(mfid)));
        attrs.push(MemberAttrs {
            is_static,
            kind: fkind,
        });
    }
    items.push(m.consts.intern(Const::number(non_static as f64)));
    let members = m.consts.push_array(items);
    emit(
        m,
        b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor,
            heritage,
            members,
            member_attrs: attrs,
            count: 0,
        })),
    )
}

/// Attach `es2abc`-style reactive prototype getter & setter bridges via
/// `DefineGetterSetterByValue(proto_val, prop, getter, setter)`.
fn attach_reactive_bridge(
    m: &mut Module,
    main_bb: BlockId,
    proto_val: ValueId,
    prop: &str,
    backing_prop: &str,
    unwrap_raw_object: bool,
) -> Option<(InstId, ValueId)> {
    let (gfid, gbb, gp) = add_fn(m, &format!("get_{prop}"), FunctionKind::Getter, 0);
    let w_val = load_prop(m, gbb, gp[2], backing_prop);
    let get_fn = load_prop(m, gbb, w_val, "get");
    let (_, got_val) = emit_call(m, gbb, get_fn, Some(w_val), vec![], CallKind::Dynamic);
    let mut raw_call_entry = None;
    let ret_val = if unwrap_raw_object {
        let obs_obj = try_global(m, gbb, "RawUnwrapper");
        let raw_fn = load_prop(m, gbb, obs_obj, "GetRawObject");
        let (raw_iid, unwrapped) = emit_call(
            m,
            gbb,
            raw_fn,
            Some(obs_obj),
            vec![got_val],
            CallKind::Dynamic,
        );
        raw_call_entry = Some((raw_iid, got_val));
        unwrapped
    } else {
        got_val
    };
    emit_void(
        m,
        gbb,
        Op::Return {
            value: Some(ret_val),
        },
    );

    let (sfid, sbb, sp) = add_fn(m, &format!("set_{prop}"), FunctionKind::Setter, 1);
    let sw_val = load_prop(m, sbb, sp[2], backing_prop);
    let set_fn = load_prop(m, sbb, sw_val, "set");
    let _ = emit_call(m, sbb, set_fn, Some(sw_val), vec![sp[3]], CallKind::Dynamic);
    emit_void(m, sbb, Op::Return { value: None });

    let key = load_string(m, main_bb, prop);
    let g_clos = make_closure(m, main_bb, gfid, 0);
    let s_clos = make_closure(m, main_bb, sfid, 1);
    let set_name = load_undef(m, main_bb);
    let _ = emit(
        m,
        main_bb,
        Op::DefineGetterSetterByValue {
            obj: proto_val,
            key,
            getter: g_clos,
            setter: s_clos,
            set_name,
        },
    );
    raw_call_entry
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageRegistration {
    LoadDocument,
    NamedRoute,
    EscapeToGlobal,
}

struct AlbumPageFixture {
    module: Module,
    main_fn: FuncId,
    page_ctor: FuncId,
    page_cls_site: InstId,
    super_call_iid: InstId,
    wrapper_call_iid: InstId,
    ds_inst: ValueId,
    reg_call_iid: Option<InstId>,
    route_fn: Option<FuncId>,
    ds_load_data: FuncId,
    other_load_data: FuncId,
    on_show_fn: FuncId,
    on_page_show_call: InstId,
    on_active_call: InstId,
    on_page_show_more_albums_val: ValueId,
    ds_alloc_call: InstId,
}

fn build_album_set_page_fixture(reg: PageRegistration) -> AlbumPageFixture {
    let mut m = mk_module();

    let (ds_ctor, ds_ctor_bb, ds_cp) =
        add_fn(&mut m, "MoreAlbumsDataSource", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        ds_ctor_bb,
        Op::Return {
            value: Some(ds_cp[2]),
        },
    );
    let (ds_load_data, ds_ld_bb, _) = add_fn(&mut m, "loadData", FunctionKind::Function, 0);
    emit_void(&mut m, ds_ld_bb, Op::Return { value: None });

    let (other_ctor, other_cbb, other_cp) =
        add_fn(&mut m, "OtherDataSource", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        other_cbb,
        Op::Return {
            value: Some(other_cp[2]),
        },
    );
    let (other_load_data, other_ld_bb, _) = add_fn(&mut m, "loadData", FunctionKind::Function, 0);
    emit_void(&mut m, other_ld_bb, Op::Return { value: None });

    let (page_ctor, ctor_bb, ctor_p) = add_fn(&mut m, "AlbumSetPage", FunctionKind::Constructor, 2);
    let (set_init_fn, set_init_bb, set_init_p) = add_fn(
        &mut m,
        "setInitiallyProvidedValue",
        FunctionKind::Function,
        1,
    );
    let (on_show_fn, show_bb, show_p) = add_fn(&mut m, "onPageShow", FunctionKind::Function, 0);
    let (on_active_fn, active_bb, active_p) = add_fn(&mut m, "onActive", FunctionKind::Function, 0);

    let (main_fn, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);

    let ds_cls_val = define_class(
        &mut m,
        main_bb,
        ds_ctor,
        None,
        &[("loadData", ds_load_data, FunctionKind::Function, false)],
    );
    let _other_cls_val = define_class(
        &mut m,
        main_bb,
        other_ctor,
        None,
        &[("loadData", other_load_data, FunctionKind::Function, false)],
    );

    let _ = emit(
        &mut m,
        main_bb,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        main_bb,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: ds_cls_val,
            kind: LexEnvKind::Plain,
        },
    );

    let base_view_val = try_global(&mut m, main_bb, "BaseView");
    let page_cls_val = define_class(
        &mut m,
        main_bb,
        page_ctor,
        Some(base_view_val),
        &[
            (
                "setInitiallyProvidedValue",
                set_init_fn,
                FunctionKind::Function,
                false,
            ),
            ("onPageShow", on_show_fn, FunctionKind::Function, false),
            ("onActive", on_active_fn, FunctionKind::Function, false),
        ],
    );
    let page_cls_site = def_inst(&m, page_cls_val);
    emit_void(
        &mut m,
        main_bb,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            value: page_cls_val,
            kind: LexEnvKind::Plain,
        },
    );
    let page_proto = load_prop(&mut m, main_bb, page_cls_val, "prototype");
    let _ = attach_reactive_bridge(
        &mut m,
        main_bb,
        page_proto,
        "moreAlbums",
        "__moreAlbums",
        false,
    );

    let (super_call_iid, super_this) = emit_call(
        &mut m,
        ctor_bb,
        ctor_p[0],
        Some(ctor_p[2]),
        vec![ctor_p[3], ctor_p[4]],
        CallKind::Super,
    );
    let ds_ctor_ref = emit(
        &mut m,
        ctor_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (ds_alloc_call, ds_inst) =
        emit_call(&mut m, ctor_bb, ds_ctor_ref, None, vec![], CallKind::New);
    let obs_ctor = try_global(&mut m, ctor_bb, "CellBox");
    let prop_str = load_string(&mut m, ctor_bb, "moreAlbums");
    let (wrapper_call_iid, wrapper_inst) = emit_call(
        &mut m,
        ctor_bb,
        obs_ctor,
        None,
        vec![ds_inst, super_this, prop_str],
        CallKind::New,
    );
    store_prop(&mut m, ctor_bb, super_this, "__moreAlbums", wrapper_inst);
    let set_init_callee = load_prop(&mut m, ctor_bb, super_this, "setInitiallyProvidedValue");
    let _ = emit_call(
        &mut m,
        ctor_bb,
        set_init_callee,
        Some(super_this),
        vec![ctor_p[4]],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        ctor_bb,
        Op::Return {
            value: Some(super_this),
        },
    );

    let p_more = load_prop(&mut m, set_init_bb, set_init_p[3], "moreAlbums");
    let si_undef = load_undef(&mut m, set_init_bb);
    let cond = emit(
        &mut m,
        set_init_bb,
        Op::Compare {
            op: CmpOp::StrictNotEq,
            lhs: p_more,
            rhs: si_undef,
        },
    );
    let then_bb = add_block(&mut m, set_init_fn);
    let exit_bb = add_block(&mut m, set_init_fn);
    link(&mut m, set_init_bb, then_bb);
    link(&mut m, set_init_bb, exit_bb);
    emit_void(
        &mut m,
        set_init_bb,
        Op::CondBranch {
            cond,
            true_dest: then_bb,
            false_dest: exit_bb,
        },
    );
    store_prop(&mut m, then_bb, set_init_p[2], "moreAlbums", p_more);
    link(&mut m, then_bb, exit_bb);
    emit_void(&mut m, then_bb, Op::Branch { dest: exit_bb });
    emit_void(&mut m, exit_bb, Op::Return { value: None });

    let on_page_show_more_albums_val = load_prop(&mut m, show_bb, show_p[2], "moreAlbums");
    let show_callee = load_prop(&mut m, show_bb, on_page_show_more_albums_val, "loadData");
    let (on_page_show_call, show_res) = emit_call(
        &mut m,
        show_bb,
        show_callee,
        Some(on_page_show_more_albums_val),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        show_bb,
        Op::Return {
            value: Some(show_res),
        },
    );

    let active_more = load_prop(&mut m, active_bb, active_p[2], "moreAlbums");
    let active_callee = load_prop(&mut m, active_bb, active_more, "loadData");
    let (on_active_call, active_res) = emit_call(
        &mut m,
        active_bb,
        active_callee,
        Some(active_more),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        active_bb,
        Op::Return {
            value: Some(active_res),
        },
    );

    let mut reg_call_iid = None;
    let mut route_fn_out = None;
    match reg {
        PageRegistration::LoadDocument => {
            let m_undef = load_undef(&mut m, main_bb);
            let m_empty = alloc_object(&mut m, main_bb);
            let (_, root_page) = emit_call(
                &mut m,
                main_bb,
                page_cls_val,
                None,
                vec![m_undef, m_empty],
                CallKind::New,
            );
            let ld_fn = try_global(&mut m, main_bb, "loadDocument");
            let (riid, _) = emit_call(
                &mut m,
                main_bb,
                ld_fn,
                None,
                vec![root_page],
                CallKind::Dynamic,
            );
            reg_call_iid = Some(riid);
        }
        PageRegistration::NamedRoute => {
            let (route_fn, route_bb, _) =
                add_fn(&mut m, "route_factory", FunctionKind::Function, 0);
            let r_cls = emit(
                &mut m,
                route_bb,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let r_undef = load_undef(&mut m, route_bb);
            let r_empty = alloc_object(&mut m, route_bb);
            let (_, r_page) = emit_call(
                &mut m,
                route_bb,
                r_cls,
                None,
                vec![r_undef, r_empty],
                CallKind::New,
            );
            emit_void(
                &mut m,
                route_bb,
                Op::Return {
                    value: Some(r_page),
                },
            );

            let rf_clos = make_closure(&mut m, main_bb, route_fn, 0);
            let rnr_fn = try_global(&mut m, main_bb, "registerNamedRoute");
            let (riid, _) = emit_call(
                &mut m,
                main_bb,
                rnr_fn,
                None,
                vec![rf_clos],
                CallKind::Dynamic,
            );
            reg_call_iid = Some(riid);
            route_fn_out = Some(route_fn);
        }
        PageRegistration::EscapeToGlobal => {
            let exp_sym = intern(&mut m, "ExportedPage");
            emit_void(
                &mut m,
                main_bb,
                Op::StoreGlobal {
                    name: exp_sym,
                    value: page_cls_val,
                },
            );
        }
    }
    emit_void(&mut m, main_bb, Op::Return { value: None });

    AlbumPageFixture {
        module: m,
        main_fn,
        page_ctor,
        page_cls_site,
        super_call_iid,
        wrapper_call_iid,
        ds_inst,
        reg_call_iid,
        route_fn: route_fn_out,
        ds_load_data,
        other_load_data,
        on_show_fn,
        on_page_show_call,
        on_active_call,
        on_page_show_more_albums_val,
        ds_alloc_call,
    }
}

fn prepare_album_fixture(
    mut fix: AlbumPageFixture,
) -> (
    AlbumPageFixture,
    LifecycleHarness,
    ModuleLinkTable,
    Arc<ReactiveModelIndex>,
) {
    let entry = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![fix.main_fn],
        shared_preamble: Vec::new(),
        pre_intern_syms: Vec::new(),
        components: vec![LifecycleComponentSpec {
            class_id: ClassId::new(0),
            ctor: fix.page_ctor,
            ctor_args: vec![
                LifecycleArgSpec::Undefined,
                LifecycleArgSpec::FreshEmptyObject,
            ],
            context_prop: None,
            creation_calls: Vec::new(),
            steady_calls: vec![LifecycleHookCall {
                func: fix.on_show_fn,
                args: Vec::new(),
            }],
            teardown_calls: Vec::new(),
        }],
        has_classes: true,
    }
    .append(&mut fix.module);
    let links = ModuleLinkTable::build_with_harness(&fix.module, entry.func);
    let mut reactive = new_reactive_for(&fix.module, &links, &BTreeMap::new());
    reactive.reactive_view_classes.insert(fix.page_cls_site);
    let _ = fix.super_call_iid;
    reactive.wrapper_calls.insert(
        fix.wrapper_call_iid,
        WrapperCallSite {
            func: fix.page_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(fix.ds_inst),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    if let Some(riid) = fix.reg_call_iid {
        reactive.root_registration_calls.insert(riid);
        if let Some(rf) = fix.route_fn {
            reactive.route_factory_funcs.insert(rf);
        }
    }
    reactive.rebuild_derived_tables();
    (fix, entry, links, Arc::new(reactive))
}

#[test]
fn album_set_page_reactive_state_resolves_in_pta_and_closed_dispatch() {
    for reg in [PageRegistration::LoadDocument, PageRegistration::NamedRoute] {
        let (fix, entry, links_val, reactive) =
            prepare_album_fixture(build_album_set_page_fixture(reg));
        let m = &fix.module;
        let harness = entry.func;
        let links = &links_val;

        let base_cg = CallGraph::build_with_reactive(m, links, &reactive);
        for call_iid in [fix.on_page_show_call, fix.on_active_call] {
            let edge = base_cg.edge_at(call_iid).expect("call edge exists");
            let CallTargets::Resolved(ts) = &edge.targets else {
                panic!("expected CHA + ReactiveModelIndex to find MoreAlbumsDataSource::loadData");
            };
            assert!(ts.contains(&fix.ds_load_data));
            assert!(!ts.contains(&fix.other_load_data));
        }

        let closed = ClosedDispatchIndex::build_default_with_reactive(
            m,
            links,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            harness,
        );
        let refined_cg = CallGraph::refine_with_closed_dispatch(m, links, &base_cg, &closed);
        for call_iid in [fix.on_page_show_call, fix.on_active_call] {
            assert!(closed.is_call_closed(call_iid));
            let edge = refined_cg.edge_at(call_iid).unwrap();
            assert_eq!(edge.targets, CallTargets::Resolved(vec![fix.ds_load_data]));
            assert!(edge.resolution_complete);
        }

        let cfg = PtaConfig {
            harness_func: harness,
            reactive_model: Some(Arc::clone(&reactive)),
            ..PtaConfig::default()
        };
        let crate::dataflow::pta::PtaParts {
            graph: pta_cg,
            tables,
            stats,
        } = analyze_with_links_and_roots(m, links, &base_cg, &cfg, None).into_parts();
        assert!(!stats.capped);
        for call_iid in [fix.on_page_show_call, fix.on_active_call] {
            let edge = pta_cg.edge_at(call_iid).unwrap();
            assert_eq!(edge.targets, CallTargets::Resolved(vec![fix.ds_load_data]));
            assert!(edge.resolution_complete);
        }
        let oracle = Rung2AliasOracle::new(m, tables, stats);
        let q = oracle.query(fix.on_page_show_more_albums_val, fix.on_page_show_call);
        assert!(!q.has_unknown);
        assert_eq!(q.sites.iter().collect::<Vec<_>>(), vec![fix.ds_alloc_call]);

        let mut roots: Vec<FuncId> = entry.entry_funcs.clone();
        roots.push(fix.on_show_fn);
        let mut session = PtaSession::new(m, links, &base_cg, &cfg);
        session.expand_roots(Some(&roots));
        let sliced_out = session.finish();
        let show_edge = sliced_out.graph().edge_at(fix.on_page_show_call).unwrap();
        assert_eq!(
            show_edge.targets,
            CallTargets::Resolved(vec![fix.ds_load_data])
        );
        assert!(show_edge.resolution_complete);
    }

    let (esc_fix, esc_entry, elinks_val, ereactive) = prepare_album_fixture(
        build_album_set_page_fixture(PageRegistration::EscapeToGlobal),
    );
    let em = &esc_fix.module;
    let eharness = esc_entry.func;
    let elinks = &elinks_val;
    let ebase = CallGraph::build_with_reactive(em, elinks, &ereactive);
    let eclosed = ClosedDispatchIndex::build_default_with_reactive(
        em,
        elinks,
        &ereactive,
        &ebase,
        &NoAliasOracle,
        eharness,
    );
    assert!(!eclosed.is_call_closed(esc_fix.on_page_show_call));
    assert!(!eclosed.is_call_closed(esc_fix.on_active_call));

    let ecfg = PtaConfig {
        harness_func: eharness,
        reactive_model: Some(ereactive),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: ep_cg,
        tables: etables,
        stats: estats,
    } = analyze_with_links_and_roots(em, elinks, &ebase, &ecfg, None).into_parts();
    assert!(
        !ep_cg
            .edge_at(esc_fix.on_page_show_call)
            .unwrap()
            .resolution_complete
    );
    assert!(
        !ep_cg
            .edge_at(esc_fix.on_active_call)
            .unwrap()
            .resolution_complete
    );
    let eoracle = Rung2AliasOracle::new(em, etables, estats);
    assert!(
        eoracle
            .query(
                esc_fix.on_page_show_more_albums_val,
                esc_fix.on_page_show_call
            )
            .has_unknown
    );
}

#[test]
fn reactive_provide_consume_and_channel_link_soundness() {
    let mut m = mk_module();

    let (ds_ctor, ds_cbb, ds_cp) = add_fn(&mut m, "AlbumSrc", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        ds_cbb,
        Op::Return {
            value: Some(ds_cp[2]),
        },
    );
    let (ds_load, ds_lbb, _) = add_fn(&mut m, "loadData", FunctionKind::Function, 0);
    emit_void(&mut m, ds_lbb, Op::Return { value: None });

    let (parent_ctor, p_cbb, p_cp) = add_fn(&mut m, "ParentView", FunctionKind::Constructor, 2);
    let (child_ctor, c_cbb, c_cp) = add_fn(&mut m, "ChildView", FunctionKind::Constructor, 2);
    let (child_show, cs_bb, cs_p) = add_fn(&mut m, "onPageShow", FunctionKind::Function, 0);
    let (main_fn, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);

    let ds_cls = define_class(
        &mut m,
        main_bb,
        ds_ctor,
        None,
        &[("loadData", ds_load, FunctionKind::Function, false)],
    );
    let _ = emit(
        &mut m,
        main_bb,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: LexEnvKind::Plain,
        },
    );
    emit_void(
        &mut m,
        main_bb,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            value: ds_cls,
            kind: LexEnvKind::Plain,
        },
    );

    let vpu = try_global(&mut m, main_bb, "BaseView");
    let parent_cls = define_class(&mut m, main_bb, parent_ctor, Some(vpu), &[]);
    let parent_cls_site = def_inst(&m, parent_cls);
    let child_cls = define_class(
        &mut m,
        main_bb,
        child_ctor,
        Some(vpu),
        &[("onPageShow", child_show, FunctionKind::Function, false)],
    );
    let child_cls_site = def_inst(&m, child_cls);
    let child_proto = load_prop(&mut m, main_bb, child_cls, "prototype");
    let _ = attach_reactive_bridge(
        &mut m,
        main_bb,
        child_proto,
        "consumed",
        "__consumed",
        false,
    );
    let _ = attach_reactive_bridge(&mut m, main_bb, child_proto, "missing", "__missing", false);
    let _ = attach_reactive_bridge(&mut m, main_bb, child_proto, "storage", "__storage", false);

    let (p_super_iid, p_this) = emit_call(
        &mut m,
        p_cbb,
        p_cp[0],
        Some(p_cp[2]),
        vec![p_cp[3], p_cp[4]],
        CallKind::Super,
    );
    let p_ds_cls = emit(
        &mut m,
        p_cbb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (prov_ds_alloc, p_ds_inst) =
        emit_call(&mut m, p_cbb, p_ds_cls, None, vec![], CallKind::New);
    let obs_ctor = try_global(&mut m, p_cbb, "CellBox");
    let p_name = load_string(&mut m, p_cbb, "src");
    let (p_wrap_iid, p_wrapper) = emit_call(
        &mut m,
        p_cbb,
        obs_ctor,
        None,
        vec![p_ds_inst, p_this, p_name],
        CallKind::New,
    );
    store_prop(&mut m, p_cbb, p_this, "__src", p_wrapper);
    let add_prov_fn = load_prop(&mut m, p_cbb, p_this, "addProvidedVar");
    let alias_sym = intern(&mut m, "albumSrc");
    let alias_str = load_string(&mut m, p_cbb, "albumSrc");
    let (prov_iid, _) = emit_call(
        &mut m,
        p_cbb,
        add_prov_fn,
        Some(p_this),
        vec![alias_str, p_wrapper],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        p_cbb,
        Op::Return {
            value: Some(p_this),
        },
    );

    let (c_super_iid, c_this) = emit_call(
        &mut m,
        c_cbb,
        c_cp[0],
        Some(c_cp[2]),
        vec![c_cp[3], c_cp[4]],
        CallKind::Super,
    );
    let ic_fn1 = load_prop(&mut m, c_cbb, c_this, "initializeConsume");
    let a1 = load_string(&mut m, c_cbb, "albumSrc");
    let pn1 = load_string(&mut m, c_cbb, "consumed");
    let (cons1_iid, w_cons) = emit_call(
        &mut m,
        c_cbb,
        ic_fn1,
        Some(c_this),
        vec![a1, pn1],
        CallKind::Dynamic,
    );
    store_prop(&mut m, c_cbb, c_this, "__consumed", w_cons);

    let ic_fn2 = load_prop(&mut m, c_cbb, c_this, "initializeConsume");
    let missing_sym = intern(&mut m, "missing");
    let a2 = load_string(&mut m, c_cbb, "missing");
    let pn2 = load_string(&mut m, c_cbb, "missing");
    let (cons2_iid, w_miss) = emit_call(
        &mut m,
        c_cbb,
        ic_fn2,
        Some(c_this),
        vec![a2, pn2],
        CallKind::Dynamic,
    );
    store_prop(&mut m, c_cbb, c_this, "__missing", w_miss);

    let c_ds_cls = emit(
        &mut m,
        c_cbb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (st_default_alloc, st_default) =
        emit_call(&mut m, c_cbb, c_ds_cls, None, vec![], CallKind::New);
    let st_fn = load_prop(&mut m, c_cbb, c_this, "createChannelLink");
    let shared_sym = intern(&mut m, "shared");
    let skey = load_string(&mut m, c_cbb, "shared");
    let spn = load_string(&mut m, c_cbb, "storage");
    let (st_call_iid, w_stor) = emit_call(
        &mut m,
        c_cbb,
        st_fn,
        Some(c_this),
        vec![skey, st_default, spn],
        CallKind::Dynamic,
    );
    store_prop(&mut m, c_cbb, c_this, "__storage", w_stor);
    emit_void(
        &mut m,
        c_cbb,
        Op::Return {
            value: Some(c_this),
        },
    );

    let v_cons = load_prop(&mut m, cs_bb, cs_p[2], "consumed");
    let cal_cons = load_prop(&mut m, cs_bb, v_cons, "loadData");
    let (call_cons, _) = emit_call(
        &mut m,
        cs_bb,
        cal_cons,
        Some(v_cons),
        vec![],
        CallKind::Dynamic,
    );

    let v_miss = load_prop(&mut m, cs_bb, cs_p[2], "missing");
    let cal_miss = load_prop(&mut m, cs_bb, v_miss, "loadData");
    let (call_miss, _) = emit_call(
        &mut m,
        cs_bb,
        cal_miss,
        Some(v_miss),
        vec![],
        CallKind::Dynamic,
    );

    let v_stor = load_prop(&mut m, cs_bb, cs_p[2], "storage");
    let cal_stor = load_prop(&mut m, cs_bb, v_stor, "loadData");
    let (call_stor, r_stor) = emit_call(
        &mut m,
        cs_bb,
        cal_stor,
        Some(v_stor),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        cs_bb,
        Op::Return {
            value: Some(r_stor),
        },
    );
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let harness = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![main_fn],
        shared_preamble: Vec::new(),
        pre_intern_syms: Vec::new(),
        components: vec![
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: parent_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: Vec::new(),
                steady_calls: Vec::new(),
                teardown_calls: Vec::new(),
            },
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: child_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: Vec::new(),
                steady_calls: vec![LifecycleHookCall {
                    func: child_show,
                    args: Vec::new(),
                }],
                teardown_calls: Vec::new(),
            },
        ],
        has_classes: true,
    }
    .append(&mut m)
    .func;
    let em = &m;
    let links_val = ModuleLinkTable::build_with_harness(em, harness);
    let links = &links_val;

    let mut reactive = new_reactive_for(em, links, &BTreeMap::new());
    reactive
        .reactive_view_classes
        .extend([parent_cls_site, child_cls_site]);
    let _ = (p_super_iid, c_super_iid);
    reactive.wrapper_calls.insert(
        p_wrap_iid,
        WrapperCallSite {
            func: parent_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(p_ds_inst),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.provide_calls_by_inst.insert(
        prov_iid,
        ContextProvideSite {
            call_inst: prov_iid,
            func: parent_ctor,
            alias: alias_sym,
            value: p_wrapper,
        },
    );
    reactive.wrapper_calls.insert(
        cons1_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::ContextConsume { alias: alias_sym },
            init_arg: None,
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        cons2_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::ContextConsume { alias: missing_sym },
            init_arg: None,
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        st_call_iid,
        WrapperCallSite {
            func: child_ctor,
            kind: ReactiveWrapperKind::ChannelBacked,
            init_arg: Some(st_default),
            channel_domain: Some(ChannelDomain::DOMAIN_1),
            channel_key_val: Some(skey),
            channel_key: Some(shared_sym),
            channel_two_way: true,
        },
    );
    reactive.rebuild_derived_tables();
    assert_eq!(
        reactive.wrapper_kind(st_call_iid),
        Some(ReactiveWrapperKind::ChannelBacked)
    );

    let base_cg = CallGraph::build_with_reactive(em, links, &reactive);
    let closed = ClosedDispatchIndex::build_default_with_reactive(
        em,
        links,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        harness,
    );
    let ref_cg = CallGraph::refine_with_closed_dispatch(em, links, &base_cg, &closed);

    assert!(ref_cg.edge_at(call_cons).unwrap().resolution_complete);
    assert_eq!(
        ref_cg.edge_at(call_cons).unwrap().targets,
        CallTargets::Resolved(vec![ds_load])
    );
    assert!(!ref_cg.edge_at(call_miss).unwrap().resolution_complete);
    assert!(!ref_cg.edge_at(call_stor).unwrap().resolution_complete);

    let cfg = PtaConfig {
        harness_func: harness,
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(em, links, &base_cg, &cfg, None).into_parts();
    assert!(pta_cg.edge_at(call_cons).unwrap().resolution_complete);
    assert!(!pta_cg.edge_at(call_miss).unwrap().resolution_complete);
    assert!(pta_cg.edge_at(call_stor).unwrap().resolution_complete);

    let oracle = Rung2AliasOracle::new(em, tables, stats);
    let q_cons = oracle.query(v_cons, call_cons);
    assert!(!q_cons.has_unknown);
    assert_eq!(q_cons.sites.iter().collect::<Vec<_>>(), vec![prov_ds_alloc]);
    assert!(oracle.query(v_miss, call_miss).has_unknown);
    let q_stor = oracle.query(v_stor, call_stor);
    assert!(!q_stor.has_unknown);
    assert_eq!(
        q_stor.sites.iter().collect::<Vec<_>>(),
        vec![st_default_alloc]
    );
}

#[test]
fn reactive_nested_object_link_get_raw_object_and_two_way_link() {
    let mut m = mk_module();

    let (ctor_a, cbb_a, cp_a) = add_fn(&mut m, "ItemA", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        cbb_a,
        Op::Return {
            value: Some(cp_a[2]),
        },
    );
    let (render_a, rbb_a, _) = add_fn(&mut m, "renderItem", FunctionKind::Function, 0);
    emit_void(&mut m, rbb_a, Op::Return { value: None });

    let (ctor_b, cbb_b, cp_b) = add_fn(&mut m, "ItemB", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        cbb_b,
        Op::Return {
            value: Some(cp_b[2]),
        },
    );
    let (render_b, rbb_b, _) = add_fn(&mut m, "renderItem", FunctionKind::Function, 0);
    emit_void(&mut m, rbb_b, Op::Return { value: None });

    let (obj_child_ctor, oc_cbb, oc_cp) =
        add_fn(&mut m, "ObjLinkChild", FunctionKind::Constructor, 2);
    let (obj_child_build, oc_bbb, oc_bp) = add_fn(&mut m, "build", FunctionKind::Function, 0);

    let (link_child_ctor, lc_cbb, lc_cp) =
        add_fn(&mut m, "TwoWayChild", FunctionKind::Constructor, 2);
    let (link_child_build, lc_bbb, lc_bp) = add_fn(&mut m, "build", FunctionKind::Function, 0);

    let (parent_ctor, p_cbb, p_cp) = add_fn(&mut m, "ParentView", FunctionKind::Constructor, 2);
    let (parent_init_render, pir_bb, pir_p) =
        add_fn(&mut m, "initialRender", FunctionKind::Function, 0);
    let (parent_show, ps_bb, ps_p) = add_fn(&mut m, "onPageShow", FunctionKind::Function, 0);

    let (main_fn, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
    let raw_cls_a = define_class(
        &mut m,
        main_bb,
        ctor_a,
        None,
        &[("renderItem", render_a, FunctionKind::Function, false)],
    );
    let raw_cls_a_site = def_inst(&m, raw_cls_a);
    let obs_dec_fn = try_global(&mut m, main_bb, "Observed");
    let (obs_dec_iid, dec_cls_a) = emit_call(
        &mut m,
        main_bb,
        obs_dec_fn,
        None,
        vec![raw_cls_a],
        CallKind::Dynamic,
    );
    let raw_cls_b = define_class(
        &mut m,
        main_bb,
        ctor_b,
        None,
        &[("renderItem", render_b, FunctionKind::Function, false)],
    );

    let _ = emit(
        &mut m,
        main_bb,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 4,
            kind: LexEnvKind::Plain,
        },
    );
    for (slot, val) in [(0, dec_cls_a), (1, raw_cls_b)] {
        emit_void(
            &mut m,
            main_bb,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
    }

    let vpu = try_global(&mut m, main_bb, "BaseView");
    let oc_cls = define_class(
        &mut m,
        main_bb,
        obj_child_ctor,
        Some(vpu),
        &[("build", obj_child_build, FunctionKind::Function, false)],
    );
    let oc_cls_site = def_inst(&m, oc_cls);
    let lc_cls = define_class(
        &mut m,
        main_bb,
        link_child_ctor,
        Some(vpu),
        &[("build", link_child_build, FunctionKind::Function, false)],
    );
    let lc_cls_site = def_inst(&m, lc_cls);
    let p_cls = define_class(
        &mut m,
        main_bb,
        parent_ctor,
        Some(vpu),
        &[
            (
                "initialRender",
                parent_init_render,
                FunctionKind::Function,
                false,
            ),
            ("onPageShow", parent_show, FunctionKind::Function, false),
        ],
    );
    let p_cls_site = def_inst(&m, p_cls);
    for (slot, val) in [(2, oc_cls), (3, lc_cls)] {
        emit_void(
            &mut m,
            main_bb,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot,
                value: val,
                kind: LexEnvKind::Plain,
            },
        );
    }

    let mut raw_calls = BTreeMap::new();
    let oc_proto = load_prop(&mut m, main_bb, oc_cls, "prototype");
    if let Some((riid, rarg)) =
        attach_reactive_bridge(&mut m, main_bb, oc_proto, "objItem", "__objItem", true)
    {
        raw_calls.insert(riid, rarg);
    }
    let lc_proto = load_prop(&mut m, main_bb, lc_cls, "prototype");
    let _ = attach_reactive_bridge(&mut m, main_bb, lc_proto, "linkItem", "__linkItem", false);
    let p_proto = load_prop(&mut m, main_bb, p_cls, "prototype");
    let _ = attach_reactive_bridge(&mut m, main_bb, p_proto, "stateItem", "__stateItem", false);

    let (oc_sup_iid, oc_this) = emit_call(
        &mut m,
        oc_cbb,
        oc_cp[0],
        Some(oc_cp[2]),
        vec![oc_cp[3], oc_cp[4]],
        CallKind::Super,
    );
    let oc_init = load_prop(&mut m, oc_cbb, oc_cp[4], "objItem");
    let nesed_ctor = try_global(&mut m, oc_cbb, "NestedObjBox");
    let oc_pn = load_string(&mut m, oc_cbb, "objItem");
    let (nesed_call_iid, oc_w) = emit_call(
        &mut m,
        oc_cbb,
        nesed_ctor,
        None,
        vec![oc_init, oc_this, oc_pn],
        CallKind::New,
    );
    store_prop(&mut m, oc_cbb, oc_this, "__objItem", oc_w);
    emit_void(
        &mut m,
        oc_cbb,
        Op::Return {
            value: Some(oc_this),
        },
    );

    let oc_val = load_prop(&mut m, oc_bbb, oc_bp[2], "objItem");
    let oc_cal = load_prop(&mut m, oc_bbb, oc_val, "renderItem");
    let (oc_render_call, oc_res) = emit_call(
        &mut m,
        oc_bbb,
        oc_cal,
        Some(oc_val),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        oc_bbb,
        Op::Return {
            value: Some(oc_res),
        },
    );

    let (lc_sup_iid, lc_this) = emit_call(
        &mut m,
        lc_cbb,
        lc_cp[0],
        Some(lc_cp[2]),
        vec![lc_cp[3], lc_cp[4]],
        CallKind::Super,
    );
    let lc_init = load_prop(&mut m, lc_cbb, lc_cp[4], "linkItem");
    let tw_ctor = try_global(&mut m, lc_cbb, "SyncTwoWayBox");
    let lc_pn = load_string(&mut m, lc_cbb, "linkItem");
    let (tw_call_iid, lc_w) = emit_call(
        &mut m,
        lc_cbb,
        tw_ctor,
        None,
        vec![lc_init, lc_this, lc_pn],
        CallKind::New,
    );
    store_prop(&mut m, lc_cbb, lc_this, "__linkItem", lc_w);
    emit_void(
        &mut m,
        lc_cbb,
        Op::Return {
            value: Some(lc_this),
        },
    );

    let b_cls_ref = emit(
        &mut m,
        lc_bbb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, new_b) = emit_call(&mut m, lc_bbb, b_cls_ref, None, vec![], CallKind::New);
    store_prop(&mut m, lc_bbb, lc_bp[2], "linkItem", new_b);
    emit_void(&mut m, lc_bbb, Op::Return { value: None });

    let (p_sup_iid, p_this) = emit_call(
        &mut m,
        p_cbb,
        p_cp[0],
        Some(p_cp[2]),
        vec![p_cp[3], p_cp[4]],
        CallKind::Super,
    );
    let a_cls_ref = emit(
        &mut m,
        p_cbb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let (_, new_a) = emit_call(&mut m, p_cbb, a_cls_ref, None, vec![], CallKind::New);
    let obs_ctor = try_global(&mut m, p_cbb, "CellBox");
    let st_pn = load_string(&mut m, p_cbb, "stateItem");
    let (st_call_iid, st_w) = emit_call(
        &mut m,
        p_cbb,
        obs_ctor,
        None,
        vec![new_a, p_this, st_pn],
        CallKind::New,
    );
    store_prop(&mut m, p_cbb, p_this, "__stateItem", st_w);
    emit_void(
        &mut m,
        p_cbb,
        Op::Return {
            value: Some(p_this),
        },
    );

    let p_state_val = load_prop(&mut m, pir_bb, pir_p[2], "stateItem");
    let p_oc_params = alloc_object(&mut m, pir_bb);
    store_prop(&mut m, pir_bb, p_oc_params, "objItem", p_state_val);
    let oc_cls_ref = emit(
        &mut m,
        pir_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 2,
            kind: LexEnvKind::Plain,
        },
    );
    let _ = emit_call(
        &mut m,
        pir_bb,
        oc_cls_ref,
        None,
        vec![pir_p[2], p_oc_params],
        CallKind::New,
    );

    let p_state_wrapper = load_prop(&mut m, pir_bb, pir_p[2], "__stateItem");
    let p_lc_params = alloc_object(&mut m, pir_bb);
    store_prop(&mut m, pir_bb, p_lc_params, "linkItem", p_state_wrapper);
    let lc_cls_ref = emit(
        &mut m,
        pir_bb,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 3,
            kind: LexEnvKind::Plain,
        },
    );
    let _ = emit_call(
        &mut m,
        pir_bb,
        lc_cls_ref,
        None,
        vec![pir_p[2], p_lc_params],
        CallKind::New,
    );
    emit_void(&mut m, pir_bb, Op::Return { value: None });

    let ps_val = load_prop(&mut m, ps_bb, ps_p[2], "stateItem");
    let ps_cal = load_prop(&mut m, ps_bb, ps_val, "renderItem");
    let (parent_render_call, ps_res) = emit_call(
        &mut m,
        ps_bb,
        ps_cal,
        Some(ps_val),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        ps_bb,
        Op::Return {
            value: Some(ps_res),
        },
    );
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let build_sym = intern(&mut m, "build");
    let init_render_sym = intern(&mut m, "initialRender");
    let show_sym = intern(&mut m, "onPageShow");
    let harness = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![main_fn],
        shared_preamble: Vec::new(),
        pre_intern_syms: Vec::new(),
        components: vec![
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: obj_child_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: Vec::new(),
                steady_calls: vec![LifecycleHookCall {
                    func: obj_child_build,
                    args: Vec::new(),
                }],
                teardown_calls: Vec::new(),
            },
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: link_child_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: Vec::new(),
                steady_calls: vec![LifecycleHookCall {
                    func: link_child_build,
                    args: Vec::new(),
                }],
                teardown_calls: Vec::new(),
            },
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: parent_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: vec![LifecycleHookCall {
                    func: parent_init_render,
                    args: Vec::new(),
                }],
                steady_calls: vec![LifecycleHookCall {
                    func: parent_show,
                    args: Vec::new(),
                }],
                teardown_calls: Vec::new(),
            },
        ],
        has_classes: true,
    }
    .append(&mut m)
    .func;
    let em = &m;
    let links_val = ModuleLinkTable::build_with_harness(em, harness);
    let links = &links_val;

    let mut reactive = new_reactive_for(em, links, &raw_calls);
    reactive.observed_classes.insert(raw_cls_a_site);
    reactive.observed_decorator_calls.insert(obs_dec_iid);
    reactive
        .reactive_view_classes
        .extend([oc_cls_site, lc_cls_site, p_cls_site]);
    reactive.view_lifecycle_methods.insert(
        oc_cls_site,
        vec![ViewLifecycleEntry {
            prop: build_sym,
            func: obj_child_build,
            takes_params_obj: false,
        }],
    );
    reactive.view_lifecycle_methods.insert(
        lc_cls_site,
        vec![ViewLifecycleEntry {
            prop: build_sym,
            func: link_child_build,
            takes_params_obj: false,
        }],
    );
    reactive.view_lifecycle_methods.insert(
        p_cls_site,
        vec![
            ViewLifecycleEntry {
                prop: init_render_sym,
                func: parent_init_render,
                takes_params_obj: false,
            },
            ViewLifecycleEntry {
                prop: show_sym,
                func: parent_show,
                takes_params_obj: false,
            },
        ],
    );
    let _ = (oc_sup_iid, lc_sup_iid, p_sup_iid);
    reactive.wrapper_calls.insert(
        nesed_call_iid,
        WrapperCallSite {
            func: obj_child_ctor,
            kind: ReactiveWrapperKind::SynchedObjectLink,
            init_arg: Some(oc_init),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        tw_call_iid,
        WrapperCallSite {
            func: link_child_ctor,
            kind: ReactiveWrapperKind::SynchedTwoWay,
            init_arg: Some(lc_init),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        st_call_iid,
        WrapperCallSite {
            func: parent_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(new_a),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.rebuild_derived_tables();
    assert_eq!(
        reactive.wrapper_kind(nesed_call_iid),
        Some(ReactiveWrapperKind::SynchedObjectLink)
    );

    let mut expected = vec![render_a, render_b];
    expected.sort();

    let base_cg = CallGraph::build_with_reactive(em, links, &reactive);
    let closed = ClosedDispatchIndex::build_default_with_reactive(
        em,
        links,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        harness,
    );
    let ref_cg = CallGraph::refine_with_closed_dispatch(em, links, &base_cg, &closed);
    for call_iid in [parent_render_call, oc_render_call] {
        let edge = ref_cg.edge_at(call_iid).unwrap();
        assert_eq!(edge.targets, CallTargets::Resolved(expected.clone()));
        assert!(edge.resolution_complete);
    }

    let cfg = PtaConfig {
        harness_func: harness,
        reactive_model: Some(Arc::new(reactive)),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables: _,
        stats: _,
    } = analyze_with_links_and_roots(em, links, &base_cg, &cfg, None).into_parts();
    for call_iid in [parent_render_call, oc_render_call] {
        let edge = pta_cg.edge_at(call_iid).unwrap();
        assert_eq!(edge.targets, CallTargets::Resolved(expected.clone()));
        assert!(edge.resolution_complete);
    }
}

#[test]
fn setter_multi_target_prototype_mutation_and_apply_soundness() {
    for mutate_proto in [false, true] {
        let mut m = mk_module();
        let (ctor_a, cb_a, cp_a) = add_fn(&mut m, "DataSourceA", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            cb_a,
            Op::Return {
                value: Some(cp_a[2]),
            },
        );
        let (load_a, lb_a, _) = add_fn(&mut m, "loadData", FunctionKind::Function, 0);
        emit_void(&mut m, lb_a, Op::Return { value: None });

        let (ctor_b, cb_b, cp_b) = add_fn(&mut m, "DataSourceB", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            cb_b,
            Op::Return {
                value: Some(cp_b[2]),
            },
        );
        let (load_b, lb_b, _) = add_fn(&mut m, "loadData", FunctionKind::Function, 0);
        emit_void(&mut m, lb_b, Op::Return { value: None });

        let (page_ctor, p_cb, p_cp) = add_fn(&mut m, "Page", FunctionKind::Constructor, 2);
        let (page_swap, sw_bb, sw_p) = add_fn(&mut m, "aboutToAppear", FunctionKind::Function, 0);
        let (page_show, sh_bb, sh_p) = add_fn(&mut m, "onPageShow", FunctionKind::Function, 0);
        let (main_fn, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);

        let cls_a = define_class(
            &mut m,
            main_bb,
            ctor_a,
            None,
            &[("loadData", load_a, FunctionKind::Function, false)],
        );
        let cls_b = define_class(
            &mut m,
            main_bb,
            ctor_b,
            None,
            &[("loadData", load_b, FunctionKind::Function, false)],
        );
        let _ = emit(
            &mut m,
            main_bb,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        for (slot, val) in [(0, cls_a), (1, cls_b)] {
            emit_void(
                &mut m,
                main_bb,
                Op::PutLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 0,
                    slot,
                    value: val,
                    kind: LexEnvKind::Plain,
                },
            );
        }

        let vpu = try_global(&mut m, main_bb, "BaseView");
        let page_cls = define_class(
            &mut m,
            main_bb,
            page_ctor,
            Some(vpu),
            &[
                ("aboutToAppear", page_swap, FunctionKind::Function, false),
                ("onPageShow", page_show, FunctionKind::Function, false),
            ],
        );
        let page_cls_site = def_inst(&m, page_cls);
        let page_proto = load_prop(&mut m, main_bb, page_cls, "prototype");
        let _ = attach_reactive_bridge(
            &mut m,
            main_bb,
            page_proto,
            "moreAlbums",
            "__moreAlbums",
            false,
        );

        if mutate_proto {
            let obj_glob = try_global(&mut m, main_bb, "Object");
            let def_fn = load_prop(&mut m, main_bb, obj_glob, "defineProperty");
            let key_s = load_string(&mut m, main_bb, "moreAlbums");
            let desc = alloc_object(&mut m, main_bb);
            let _ = emit_call(
                &mut m,
                main_bb,
                def_fn,
                Some(obj_glob),
                vec![page_proto, key_s, desc],
                CallKind::Dynamic,
            );
        }

        let (p_sup_iid, p_this) = emit_call(
            &mut m,
            p_cb,
            p_cp[0],
            Some(p_cp[2]),
            vec![p_cp[3], p_cp[4]],
            CallKind::Super,
        );
        let a_ref = emit(
            &mut m,
            p_cb,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, inst_a) = emit_call(&mut m, p_cb, a_ref, None, vec![], CallKind::New);
        let obs_ctor = try_global(&mut m, p_cb, "CellBox");
        let pn = load_string(&mut m, p_cb, "moreAlbums");
        let (w_iid, w_inst) = emit_call(
            &mut m,
            p_cb,
            obs_ctor,
            None,
            vec![inst_a, p_this, pn],
            CallKind::New,
        );
        store_prop(&mut m, p_cb, p_this, "__moreAlbums", w_inst);
        emit_void(
            &mut m,
            p_cb,
            Op::Return {
                value: Some(p_this),
            },
        );

        let b_ref = emit(
            &mut m,
            sw_bb,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let (_, inst_b) = emit_call(&mut m, sw_bb, b_ref, None, vec![], CallKind::New);
        store_prop(&mut m, sw_bb, sw_p[2], "moreAlbums", inst_b);
        emit_void(&mut m, sw_bb, Op::Return { value: None });

        let sh_more = load_prop(&mut m, sh_bb, sh_p[2], "moreAlbums");
        let sh_cal = load_prop(&mut m, sh_bb, sh_more, "loadData");
        let (show_call, sh_res) = emit_call(
            &mut m,
            sh_bb,
            sh_cal,
            Some(sh_more),
            vec![],
            CallKind::Dynamic,
        );
        emit_void(
            &mut m,
            sh_bb,
            Op::Return {
                value: Some(sh_res),
            },
        );
        emit_void(&mut m, main_bb, Op::Return { value: None });

        let harness = EntryPlan {
            config: LifecycleHarnessConfig::default(),
            init_funcs: vec![main_fn],
            shared_preamble: Vec::new(),
            pre_intern_syms: Vec::new(),
            components: vec![LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: page_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: vec![LifecycleHookCall {
                    func: page_swap,
                    args: Vec::new(),
                }],
                steady_calls: vec![LifecycleHookCall {
                    func: page_show,
                    args: Vec::new(),
                }],
                teardown_calls: Vec::new(),
            }],
            has_classes: true,
        }
        .append(&mut m)
        .func;
        let em = &m;
        let links_val = ModuleLinkTable::build_with_harness(em, harness);
        let links = &links_val;
        let mut reactive = new_reactive_for(em, links, &BTreeMap::new());
        reactive.reactive_view_classes.insert(page_cls_site);
        let _ = p_sup_iid;
        reactive.wrapper_calls.insert(
            w_iid,
            WrapperCallSite {
                func: page_ctor,
                kind: ReactiveWrapperKind::ObservedLocal,
                init_arg: Some(inst_a),
                channel_domain: None,
                channel_key_val: None,
                channel_key: None,
                channel_two_way: false,
            },
        );
        reactive.rebuild_derived_tables();

        let base_cg = CallGraph::build_with_reactive(em, links, &reactive);
        let closed = ClosedDispatchIndex::build_default_with_reactive(
            em,
            links,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            harness,
        );
        let ref_cg = CallGraph::refine_with_closed_dispatch(em, links, &base_cg, &closed);

        let mut expected = vec![load_a, load_b];
        expected.sort();

        if !mutate_proto {
            let edge = ref_cg.edge_at(show_call).unwrap();
            assert_eq!(edge.targets, CallTargets::Resolved(expected.clone()));
            assert!(edge.resolution_complete);

            let cfg = PtaConfig {
                harness_func: harness,
                reactive_model: Some(Arc::new(reactive)),
                ..PtaConfig::default()
            };
            let crate::dataflow::pta::PtaParts {
                graph: pta_cg,
                tables: _,
                stats: _,
            } = analyze_with_links_and_roots(em, links, &base_cg, &cfg, None).into_parts();
            let p_edge = pta_cg.edge_at(show_call).unwrap();
            assert_eq!(p_edge.targets, CallTargets::Resolved(expected));
            assert!(p_edge.resolution_complete);
        } else {
            assert!(!closed.is_call_closed(show_call));
            assert!(!ref_cg.edge_at(show_call).unwrap().resolution_complete);
        }
    }

    // Part B: Closed vs rebound `CallKind::Apply` (`#97(b)`):
    for rebound_this in [false, true] {
        let mut m = mk_module();
        let (svc_ctor, sc_bb, sc_p) = add_fn(&mut m, "Svc", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            sc_bb,
            Op::Return {
                value: Some(sc_p[2]),
            },
        );
        let (svc_ping, sp_bb, _) = add_fn(&mut m, "ping", FunctionKind::Function, 0);
        emit_void(&mut m, sp_bb, Op::Return { value: None });

        let (box_ctor, bc_bb, bc_p) = add_fn(&mut m, "Box", FunctionKind::Constructor, 1);
        store_prop(&mut m, bc_bb, bc_p[2], "svc", bc_p[3]);
        emit_void(
            &mut m,
            bc_bb,
            Op::Return {
                value: Some(bc_p[2]),
            },
        );

        let (box_run, br_bb, br_p) = add_fn(&mut m, "run", FunctionKind::Function, 0);
        let run_svc = load_prop(&mut m, br_bb, br_p[2], "svc");
        let run_cal = load_prop(&mut m, br_bb, run_svc, "ping");
        let (inner_ping_call, run_res) = emit_call(
            &mut m,
            br_bb,
            run_cal,
            Some(run_svc),
            vec![],
            CallKind::Dynamic,
        );
        emit_void(
            &mut m,
            br_bb,
            Op::Return {
                value: Some(run_res),
            },
        );

        let (_, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
        let svc_cls = define_class(
            &mut m,
            main_bb,
            svc_ctor,
            None,
            &[("ping", svc_ping, FunctionKind::Function, false)],
        );
        let box_cls = define_class(
            &mut m,
            main_bb,
            box_ctor,
            None,
            &[("run", box_run, FunctionKind::Function, false)],
        );
        let (_, svc_inst) = emit_call(&mut m, main_bb, svc_cls, None, vec![], CallKind::New);
        let (_, box_inst) = emit_call(
            &mut m,
            main_bb,
            box_cls,
            None,
            vec![svc_inst],
            CallKind::New,
        );
        let fn_val = load_prop(&mut m, main_bb, box_inst, "run");
        let apply_this = if rebound_this {
            alloc_object(&mut m, main_bb)
        } else {
            box_inst
        };
        let args_arr = alloc_array(&mut m, main_bb);
        let (apply_call, _) = emit_call(
            &mut m,
            main_bb,
            fn_val,
            Some(apply_this),
            vec![args_arr],
            CallKind::Apply,
        );
        emit_void(&mut m, main_bb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let base_cg = CallGraph::build_with_links(&m, &links);
        let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
        let ref_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);

        if !rebound_this {
            assert!(closed.is_call_closed(apply_call));
            assert!(closed.is_call_closed(inner_ping_call));
            assert!(ref_cg.edge_at(apply_call).unwrap().resolution_complete);
            assert!(ref_cg.edge_at(inner_ping_call).unwrap().resolution_complete);
        } else {
            assert!(!closed.is_call_closed(apply_call));
            assert!(!closed.is_call_closed(inner_ping_call));
            assert!(!ref_cg.edge_at(inner_ping_call).unwrap().resolution_complete);
        }
    }
}

#[test]
fn instance_escape_via_unresolved_call_field_store_or_lex_put_unseals_class_inst() {
    for mode in 0..4u8 {
        let mut m = mk_module();
        let (mut_fn, mut_bb, mut_p) = add_fn(&mut m, "mutator", FunctionKind::Function, 3);
        emit_void(
            &mut m,
            mut_bb,
            Op::StorePropDyn {
                object: mut_p[3],
                key: mut_p[4],
                value: mut_p[5],
            },
        );
        emit_void(&mut m, mut_bb, Op::Return { value: None });

        let (v_ctor, vc_bb, vc_p) = add_fn(&mut m, "Victim", FunctionKind::Constructor, 0);
        emit_void(
            &mut m,
            vc_bb,
            Op::Return {
                value: Some(vc_p[2]),
            },
        );
        let (v_ping, vp_bb, _) = add_fn(&mut m, "ping", FunctionKind::Function, 0);
        emit_void(&mut m, vp_bb, Op::Return { value: None });

        let (_, main_bb, main_p) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 2);
        let _ = load_method_ref(&mut m, main_bb, mut_fn);
        let _ = emit(
            &mut m,
            main_bb,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cls = define_class(
            &mut m,
            main_bb,
            v_ctor,
            None,
            &[("ping", v_ping, FunctionKind::Function, false)],
        );
        let (_, v_inst) = emit_call(&mut m, main_bb, v_cls, None, vec![], CallKind::New);

        match mode {
            0 => {
                let _ = emit_call(
                    &mut m,
                    main_bb,
                    main_p[3],
                    None,
                    vec![v_inst],
                    CallKind::Dynamic,
                );
            }
            1 => {
                store_prop(&mut m, main_bb, main_p[4], "item", v_inst);
            }
            2 => {
                emit_void(
                    &mut m,
                    main_bb,
                    Op::PutLexVar {
                        env: erek_ir::EnvBase::Current,
                        level: 0,
                        slot: 0,
                        value: v_inst,
                        kind: LexEnvKind::Plain,
                    },
                );
            }
            _ => {
                let console_sym = m.sym.intern("console");
                let console_obj = emit(
                    &mut m,
                    main_bb,
                    Op::TryGetGlobal {
                        name: console_sym,
                        default: None,
                    },
                );
                let log_fn = load_prop(&mut m, main_bb, console_obj, "log");
                let _ = emit_call(
                    &mut m,
                    main_bb,
                    log_fn,
                    Some(console_obj),
                    vec![v_inst],
                    CallKind::Dynamic,
                );
            }
        }

        let ping_cal = load_prop(&mut m, main_bb, v_inst, "ping");
        let (ping_call, _) = emit_call(
            &mut m,
            main_bb,
            ping_cal,
            Some(v_inst),
            vec![],
            CallKind::Dynamic,
        );
        emit_void(&mut m, main_bb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let base_cg = CallGraph::build_with_links(&m, &links);
        let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);
        if mode < 3 {
            assert!(
                !closed.is_call_closed(ping_call),
                "escape mode {mode} must unseal Victim instance"
            );
        } else {
            assert!(
                closed.is_call_closed(ping_call),
                "console.log(v_inst) must keep Victim instance sealed"
            );
        }
    }
}

#[test]
fn external_base_partial_override_and_harness_input_param_stay_open() {
    let mut m = mk_module();
    let base_view_sym = m.sym.intern("BaseView");
    let (base_ctor, bc_bb, bc_p) = add_fn(&mut m, "MidView", FunctionKind::Constructor, 2);
    let b_self = emit(&mut m, bc_bb, Op::LoadFunction);
    let (b_sup_iid, b_this) = emit_call(
        &mut m,
        bc_bb,
        b_self,
        None,
        vec![bc_p[3], bc_p[4]],
        CallKind::Super,
    );
    emit_void(
        &mut m,
        bc_bb,
        Op::Return {
            value: Some(b_this),
        },
    );

    let (base_ir, bir_bb, bir_p) = add_fn(&mut m, "initialRender", FunctionKind::Function, 0);
    let hook_cal = load_prop(&mut m, bir_bb, bir_p[2], "hook");
    let (hook_call, _) = emit_call(
        &mut m,
        bir_bb,
        hook_cal,
        Some(bir_p[2]),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(&mut m, bir_bb, Op::Return { value: None });

    let (sub_ctor, sc_bb, sc_p) = add_fn(&mut m, "SubView", FunctionKind::Constructor, 2);
    let s_self = emit(&mut m, sc_bb, Op::LoadFunction);
    let (s_sup_iid, s_this) = emit_call(
        &mut m,
        sc_bb,
        s_self,
        None,
        vec![sc_p[3], sc_p[4]],
        CallKind::Super,
    );
    emit_void(
        &mut m,
        sc_bb,
        Op::Return {
            value: Some(s_this),
        },
    );
    let (sub_hook, sh_bb, _) = add_fn(&mut m, "hook", FunctionKind::Function, 0);
    emit_void(&mut m, sh_bb, Op::Return { value: None });

    let stage_sym = m.sym.intern("BaseStage");
    let (ab_ctor, ac_bb, _ac_p) = add_fn(&mut m, "EntryStage", FunctionKind::Constructor, 0);
    let a_self = emit(&mut m, ac_bb, Op::LoadFunction);
    let (a_sup_iid, a_this) = emit_call(&mut m, ac_bb, a_self, None, vec![], CallKind::Super);
    emit_void(
        &mut m,
        ac_bb,
        Op::Return {
            value: Some(a_this),
        },
    );

    let (on_create, oc_bb, oc_p) = add_fn(&mut m, "onCreate", FunctionKind::Function, 2);
    let want_cb = load_prop(&mut m, oc_bb, oc_p[3], "cb");
    let (want_call, _) = emit_call(
        &mut m,
        oc_bb,
        want_cb,
        Some(oc_p[3]),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(&mut m, oc_bb, Op::Return { value: None });

    let (main_fn, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
    let vp_global = emit(
        &mut m,
        main_bb,
        Op::TryGetGlobal {
            name: base_view_sym,
            default: None,
        },
    );
    let base_cls = define_class(
        &mut m,
        main_bb,
        base_ctor,
        Some(vp_global),
        &[("initialRender", base_ir, FunctionKind::Function, false)],
    );
    let base_cls_site = def_inst(&m, base_cls);
    let sub_cls = define_class(
        &mut m,
        main_bb,
        sub_ctor,
        Some(base_cls),
        &[("hook", sub_hook, FunctionKind::Function, false)],
    );
    let sub_cls_site = def_inst(&m, sub_cls);
    let _ = emit_call(&mut m, main_bb, sub_cls, None, vec![], CallKind::New);

    let ua_global = emit(
        &mut m,
        main_bb,
        Op::TryGetGlobal {
            name: stage_sym,
            default: None,
        },
    );
    let ab_cls = define_class(
        &mut m,
        main_bb,
        ab_ctor,
        Some(ua_global),
        &[("onCreate", on_create, FunctionKind::Function, false)],
    );
    let ab_cls_site = def_inst(&m, ab_cls);
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let harness = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![main_fn],
        shared_preamble: vec![
            SharedPreambleInit::GlobalLoad("__test_input__"),
            SharedPreambleInit::EmptyObject,
        ],
        pre_intern_syms: Vec::new(),
        components: vec![
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: base_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: vec![LifecycleHookCall {
                    func: base_ir,
                    args: Vec::new(),
                }],
                steady_calls: Vec::new(),
                teardown_calls: Vec::new(),
            },
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: sub_ctor,
                ctor_args: vec![
                    LifecycleArgSpec::Undefined,
                    LifecycleArgSpec::FreshEmptyObject,
                ],
                context_prop: None,
                creation_calls: Vec::new(),
                steady_calls: Vec::new(),
                teardown_calls: Vec::new(),
            },
            LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: ab_ctor,
                ctor_args: Vec::new(),
                context_prop: None,
                creation_calls: vec![LifecycleHookCall {
                    func: on_create,
                    args: vec![
                        LifecycleArgSpec::SharedPreamble(0),
                        LifecycleArgSpec::SharedPreamble(1),
                    ],
                }],
                steady_calls: Vec::new(),
                teardown_calls: Vec::new(),
            },
        ],
        has_classes: true,
    }
    .append(&mut m)
    .func;
    let links = ModuleLinkTable::build_with_harness(&m, harness);
    let mut reactive = new_reactive_for(&m, &links, &BTreeMap::new());
    reactive
        .reactive_view_classes
        .extend([base_cls_site, sub_cls_site]);
    reactive.sdk_lifecycle_classes.insert(ab_cls_site);
    let _ = (b_sup_iid, s_sup_iid, a_sup_iid);
    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let closed = ClosedDispatchIndex::build_default_with_reactive(
        &m,
        &links,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        harness,
    );

    assert!(
        !closed.is_call_closed(hook_call),
        "`this.hook()` on MidView extending external BaseView must remain open when MidView lacks `hook`"
    );
    assert!(
        !closed.is_call_closed(want_call),
        "`input.cb()` in EntryStage.onCreate must not treat harness input placeholder as a sealed empty literal"
    );
}

#[test]
fn reactive_non_view_method_gating_subclass_custom_getter_and_consume_write_sync() {
    let mut m = mk_module();
    let base_view_sym = m.sym.intern("BaseView");
    let obs_sym = m.sym.intern("CellBox");

    let (fn_init, fi_bb, _) = add_fn(&mut m, "fnInit", FunctionKind::Function, 0);
    emit_void(&mut m, fi_bb, Op::Return { value: None });
    let (fn_cons_write, fc_bb, _) = add_fn(&mut m, "fnConsWrite", FunctionKind::Function, 0);
    emit_void(&mut m, fc_bb, Op::Return { value: None });
    let (fn_sub_custom, fs_bb, _) = add_fn(&mut m, "fnSubCustom", FunctionKind::Function, 0);
    emit_void(&mut m, fs_bb, Op::Return { value: None });

    let (plain_ctor, pc_bb, pc_p) = add_fn(&mut m, "PlainStore", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        pc_bb,
        Op::Return {
            value: Some(pc_p[2]),
        },
    );
    let (plain_ic, pic_bb, _) = add_fn(&mut m, "initializeConsume", FunctionKind::Function, 1);
    emit_void(&mut m, pic_bb, Op::Return { value: None });
    let (plain_sal, psal_bb, _) = add_fn(&mut m, "setAndLink", FunctionKind::Function, 2);
    emit_void(&mut m, psal_bb, Op::Return { value: None });

    let (p_ctor, pvc_bb, pvc_p) = add_fn(&mut m, "ParentView", FunctionKind::Constructor, 2);
    let pv_self = emit(&mut m, pvc_bb, Op::LoadFunction);
    let (pv_sup_iid, pv_this) = emit_call(
        &mut m,
        pvc_bb,
        pv_self,
        None,
        vec![pvc_p[3], pvc_p[4]],
        CallKind::Super,
    );
    let obs_ctor = emit(
        &mut m,
        pvc_bb,
        Op::TryGetGlobal {
            name: obs_sym,
            default: None,
        },
    );
    let fn_init_ref = load_method_ref(&mut m, pvc_bb, fn_init);
    let act_str = load_string(&mut m, pvc_bb, "action");
    let (w_act_iid, w_act) = emit_call(
        &mut m,
        pvc_bb,
        obs_ctor,
        None,
        vec![fn_init_ref, pv_this, act_str],
        CallKind::New,
    );
    store_prop(&mut m, pvc_bb, pv_this, "__action", w_act);
    let shared_sym = intern(&mut m, "shared");
    let sh_str = load_string(&mut m, pvc_bb, "shared");
    let (w_sh_iid, w_sh) = emit_call(
        &mut m,
        pvc_bb,
        obs_ctor,
        None,
        vec![fn_init_ref, pv_this, sh_str],
        CallKind::New,
    );
    store_prop(&mut m, pvc_bb, pv_this, "__shared", w_sh);
    let add_prov_cal = load_prop(&mut m, pvc_bb, pv_this, "addProvidedVar");
    let (prov_sh_iid, _) = emit_call(
        &mut m,
        pvc_bb,
        add_prov_cal,
        Some(pv_this),
        vec![sh_str, w_sh],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        pvc_bb,
        Op::Return {
            value: Some(pv_this),
        },
    );

    let (p_get_act, pga_bb, pga_p) = add_fn(&mut m, "get_action", FunctionKind::Getter, 0);
    let b_act = load_prop(&mut m, pga_bb, pga_p[2], "__action");
    let b_act_get = load_prop(&mut m, pga_bb, b_act, "get");
    let (_, b_act_val) = emit_call(
        &mut m,
        pga_bb,
        b_act_get,
        Some(b_act),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        pga_bb,
        Op::Return {
            value: Some(b_act_val),
        },
    );

    let (p_get_sh, pgs_bb, pgs_p) = add_fn(&mut m, "get_shared", FunctionKind::Getter, 0);
    let b_sh = load_prop(&mut m, pgs_bb, pgs_p[2], "__shared");
    let b_sh_get = load_prop(&mut m, pgs_bb, b_sh, "get");
    let (_, b_sh_val) = emit_call(
        &mut m,
        pgs_bb,
        b_sh_get,
        Some(b_sh),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        pgs_bb,
        Op::Return {
            value: Some(b_sh_val),
        },
    );

    let (p_ir, pir_bb, pir_p) = add_fn(&mut m, "initialRender", FunctionKind::Function, 0);
    let sh_read = load_prop(&mut m, pir_bb, pir_p[2], "shared");
    let (parent_shared_call, _) =
        emit_call(&mut m, pir_bb, sh_read, None, vec![], CallKind::Dynamic);
    emit_void(&mut m, pir_bb, Op::Return { value: None });

    let (s_ctor, svc_bb, svc_p) = add_fn(&mut m, "SubView", FunctionKind::Constructor, 2);
    let sv_self = emit(&mut m, svc_bb, Op::LoadFunction);
    let (sv_sup_iid, sv_this) = emit_call(
        &mut m,
        svc_bb,
        sv_self,
        None,
        vec![svc_p[3], svc_p[4]],
        CallKind::Super,
    );
    let ic_cal = load_prop(&mut m, svc_bb, sv_this, "initializeConsume");
    let sh_str_s = load_string(&mut m, svc_bb, "shared");
    let (cw_sh_iid, cw_sh) = emit_call(
        &mut m,
        svc_bb,
        ic_cal,
        Some(sv_this),
        vec![sh_str_s, sh_str_s],
        CallKind::Dynamic,
    );
    store_prop(&mut m, svc_bb, sv_this, "__cons_sh", cw_sh);
    emit_void(
        &mut m,
        svc_bb,
        Op::Return {
            value: Some(sv_this),
        },
    );

    let (s_get_act, sga_bb, _) = add_fn(&mut m, "sub_get_action", FunctionKind::Getter, 0);
    let custom_ref = load_method_ref(&mut m, sga_bb, fn_sub_custom);
    emit_void(
        &mut m,
        sga_bb,
        Op::Return {
            value: Some(custom_ref),
        },
    );

    let (s_ir, sir_bb, sir_p) = add_fn(&mut m, "subRender", FunctionKind::Function, 0);
    let cw_loaded = load_prop(&mut m, sir_bb, sir_p[2], "__cons_sh");
    let cw_set = load_prop(&mut m, sir_bb, cw_loaded, "set");
    let cw_set_load_iid = def_inst(&m, cw_set);
    let write_ref = load_method_ref(&mut m, sir_bb, fn_cons_write);
    let (cw_set_call_iid, _) = emit_call(
        &mut m,
        sir_bb,
        cw_set,
        Some(cw_loaded),
        vec![write_ref],
        CallKind::Dynamic,
    );
    let sub_act_val = load_prop(&mut m, sir_bb, sir_p[2], "action");
    let (sub_act_call, _) = emit_call(&mut m, sir_bb, sub_act_val, None, vec![], CallKind::Dynamic);
    emit_void(&mut m, sir_bb, Op::Return { value: None });

    let (_, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
    let plain_cls = define_class(
        &mut m,
        main_bb,
        plain_ctor,
        None,
        &[
            ("initializeConsume", plain_ic, FunctionKind::Function, false),
            ("setAndLink", plain_sal, FunctionKind::Function, false),
        ],
    );
    let (_, plain_inst) = emit_call(&mut m, main_bb, plain_cls, None, vec![], CallKind::New);
    let k_s = load_string(&mut m, main_bb, "k");
    let pic_cal = load_prop(&mut m, main_bb, plain_inst, "initializeConsume");
    let (plain_ic_call, _) = emit_call(
        &mut m,
        main_bb,
        pic_cal,
        Some(plain_inst),
        vec![k_s],
        CallKind::Dynamic,
    );
    let psal_cal = load_prop(&mut m, main_bb, plain_inst, "setAndLink");
    let (plain_sal_call, _) = emit_call(
        &mut m,
        main_bb,
        psal_cal,
        Some(plain_inst),
        vec![k_s, k_s],
        CallKind::Dynamic,
    );

    let vp_global = emit(
        &mut m,
        main_bb,
        Op::TryGetGlobal {
            name: base_view_sym,
            default: None,
        },
    );
    let parent_cls = define_class(
        &mut m,
        main_bb,
        p_ctor,
        Some(vp_global),
        &[
            ("action", p_get_act, FunctionKind::Getter, false),
            ("shared", p_get_sh, FunctionKind::Getter, false),
            ("initialRender", p_ir, FunctionKind::Function, false),
        ],
    );
    let parent_cls_site = def_inst(&m, parent_cls);
    let sub_cls = define_class(
        &mut m,
        main_bb,
        s_ctor,
        Some(parent_cls),
        &[
            ("action", s_get_act, FunctionKind::Getter, false),
            ("initialRender", s_ir, FunctionKind::Function, false),
        ],
    );
    let sub_cls_site = def_inst(&m, sub_cls);
    let undef_cid = m.consts.intern(Const::Undefined);
    let undef_v = emit(&mut m, main_bb, Op::LoadConst(undef_cid));
    let empty_o = alloc_object(&mut m, main_bb);
    let (_, p_inst) = emit_call(
        &mut m,
        main_bb,
        parent_cls,
        None,
        vec![undef_v, empty_o],
        CallKind::New,
    );
    let pir_cal = load_prop(&mut m, main_bb, p_inst, "initialRender");
    let _ = emit_call(
        &mut m,
        main_bb,
        pir_cal,
        Some(p_inst),
        vec![],
        CallKind::Dynamic,
    );
    let empty_o2 = alloc_object(&mut m, main_bb);
    let (_, s_inst) = emit_call(
        &mut m,
        main_bb,
        sub_cls,
        None,
        vec![p_inst, empty_o2],
        CallKind::New,
    );
    let sir_cal = load_prop(&mut m, main_bb, s_inst, "initialRender");
    let _ = emit_call(
        &mut m,
        main_bb,
        sir_cal,
        Some(s_inst),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = new_reactive_for(&m, &links, &BTreeMap::new());
    reactive
        .reactive_view_classes
        .extend([parent_cls_site, sub_cls_site]);
    reactive
        .reactive_view_setter_free_props
        .insert(intern(&mut m, "__cons_sh"));
    let _ = (pv_sup_iid, sv_sup_iid);
    reactive.wrapper_calls.insert(
        w_act_iid,
        WrapperCallSite {
            func: p_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(fn_init_ref),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_calls.insert(
        w_sh_iid,
        WrapperCallSite {
            func: p_ctor,
            kind: ReactiveWrapperKind::ObservedLocal,
            init_arg: Some(fn_init_ref),
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.provide_calls_by_inst.insert(
        prov_sh_iid,
        ContextProvideSite {
            call_inst: prov_sh_iid,
            func: p_ctor,
            alias: shared_sym,
            value: w_sh,
        },
    );
    reactive.wrapper_calls.insert(
        cw_sh_iid,
        WrapperCallSite {
            func: s_ctor,
            kind: ReactiveWrapperKind::ContextConsume { alias: shared_sym },
            init_arg: None,
            channel_domain: None,
            channel_key_val: None,
            channel_key: None,
            channel_two_way: false,
        },
    );
    reactive.wrapper_method_calls.insert(
        cw_set_call_iid,
        WrapperMethodSite {
            func: s_ir,
            load_inst: cw_set_load_iid,
            recv: cw_loaded,
            op: WrapperMethodOp::Set(write_ref),
        },
    );
    reactive.rebuild_derived_tables();

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    let reactive_arc = Arc::new(reactive);
    let crate::dataflow::pta::PtaParts {
        graph: pta_cg,
        tables: _,
        stats: _,
    } = analyze_with_links_and_roots(
        &m,
        &links,
        &base_cg,
        &PtaConfig {
            reactive_model: Some(Arc::clone(&reactive_arc)),
            ..PtaConfig::default()
        },
        None,
    )
    .into_parts();
    let closed = ClosedDispatchIndex::build_default_with_reactive(
        &m,
        &links,
        &reactive_arc,
        &base_cg,
        &NoAliasOracle,
        None,
    );

    assert_eq!(pta_cg.callees_of_call_at(plain_ic_call), &[plain_ic]);
    assert_eq!(pta_cg.callees_of_call_at(plain_sal_call), &[plain_sal]);
    assert_eq!(
        closed.resolved_callees(plain_ic_call),
        Some([plain_ic].as_slice())
    );
    assert_eq!(
        closed.resolved_callees(plain_sal_call),
        Some([plain_sal].as_slice())
    );

    assert_eq!(pta_cg.callees_of_call_at(sub_act_call), &[fn_sub_custom]);
    assert_eq!(
        closed.resolved_callees(sub_act_call),
        Some([fn_sub_custom].as_slice())
    );

    let mut expected_shared = vec![fn_init, fn_cons_write];
    expected_shared.sort();
    assert_eq!(
        pta_cg.callees_of_call_at(parent_shared_call),
        expected_shared.as_slice()
    );
    assert_eq!(
        closed.resolved_callees(parent_shared_call),
        Some(expected_shared.as_slice())
    );
}

#[test]
fn root_registration_call_keeps_page_sealed_under_mutator_presence() {
    let mut m = mk_module();

    let (my_ctor, my_cbb, my_cp) = add_fn(&mut m, "MyPage", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        my_cbb,
        Op::Return {
            value: Some(my_cp[2]),
        },
    );
    let (my_helper, my_hbb, _) = add_fn(&mut m, "cleanHelper", FunctionKind::Function, 0);
    emit_void(&mut m, my_hbb, Op::Return { value: None });

    let (other_ctor, other_cbb, other_cp) =
        add_fn(&mut m, "OtherPage", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        other_cbb,
        Op::Return {
            value: Some(other_cp[2]),
        },
    );
    let (other_helper, other_hbb, _) = add_fn(&mut m, "cleanHelper", FunctionKind::Function, 0);
    emit_void(&mut m, other_hbb, Op::Return { value: None });

    let (_, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
    let base_view = try_global(&mut m, main_bb, "BaseView");
    let my_page_cls = define_class(
        &mut m,
        main_bb,
        my_ctor,
        Some(base_view),
        &[("cleanHelper", my_helper, FunctionKind::Function, false)],
    );
    let my_page_cls_site = def_inst(&m, my_page_cls);
    let _other_cls = define_class(
        &mut m,
        main_bb,
        other_ctor,
        None,
        &[("cleanHelper", other_helper, FunctionKind::Function, false)],
    );

    let undef_v = load_undef(&mut m, main_bb);
    let params_obj = alloc_object(&mut m, main_bb);
    let (_, page) = emit_call(
        &mut m,
        main_bb,
        my_page_cls,
        None,
        vec![undef_v, params_obj],
        CallKind::New,
    );

    let ext_obj = try_global(&mut m, main_bb, "extMutTarget");
    let dyn_idx = try_global(&mut m, main_bb, "dynIdx");
    let clos_fn = make_closure(&mut m, main_bb, other_helper, 0);
    emit_void(
        &mut m,
        main_bb,
        Op::StorePropDyn {
            object: ext_obj,
            key: dyn_idx,
            value: clos_fn,
        },
    );
    let empty_arr_cid = m.consts.push_array(vec![]);
    let local_arr = emit(
        &mut m,
        main_bb,
        Op::AllocArray {
            shape: Some(empty_arr_cid),
        },
    );
    emit_void(
        &mut m,
        main_bb,
        Op::StorePropDyn {
            object: local_arr,
            key: dyn_idx,
            value: page,
        },
    );

    let create_fn = load_prop(&mut m, main_bb, base_view, "create");
    let (create_call, _) = emit_call(
        &mut m,
        main_bb,
        create_fn,
        Some(base_view),
        vec![page],
        CallKind::Dynamic,
    );

    let helper_cal = load_prop(&mut m, main_bb, page, "cleanHelper");
    let (helper_call, _) = emit_call(
        &mut m,
        main_bb,
        helper_cal,
        Some(page),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let mut reactive = new_reactive_for(&m, &links, &BTreeMap::new());
    reactive.reactive_view_classes.insert(my_page_cls_site);
    reactive.root_registration_calls.insert(create_call);
    assert!(reactive.is_root_registration_call(create_call));

    let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
    assert!(!base_cg.edge_at(helper_call).unwrap().resolution_complete);

    let closed = ClosedDispatchIndex::build_default_with_reactive(
        &m,
        &links,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        None,
    );
    assert!(closed.is_call_closed(helper_call));
    assert_eq!(
        closed.resolved_callees(helper_call),
        Some([my_helper].as_slice())
    );
    let ref_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);
    assert!(ref_cg.edge_at(helper_call).unwrap().resolution_complete);
    assert_eq!(ref_cg.callees_of_call_at(helper_call), &[my_helper]);
}

#[test]
fn lazy_caller_escape_cache_and_cyclic_backedge_phi_soundness() {
    let mut m = mk_module();

    // Three classes sharing method name `run`, plus an unrelated dynamic mutator helper
    // so Pass-3 `inst_mutator_funcs` is active.
    let (sealed_ctor, sc_bb, sc_p) = add_fn(&mut m, "SealedItem", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        sc_bb,
        Op::Return {
            value: Some(sc_p[2]),
        },
    );
    let (sealed_run, sr_bb, _) = add_fn(&mut m, "run", FunctionKind::Function, 0);
    emit_void(&mut m, sr_bb, Op::Return { value: None });

    let (local_ctor, lc_bb, lc_p) = add_fn(&mut m, "LocalItem", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        lc_bb,
        Op::Return {
            value: Some(lc_p[2]),
        },
    );
    let (local_run, lr_bb, _) = add_fn(&mut m, "run", FunctionKind::Function, 0);
    emit_void(&mut m, lr_bb, Op::Return { value: None });

    let (esc_ctor, ec_bb, ec_p) = add_fn(&mut m, "LoopEscapedItem", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        ec_bb,
        Op::Return {
            value: Some(ec_p[2]),
        },
    );
    let (esc_run, er_bb, _) = add_fn(&mut m, "run", FunctionKind::Function, 0);
    emit_void(&mut m, er_bb, Op::Return { value: None });

    // Unrelated dynamic-callable mutator function (`inst_mutator_funcs` non-empty).
    let (noop_fn, nf_bb, _) = add_fn(&mut m, "noop", FunctionKind::Function, 0);
    emit_void(&mut m, nf_bb, Op::Return { value: None });
    let (mut_helper, mh_bb, mh_p) = add_fn(&mut m, "dynMutator", FunctionKind::Function, 2);
    let mh_clos = make_closure(&mut m, mh_bb, noop_fn, 0);
    emit_void(
        &mut m,
        mh_bb,
        Op::StorePropDyn {
            object: mh_p[3],
            key: mh_p[4],
            value: mh_clos,
        },
    );
    emit_void(&mut m, mh_bb, Op::Return { value: None });

    // Factory 1: defines and constructs `new SealedItem()` and returns it; caller keeps it non-escaped.
    let (make_sealed, ms_bb, _) = add_fn(&mut m, "makeSealed", FunctionKind::Function, 0);
    let ms_cls = define_class(
        &mut m,
        ms_bb,
        sealed_ctor,
        None,
        &[("run", sealed_run, FunctionKind::Function, false)],
    );
    let (_, ms_inst) = emit_call(&mut m, ms_bb, ms_cls, None, vec![], CallKind::New);
    emit_void(
        &mut m,
        ms_bb,
        Op::Return {
            value: Some(ms_inst),
        },
    );

    // Factory 2: defines and constructs `new LocalItem()`, calls `.run()` locally, and returns
    // `undefined` (NOT `rv`), while caller escapes the returned `undefined` to an external sink.
    let (make_local, ml_bb, _) = add_fn(&mut m, "makeLocalOnly", FunctionKind::Function, 0);
    let ml_cls = define_class(
        &mut m,
        ml_bb,
        local_ctor,
        None,
        &[("run", local_run, FunctionKind::Function, false)],
    );
    let (_, ml_inst) = emit_call(&mut m, ml_bb, ml_cls, None, vec![], CallKind::New);
    let ml_run_cal = load_prop(&mut m, ml_bb, ml_inst, "run");
    let (local_run_call, _) = emit_call(
        &mut m,
        ml_bb,
        ml_run_cal,
        Some(ml_inst),
        vec![],
        CallKind::Dynamic,
    );
    let ml_undef = load_undef(&mut m, ml_bb);
    emit_void(
        &mut m,
        ml_bb,
        Op::Return {
            value: Some(ml_undef),
        },
    );

    // Consumer of `SealedItem` called via a resolved direct closure edge from `driver_fn`.
    let (consume_sealed, cs_bb, cs_p) = add_fn(&mut m, "consumeSealed", FunctionKind::Function, 1);
    let sealed_run_cal = load_prop(&mut m, cs_bb, cs_p[3], "run");
    let (sealed_run_call, _) = emit_call(
        &mut m,
        cs_bb,
        sealed_run_cal,
        Some(cs_p[3]),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(&mut m, cs_bb, Op::Return { value: None });

    // Factory 3: defines and constructs `new LoopEscapedItem()`, calls `.run()`, and returns it;
    // caller threads the result through `Op::Mov` + cyclic back-edge `Op::Phi` to `extSink`.
    let (make_esc, me_bb, _) = add_fn(&mut m, "makeLoopEscaped", FunctionKind::Function, 0);
    let me_cls = define_class(
        &mut m,
        me_bb,
        esc_ctor,
        None,
        &[("run", esc_run, FunctionKind::Function, false)],
    );
    let (_, me_inst) = emit_call(&mut m, me_bb, me_cls, None, vec![], CallKind::New);
    let esc_run_cal = load_prop(&mut m, me_bb, me_inst, "run");
    let (esc_run_call, _) = emit_call(
        &mut m,
        me_bb,
        esc_run_cal,
        Some(me_inst),
        vec![],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        me_bb,
        Op::Return {
            value: Some(me_inst),
        },
    );

    // Clean caller `driver_fn` (not in `inst_mutator_funcs` and zero shared non-primitive stores)
    // so `caller_escapes_call_result` + `caller_uses_cache` decide whether returned instances escape.
    let (driver_fn, entry_bb, _) = add_fn(&mut m, "driver", FunctionKind::Function, 0);
    let hdr_bb = add_block(&mut m, driver_fn);
    let latch_bb = add_block(&mut m, driver_fn);
    let exit_bb = add_block(&mut m, driver_fn);

    let ms_clos = make_closure(&mut m, entry_bb, make_sealed, 0);
    let (ms_call_iid, sealed_obj) =
        emit_call(&mut m, entry_bb, ms_clos, None, vec![], CallKind::Direct);
    let console_obj = try_global(&mut m, entry_bb, "console");
    let console_log = load_prop(&mut m, entry_bb, console_obj, "log");
    let _ = emit_call(
        &mut m,
        entry_bb,
        console_log,
        Some(console_obj),
        vec![sealed_obj],
        CallKind::Dynamic,
    );
    let json_obj = try_global(&mut m, entry_bb, "JSON");
    let json_stringify = load_prop(&mut m, entry_bb, json_obj, "stringify");
    let _ = emit_call(
        &mut m,
        entry_bb,
        json_stringify,
        Some(json_obj),
        vec![sealed_obj],
        CallKind::Dynamic,
    );
    let cs_clos = make_closure(&mut m, entry_bb, consume_sealed, 1);
    let _ = emit_call(
        &mut m,
        entry_bb,
        cs_clos,
        None,
        vec![sealed_obj],
        CallKind::Direct,
    );

    // Pad `driver_fn` into a large caller so `caller_uses_cache` indexes a non-trivial body once
    // and reuses the cached def-use map across all call-result escape queries on `driver_fn`.
    let mut pad_v = load_undef(&mut m, entry_bb);
    for _ in 0..64 {
        pad_v = emit(&mut m, entry_bb, Op::Mov { src: pad_v });
    }
    let (_, unused_sealed_obj) =
        emit_call(&mut m, entry_bb, ms_clos, None, vec![], CallKind::Direct);
    let _ = (pad_v, unused_sealed_obj);

    let ext_sink = try_global(&mut m, entry_bb, "extSink");
    let ml_clos = make_closure(&mut m, entry_bb, make_local, 0);
    let (ml_call_iid, ml_ret) =
        emit_call(&mut m, entry_bb, ml_clos, None, vec![], CallKind::Direct);
    let _ = emit_call(
        &mut m,
        entry_bb,
        ext_sink,
        None,
        vec![ml_ret],
        CallKind::Dynamic,
    );

    let init_undef = load_undef(&mut m, entry_bb);
    let me_clos = make_closure(&mut m, entry_bb, make_esc, 0);
    let loop_cond = try_global(&mut m, entry_bb, "loopCond");
    emit_void(&mut m, entry_bb, Op::Branch { dest: hdr_bb });
    link(&mut m, entry_bb, hdr_bb);

    // `hdr_bb` precedes `latch_bb` in `driver_fn.blocks`: cyclic back-edge `Phi`.
    let entry_edge = erek_ir::Edge {
        from: entry_bb,
        kind: erek_ir::EdgeKind::Normal,
    };
    let latch_edge = erek_ir::Edge {
        from: latch_bb,
        kind: erek_ir::EdgeKind::Normal,
    };
    let phi_v = emit(
        &mut m,
        hdr_bb,
        Op::Phi {
            entries: vec![erek_ir::PhiInput::new(entry_edge, init_undef)],
        },
    );
    let phi_iid = def_inst(&m, phi_v);
    let _ = emit_call(
        &mut m,
        hdr_bb,
        ext_sink,
        None,
        vec![phi_v],
        CallKind::Dynamic,
    );
    emit_void(
        &mut m,
        hdr_bb,
        Op::CondBranch {
            cond: loop_cond,
            true_dest: latch_bb,
            false_dest: exit_bb,
        },
    );
    link(&mut m, hdr_bb, latch_bb);
    link(&mut m, hdr_bb, exit_bb);

    let (me_call_iid, esc_obj) =
        emit_call(&mut m, latch_bb, me_clos, None, vec![], CallKind::Direct);
    let esc_mov = emit(&mut m, latch_bb, Op::Mov { src: esc_obj });
    emit_void(&mut m, latch_bb, Op::Branch { dest: hdr_bb });
    link(&mut m, latch_bb, hdr_bb);
    m.inst_mut(phi_iid).unwrap().op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::new(entry_edge, init_undef),
            erek_ir::PhiInput::new(latch_edge, esc_mov),
        ],
    };
    emit_void(&mut m, exit_bb, Op::Return { value: None });

    let (_, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);

    let mut_clos = make_closure(&mut m, main_bb, mut_helper, 2);
    let ext_target = try_global(&mut m, main_bb, "extTarget");
    let ext_key = try_global(&mut m, main_bb, "extKey");
    let _ = emit_call(
        &mut m,
        main_bb,
        mut_clos,
        None,
        vec![ext_target, ext_key],
        CallKind::Direct,
    );
    let driver_clos = make_closure(&mut m, main_bb, driver_fn, 0);
    let _ = emit_call(&mut m, main_bb, driver_clos, None, vec![], CallKind::Direct);
    emit_void(&mut m, main_bb, Op::Return { value: None });

    let links = ModuleLinkTable::build(&m);
    let base_cg = CallGraph::build_with_links(&m, &links);

    // Direct white-box verification of `caller_escapes_call_result` + lazy `CallerUsesMap` reuse.
    let reactive = ReactiveModelIndex::from_es_accessors(&m);
    let static_lex_env = StaticLexEnvIndex::build(&m, &links);
    let empty_syms = std::collections::HashSet::new();
    let empty_sites = std::collections::HashSet::new();
    let empty_unmod = crate::dataflow::FuncBitSet::new(m.functions.len());
    let empty_nonprim = vec![false; m.functions.len()];
    let empty_param_flow = super::param_flow::FuncParamFlowSummaries::empty(m.functions.len());
    let esc_env = super::reactive_sealing::CallerEscapeEnv {
        module: &m,
        links: &links,
        static_lex_env: &static_lex_env,
        unsealed_lex_env_sites: &empty_sites,
        pta_active: false,
        reactive: &reactive,
        callgraph: &base_cg,
        global_written_syms: &empty_syms,
        shadowed_clean_builtin_props: &empty_syms,
        has_dyn_global_store: false,
        may_have_open_inherited_setter: false,
        has_pta_unmodeled_proto_or_global_mut: false,
        has_pta_unmodeled_hazard: false,
        inst_mutator_funcs: &empty_unmod,
        func_writes_shared_nonprim: &empty_nonprim,
        func_has_pta_unmodeled_mut: &empty_unmod,
        param_flow: &empty_param_flow,
    };
    let mod_uses = erek_ir::usedef::ModuleUses::build(&m);
    assert!(
        !super::reactive_sealing::caller_escapes_call_result(
            &esc_env,
            driver_fn,
            ms_call_iid,
            &mod_uses,
        )
        .escapes
    );
    assert!(
        super::reactive_sealing::caller_escapes_call_result(
            &esc_env,
            driver_fn,
            me_call_iid,
            &mod_uses,
        )
        .escapes
    );
    assert!(
        super::reactive_sealing::caller_escapes_call_result(
            &esc_env,
            driver_fn,
            ml_call_iid,
            &mod_uses,
        )
        .escapes
    );

    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &NoAliasOracle, None);

    assert!(closed.is_call_closed(sealed_run_call));
    assert_eq!(
        closed.resolved_callees(sealed_run_call),
        Some([sealed_run].as_slice())
    );
    assert!(closed.is_call_closed(local_run_call));
    assert_eq!(
        closed.resolved_callees(local_run_call),
        Some([local_run].as_slice())
    );
    assert!(!closed.is_call_closed(esc_run_call));
    let ref_cg = CallGraph::refine_with_closed_dispatch(&m, &links, &base_cg, &closed);
    assert!(ref_cg.edge_at(sealed_run_call).unwrap().resolution_complete);
    assert!(ref_cg.edge_at(local_run_call).unwrap().resolution_complete);
    assert!(!ref_cg.edge_at(esc_run_call).unwrap().resolution_complete);
}

#[test]
fn singleton_owner_sticky_conflict_and_unique_home_owner_combinatorics() {
    use super::harvest::{SingletonOwner, unique_home_owner, unique_inst_or_ctor_class};

    // 1. `A -> A` stays `Unique(A)`.
    let mut same = SingletonOwner::Unset;
    assert!(!same.is_any());
    assert!(!same.is_conflict());
    assert_eq!(same.unique(), None);
    same.record(7u32);
    assert_eq!(same, SingletonOwner::Unique(7));
    assert!(same.is_any());
    assert!(!same.is_conflict());
    assert_eq!(same.unique(), Some(7));
    same.record(7u32);
    assert_eq!(same, SingletonOwner::Unique(7));
    assert_eq!(same.unique(), Some(7));

    // 2. `A -> B -> B` and `A -> B -> A` remain sticky `Conflict`.
    let mut abb = SingletonOwner::Unset;
    abb.record((1u32, false));
    abb.record((2u32, false));
    assert_eq!(abb, SingletonOwner::Conflict);
    assert!(abb.is_conflict());
    assert!(abb.is_any());
    assert_eq!(abb.unique(), None);
    abb.record((2u32, false));
    assert_eq!(abb, SingletonOwner::Conflict);
    assert_eq!(abb.unique(), None);
    abb.record((1u32, false));
    assert_eq!(abb, SingletonOwner::Conflict);
    assert_eq!(abb.unique(), None);

    // 3. `unique_home_owner` / `unique_inst_or_ctor_class` combinatorics across
    //    `Unset`, `Unique`, `Conflict`, same-class static vs ctor, and cross-class conflicts.
    let ctors = [
        SingletonOwner::Unset,     // 0: neither
        SingletonOwner::Unique(3), // 1: ctor only
        SingletonOwner::Unset,     // 2: inst method only
        SingletonOwner::Unset,     // 3: static method only
        SingletonOwner::Unique(3), // 4: matching ctor + inst method on same class
        SingletonOwner::Unique(3), // 5: conflicting ctor + static method on same class
        SingletonOwner::Unique(3), // 6: conflicting ctor + inst method on different class
        SingletonOwner::Conflict,  // 7: conflicted ctor + valid inst method
        SingletonOwner::Unique(3), // 8: valid ctor + conflicted method
    ];
    let methods = [
        SingletonOwner::Unset,
        SingletonOwner::Unset,
        SingletonOwner::Unique((3, false)),
        SingletonOwner::Unique((3, true)),
        SingletonOwner::Unique((3, false)),
        SingletonOwner::Unique((3, true)),
        SingletonOwner::Unique((4, false)),
        SingletonOwner::Unique((3, false)),
        SingletonOwner::Conflict,
    ];

    assert_eq!(unique_home_owner(&ctors, &methods, 0), None);
    assert_eq!(unique_inst_or_ctor_class(&ctors, &methods, 0), None);

    assert_eq!(unique_home_owner(&ctors, &methods, 1), Some((3, false)));
    assert_eq!(unique_inst_or_ctor_class(&ctors, &methods, 1), Some(3));

    assert_eq!(unique_home_owner(&ctors, &methods, 2), Some((3, false)));
    assert_eq!(unique_inst_or_ctor_class(&ctors, &methods, 2), Some(3));

    assert_eq!(unique_home_owner(&ctors, &methods, 3), Some((3, true)));
    assert_eq!(unique_inst_or_ctor_class(&ctors, &methods, 3), None);

    assert_eq!(unique_home_owner(&ctors, &methods, 4), Some((3, false)));
    assert_eq!(unique_inst_or_ctor_class(&ctors, &methods, 4), Some(3));

    for conflicted_fi in [5, 6, 7, 8, 99] {
        assert_eq!(
            unique_home_owner(&ctors, &methods, conflicted_fi),
            None,
            "fi={conflicted_fi} must not resolve to a unique home owner"
        );
        assert_eq!(
            unique_inst_or_ctor_class(&ctors, &methods, conflicted_fi),
            None,
            "fi={conflicted_fi} must not resolve to a unique inst/ctor class"
        );
    }
}

#[test]
fn may_reach_unclean_fresh_alloc_val_and_must_be_user_cls_walk_nested_mov_and_phi() {
    use super::reactive_sealing::{
        FuncUsesView, may_reach_unclean_fresh_alloc_val, must_be_obj_lit_val, must_be_user_cls_val,
    };

    let mut m = Module::new();
    let d_sym = m.sym.intern("Ltest;");
    let n_sym = m.sym.intern("test");
    m.classes.push(erek_ir::ClassData::new(d_sym, n_sym));
    let s_x = intern(&mut m, "x");
    let (setter_fn, setter_bb, _) = add_fn(&mut m, "set_x", FunctionKind::Setter, 1);
    emit_void(&mut m, setter_bb, Op::Return { value: None });
    let (ctor_a, ctor_a_bb, ctor_a_p) = add_fn(&mut m, "ClsA", FunctionKind::Function, 0);
    emit_void(
        &mut m,
        ctor_a_bb,
        Op::Return {
            value: Some(ctor_a_p[2]),
        },
    );
    let (ctor_b, ctor_b_bb, ctor_b_p) = add_fn(&mut m, "ClsB", FunctionKind::Function, 0);
    emit_void(
        &mut m,
        ctor_b_bb,
        Op::Return {
            value: Some(ctor_b_p[2]),
        },
    );

    let (drv_fn, b_entry, drv_p) = add_fn(&mut m, "driver", FunctionKind::Function, 3);
    let cond1 = drv_p[3];
    let cond2 = drv_p[4];
    let open_param = drv_p[5];

    let b_left = add_block(&mut m, drv_fn);
    let b_right = add_block(&mut m, drv_fn);
    let b_r_clean = add_block(&mut m, drv_fn);
    let b_r_unclean = add_block(&mut m, drv_fn);
    let b_r_join = add_block(&mut m, drv_fn);
    let b_top_join = add_block(&mut m, drv_fn);
    let b_loop = add_block(&mut m, drv_fn);
    let b_cycle = add_block(&mut m, drv_fn);
    let b_exit = add_block(&mut m, drv_fn);

    let cls_a = define_class(&mut m, b_entry, ctor_a, None, &[]);
    let cls_b = define_class(&mut m, b_entry, ctor_b, None, &[]);
    emit_void(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: cond1,
            true_dest: b_left,
            false_dest: b_right,
        },
    );
    link(&mut m, b_entry, b_left);
    link(&mut m, b_entry, b_right);

    let clean_a = alloc_object(&mut m, b_left);
    let mov_clean_a = emit(&mut m, b_left, Op::Mov { src: clean_a });
    let mov_cls_a = emit(&mut m, b_left, Op::Mov { src: cls_a });
    emit_void(&mut m, b_left, Op::Branch { dest: b_top_join });
    link(&mut m, b_left, b_top_join);

    emit_void(
        &mut m,
        b_right,
        Op::CondBranch {
            cond: cond2,
            true_dest: b_r_clean,
            false_dest: b_r_unclean,
        },
    );
    link(&mut m, b_right, b_r_clean);
    link(&mut m, b_right, b_r_unclean);

    let clean_b = alloc_object(&mut m, b_r_clean);
    emit_void(&mut m, b_r_clean, Op::Branch { dest: b_r_join });
    link(&mut m, b_r_clean, b_r_join);

    let unclean_setter_obj = alloc_object(&mut m, b_r_unclean);
    let setter_clos = make_closure(&mut m, b_r_unclean, setter_fn, 1);
    let _ = emit(
        &mut m,
        b_r_unclean,
        Op::DefineMethod {
            object: unclean_setter_obj,
            name: s_x,
            func: setter_clos,
            length: 1,
        },
    );
    emit_void(&mut m, b_r_unclean, Op::Branch { dest: b_r_join });
    link(&mut m, b_r_unclean, b_r_join);

    let inner_phi_unclean = emit(
        &mut m,
        b_r_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_r_clean, clean_b),
                erek_ir::PhiInput::normal(b_r_unclean, unclean_setter_obj),
            ],
        },
    );
    let clean_c = alloc_object(&mut m, b_r_join);
    emit_void(&mut m, b_r_join, Op::Branch { dest: b_top_join });
    link(&mut m, b_r_join, b_top_join);

    let outer_phi_unclean = emit(
        &mut m,
        b_top_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_left, mov_clean_a),
                erek_ir::PhiInput::normal(b_r_join, inner_phi_unclean),
            ],
        },
    );
    let outer_phi_clean = emit(
        &mut m,
        b_top_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_left, mov_clean_a),
                erek_ir::PhiInput::normal(b_r_join, clean_c),
            ],
        },
    );
    let cls_phi_both = emit(
        &mut m,
        b_top_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_left, mov_cls_a),
                erek_ir::PhiInput::normal(b_r_join, cls_b),
            ],
        },
    );
    let cls_phi_mixed = emit(
        &mut m,
        b_top_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_left, mov_cls_a),
                erek_ir::PhiInput::normal(b_r_join, open_param),
            ],
        },
    );
    let val_v = load_undef(&mut m, b_top_join);
    emit_void(
        &mut m,
        b_top_join,
        Op::StoreProp {
            object: outer_phi_unclean,
            name: s_x,
            value: val_v,
        },
    );
    let store_iid = *m.block(b_top_join).unwrap().insts.last().unwrap();
    emit_void(&mut m, b_top_join, Op::Branch { dest: b_loop });
    link(&mut m, b_top_join, b_loop);

    let phi_loop_cls = emit(&mut m, b_loop, Op::Phi { entries: vec![] });
    let phi_loop_cls_iid = def_inst(&m, phi_loop_cls);
    let phi_loop_open = emit(&mut m, b_loop, Op::Phi { entries: vec![] });
    let phi_loop_open_iid = def_inst(&m, phi_loop_open);
    let phi_loop_lit = emit(&mut m, b_loop, Op::Phi { entries: vec![] });
    let phi_loop_lit_iid = def_inst(&m, phi_loop_lit);
    emit_void(
        &mut m,
        b_loop,
        Op::CondBranch {
            cond: cond1,
            true_dest: b_loop,
            false_dest: b_exit,
        },
    );
    link(&mut m, b_loop, b_loop);
    link(&mut m, b_loop, b_exit);
    m.inst_mut(phi_loop_cls_iid).unwrap().op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::normal(b_top_join, cls_a),
            erek_ir::PhiInput::normal(b_loop, phi_loop_cls),
        ],
    };
    m.inst_mut(phi_loop_open_iid).unwrap().op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::normal(b_top_join, open_param),
            erek_ir::PhiInput::normal(b_loop, phi_loop_open),
        ],
    };
    m.inst_mut(phi_loop_lit_iid).unwrap().op = Op::Phi {
        entries: vec![
            erek_ir::PhiInput::normal(b_top_join, outer_phi_clean),
            erek_ir::PhiInput::normal(b_loop, phi_loop_lit),
        ],
    };

    let self_phi = emit(&mut m, b_cycle, Op::Phi { entries: vec![] });
    let self_phi_iid = def_inst(&m, self_phi);
    emit_void(&mut m, b_cycle, Op::Branch { dest: b_cycle });
    link(&mut m, b_cycle, b_cycle);
    m.inst_mut(self_phi_iid).unwrap().op = Op::Phi {
        entries: vec![erek_ir::PhiInput::normal(b_cycle, self_phi)],
    };

    emit_void(&mut m, b_exit, Op::Return { value: None });

    let rep = erek_ir::verify::verify_module(&m);
    assert!(rep.is_ok(), "unit test IR must pass verifier: {rep:?}");

    let mod_uses = erek_ir::usedef::ModuleUses::build(&m);
    let uses_of = FuncUsesView::new(&mod_uses, drv_fn);

    assert!(
        may_reach_unclean_fresh_alloc_val(&m, &uses_of, outer_phi_unclean, store_iid),
        "Phi(Mov(cleanA), Phi(cleanB, uncleanSetterObj)) must reach uncleanSetterObj"
    );
    assert!(
        !may_reach_unclean_fresh_alloc_val(&m, &uses_of, outer_phi_clean, store_iid),
        "Phi(Mov(cleanA), cleanC) must not report an unclean fresh allocation"
    );

    assert!(must_be_user_cls_val(&m, cls_a));
    assert!(must_be_user_cls_val(&m, cls_phi_both));
    assert!(
        must_be_user_cls_val(&m, phi_loop_cls),
        "reachable grounded Phi(cls_a, phi_loop_cls) loop must be accepted as MUST-class"
    );
    assert!(
        !must_be_user_cls_val(&m, phi_loop_open),
        "reachable open Phi(open_param, phi_loop_open) loop must not be accepted as MUST-class"
    );
    assert!(
        !must_be_user_cls_val(&m, cls_phi_mixed),
        "Phi(DefineClass, openParam) is only MAY-class, never MUST-class"
    );
    assert!(
        !must_be_user_cls_val(&m, self_phi),
        "ungrounded self-referential Phi cycle must not be accepted as MUST-class"
    );
    assert!(must_be_obj_lit_val(&m, phi_loop_lit));
    assert!(!must_be_obj_lit_val(&m, self_phi));
}

#[test]
fn multi_hundred_class_reactive_named_store_cascade_and_all_props_buckets_converge() {
    const N_CLASSES: usize = 256;
    const CASCADE_END: usize = 128;
    const ALL_PROPS_END: usize = 160;

    for with_unsealed_mutator in [false, true] {
        let mut m = mk_module();
        let base_view_sym = m.sym.intern("BaseView");
        let obs_sym = m.sym.intern("CellBox");
        let escaped_root_sym = m.sym.intern("__escaped_root__");
        let escaped_spread_sym = m.sym.intern("__escaped_spread__");
        let escaped_prop_sym = m.sym.intern("__escaped_prop__");

        let mut target_fns = Vec::with_capacity(N_CLASSES);
        let mut ctors = Vec::with_capacity(N_CLASSES);
        let mut getters = Vec::with_capacity(N_CLASSES);
        let mut renders = Vec::with_capacity(N_CLASSES);
        let mut wrapper_meta = Vec::with_capacity(N_CLASSES);
        let mut render_calls = Vec::with_capacity(N_CLASSES);

        for i in 0..N_CLASSES {
            let (tfn, t_bb, _) =
                add_fn(&mut m, &format!("fnTarget_{i}"), FunctionKind::Function, 0);
            emit_void(&mut m, t_bb, Op::Return { value: None });
            target_fns.push(tfn);

            let (ctor, c_bb, c_p) = add_fn(
                &mut m,
                &format!("CascadeView_{i}"),
                FunctionKind::Constructor,
                2,
            );
            let c_self = emit(&mut m, c_bb, Op::LoadFunction);
            let (_, this_v) = emit_call(
                &mut m,
                c_bb,
                c_self,
                None,
                vec![c_p[3], c_p[4]],
                CallKind::Super,
            );
            let obs_ctor = emit(
                &mut m,
                c_bb,
                Op::TryGetGlobal {
                    name: obs_sym,
                    default: None,
                },
            );
            let fn_ref = load_method_ref(&mut m, c_bb, tfn);
            let prop_str = load_string(&mut m, c_bb, "val");
            let (w_iid, w_val) = emit_call(
                &mut m,
                c_bb,
                obs_ctor,
                None,
                vec![fn_ref, this_v, prop_str],
                CallKind::New,
            );
            store_prop(&mut m, c_bb, this_v, "__val", w_val);
            emit_void(
                &mut m,
                c_bb,
                Op::Return {
                    value: Some(this_v),
                },
            );
            ctors.push(ctor);
            wrapper_meta.push((w_iid, ctor, fn_ref));

            let (g_fn, g_bb, g_p) =
                add_fn(&mut m, &format!("get_val_{i}"), FunctionKind::Getter, 0);
            let b_w = load_prop(&mut m, g_bb, g_p[2], "__val");
            let b_get = load_prop(&mut m, g_bb, b_w, "get");
            let (_, b_res) = emit_call(&mut m, g_bb, b_get, Some(b_w), vec![], CallKind::Dynamic);
            emit_void(&mut m, g_bb, Op::Return { value: Some(b_res) });
            getters.push(g_fn);

            let (r_fn, r_bb, r_p) = add_fn(
                &mut m,
                &format!("initialRender_{i}"),
                FunctionKind::Function,
                0,
            );
            let fn_val = load_prop(&mut m, r_bb, r_p[2], "val");
            let (rcall, _) = emit_call(&mut m, r_bb, fn_val, None, vec![], CallKind::Dynamic);
            emit_void(&mut m, r_bb, Op::Return { value: None });
            renders.push(r_fn);
            render_calls.push(rcall);
        }

        if with_unsealed_mutator {
            let (_, mut_bb, mut_p) = add_fn(&mut m, "protoMutator", FunctionKind::Function, 2);
            store_prop(&mut m, mut_bb, mut_p[3], "__proto__", mut_p[4]);
            emit_void(&mut m, mut_bb, Op::Return { value: None });
        }

        let (_, main_bb, _) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
        let vp_global = emit(
            &mut m,
            main_bb,
            Op::TryGetGlobal {
                name: base_view_sym,
                default: None,
            },
        );
        let undef_v = load_undef(&mut m, main_bb);
        let mut cls_sites = Vec::with_capacity(N_CLASSES);
        let mut insts = Vec::with_capacity(N_CLASSES);

        for i in 0..N_CLASSES {
            let cls_v = define_class(
                &mut m,
                main_bb,
                ctors[i],
                Some(vp_global),
                &[
                    ("val", getters[i], FunctionKind::Getter, false),
                    ("initialRender", renders[i], FunctionKind::Function, false),
                ],
            );
            cls_sites.push(def_inst(&m, cls_v));
            let empty_o = alloc_object(&mut m, main_bb);
            let (_, inst_v) = emit_call(
                &mut m,
                main_bb,
                cls_v,
                None,
                vec![undef_v, empty_o],
                CallKind::New,
            );
            let ir_cal = load_prop(&mut m, main_bb, inst_v, "initialRender");
            let _ = emit_call(
                &mut m,
                main_bb,
                ir_cal,
                Some(inst_v),
                vec![],
                CallKind::Dynamic,
            );
            insts.push(inst_v);
        }

        for i in 0..(CASCADE_END - 1) {
            store_prop(&mut m, main_bb, insts[i], "peer", insts[i + 1]);
        }
        for i in ALL_PROPS_END..(N_CLASSES - 1) {
            store_prop(&mut m, main_bb, insts[i], "peer", insts[i + 1]);
        }
        emit_void(
            &mut m,
            main_bb,
            Op::StoreGlobal {
                name: escaped_root_sym,
                value: insts[0],
            },
        );
        for &inst_v in &insts[CASCADE_END..ALL_PROPS_END] {
            let spread_dst = alloc_object(&mut m, main_bb);
            emit_void(
                &mut m,
                main_bb,
                Op::CopyDataProps {
                    dst: spread_dst,
                    src: inst_v,
                },
            );
            emit_void(
                &mut m,
                main_bb,
                Op::StoreGlobal {
                    name: escaped_spread_sym,
                    value: spread_dst,
                },
            );
            let leaked_p = load_prop(&mut m, main_bb, inst_v, "__val");
            emit_void(
                &mut m,
                main_bb,
                Op::StoreGlobal {
                    name: escaped_prop_sym,
                    value: leaked_p,
                },
            );
        }
        emit_void(&mut m, main_bb, Op::Return { value: None });

        let links = ModuleLinkTable::build(&m);
        let mut reactive = new_reactive_for(&m, &links, &BTreeMap::new());
        reactive.reactive_view_classes.extend(cls_sites);
        for (w_iid, ctor, fn_ref) in wrapper_meta {
            reactive.wrapper_calls.insert(
                w_iid,
                WrapperCallSite {
                    func: ctor,
                    kind: ReactiveWrapperKind::ObservedLocal,
                    init_arg: Some(fn_ref),
                    channel_domain: None,
                    channel_key_val: None,
                    channel_key: None,
                    channel_two_way: false,
                },
            );
        }
        let base_cg = CallGraph::build_with_reactive(&m, &links, &reactive);
        let closed = ClosedDispatchIndex::build_default_with_reactive(
            &m,
            &links,
            &reactive,
            &base_cg,
            &NoAliasOracle,
            None,
        );
        assert!(closed.status().is_converged());

        for (i, &rcall) in render_calls.iter().enumerate().take(ALL_PROPS_END) {
            assert!(
                !closed.is_call_closed(rcall),
                "escaped cascade/AllProps class {i} (unsealed_mut={with_unsealed_mutator}) must unseal wrapper"
            );
        }
        if !with_unsealed_mutator {
            for i in ALL_PROPS_END..N_CLASSES {
                assert!(
                    closed.is_call_closed(render_calls[i]),
                    "isolated sealed island class {i} must stay closed"
                );
                assert_eq!(
                    closed.resolved_callees(render_calls[i]),
                    Some(&[target_fns[i]][..]),
                );
            }
        }
    }
}
