//! Unit tests for Task 1 — receiver-class `this` filtering on polymorphic
//! instance method calls under `0-CFA` (`PackedCtx::COLLAPSED`).

use super::*;
use crate::lifecycle::{
    EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarnessConfig, LifecycleHookCall,
    SharedPreambleInit,
};
use erek_ir::DefineClassData;
use erek_ir::function::{Block, FunctionData, Value};
use erek_ir::module::{ClassData, EsModule, FunctionKind};
use erek_ir::op::SuperKey;
use erek_ir::ty::Ty;

fn make_esm_module() -> (Module, ClassId) {
    let mut m = Module::new();
    let d = m.sym.intern("Lapp/entry/ets/pages/DataSources;");
    let n = m.sym.intern("app/entry/ets/pages/DataSources");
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

fn build_class_members_const(m: &mut Module, methods: &[(Sym, FuncId)]) -> erek_ir::ConstId {
    let mut items = Vec::with_capacity(methods.len() * 2 + 1);
    for &(sym, fid) in methods {
        items.push(m.consts.intern(Const::String(sym)));
        items.push(m.consts.intern(Const::method_ref(fid)));
    }
    items.push(m.consts.intern(Const::number(methods.len() as f64)));
    m.consts.push_array(items)
}

fn emit_derived_ctor(m: &mut Module, cid: ClassId, name: &str) -> FuncId {
    let (ctor, bb, _p) = add_cls_fn(m, cid, name, FunctionKind::Constructor, 0);
    let self_fn = emit(m, bb, Op::LoadFunction);
    let sup_res = emit(
        m,
        bb,
        Op::Call {
            callee: self_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
    );
    emit_void(
        m,
        bb,
        Op::Return {
            value: Some(sup_res),
        },
    );
    ctor
}

#[test]
fn abs_data_source_0cfa_polymorphic_this_load_data_isolates_concrete_subclasses() {
    let (mut m, cid) = make_esm_module();
    let s_base_view = m.sym.intern("BaseView");
    let s_on_active = m.sym.intern("onActive");
    let s_load_data = m.sym.intern("loadData");
    let s_escape = m.sym.intern("externalSink");
    let c_undef = m.consts.intern(Const::Undefined);
    let empty_members = build_class_members_const(&mut m, &[]);

    // Anchor component so `EntryPlan` activates whole-app harness mode.
    let (anchor_ctor, anchor_b, anchor_p) =
        add_cls_fn(&mut m, cid, "AnchorPage", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        anchor_b,
        Op::Return {
            value: Some(anchor_p[2]),
        },
    );

    // `class AbsDataSource { onActive() { this.loadData(); } loadData() {} }`
    let (abs_ctor, abs_cb, abs_cp) =
        add_cls_fn(&mut m, cid, "AbsDataSource", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        abs_cb,
        Op::Return {
            value: Some(abs_cp[2]),
        },
    );

    let (abs_on_active, on_act_b, on_act_p) = add_cls_fn(
        &mut m,
        cid,
        "AbsDataSource#onActive",
        FunctionKind::Function,
        0,
    );
    let base_this = on_act_p[2];
    let ld_fn = emit(
        &mut m,
        on_act_b,
        Op::LoadProp {
            object: base_this,
            name: s_load_data,
        },
    );
    let on_act_call_iid = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        on_act_b,
        Op::Call {
            callee: ld_fn,
            this: Some(base_this),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, on_act_b, Op::Return { value: None });

    let (abs_load, abs_ld_b, abs_ld_p) = add_cls_fn(
        &mut m,
        cid,
        "AbsDataSource#loadData",
        FunctionKind::Function,
        0,
    );
    let abs_ld_this = abs_ld_p[2];
    emit_void(&mut m, abs_ld_b, Op::Return { value: None });

    // Three concrete subclasses overriding `loadData()`, plus a fourth grandchild
    // `CityAlbumsDataSource extends AlbumSetDataSource` inheriting `AlbumSetDataSource#loadData`,
    // where `PortraitAlbumDataSource#loadData` also calls `super.loadData()`.
    let album_ctor = emit_derived_ctor(&mut m, cid, "AlbumSetDataSource");
    let (album_load, album_ld_b, album_ld_p) = add_cls_fn(
        &mut m,
        cid,
        "AlbumSetDataSource#loadData",
        FunctionKind::Function,
        0,
    );
    let album_ld_this = album_ld_p[2];
    emit_void(&mut m, album_ld_b, Op::Return { value: None });

    let city_ctor = emit_derived_ctor(&mut m, cid, "CityAlbumsDataSource");

    let media_ctor = emit_derived_ctor(&mut m, cid, "MediaDataSource");
    let (media_load, media_ld_b, media_ld_p) = add_cls_fn(
        &mut m,
        cid,
        "MediaDataSource#loadData",
        FunctionKind::Function,
        0,
    );
    let media_ld_this = media_ld_p[2];
    emit_void(&mut m, media_ld_b, Op::Return { value: None });

    let portrait_ctor = emit_derived_ctor(&mut m, cid, "PortraitAlbumDataSource");
    let (portrait_load, portrait_ld_b, portrait_ld_p) = add_cls_fn(
        &mut m,
        cid,
        "PortraitAlbumDataSource#loadData",
        FunctionKind::Function,
        0,
    );
    let portrait_ld_this = portrait_ld_p[2];
    let sup_ld = emit(
        &mut m,
        portrait_ld_b,
        Op::LoadSuper {
            key: SuperKey::Name(s_load_data),
            this_value: portrait_ld_this,
        },
    );
    let _ = emit(
        &mut m,
        portrait_ld_b,
        Op::Call {
            callee: sup_ld,
            this: Some(portrait_ld_this),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, portrait_ld_b, Op::Return { value: None });

    // `func_main_0`: define hierarchy, instantiate multiple subclasses across > 18
    // `onActive()` call sites so `AbsDataSource#onActive` collapses to `PackedCtx::COLLAPSED`,
    // and escape ONLY one `PortraitAlbumDataSource` instance to host.
    let (main_fid, main_b, _main_p) =
        add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let undef = emit(&mut m, main_b, Op::LoadConst(c_undef));
    let vpu = emit(
        &mut m,
        main_b,
        Op::TryGetGlobal {
            name: s_base_view,
            default: Some(undef),
        },
    );
    let _ = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: anchor_ctor,
            heritage: Some(vpu),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let abs_members = build_class_members_const(
        &mut m,
        &[(s_on_active, abs_on_active), (s_load_data, abs_load)],
    );
    let abs_cls = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: abs_ctor,
            heritage: None,
            members: abs_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let album_members = build_class_members_const(&mut m, &[(s_load_data, album_load)]);
    let album_cls_raw = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: album_ctor,
            heritage: Some(abs_cls),
            members: album_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    // Pass `album_cls` through `ThrowUndefinedIfHoleWithName` + `Mov` to mirror lazy ESM class carriers.
    emit_void(
        &mut m,
        main_b,
        Op::ThrowUndefinedIfHoleWithName {
            name: s_load_data,
            value: album_cls_raw,
        },
    );
    let album_cls = emit(&mut m, main_b, Op::Mov { src: album_cls_raw });

    let city_cls = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: city_ctor,
            heritage: Some(album_cls),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let media_members = build_class_members_const(&mut m, &[(s_load_data, media_load)]);
    let media_cls = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: media_ctor,
            heritage: Some(abs_cls),
            members: media_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let portrait_members = build_class_members_const(&mut m, &[(s_load_data, portrait_load)]);
    let portrait_cls = emit(
        &mut m,
        main_b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: portrait_ctor,
            heritage: Some(abs_cls),
            members: portrait_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let mut album_sites = Vec::new();
    let mut city_sites = Vec::new();
    let mut media_sites = Vec::new();
    let mut portrait_sites = Vec::new();

    // 20 distinct `onActive()` call sites (> 18) across the 4 concrete subclasses.
    for i in 0..20usize {
        let (cls_val, bucket) = match i % 4 {
            0 => (album_cls, &mut album_sites),
            1 => (media_cls, &mut media_sites),
            2 => (portrait_cls, &mut portrait_sites),
            _ => (city_cls, &mut city_sites),
        };
        let new_iid = InstId::new(m.insts.len() as u32);
        let inst = emit(
            &mut m,
            main_b,
            Op::Call {
                callee: cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        bucket.push(new_iid);
        let oa = emit(
            &mut m,
            main_b,
            Op::LoadProp {
                object: inst,
                name: s_on_active,
            },
        );
        let _ = emit(
            &mut m,
            main_b,
            Op::Call {
                callee: oa,
                this: Some(inst),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }

    // Escape one `PortraitAlbumDataSource` instance to host; sibling subclasses
    // (`AlbumSetDataSource#loadData`, `MediaDataSource#loadData`) must NOT become
    // externally invocable!
    let ext_sink = emit(
        &mut m,
        main_b,
        Op::TryGetGlobal {
            name: s_escape,
            default: Some(undef),
        },
    );
    let _escaped_portrait_iid = InstId::new(m.insts.len() as u32);
    let escaped_portrait = emit(
        &mut m,
        main_b,
        Op::Call {
            callee: portrait_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let _ = emit(
        &mut m,
        main_b,
        Op::Call {
            callee: ext_sink,
            this: None,
            args: vec![escaped_portrait],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, main_b, Op::Return { value: None });

    let mut aug = m;
    let hfunc = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![main_fid],
        shared_preamble: Vec::new(),
        pre_intern_syms: Vec::new(),
        components: vec![LifecycleComponentSpec {
            class_id: cid,
            ctor: anchor_ctor,
            ctor_args: vec![
                LifecycleArgSpec::Undefined,
                LifecycleArgSpec::FreshEmptyObject,
            ],
            context_prop: None,
            creation_calls: Vec::new(),
            steady_calls: Vec::new(),
            teardown_calls: Vec::new(),
        }],
        has_classes: true,
    }
    .append(&mut aug)
    .func
    .expect("harness");
    let links = ModuleLinkTable::build_with_harness(&aug, Some(hfunc));
    let base_cg = CallGraph::build_with_links(&aug, &links);
    let cfg = PtaConfig {
        harness_func: Some(hfunc),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(&aug, &links, &base_cg, &cfg, None).into_parts();
    assert!(
        stats.collapsed_0cfa_funcs >= 1,
        "AbsDataSource#onActive (> 18 callers) must collapse to 0-CFA"
    );
    assert!(cg.edge_at(on_act_call_iid).unwrap().resolution_complete);

    let oracle = Rung2AliasOracle::new(&aug, tables, stats);

    // `AlbumSetDataSource#loadData` receives ONLY `AlbumSetDataSource` + `CityAlbumsDataSource`!
    let mut expected_album = album_sites.clone();
    expected_album.extend_from_slice(&city_sites);
    expected_album.sort_unstable();
    let q_album = oracle.query(album_ld_this, on_act_call_iid);
    assert!(!q_album.has_unknown);
    assert_eq!(q_album.sites.iter().collect::<Vec<_>>(), expected_album);

    // `MediaDataSource#loadData` receives ONLY `MediaDataSource` sites!
    let q_media = oracle.query(media_ld_this, on_act_call_iid);
    assert!(!q_media.has_unknown);
    assert_eq!(q_media.sites.iter().collect::<Vec<_>>(), media_sites);

    // `AbsDataSource#loadData` receives `PortraitAlbumDataSource` via `super.loadData()`!
    let q_abs_ld = oracle.query(abs_ld_this, on_act_call_iid);
    assert_eq!(q_abs_ld.sites.iter().collect::<Vec<_>>(), portrait_sites);

    // Escaping `PortraitAlbumDataSource` marks `portrait_load` externally invocable,
    // while `album_load` and `media_load` stay sealed (`!is_func_externally_invocable`)!
    assert!(oracle.is_func_externally_invocable(portrait_load));
    assert!(!oracle.is_func_externally_invocable(album_load));
    assert!(!oracle.is_func_externally_invocable(media_load));
}

#[test]
fn polymorphic_this_filter_stays_sound_on_unknown_monkey_patch_dyn_store_and_custom_ctor() {
    let (mut m, cid) = make_esm_module();
    let s_run = m.sym.intern("run");
    let s_patched = m.sym.intern("patchedMethod");
    let s_dyn_m = m.sym.intern("dynMethod");
    let s_unknown_src = m.sym.intern("unknownReceiver");
    let s_dyn_key = m.sym.intern("dynamicKey");
    let c_undef = m.consts.intern(Const::Undefined);
    let c_empty_obj = m.consts.intern_object([]);

    // Case 1: `Obj::Unknown` receiver reaching `dispatchRun(x)` must propagate `has_unknown` into `SubA#run`'s `this`.
    let (sub_a_ctor, a_cb, a_cp) = add_cls_fn(&mut m, cid, "SubA", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        a_cb,
        Op::Return {
            value: Some(a_cp[2]),
        },
    );
    let (sub_a_run, a_rb, a_rp) = add_cls_fn(&mut m, cid, "SubA#run", FunctionKind::Function, 0);
    let a_run_this = a_rp[2];
    emit_void(&mut m, a_rb, Op::Return { value: None });

    // Case 2: Monkey-patched `instB.patchedMethod = subA_patched` must forward `instB` into `subA_patched`'s `this`.
    let (sub_b_ctor, b_cb, b_cp) = add_cls_fn(&mut m, cid, "SubB", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        b_cb,
        Op::Return {
            value: Some(b_cp[2]),
        },
    );
    let (sub_a_patched, ap_b, ap_p) =
        add_cls_fn(&mut m, cid, "SubA#patchedMethod", FunctionKind::Function, 0);
    let ap_this = ap_p[2];
    emit_void(&mut m, ap_b, Op::Return { value: None });
    let (sub_b_patched, bp_b, _bp_p) =
        add_cls_fn(&mut m, cid, "SubB#patchedMethod", FunctionKind::Function, 0);
    emit_void(&mut m, bp_b, Op::Return { value: None });

    // Case 3: Late dynamic property store `instB2[dynKey] = subADynClosure` re-arms `FilterThis` via `dyn_loads_by_obj`.
    let (sub_a_dyn, ad_b, ad_p) =
        add_cls_fn(&mut m, cid, "SubA#dynMethod", FunctionKind::Function, 0);
    let ad_this = ad_p[2];
    emit_void(&mut m, ad_b, Op::Return { value: None });
    let (sub_b_dyn, bd_b, _bd_p) =
        add_cls_fn(&mut m, cid, "SubB#dynMethod", FunctionKind::Function, 0);
    emit_void(&mut m, bd_b, Op::Return { value: None });

    // Case 4: Custom object-returning constructor `CustomCtor` passes its custom object cleanly.
    let (cust_ctor, cc_b, _cc_p) =
        add_cls_fn(&mut m, cid, "CustomCtor", FunctionKind::Constructor, 0);
    let cust_ret_iid = InstId::new(m.insts.len() as u32);
    let cust_obj = emit(&mut m, cc_b, Op::AllocObject { shape: c_empty_obj });
    let cust_fn_cl = closure_of(&mut m, cc_b, sub_a_run);
    emit_void(
        &mut m,
        cc_b,
        Op::StoreProp {
            object: cust_obj,
            name: s_run,
            value: cust_fn_cl,
        },
    );
    emit_void(
        &mut m,
        cc_b,
        Op::Return {
            value: Some(cust_obj),
        },
    );

    let (entry_fid, eb, _ep) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let _ = entry_fid;
    let undef = emit(&mut m, eb, Op::LoadConst(c_undef));

    let a_members = build_class_members_const(
        &mut m,
        &[
            (s_run, sub_a_run),
            (s_patched, sub_a_patched),
            (s_dyn_m, sub_a_dyn),
        ],
    );
    let cls_a = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_a_ctor,
            heritage: None,
            members: a_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let b_members =
        build_class_members_const(&mut m, &[(s_patched, sub_b_patched), (s_dyn_m, sub_b_dyn)]);
    let cls_b = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: sub_b_ctor,
            heritage: None,
            members: b_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let cust_members = build_class_members_const(&mut m, &[]);
    let cls_cust = emit(
        &mut m,
        eb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: cust_ctor,
            heritage: None,
            members: cust_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );

    let inst_a = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cls_a,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let unk = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_unknown_src,
            default: Some(undef),
        },
    );
    let inst_cust = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cls_cust,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let edge = erek_ir::function::Edge {
        from: eb,
        kind: erek_ir::function::EdgeKind::Normal,
    };
    let poly_recv = emit(
        &mut m,
        eb,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::new(edge, inst_a),
                erek_ir::PhiInput::new(edge, unk),
                erek_ir::PhiInput::new(edge, inst_cust),
            ],
        },
    );
    let fn_v = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: poly_recv,
            name: s_run,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: fn_v,
            this: Some(poly_recv),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Monkey-patch `inst_b1.patchedMethod = closure(sub_a_patched)` and invoke.
    let inst_b1_iid = InstId::new(m.insts.len() as u32);
    let inst_b1 = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cls_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let cl_ap = closure_of(&mut m, eb, sub_a_patched);
    emit_void(
        &mut m,
        eb,
        Op::StoreProp {
            object: inst_b1,
            name: s_patched,
            value: cl_ap,
        },
    );
    let pm_v = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: inst_b1,
            name: s_patched,
        },
    );
    let call_pm = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: pm_v,
            this: Some(inst_b1),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    // Invoke `inst_b2.dynMethod()` FIRST, then store `inst_b2[dynKey] = closure(sub_a_dyn)`
    // AFTER so `FilterThis` must re-arm via `dyn_loads_by_obj`!
    let inst_b2_iid = InstId::new(m.insts.len() as u32);
    let inst_b2 = emit(
        &mut m,
        eb,
        Op::Call {
            callee: cls_b,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let dm_v = emit(
        &mut m,
        eb,
        Op::LoadProp {
            object: inst_b2,
            name: s_dyn_m,
        },
    );
    let _ = emit(
        &mut m,
        eb,
        Op::Call {
            callee: dm_v,
            this: Some(inst_b2),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let dyn_k = emit(
        &mut m,
        eb,
        Op::TryGetGlobal {
            name: s_dyn_key,
            default: Some(undef),
        },
    );
    let cl_ad = closure_of(&mut m, eb, sub_a_dyn);
    emit_void(
        &mut m,
        eb,
        Op::StorePropDyn {
            object: inst_b2,
            key: dyn_k,
            value: cl_ad,
        },
    );
    emit_void(&mut m, eb, Op::Return { value: None });

    let out = run(&m);
    let crate::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = out.into_parts();
    let _ = cg;
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    // 1. `Obj::Unknown` receiver and `CustomCtor` custom object both reach `SubA#run`'s `this`.
    let q_run = oracle.query(a_run_this, call_pm);
    assert!(q_run.has_unknown);
    assert!(q_run.sites.contains(cust_ret_iid));

    // 2. Monkey-patched `inst_b1` reaches `SubA#patchedMethod`'s `this`.
    let q_ap = oracle.query(ap_this, call_pm);
    assert!(q_ap.sites.contains(inst_b1_iid));

    // 3. Late dynamic property write `inst_b2[dynKey] = ...` re-armed `FilterThis` so `inst_b2` reaches `SubA#dynMethod`.
    let q_ad = oracle.query(ad_this, call_pm);
    assert!(q_ad.sites.contains(inst_b2_iid));
}

#[test]
fn many_instance_field_writes_do_not_rearm_filter_this_and_late_named_or_dyn_override_stays_sound()
{
    let (mut m, cid) = make_esm_module();
    let s_disp_work = m.sym.intern("dispatchWork");
    let s_disp_patched = m.sym.intern("dispatchPatched");
    let s_disp_dyn = m.sym.intern("dispatchDyn");
    let s_work = m.sym.intern("doWork");
    let s_patched = m.sym.intern("patchedWork");
    let s_dyn_m = m.sym.intern("dynWork");
    let s_dyn_key = m.sym.intern("dynOverrideKey");
    let c_undef = m.consts.intern(Const::Undefined);
    let c_int = m.consts.intern(Const::Int32(1));
    let field_syms: Vec<Sym> = (0..24)
        .map(|i| m.sym.intern(&format!("field_{i}")))
        .collect();

    // `Base` with `dispatchWork`, `dispatchPatched`, and `dispatchDyn`.
    let (base_ctor, bcb, bcp) = add_cls_fn(&mut m, cid, "Base", FunctionKind::Constructor, 0);
    let b_num = emit(&mut m, bcb, Op::LoadConst(c_int));
    for &fs in &field_syms {
        emit_void(
            &mut m,
            bcb,
            Op::StoreProp {
                object: bcp[2],
                name: fs,
                value: b_num,
            },
        );
    }
    emit_void(
        &mut m,
        bcb,
        Op::Return {
            value: Some(bcp[2]),
        },
    );

    let mut make_disp = |fn_name: &str, target_sym: Sym| -> FuncId {
        let (fid, db, dp) = add_cls_fn(&mut m, cid, fn_name, FunctionKind::Function, 0);
        let cal = emit(
            &mut m,
            db,
            Op::LoadProp {
                object: dp[2],
                name: target_sym,
            },
        );
        let _ = emit(
            &mut m,
            db,
            Op::Call {
                callee: cal,
                this: Some(dp[2]),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, db, Op::Return { value: None });
        fid
    };
    let disp_work_fn = make_disp("dispatchWork", s_work);
    let disp_patched_fn = make_disp("dispatchPatched", s_patched);
    let disp_dyn_fn = make_disp("dispatchDyn", s_dyn_m);

    // `SubA extends Base`
    let suba_ctor = emit_derived_ctor(&mut m, cid, "SubA");
    let (suba_work, aw_b, aw_p) = add_cls_fn(&mut m, cid, "a_work", FunctionKind::Function, 0);
    let aw_ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(
        &mut m,
        aw_b,
        Op::Return {
            value: Some(aw_p[2]),
        },
    );

    let (suba_patched, ap_b, ap_p) =
        add_cls_fn(&mut m, cid, "a_patched", FunctionKind::Function, 0);
    let ap_ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(
        &mut m,
        ap_b,
        Op::Return {
            value: Some(ap_p[2]),
        },
    );

    let (suba_dyn, ad_b, ad_p) = add_cls_fn(&mut m, cid, "a_dyn", FunctionKind::Function, 0);
    let ad_ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(
        &mut m,
        ad_b,
        Op::Return {
            value: Some(ad_p[2]),
        },
    );

    // `SubB extends Base`
    let subb_ctor = emit_derived_ctor(&mut m, cid, "SubB");
    let (subb_work, bw_b, bw_p) = add_cls_fn(&mut m, cid, "b_work", FunctionKind::Function, 0);
    let bw_ret_iid = InstId::new(m.insts.len() as u32);
    emit_void(
        &mut m,
        bw_b,
        Op::Return {
            value: Some(bw_p[2]),
        },
    );
    let (subb_patched, bp_b, _) = add_cls_fn(&mut m, cid, "b_patched", FunctionKind::Function, 0);
    emit_void(&mut m, bp_b, Op::Return { value: None });
    let (subb_dyn, bd_b, _) = add_cls_fn(&mut m, cid, "b_dyn", FunctionKind::Function, 0);
    emit_void(&mut m, bd_b, Op::Return { value: None });

    let (_, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let base_members = build_class_members_const(
        &mut m,
        &[
            (s_disp_work, disp_work_fn),
            (s_disp_patched, disp_patched_fn),
            (s_disp_dyn, disp_dyn_fn),
        ],
    );
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: Vec::new(),
            count: 3,
        })),
    );
    let a_members = build_class_members_const(
        &mut m,
        &[
            (s_work, suba_work),
            (s_patched, suba_patched),
            (s_dyn_m, suba_dyn),
        ],
    );
    let a_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: suba_ctor,
            heritage: Some(base_cls),
            members: a_members,
            member_attrs: Vec::new(),
            count: 3,
        })),
    );
    let b_members = build_class_members_const(
        &mut m,
        &[
            (s_work, subb_work),
            (s_patched, subb_patched),
            (s_dyn_m, subb_dyn),
        ],
    );
    let b_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: subb_ctor,
            heritage: Some(base_cls),
            members: b_members,
            member_attrs: Vec::new(),
            count: 3,
        })),
    );

    let inst_a_iid = InstId::new(m.insts.len() as u32);
    let inst_a = emit(
        &mut m,
        mb,
        Op::Call {
            callee: a_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let inst_b_clean_iid = InstId::new(m.insts.len() as u32);
    let inst_b_clean = emit(
        &mut m,
        mb,
        Op::Call {
            callee: b_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let inst_b_named_iid = InstId::new(m.insts.len() as u32);
    let inst_b_named = emit(
        &mut m,
        mb,
        Op::Call {
            callee: b_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    let inst_b_dyn_iid = InstId::new(m.insts.len() as u32);
    let inst_b_dyn = emit(
        &mut m,
        mb,
        Op::Call {
            callee: b_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );

    for (disp_sym, recvs) in [
        (s_disp_work, [inst_a, inst_b_clean, inst_b_named]),
        (s_disp_patched, [inst_a, inst_b_clean, inst_b_named]),
        (s_disp_dyn, [inst_a, inst_b_clean, inst_b_dyn]),
    ] {
        for recv in recvs {
            let d_cal = emit(
                &mut m,
                mb,
                Op::LoadProp {
                    object: recv,
                    name: disp_sym,
                },
            );
            let _ = emit(
                &mut m,
                mb,
                Op::Call {
                    callee: d_cal,
                    this: Some(recv),
                    args: Vec::new(),
                    kind: CallKind::Dynamic,
                },
            );
        }
    }

    // Write 24 fields again AFTER `dispatch*` calls have registered `FilterThis` waiters!
    let m_num = emit(&mut m, mb, Op::LoadConst(c_int));
    for recv in [inst_a, inst_b_clean, inst_b_named, inst_b_dyn] {
        for &fs in &field_syms {
            emit_void(
                &mut m,
                mb,
                Op::StoreProp {
                    object: recv,
                    name: fs,
                    value: m_num,
                },
            );
        }
    }

    // Late named override `inst_b_named.patchedWork = suba_patched` and late dynamic
    // override `inst_b_dyn[dynKey] = suba_dyn`!
    let cl_ap = closure_of(&mut m, mb, suba_patched);
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: inst_b_named,
            name: s_patched,
            value: cl_ap,
        },
    );
    let undef = emit(&mut m, mb, Op::LoadConst(c_undef));
    let dyn_k = emit(
        &mut m,
        mb,
        Op::TryGetGlobal {
            name: s_dyn_key,
            default: Some(undef),
        },
    );
    let cl_ad = closure_of(&mut m, mb, suba_dyn);
    emit_void(
        &mut m,
        mb,
        Op::StorePropDyn {
            object: inst_b_dyn,
            key: dyn_k,
            value: cl_ad,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let base = CallGraph::build(&m);
    let cfg = PtaConfig {
        context_collapse_threshold: Some(0),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    // `SubA#doWork` receives ONLY `inst_a` (NEVER `inst_b_clean` or `inst_b_named`)!
    assert_eq!(
        oracle
            .query(aw_p[2], aw_ret_iid)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![inst_a_iid]
    );
    let mut exp_bw = vec![inst_b_clean_iid, inst_b_named_iid];
    exp_bw.sort_unstable();
    assert_eq!(
        oracle
            .query(bw_p[2], bw_ret_iid)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        exp_bw
    );

    // `SubA#patchedWork` receives `inst_a` and `inst_b_named` (NEVER `inst_b_clean`)!
    let mut exp_ap = vec![inst_a_iid, inst_b_named_iid];
    exp_ap.sort_unstable();
    assert_eq!(
        oracle
            .query(ap_p[2], ap_ret_iid)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        exp_ap
    );

    // `SubA#dynWork` receives `inst_a` and `inst_b_dyn` (NEVER `inst_b_clean` or `inst_b_named`)!
    let mut exp_ad = vec![inst_a_iid, inst_b_dyn_iid];
    exp_ad.sort_unstable();
    assert_eq!(
        oracle
            .query(ad_p[2], ad_ret_iid)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        exp_ad
    );
}

#[test]
fn closed_dispatch_closes_abstract_template_method_on_sdk_base_while_keeping_sdk_and_unknown_bases_open()
 {
    use crate::callgraph::{ClosedDispatchIndex, NoAliasOracle, ReactiveModelIndex};
    use erek_ir::module::{ImportDecl, ModuleRequest};
    use erek_ir::op::ModuleVarKind;

    let mut m = Module::new();
    let d = m.sym.intern("Lapp/entry/ets/stage/MainStage;");
    let n = m.sym.intern("app/entry/ets/stage/MainStage");
    m.classes.push(ClassData::new(d, n));
    let cid = ClassId::new(0);

    let s_req_stage = m.sym.intern("@ext.sdk/app.BaseStage");
    let s_req_unk = m.sym.intern("@pkg/thirdparty/UnknownBase");
    let s_stage = m.sym.intern("BaseStage");
    let s_unk = m.sym.intern("UnknownBase");
    let s_init_data = m.sym.intern("initData");
    let s_get_mgr = m.sym.intern("getTimelineDataSourceManagerInstance");
    let s_on_create = m.sym.intern("onCreate");
    let c_empty = m.consts.intern_object([]);

    set_class_es_module(
        &mut m,
        cid,
        EsModule {
            module_requests: vec![
                ModuleRequest {
                    specifier: s_req_stage,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: s_req_unk,
                    lazy: false,
                },
            ],
            imports: vec![
                ImportDecl::Regular {
                    module_request: s_req_stage,
                    import_name: s_stage,
                    local_name: s_stage,
                },
                ImportDecl::Regular {
                    module_request: s_req_unk,
                    import_name: s_unk,
                    local_name: s_unk,
                },
            ],
            exports: Vec::new(),
        },
    );

    // 1. `abstract class CommonStage extends BaseStage` calling `this.getTimelineDataSourceManagerInstance()`
    //    and `this.onCreate()` (a known SDK base lifecycle method name).
    let common_ctor = emit_derived_ctor(&mut m, cid, "CommonStage");
    let (init_data_fn, id_b, id_p) = add_cls_fn(&mut m, cid, "initData", FunctionKind::Function, 0);
    let mgr_cal = emit(
        &mut m,
        id_b,
        Op::LoadProp {
            object: id_p[2],
            name: s_get_mgr,
        },
    );
    let get_mgr_call = InstId::new(m.insts.len() as u32);
    let mgr_res = emit(
        &mut m,
        id_b,
        Op::Call {
            callee: mgr_cal,
            this: Some(id_p[2]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    let oc_cal = emit(
        &mut m,
        id_b,
        Op::LoadProp {
            object: id_p[2],
            name: s_on_create,
        },
    );
    let sdk_oc_call = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        id_b,
        Op::Call {
            callee: oc_cal,
            this: Some(id_p[2]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(
        &mut m,
        id_b,
        Op::Return {
            value: Some(mgr_res),
        },
    );

    // `class MainStage extends CommonStage` implementing `getTimelineDataSourceManagerInstance`
    // and `onCreate`.
    let main_ab_ctor = emit_derived_ctor(&mut m, cid, "MainStage");
    let (main_get_mgr, mg_b, _) = add_cls_fn(
        &mut m,
        cid,
        "getTimelineDataSourceManagerInstance",
        FunctionKind::Function,
        0,
    );
    let mgr_obj = emit(&mut m, mg_b, Op::AllocObject { shape: c_empty });
    emit_void(
        &mut m,
        mg_b,
        Op::Return {
            value: Some(mgr_obj),
        },
    );

    let (main_on_create, moc_b, _) = add_cls_fn(&mut m, cid, "onCreate", FunctionKind::Function, 0);
    emit_void(&mut m, moc_b, Op::Return { value: None });

    // 2. `class ThirdPartyMid extends UnknownBase` calling `this.getTimelineDataSourceManagerInstance()`
    //    must remain OPEN because `UnknownBase` is an arbitrary unknown external package!
    let unk_mid_ctor = emit_derived_ctor(&mut m, cid, "ThirdPartyMid");
    let (unk_init_fn, ui_b, ui_p) = add_cls_fn(&mut m, cid, "unkInit", FunctionKind::Function, 0);
    let unk_cal = emit(
        &mut m,
        ui_b,
        Op::LoadProp {
            object: ui_p[2],
            name: s_get_mgr,
        },
    );
    let unk_mgr_call = InstId::new(m.insts.len() as u32);
    let _ = emit(
        &mut m,
        ui_b,
        Op::Call {
            callee: unk_cal,
            this: Some(ui_p[2]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, ui_b, Op::Return { value: None });

    let unk_sub_ctor = emit_derived_ctor(&mut m, cid, "ThirdPartyLeaf");
    let (unk_sub_mgr, us_b, _) =
        add_cls_fn(&mut m, cid, "unkLeafGetMgr", FunctionKind::Function, 0);
    emit_void(&mut m, us_b, Op::Return { value: None });

    let (main_fid, mb, _) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let stage_v = emit(
        &mut m,
        mb,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let common_members = build_class_members_const(&mut m, &[(s_init_data, init_data_fn)]);
    let common_cls_site = InstId::new(m.insts.len() as u32);
    let common_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: common_ctor,
            heritage: Some(stage_v),
            members: common_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let main_members = build_class_members_const(
        &mut m,
        &[(s_get_mgr, main_get_mgr), (s_on_create, main_on_create)],
    );
    let main_cls_site = InstId::new(m.insts.len() as u32);
    let main_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: main_ab_ctor,
            heritage: Some(common_cls),
            members: main_members,
            member_attrs: Vec::new(),
            count: 2,
        })),
    );
    let main_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: main_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let id_cal = emit(
        &mut m,
        mb,
        Op::LoadProp {
            object: main_inst,
            name: s_init_data,
        },
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: id_cal,
            this: Some(main_inst),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );

    let unk_v = emit(
        &mut m,
        mb,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
    );
    let unk_mid_members = build_class_members_const(&mut m, &[(s_init_data, unk_init_fn)]);
    let unk_mid_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: unk_mid_ctor,
            heritage: Some(unk_v),
            members: unk_mid_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let unk_sub_members = build_class_members_const(&mut m, &[(s_get_mgr, unk_sub_mgr)]);
    let unk_sub_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: unk_sub_ctor,
            heritage: Some(unk_mid_cls),
            members: unk_sub_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: unk_sub_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let mut aug = m;
    let hfunc = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs: vec![main_fid],
        shared_preamble: vec![
            SharedPreambleInit::GlobalLoad("__test_input__"),
            SharedPreambleInit::EmptyObject,
        ],
        pre_intern_syms: Vec::new(),
        components: vec![LifecycleComponentSpec {
            class_id: cid,
            ctor: main_ab_ctor,
            ctor_args: Vec::new(),
            context_prop: None,
            creation_calls: vec![LifecycleHookCall {
                func: main_on_create,
                args: Vec::new(),
            }],
            steady_calls: Vec::new(),
            teardown_calls: Vec::new(),
        }],
        has_classes: true,
    }
    .append(&mut aug)
    .func
    .expect("harness");
    let links = ModuleLinkTable::build_with_harness(&aug, Some(hfunc));
    let mut reactive = ReactiveModelIndex::from_es_accessors(&aug);
    reactive.sdk_lifecycle_classes.insert(common_cls_site);
    reactive.sdk_lifecycle_classes.insert(main_cls_site);
    reactive.host_lifecycle_base_props.insert(s_on_create);
    let base_cg = CallGraph::build_with_reactive(&aug, &links, &reactive);
    let closed = ClosedDispatchIndex::build_default_with_reactive(
        &aug,
        &links,
        &reactive,
        &base_cg,
        &NoAliasOracle,
        Some(hfunc),
    );
    let refined = CallGraph::refine_with_closed_dispatch(&aug, &links, &base_cg, &closed);

    // 1. `CommonStage#initData` calling `this.getTimelineDataSourceManagerInstance()` is CLOSED to `[main_get_mgr]`!
    assert!(closed.is_call_closed(get_mgr_call));
    assert_eq!(
        closed.resolved_callees(get_mgr_call),
        Some([main_get_mgr].as_slice())
    );
    assert!(refined.edge_at(get_mgr_call).unwrap().resolution_complete);
    assert_eq!(refined.callees_of_call_at(get_mgr_call), &[main_get_mgr]);

    // 2. Calling `this.onCreate()` (a known SDK base lifecycle method) when `CommonStage`
    //    doesn't define `onCreate` stays conservatively OPEN!
    assert!(!closed.is_call_closed(sdk_oc_call));

    // 3. Unknown third-party `extends UnknownBase` stays conservatively OPEN!
    assert!(!closed.is_call_closed(unk_mgr_call));
}

#[test]
fn per_obj_loc_this_filter_isolates_siblings_despite_plain_obj_store_and_rearms_own_override() {
    let (mut m, cid) = make_esm_module();

    let s_on_active = m.sym.intern("onActive");
    let s_load_data = m.sym.intern("loadData");
    let s_tag = m.sym.intern("tag");
    let c_empty_obj = m.consts.intern_object([]);

    let (base_ctor, bc_b, bc_p) = add_cls_fn(&mut m, cid, "Base", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        bc_b,
        Op::Return {
            value: Some(bc_p[2]),
        },
    );

    let (on_active_fn, oa_b, oa_p) = add_cls_fn(&mut m, cid, "onActive", FunctionKind::Function, 0);
    let oa_this = oa_p[2];
    let ld_callee = emit(
        &mut m,
        oa_b,
        Op::LoadProp {
            object: oa_this,
            name: s_load_data,
        },
    );
    let _ = emit(
        &mut m,
        oa_b,
        Op::Call {
            callee: ld_callee,
            this: Some(oa_this),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, oa_b, Op::Return { value: None });

    let (suba_ctor, sa_b, sa_p) = add_cls_fn(&mut m, cid, "SubA", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        sa_b,
        Op::Return {
            value: Some(sa_p[2]),
        },
    );
    let (suba_ld, sal_b, sal_p) =
        add_cls_fn(&mut m, cid, "subA_loadData", FunctionKind::Function, 0);
    let suba_this_read_iid = InstId::new(m.insts.len() as u32);
    let suba_tag_val = emit(
        &mut m,
        sal_b,
        Op::LoadProp {
            object: sal_p[2],
            name: s_tag,
        },
    );
    emit_void(
        &mut m,
        sal_b,
        Op::Return {
            value: Some(suba_tag_val),
        },
    );

    let (subb_ctor, sb_b, sb_p) = add_cls_fn(&mut m, cid, "SubB", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        sb_b,
        Op::Return {
            value: Some(sb_p[2]),
        },
    );
    let (subb_ld, sbl_b, sbl_p) =
        add_cls_fn(&mut m, cid, "subB_loadData", FunctionKind::Function, 0);
    let subb_tag_read_iid = InstId::new(m.insts.len() as u32);
    let subb_tag = emit(
        &mut m,
        sbl_b,
        Op::LoadProp {
            object: sbl_p[2],
            name: s_tag,
        },
    );
    emit_void(
        &mut m,
        sbl_b,
        Op::Return {
            value: Some(subb_tag),
        },
    );

    let (plain_ld, pl_b, _pl_p) =
        add_cls_fn(&mut m, cid, "plain_loadData", FunctionKind::Function, 0);
    emit_void(&mut m, pl_b, Op::Return { value: None });

    let (late_override_fn, lo_b, lo_p) =
        add_cls_fn(&mut m, cid, "lateOverride", FunctionKind::Function, 2);
    emit_void(
        &mut m,
        lo_b,
        Op::StoreProp {
            object: lo_p[3],
            name: s_load_data,
            value: lo_p[4],
        },
    );
    emit_void(&mut m, lo_b, Op::Return { value: None });

    let (_main_fn, mb, _mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let base_members = build_class_members_const(&mut m, &[(s_on_active, on_active_fn)]);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let suba_members = build_class_members_const(&mut m, &[(s_load_data, suba_ld)]);
    let suba_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: suba_ctor,
            heritage: Some(base_cls),
            members: suba_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let subb_members = build_class_members_const(&mut m, &[(s_load_data, subb_ld)]);
    let subb_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: subb_ctor,
            heritage: Some(base_cls),
            members: subb_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );

    let plain_raw = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    let plain_cl = closure_of(&mut m, mb, plain_ld);
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: plain_raw,
            name: s_load_data,
            value: plain_cl,
        },
    );

    let suba_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: suba_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let tag_a_iid = InstId::new(m.insts.len() as u32);
    let tag_a = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: suba_inst,
            name: s_tag,
            value: tag_a,
        },
    );

    let subb_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: subb_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let tag_b_iid = InstId::new(m.insts.len() as u32);
    let tag_b = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: subb_inst,
            name: s_tag,
            value: tag_b,
        },
    );

    let suba_patched = emit(
        &mut m,
        mb,
        Op::Call {
            callee: suba_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let tag_ap_iid = InstId::new(m.insts.len() as u32);
    let tag_ap = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: suba_patched,
            name: s_tag,
            value: tag_ap,
        },
    );

    for recv in [suba_inst, subb_inst, suba_patched] {
        let oa = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: recv,
                name: s_on_active,
            },
        );
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: oa,
                this: Some(recv),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }

    let subb_ld_cl = closure_of(&mut m, mb, subb_ld);
    let lo_cl = closure_of(&mut m, mb, late_override_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: lo_cl,
            this: None,
            args: vec![suba_patched, subb_ld_cl],
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, mb, Op::Return { value: None });

    let base = CallGraph::build(&m);
    let cfg = PtaConfig {
        context_collapse_threshold: Some(0),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    let q_a = oracle.query(suba_tag_val, suba_this_read_iid);
    assert!(!q_a.has_unknown);
    let mut exp_a = vec![tag_a_iid, tag_ap_iid];
    exp_a.sort_unstable();
    assert_eq!(q_a.sites.iter().collect::<Vec<_>>(), exp_a);

    let q_b = oracle.query(subb_tag, subb_tag_read_iid);
    assert!(!q_b.has_unknown);
    let mut exp_b = vec![tag_b_iid, tag_ap_iid];
    exp_b.sort_unstable();
    assert_eq!(q_b.sites.iter().collect::<Vec<_>>(), exp_b);
}

#[test]
fn untracked_helper_prototype_mutation_stays_sound_while_keeping_clean_siblings_precise() {
    let (mut m, cid) = make_esm_module();

    let s_proto = m.sym.intern("prototype");
    let s_on_active = m.sym.intern("onActive");
    let s_load_data = m.sym.intern("loadData");
    let s_tag = m.sym.intern("tag");
    let c_empty_obj = m.consts.intern_object([]);

    let (base_ctor, bc_b, bc_p) = add_cls_fn(&mut m, cid, "Base", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        bc_b,
        Op::Return {
            value: Some(bc_p[2]),
        },
    );

    let (on_active_fn, oa_b, oa_p) = add_cls_fn(&mut m, cid, "onActive", FunctionKind::Function, 0);
    let ld_callee = emit(
        &mut m,
        oa_b,
        Op::LoadProp {
            object: oa_p[2],
            name: s_load_data,
        },
    );
    let _ = emit(
        &mut m,
        oa_b,
        Op::Call {
            callee: ld_callee,
            this: Some(oa_p[2]),
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
    );
    emit_void(&mut m, oa_b, Op::Return { value: None });

    let (suba_ctor, sa_b, sa_p) = add_cls_fn(&mut m, cid, "SubA", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        sa_b,
        Op::Return {
            value: Some(sa_p[2]),
        },
    );
    let (suba_ld, sal_b, sal_p) =
        add_cls_fn(&mut m, cid, "subA_loadData", FunctionKind::Function, 0);
    let suba_tag_iid = InstId::new(m.insts.len() as u32);
    let suba_tag = emit(
        &mut m,
        sal_b,
        Op::LoadProp {
            object: sal_p[2],
            name: s_tag,
        },
    );
    emit_void(
        &mut m,
        sal_b,
        Op::Return {
            value: Some(suba_tag),
        },
    );

    let (subb_ctor, sb_b, sb_p) = add_cls_fn(&mut m, cid, "SubB", FunctionKind::Constructor, 0);
    emit_void(
        &mut m,
        sb_b,
        Op::Return {
            value: Some(sb_p[2]),
        },
    );
    let (subb_ld, sbl_b, _sbl_p) =
        add_cls_fn(&mut m, cid, "subB_loadData", FunctionKind::Function, 0);
    emit_void(&mut m, sbl_b, Op::Return { value: None });

    let (patch_fn, pp_b, pp_p) = add_cls_fn(&mut m, cid, "patchProto", FunctionKind::Function, 2);
    let cls_proto = emit(
        &mut m,
        pp_b,
        Op::LoadProp {
            object: pp_p[3],
            name: s_proto,
        },
    );
    emit_void(
        &mut m,
        pp_b,
        Op::StoreProp {
            object: cls_proto,
            name: s_load_data,
            value: pp_p[4],
        },
    );
    emit_void(&mut m, pp_b, Op::Return { value: None });

    let (_main_fn, mb, _mp) = add_cls_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 0);
    let base_members = build_class_members_const(&mut m, &[(s_on_active, on_active_fn)]);
    let base_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: base_ctor,
            heritage: None,
            members: base_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let suba_members = build_class_members_const(&mut m, &[(s_load_data, suba_ld)]);
    let suba_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: suba_ctor,
            heritage: Some(base_cls),
            members: suba_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    let subb_members = build_class_members_const(&mut m, &[(s_load_data, subb_ld)]);
    let subb_cls = emit(
        &mut m,
        mb,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: subb_ctor,
            heritage: Some(base_cls),
            members: subb_members,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );

    let suba_ld_cl = closure_of(&mut m, mb, suba_ld);
    let patch_cl = closure_of(&mut m, mb, patch_fn);
    let _ = emit(
        &mut m,
        mb,
        Op::Call {
            callee: patch_cl,
            this: None,
            args: vec![subb_cls, suba_ld_cl],
            kind: CallKind::Dynamic,
        },
    );

    let suba_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: suba_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let tag_a_iid = InstId::new(m.insts.len() as u32);
    let tag_a = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: suba_inst,
            name: s_tag,
            value: tag_a,
        },
    );

    let subb_inst = emit(
        &mut m,
        mb,
        Op::Call {
            callee: subb_cls,
            this: None,
            args: Vec::new(),
            kind: CallKind::New,
        },
    );
    let tag_b_iid = InstId::new(m.insts.len() as u32);
    let tag_b = emit(&mut m, mb, Op::AllocObject { shape: c_empty_obj });
    emit_void(
        &mut m,
        mb,
        Op::StoreProp {
            object: subb_inst,
            name: s_tag,
            value: tag_b,
        },
    );

    for recv in [suba_inst, subb_inst] {
        let oa = emit(
            &mut m,
            mb,
            Op::LoadProp {
                object: recv,
                name: s_on_active,
            },
        );
        let _ = emit(
            &mut m,
            mb,
            Op::Call {
                callee: oa,
                this: Some(recv),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
    }
    emit_void(&mut m, mb, Op::Return { value: None });

    let base = CallGraph::build(&m);
    let cfg = PtaConfig {
        context_collapse_threshold: Some(0),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts {
        graph: _,
        tables,
        stats,
    } = analyze(&m, &base, &cfg).into_parts();
    let oracle = Rung2AliasOracle::new(&m, tables, stats);

    let q = oracle.query(suba_tag, suba_tag_iid);
    assert!(!q.has_unknown);
    let mut exp = vec![tag_a_iid, tag_b_iid];
    exp.sort_unstable();
    assert_eq!(q.sites.iter().collect::<Vec<_>>(), exp);
}

struct PolyFixture {
    work_sym: Sym,
    disp_call: InstId,
    sub_cls: [ValueId; 3],
    sub_fns: [FuncId; 3],
    sub_tags: [ValueId; 3],
}

impl PolyFixture {
    fn assert_sub(&self, oracle: &Rung2AliasOracle<'_>, idx: usize, exp: &[InstId]) {
        let mut sorted = exp.to_vec();
        sorted.sort_unstable();
        let q = oracle.query(self.sub_tags[idx], self.disp_call);
        assert!(!q.has_unknown);
        assert_eq!(q.sites.iter().collect::<Vec<_>>(), sorted);
    }
}

type SymFn = (Sym, FuncId);

fn def_cls(
    m: &mut Module,
    b: BlockId,
    ctor: FuncId,
    sup: Option<ValueId>,
    ms: &[SymFn],
) -> ValueId {
    let d = DefineClassData {
        ctor,
        heritage: sup,
        members: build_class_members_const(m, ms),
        member_attrs: Vec::new(),
        count: ms.len() as u16,
    };
    emit(m, b, Op::DefineClass(Box::new(d)))
}

fn load_prop(m: &mut Module, b: BlockId, object: ValueId, name: Sym) -> ValueId {
    emit(m, b, Op::LoadProp { object, name })
}

fn store_prop(m: &mut Module, b: BlockId, object: ValueId, name: Sym, value: ValueId) {
    let op = Op::StoreProp {
        object,
        name,
        value,
    };
    emit_void(m, b, op);
}

fn emit_new(m: &mut Module, b: BlockId, callee: ValueId) -> ValueId {
    let op = Op::Call {
        callee,
        this: None,
        args: Vec::new(),
        kind: CallKind::New,
    };
    emit(m, b, op)
}

fn dyn_call(m: &mut Module, b: BlockId, callee: ValueId, this: Option<ValueId>, args: &[ValueId]) {
    let op = Op::Call {
        callee,
        this,
        args: args.to_vec(),
        kind: CallKind::Dynamic,
    };
    let _ = emit(m, b, op);
}

fn load_const_val(m: &mut Module, b: BlockId, c: Const) -> ValueId {
    let cid = m.consts.intern(c);
    emit(m, b, Op::LoadConst(cid))
}

fn ret_val(m: &mut Module, b: BlockId, value: Option<ValueId>) {
    emit_void(m, b, Op::Return { value });
}

fn try_global(m: &mut Module, b: BlockId, name: &str, default: ValueId) -> ValueId {
    let (name, default) = (m.sym.intern(name), Some(default));
    emit(m, b, Op::TryGetGlobal { name, default })
}

fn emit_poly_hierarchy(m: &mut Module, cid: ClassId, b: BlockId, inl: [bool; 3]) -> PolyFixture {
    let [disp_sym, work_sym, tag_sym] = ["onActive", "loadData", "tag"].map(|s| m.sym.intern(s));
    let (base_ctor, bc_b, bc_p) = add_cls_fn(m, cid, "Base", FunctionKind::Constructor, 0);
    ret_val(m, bc_b, Some(bc_p[2]));
    let (disp_fn, db, dp) = add_record_fn(m, cid, "dispatch", 0);
    let cal = load_prop(m, db, dp[2], work_sym);
    let disp_call = InstId::new(m.insts.len() as u32);
    dyn_call(m, db, cal, Some(dp[2]), &[]);
    ret_val(m, db, None);

    let mut ctors = [FuncId::new(0); 3];
    let mut sub_fns = [FuncId::new(0); 3];
    let mut sub_tags = [ValueId::new(0); 3];
    for i in 0..3 {
        ctors[i] = emit_derived_ctor(m, cid, &format!("Sub{i}"));
        let (fid, mb, mp) = add_record_fn(m, cid, &format!("sub{i}_work"), 0);
        sub_tags[i] = load_prop(m, mb, mp[2], tag_sym);
        ret_val(m, mb, Some(sub_tags[i]));
        sub_fns[i] = fid;
    }
    let base_cls = def_cls(m, b, base_ctor, None, &[(disp_sym, disp_fn)]);
    let empty: &[SymFn] = &[];
    let mut sub_cls = [ValueId::new(0); 3];
    for i in 0..3 {
        let one = [(work_sym, sub_fns[i])];
        let ms = if inl[i] { &one[..] } else { empty };
        sub_cls[i] = def_cls(m, b, ctors[i], Some(base_cls), ms);
    }
    PolyFixture {
        work_sym,
        disp_call,
        sub_cls,
        sub_fns,
        sub_tags,
    }
}

fn push_plain_lex(m: &mut Module, b: BlockId, num_vars: u16) {
    let op = Op::NewLexEnv {
        parent: erek_ir::EnvBase::Current,
        num_vars,
        kind: erek_ir::LexEnvKind::Plain,
    };
    let _ = emit(m, b, op);
}

fn put_plain_lex(m: &mut Module, b: BlockId, slot: u16, value: ValueId) {
    let op = Op::PutLexVar {
        env: erek_ir::EnvBase::Current,
        level: 0,
        slot,
        value,
        kind: erek_ir::LexEnvKind::Plain,
    };
    emit_void(m, b, op);
}

fn get_plain_lex(m: &mut Module, b: BlockId, slot: u16) -> ValueId {
    let op = Op::GetLexVar {
        env: erek_ir::EnvBase::Current,
        level: 0,
        slot,
        kind: erek_ir::LexEnvKind::Plain,
    };
    emit(m, b, op)
}

fn branch_to(m: &mut Module, from: BlockId, dest: BlockId) {
    emit_void(m, from, Op::Branch { dest });
    link(m, from, dest);
}

fn cond_branch_to(m: &mut Module, from: BlockId, cond: ValueId, t_dst: BlockId, f_dst: BlockId) {
    let op = Op::CondBranch {
        cond,
        true_dest: t_dst,
        false_dest: f_dst,
    };
    emit_void(m, from, op);
    if t_dst != from {
        link(m, from, t_dst);
    }
    if f_dst != from && f_dst != t_dst {
        link(m, from, f_dst);
    }
}

fn phi_edge(from: BlockId, val: ValueId) -> erek_ir::PhiInput {
    let kind = erek_ir::EdgeKind::Normal;
    erek_ir::PhiInput::new(erek_ir::Edge { from, kind }, val)
}

fn emit_phi2(m: &mut Module, b: BlockId, a: (BlockId, ValueId), c: (BlockId, ValueId)) -> ValueId {
    let entries = vec![phi_edge(a.0, a.1), phi_edge(c.0, c.1)];
    emit(m, b, Op::Phi { entries })
}

fn emit_tagged_dispatch(m: &mut Module, b: BlockId, cls_val: ValueId) -> InstId {
    let (disp_sym, tag_sym) = (m.sym.intern("onActive"), m.sym.intern("tag"));
    let inst = emit_new(m, b, cls_val);
    let tag_iid = InstId::new(m.insts.len() as u32);
    let tag = alloc_object(m, b);
    store_prop(m, b, inst, tag_sym, tag);
    let cal = load_prop(m, b, inst, disp_sym);
    dyn_call(m, b, cal, Some(inst), &[]);
    tag_iid
}

fn emit_self_loop_phi(m: &mut Module, b: BlockId, entry_in: Option<(BlockId, ValueId)>) -> ValueId {
    link(m, b, b);
    let (phi_iid, entries) = (InstId::new(m.insts.len() as u32), Vec::new());
    let phi_val = emit(m, b, Op::Phi { entries });
    let back_mov = emit(m, b, Op::Mov { src: phi_val });
    let mut entries: Vec<_> = entry_in.into_iter().map(|(p, v)| phi_edge(p, v)).collect();
    entries.push(phi_edge(b, back_mov));
    m.inst_mut(phi_iid).unwrap().op = Op::Phi { entries };
    phi_val
}

fn run_0cfa(m: &Module) -> Rung2AliasOracle<'_> {
    let base = CallGraph::build(m);
    let cfg = PtaConfig {
        context_collapse_threshold: Some(0),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts { tables, stats, .. } = analyze(m, &base, &cfg).into_parts();
    assert!(!stats.capped);
    Rung2AliasOracle::new(m, tables, stats)
}

#[test]
fn this_filter_deep_reverse_lex_and_module_slot_poisoning_prevents_false_exact_class() {
    use erek_ir::module::{ExportDecl, ImportDecl, ModuleRequest};
    use erek_ir::op::ModuleVarKind::{self, External, Local};

    let mut m = Module::new();
    let mut paths = vec!["app/entry/ets/pages/Main".to_owned()];
    paths.extend((0..8).map(|k| format!("app/entry/ets/pages/PoisonHop{k}")));
    paths.extend((0..7).map(|k| format!("app/entry/ets/pages/CleanHop{k}")));
    for p in &paths {
        let (d, n) = (m.sym.intern(&format!("L{p};")), m.sym.intern(p));
        m.classes.push(ClassData::new(d, n));
    }
    let cid_main = ClassId::new(0);
    let s_exp @ [sa, sb, sc, s_un] =
        ["SubA", "SubB", "SubC", "UnstoredCls"].map(|s| m.sym.intern(s));
    let (s_cls, s_imp_un) = (m.sym.intern("CarriedCls"), m.sym.intern("ImpUnstored"));
    let load_mod = |m: &mut Module, b, index, kind: ModuleVarKind| {
        emit(m, b, Op::LoadModuleVar { index, kind })
    };
    let store_mod =
        |m: &mut Module, b, index, value| emit_void(m, b, Op::StoreModuleVar { index, value });
    let wire_esm = |m: &mut Module, cid: ClassId, imps: &[(&str, Sym, Sym)], exps: &[Sym]| {
        let (mut imports, mut module_requests) = (Vec::new(), Vec::<ModuleRequest>::new());
        for &(spec_str, local_name, import_name) in imps {
            let specifier = m.sym.intern(spec_str);
            imports.push(ImportDecl::Regular {
                local_name,
                import_name,
                module_request: specifier,
            });
            if !module_requests.iter().any(|r| r.specifier == specifier) {
                let req = ModuleRequest {
                    specifier,
                    lazy: false,
                };
                module_requests.push(req);
            }
        }
        let exports = exps
            .iter()
            .map(|&s| ExportDecl::Local {
                local_name: s,
                export_name: s,
            })
            .collect();
        let esm = EsModule {
            imports,
            exports,
            module_requests,
        };
        set_class_es_module(m, cid, esm);
    };

    let main_imps = [
        ("./PoisonHop0", s_cls, s_cls),
        ("./CleanHop0", sc, s_cls),
        ("./CleanHop6", s_imp_un, s_un),
    ];
    wire_esm(&mut m, cid_main, &main_imps, &s_exp);
    for k in 0..8usize {
        let mut imps = vec![("./Main", sa, sa), ("./Main", sb, sb)];
        let next_s = format!("./PoisonHop{}", k + 1);
        if k + 1 < 8 {
            imps.push((&next_s, s_cls, s_cls));
        }
        wire_esm(&mut m, ClassId::new((1 + k) as u32), &imps, &[s_cls]);
    }
    for k in 0..7usize {
        let cid = ClassId::new((9 + k) as u32);
        let next_s = format!("./CleanHop{}", k + 1);
        let imp = if k + 1 < 7 {
            [(next_s.as_str(), s_cls, s_cls)]
        } else {
            [("./Main", sc, sc)]
        };
        let exps: &[Sym] = if k == 6 { &[s_cls, s_un] } else { &[s_cls] };
        wire_esm(&mut m, cid, &imp, exps);
    }

    let (anchor_ctor, ab, ap) =
        add_cls_fn(&mut m, cid_main, "AnchorPage", FunctionKind::Constructor, 0);
    ret_val(&mut m, ab, Some(ap[2]));
    let (main_fid, mb, _) = add_record_fn(&mut m, cid_main, "func_main_0", 0);
    let h = emit_poly_hierarchy(&mut m, cid_main, mb, [true; 3]);
    let [undef, hole] = [Const::Undefined, Const::Hole].map(|c| load_const_val(&mut m, mb, c));
    let vpu = try_global(&mut m, mb, "BaseView", undef);
    let _ = def_cls(&mut m, mb, anchor_ctor, Some(vpu), &[]);
    for (idx, cls_v) in h.sub_cls.into_iter().enumerate() {
        store_mod(&mut m, mb, idx as u32, cls_v);
    }

    // 7-hop reverse-ordered lexical-slot poisoning chain (`slot 7 -> ... -> slot 0`):
    push_plain_lex(&mut m, mb, 8);
    for slot in 0..8u16 {
        put_plain_lex(&mut m, mb, slot, hole);
        put_plain_lex(&mut m, mb, slot, h.sub_cls[0]);
    }
    let lex_chosen = get_plain_lex(&mut m, mb, 0);
    for slot in 0..7u16 {
        let next_v = get_plain_lex(&mut m, mb, slot + 1);
        put_plain_lex(&mut m, mb, slot, next_v);
    }
    put_plain_lex(&mut m, mb, 7, h.sub_cls[1]);

    let mod_chosen = load_mod(&mut m, mb, 0, External);
    let mod_clean_c = load_mod(&mut m, mb, 1, External);
    let [ca, cb, _] = h.sub_cls;
    let [tag_a, tag_b, tag_lex, tag_mod, tag_c] =
        [ca, cb, lex_chosen, mod_chosen, mod_clean_c].map(|c| emit_tagged_dispatch(&mut m, mb, c));
    let [pb1, pb2, pbj] = std::array::from_fn(|_| add_block(&mut m, main_fid));
    cond_branch_to(&mut m, mb, undef, pb1, pb2);
    let loc_a = load_mod(&mut m, pb1, 0, Local);
    branch_to(&mut m, pb1, pbj);
    let loc_un = load_mod(&mut m, pb2, 3, Local);
    let ext_un = load_mod(&mut m, pb2, 2, External);
    branch_to(&mut m, pb2, pbj);
    let phi_loc = emit_phi2(&mut m, pbj, (pb1, loc_a), (pb2, loc_un));
    let phi_ext = emit_phi2(&mut m, pbj, (pb1, loc_a), (pb2, ext_un));
    ret_val(&mut m, pbj, None);

    let mut add_hop_init = |cid_idx: usize, td_c: Const, ext_slots: &[u32]| -> FuncId {
        let (fid, hb, _) = add_record_fn(&mut m, ClassId::new(cid_idx as u32), "func_main_0", 0);
        let td = load_const_val(&mut m, hb, td_c);
        store_mod(&mut m, hb, 0, td);
        for &s in ext_slots {
            let v = load_mod(&mut m, hb, s, External);
            store_mod(&mut m, hb, 0, v);
        }
        ret_val(&mut m, hb, None);
        fid
    };
    let poison_inits: Vec<_> = (0..8)
        .map(|k| add_hop_init(1 + k, Const::Undefined, &[0, if k + 1 < 8 { 2 } else { 1 }]))
        .collect();
    let clean_inits: Vec<_> = (0..7)
        .map(|k| add_hop_init(9 + k, Const::Hole, &[0]))
        .collect();
    assert!(erek_ir::verify_module(&m).is_ok());

    let mut init_funcs = vec![main_fid];
    init_funcs.extend(poison_inits.into_iter().rev());
    init_funcs.extend(clean_inits.into_iter().rev());
    init_funcs.push(main_fid);

    let mut aug = m;
    use LifecycleArgSpec::{FreshEmptyObject, Undefined};
    let comp = LifecycleComponentSpec {
        class_id: cid_main,
        ctor: anchor_ctor,
        ctor_args: vec![Undefined, FreshEmptyObject],
        context_prop: None,
        creation_calls: vec![],
        steady_calls: vec![],
        teardown_calls: vec![],
    };
    let hfunc = EntryPlan {
        config: LifecycleHarnessConfig::default(),
        init_funcs,
        shared_preamble: vec![],
        pre_intern_syms: vec![],
        components: vec![comp],
        has_classes: true,
    }
    .append(&mut aug)
    .func
    .expect("harness");
    let links = ModuleLinkTable::build_with_harness(&aug, Some(hfunc));
    let mc = super::this_filter::compute_must_cls(&aug, &links, &Default::default(), &[]);
    assert!(mc.must_cls.contains_key(&loc_a));
    assert!(!mc.must_cls.contains_key(&phi_loc) && !mc.must_cls.contains_key(&phi_ext));
    let base_cg = CallGraph::build_with_links(&aug, &links);
    let cfg = PtaConfig {
        harness_func: Some(hfunc),
        context_collapse_threshold: Some(0),
        ..PtaConfig::default()
    };
    let crate::dataflow::pta::PtaParts { tables, stats, .. } =
        analyze_with_links_and_roots(&aug, &links, &base_cg, &cfg, None).into_parts();
    assert!(!stats.capped);
    let oracle = Rung2AliasOracle::new(&aug, tables, stats);

    h.assert_sub(&oracle, 1, &[tag_b, tag_lex, tag_mod]);
    h.assert_sub(&oracle, 0, &[tag_a, tag_lex, tag_mod]);
    h.assert_sub(&oracle, 2, &[tag_lex, tag_mod, tag_c]);
}

#[test]
fn this_filter_ungrounded_cyclic_phi_and_lex_loops_stay_unreached_without_claiming_class() {
    let (mut m, cid) = make_esm_module();
    let (main_fid, b_entry, _) = add_record_fn(&mut m, cid, "func_main_0", 0);
    let h = emit_poly_hierarchy(&mut m, cid, b_entry, [true; 3]);
    let [b_ung, b_grd, b_spl, b_el, b_er] = std::array::from_fn(|_| add_block(&mut m, main_fid));
    let [b_em, b_pa, b_pm, b_pj, b_dead] = std::array::from_fn(|_| add_block(&mut m, main_fid));

    let [undef, hole] = [Const::Undefined, Const::Hole].map(|c| load_const_val(&mut m, b_entry, c));
    let cond = try_global(&mut m, b_entry, "condFlag", undef);

    push_plain_lex(&mut m, b_entry, 2);
    put_plain_lex(&mut m, b_entry, 0, hole);
    let lex_cyc = get_plain_lex(&mut m, b_entry, 0);
    let lex_cyc_mov = emit(&mut m, b_entry, Op::Mov { src: lex_cyc });
    put_plain_lex(&mut m, b_entry, 0, lex_cyc_mov);
    let lex_unwritten = get_plain_lex(&mut m, b_entry, 1);
    let _ = emit_new(&mut m, b_entry, lex_unwritten);
    emit_void(&mut m, b_entry, Op::PopLexEnv);
    branch_to(&mut m, b_entry, b_ung);

    let phi_ungrounded = emit_self_loop_phi(&mut m, b_ung, Some((b_entry, undef)));
    let _ = emit_new(&mut m, b_ung, phi_ungrounded);
    cond_branch_to(&mut m, b_ung, cond, b_ung, b_grd);

    let phi_subc = emit_self_loop_phi(&mut m, b_grd, Some((b_ung, h.sub_cls[2])));
    cond_branch_to(&mut m, b_grd, cond, b_grd, b_spl);
    cond_branch_to(&mut m, b_spl, cond, b_el, b_er);

    for (blk, write_b) in [(b_el, true), (b_er, false)] {
        push_plain_lex(&mut m, blk, 1);
        if write_b {
            put_plain_lex(&mut m, blk, 0, h.sub_cls[1]);
        }
        branch_to(&mut m, blk, b_em);
    }
    let r_mixed = get_plain_lex(&mut m, b_em, 0);
    emit_void(&mut m, b_em, Op::PopLexEnv);
    cond_branch_to(&mut m, b_em, cond, b_pa, b_pm);
    branch_to(&mut m, b_pa, b_pj);
    branch_to(&mut m, b_pm, b_pj);
    let phi_mixed = emit_phi2(&mut m, b_pj, (b_pa, h.sub_cls[0]), (b_pm, r_mixed));

    let [tag_a, tag_phi, tag_c] =
        [h.sub_cls[0], phi_mixed, phi_subc].map(|c| emit_tagged_dispatch(&mut m, b_pj, c));
    ret_val(&mut m, b_pj, None);

    let _ = emit_self_loop_phi(&mut m, b_dead, None);
    emit_void(&mut m, b_dead, Op::Branch { dest: b_dead });

    assert!(erek_ir::verify_module(&m).is_ok());
    let oracle = run_0cfa(&m);
    h.assert_sub(&oracle, 1, &[tag_phi]);
    h.assert_sub(&oracle, 0, &[tag_a, tag_phi]);
    h.assert_sub(&oracle, 2, &[tag_phi, tag_c]);
}

#[test]
fn this_filter_reverse_block_proto_to_cls_copy_chains_index_methods_and_track_escapes() {
    let (mut m, cid) = make_esm_module();
    let s_proto = m.sym.intern("prototype");
    let (main_fid, b_entry, _) = add_record_fn(&mut m, cid, "func_main_0", 0);
    let [b_use, b_hop4, b_phi, b_right, b_left, b_hop1, b_load] =
        std::array::from_fn(|_| add_block(&mut m, main_fid));
    let h = emit_poly_hierarchy(&mut m, cid, b_entry, [false, false, true]);

    let (monkey_patch, mp_b, mp_p) = add_record_fn(&mut m, cid, "monkeyPatchProto", 2);
    store_prop(&mut m, mp_b, mp_p[3], h.work_sym, mp_p[4]);
    ret_val(&mut m, mp_b, None);

    let undef = load_const_val(&mut m, b_entry, Const::Undefined);
    let cond = try_global(&mut m, b_entry, "branchCond", undef);
    branch_to(&mut m, b_entry, b_load);

    let p0 = h.sub_cls.map(|c| load_prop(&mut m, b_load, c, s_proto));
    branch_to(&mut m, b_load, b_hop1);
    let hole_guard = Op::ThrowUndefinedIfHoleWithName {
        name: s_proto,
        value: p0[0],
    };
    emit_void(&mut m, b_hop1, hole_guard);
    let p1 = p0.map(|v| emit(&mut m, b_hop1, Op::Mov { src: v }));
    cond_branch_to(&mut m, b_hop1, cond, b_left, b_right);

    let pl = p1.map(|v| emit(&mut m, b_left, Op::Mov { src: v }));
    branch_to(&mut m, b_left, b_phi);
    let pr = p1.map(|v| emit(&mut m, b_right, Op::Mov { src: v }));
    branch_to(&mut m, b_right, b_phi);

    let mut p_final = [ValueId::new(0); 3];
    for i in 0..3 {
        let p_phi = emit_phi2(&mut m, b_phi, (b_left, pl[i]), (b_right, pr[i]));
        p_final[i] = emit(&mut m, b_hop4, Op::Mov { src: p_phi });
    }
    branch_to(&mut m, b_phi, b_hop4);
    branch_to(&mut m, b_hop4, b_use);

    for i in 0..2 {
        let cl = closure_of(&mut m, b_use, h.sub_fns[i]);
        store_prop(&mut m, b_use, p_final[i], h.work_sym, cl);
    }
    let cl_a_patch = closure_of(&mut m, b_use, h.sub_fns[0]);
    let cl_mp = closure_of(&mut m, b_use, monkey_patch);
    dyn_call(&mut m, b_use, cl_mp, None, &[p_final[2], cl_a_patch]);

    let [tag_a, tag_b, tag_esc] = h.sub_cls.map(|c| emit_tagged_dispatch(&mut m, b_use, c));
    ret_val(&mut m, b_use, None);

    assert!(erek_ir::verify_module(&m).is_ok());
    let oracle = run_0cfa(&m);
    h.assert_sub(&oracle, 1, &[tag_b, tag_esc]);
    h.assert_sub(&oracle, 0, &[tag_a, tag_esc]);
}
