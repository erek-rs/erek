//! Integration tests for ArkTS host `BridgeSurface` extraction,
//! `OhosAnalysisModel`, and RNOH host-context `ReactiveModelIndex` rules.

use erek_analysis::AnalysisPlatform;
use erek_analysis::bridge::BridgeEventPayload;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::ValueDef;
use erek_ir::consts::{Const, LitMethodKind, ObjectEntry};
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
use erek_ir::module::{ClassData, ClassRole, Dialect, FunctionKind, Modifiers, Module};
use erek_ir::op::{CallKind, DefineClassData, MemberAttrs, Op};
use erek_ir::ty::Ty;
use erek_ir::verify_module;
use erek_model_ohos::{
    OHOS_BRIDGE_HOST_CONTEXT, OHOS_CONTEXT_GLOBAL, OHOS_SPECIFIER_POLICY, OhosAnalysisModel,
    build_ohos_reactive_index, extract_ohos_bridge_surface, extract_ohos_bridge_surface_in_range,
};

fn push_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    dialect: Dialect,
    modifiers: Modifiers,
    params: u16,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.dialect = dialect;
    fd.modifiers = modifiers;
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let mut pvals = Vec::new();
    for idx in 0..params {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        fd.params.push(vid);
        pvals.push(vid);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, pvals)
}

fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op,
        result: Some(vid),
        block: b,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid),
        ty: Ty::Any,
    });
    m.blocks[b.index()].insts.push(iid);
    vid
}

fn emit_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.blocks[b.index()].insts.push(iid);
    iid
}

#[test]
fn static_arkts_class_data_and_method_convention_extract_bridge_exports() {
    let mut m = Module::new();
    let g_sym = m.sym.intern("_GLOBAL");
    m.classes.push(ClassData::new(g_sym, g_sym));

    // Base `UITurboModule` record + StaticArkTS subclass `CameraModule`.
    let base_sym = m.sym.intern("LUITurboModule;");
    let base_cid = ClassId::new(m.classes.len() as u32);
    let mut base_cls = ClassData::new(base_sym, base_sym);
    base_cls.role = ClassRole::Normal;
    m.classes.push(base_cls);

    let sub_sym = m.sym.intern("Lpkg/CameraModule;");
    let sub_cid = ClassId::new(m.classes.len() as u32);
    let mut sub_cls = ClassData::new(sub_sym, sub_sym);
    sub_cls.role = ClassRole::Normal;
    sub_cls.super_class = Some(base_cid);
    m.classes.push(sub_cls);

    let (ctor_cam, b_ccam, _) = push_fn(
        &mut m,
        sub_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC,
        1,
    );
    emit_void(&mut m, b_ccam, Op::Return { value: None });

    let (_, b_gn, _) = push_fn(
        &mut m,
        sub_cid,
        "getName",
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
    );
    let c_cam_name = m.consts.push(Const::String(m.sym.intern("NativeCamera")));
    let v_cam_name = emit_val(&mut m, b_gn, Op::LoadConst(c_cam_name));
    emit_void(
        &mut m,
        b_gn,
        Op::Return {
            value: Some(v_cam_name),
        },
    );

    let (m_snap, b_snap, p_snap) = push_fn(
        &mut m,
        sub_cid,
        "takePhoto",
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC,
        2,
    );
    // `callRNFunction("DeviceEventEmitter", "emit", ["photoReady", p1])` via ArrayLiteral shape.
    let s_photo_ev = m.sym.intern("photoReady");
    let c_photo_ev = m.consts.push(Const::String(s_photo_ev));
    let arr_shape = m.consts.push_array(vec![c_photo_ev]);
    let arr_v = emit_val(
        &mut m,
        b_snap,
        Op::AllocArray {
            shape: Some(arr_shape),
        },
    );
    let s_idx1 = m.sym.intern("1");
    emit_void(
        &mut m,
        b_snap,
        Op::StoreProp {
            object: arr_v,
            name: s_idx1,
            value: p_snap[1],
        },
    );
    let s_call_rn = m.sym.intern("callRNFunction");
    let fn_call_rn = emit_val(
        &mut m,
        b_snap,
        Op::LoadProp {
            object: p_snap[0],
            name: s_call_rn,
        },
    );
    let s_dee = m.sym.intern("DeviceEventEmitter");
    let c_dee = m.consts.push(Const::String(s_dee));
    let v_dee = emit_val(&mut m, b_snap, Op::LoadConst(c_dee));
    let s_emit = m.sym.intern("emit");
    let c_emit = m.consts.push(Const::String(s_emit));
    let v_emit = emit_val(&mut m, b_snap, Op::LoadConst(c_emit));
    let _ = emit_val(
        &mut m,
        b_snap,
        Op::Call {
            callee: fn_call_rn,
            this: Some(p_snap[0]),
            args: vec![v_dee, v_emit, arr_v],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_snap, Op::Return { value: None });

    // Out-of-range convention method (`NavTurboModule#go`) excluded when restricting `func_range`.
    let (m_go, b_go, _) = push_fn(
        &mut m,
        ClassId::new(0),
        "NavTurboModule#go",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    emit_void(&mut m, b_go, Op::Return { value: None });

    assert_eq!(
        OHOS_BRIDGE_HOST_CONTEXT.root_context_global,
        OHOS_CONTEXT_GLOBAL
    );
    let full = extract_ohos_bridge_surface(&m);
    assert_eq!(full.module_exports.len(), 2);
    assert_eq!(full.event_emits.len(), 1);
    assert_eq!(
        full.event_emits[0].event_name.as_deref(),
        Some("photoReady")
    );
    assert_eq!(full.event_emits[0].event_sym, Some(s_photo_ev));
    assert_eq!(
        full.event_emits[0].payload,
        BridgeEventPayload::ArrayElement {
            array: arr_v,
            index: 1,
            direct_elem: Some(p_snap[1]),
        }
    );

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
    let ranged = extract_ohos_bridge_surface_in_range(&m, &links, 0..m_go.index());
    assert_eq!(ranged.module_exports.len(), 1);
    assert_eq!(ranged.module_exports[0].class_name, "CameraModule");
    assert_eq!(ranged.module_exports[0].ctor, Some(ctor_cam));
    assert_eq!(
        ranged.module_exports[0].registered_names,
        vec!["Camera", "CameraModule", "NativeCamera"]
    );
    assert_eq!(
        ranged.module_exports[0].methods.get("takePhoto"),
        Some(&vec![m_snap])
    );

    let via_platform =
        OhosAnalysisModel::new().extract_bridge_surface_in_range(&m, &links, 0..m_go.index());
    assert_eq!(via_platform, ranged);
}

#[test]
fn reactive_index_gates_rnoh_host_props_on_bridge_host_mode_and_turbo_symbols() {
    let mut m = Module::new();
    let g_sym = m.sym.intern("_GLOBAL");
    m.classes.push(ClassData::new(g_sym, g_sym));

    let s_ctx = m.sym.intern("ctx");
    let s_ui_ctx = m.sym.intern("uiAbilityContext");
    let sym_len_before = m.sym.len();
    assert!(m.sym.get("abilityContext").is_none());
    assert!(m.sym.get("rnInstance").is_none());
    assert!(m.sym.get("UITurboModule").is_none());

    let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);

    // 1. Standalone `build_ohos_reactive_index` / `OhosAnalysisModel::new()` never marks `ctx`.
    let standalone = build_ohos_reactive_index(&m, &links);
    assert_eq!(m.sym.len(), sym_len_before);
    assert!(!standalone.host_injected_inst_props.contains(&s_ctx));
    assert!(!standalone.host_injected_inst_props.contains(&s_ui_ctx));

    // 2. Even in `bridge_host` mode, a plain ArkTS module without TurboModule/RNOH symbols
    //    keeps `ctx` closed (`!host_injected_inst_props.contains(&s_ctx)`).
    let bh_plain = OhosAnalysisModel::bridge_host().build_reactive_model(&m, &links);
    assert!(!bh_plain.host_injected_inst_props.contains(&s_ctx));
    assert!(!bh_plain.host_injected_inst_props.contains(&s_ui_ctx));

    // 3. Once the module interns a TurboModule/RNOH symbol (`UITurboModule`), `bridge_host`
    //    marks interned `ctx` / `uiAbilityContext` while standalone `OhosAnalysisModel::new()`
    //    still keeps `ctx` closed and neither interns missing symbols.
    let _ = m.sym.intern("UITurboModule");
    let sym_len_with_tb = m.sym.len();
    let standalone_with_tb = OhosAnalysisModel::new().build_reactive_model(&m, &links);
    assert!(!standalone_with_tb.host_injected_inst_props.contains(&s_ctx));

    let bh_with_tb = OhosAnalysisModel::bridge_host().build_reactive_model(&m, &links);
    assert_eq!(
        m.sym.len(),
        sym_len_with_tb,
        "build_reactive_model must never intern missing symbols"
    );
    assert!(bh_with_tb.host_injected_inst_props.contains(&s_ctx));
    assert!(bh_with_tb.host_injected_inst_props.contains(&s_ui_ctx));
    assert!(bh_with_tb.host_lifecycle_base_props.contains(&s_ctx));
    assert!(bh_with_tb.host_lifecycle_base_props.contains(&s_ui_ctx));
}

#[test]
fn reused_args_array_across_sequential_and_branching_call_rn_function_emits_picks_dominating_store()
{
    let mut m = Module::new();
    let g_sym = m.sym.intern("_GLOBAL");
    m.classes.push(ClassData::new(g_sym, g_sym));

    // Function 1: Single basic block reusing one `args` array across two sequential
    // `rnInstance.callRNFunction("RCTDeviceEventEmitter", "emit", args)` calls.
    let (f_seq, b_seq, p_seq) = push_fn(
        &mut m,
        ClassId::new(0),
        "emitSequential",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        4,
    );
    let rn_inst = p_seq[0];
    let p1 = p_seq[1];
    let p2 = p_seq[2];
    let cond = p_seq[3];

    let s_ev1 = m.sym.intern("evFirst");
    let c_ev1 = m.consts.push(Const::String(s_ev1));
    let arr_shape = m.consts.push_array(vec![c_ev1]);
    let arr = emit_val(
        &mut m,
        b_seq,
        Op::AllocArray {
            shape: Some(arr_shape),
        },
    );
    let c_zero = m.consts.push(Const::Int32(0));
    let c_one = m.consts.push(Const::Int32(1));
    let v_zero = emit_val(&mut m, b_seq, Op::LoadConst(c_zero));
    let v_one = emit_val(&mut m, b_seq, Op::LoadConst(c_one));

    let s_call_rn = m.sym.intern("callRNFunction");
    let fn_call_rn = emit_val(
        &mut m,
        b_seq,
        Op::LoadProp {
            object: rn_inst,
            name: s_call_rn,
        },
    );
    let s_rct = m.sym.intern("RCTDeviceEventEmitter");
    let c_rct = m.consts.push(Const::String(s_rct));
    let v_rct = emit_val(&mut m, b_seq, Op::LoadConst(c_rct));
    let s_emit = m.sym.intern("emit");
    let c_emit = m.consts.push(Const::String(s_emit));
    let v_emit = emit_val(&mut m, b_seq, Op::LoadConst(c_emit));

    // First emit: `arr[1] = p1; rnInstance.callRNFunction("RCTDeviceEventEmitter", "emit", arr);`
    emit_void(
        &mut m,
        b_seq,
        Op::StorePropIdx {
            object: arr,
            index: v_one,
            value: p1,
        },
    );
    let _ = emit_val(
        &mut m,
        b_seq,
        Op::Call {
            callee: fn_call_rn,
            this: Some(rn_inst),
            args: vec![v_rct, v_emit, arr],
            kind: CallKind::Direct,
        },
    );

    // Second emit reusing `arr`: `arr[0] = "evSecond"; arr[1] = p2; callRNFunction(..., arr);`
    let s_ev2 = m.sym.intern("evSecond");
    let c_ev2 = m.consts.push(Const::String(s_ev2));
    let v_ev2 = emit_val(&mut m, b_seq, Op::LoadConst(c_ev2));
    emit_void(
        &mut m,
        b_seq,
        Op::StorePropIdx {
            object: arr,
            index: v_zero,
            value: v_ev2,
        },
    );
    emit_void(
        &mut m,
        b_seq,
        Op::StorePropIdx {
            object: arr,
            index: v_one,
            value: p2,
        },
    );
    let _ = emit_val(
        &mut m,
        b_seq,
        Op::Call {
            callee: fn_call_rn,
            this: Some(rn_inst),
            args: vec![v_rct, v_emit, arr],
            kind: CallKind::Direct,
        },
    );

    // Multi-block diamond: `b_seq` branches to `b_left` (overwrites `arr[1] = p1` and emits)
    // and `b_right` (emits without overwriting `arr[1]`, inheriting `p2` from strict dominator `b_seq`).
    let b_left = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_seq.index()].blocks.push(b_left);
    let b_right = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.functions[f_seq.index()].blocks.push(b_right);

    emit_void(
        &mut m,
        b_seq,
        Op::CondBranch {
            cond,
            true_dest: b_left,
            false_dest: b_right,
        },
    );

    emit_void(
        &mut m,
        b_left,
        Op::StorePropIdx {
            object: arr,
            index: v_one,
            value: p1,
        },
    );
    let _ = emit_val(
        &mut m,
        b_left,
        Op::Call {
            callee: fn_call_rn,
            this: Some(rn_inst),
            args: vec![v_rct, v_emit, arr],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_left, Op::Return { value: None });

    let _ = emit_val(
        &mut m,
        b_right,
        Op::Call {
            callee: fn_call_rn,
            this: Some(rn_inst),
            args: vec![v_rct, v_emit, arr],
            kind: CallKind::Direct,
        },
    );
    emit_void(&mut m, b_right, Op::Return { value: None });

    let surface = extract_ohos_bridge_surface(&m);
    assert_eq!(surface.event_emits.len(), 4);

    // Emit 0 (in `b_seq`): sees `evFirst` (shape) + `p1` (first store)
    assert_eq!(surface.event_emits[0].func, f_seq);
    assert_eq!(
        surface.event_emits[0].event_name.as_deref(),
        Some("evFirst")
    );
    assert_eq!(
        surface.event_emits[0].payload,
        BridgeEventPayload::ArrayElement {
            array: arr,
            index: 1,
            direct_elem: Some(p1),
        }
    );

    // Emit 1 (in `b_seq`): sees `evSecond` + `p2` (overwritten before second call)
    assert_eq!(
        surface.event_emits[1].event_name.as_deref(),
        Some("evSecond")
    );
    assert_eq!(
        surface.event_emits[1].payload,
        BridgeEventPayload::ArrayElement {
            array: arr,
            index: 1,
            direct_elem: Some(p2),
        }
    );

    // Emit 2 (in `b_left`): inherits `evSecond` from `b_seq`, overrides `arr[1]` with `p1`
    assert_eq!(
        surface.event_emits[2].event_name.as_deref(),
        Some("evSecond")
    );
    assert_eq!(
        surface.event_emits[2].payload,
        BridgeEventPayload::ArrayElement {
            array: arr,
            index: 1,
            direct_elem: Some(p1),
        }
    );

    // Emit 3 (in `b_right`): inherits `evSecond` and `p2` from strict dominator `b_seq`
    // (unaffected by sibling branch `b_left`'s `p1` store)
    assert_eq!(
        surface.event_emits[3].event_name.as_deref(),
        Some("evSecond")
    );
    assert_eq!(
        surface.event_emits[3].payload,
        BridgeEventPayload::ArrayElement {
            array: arr,
            index: 1,
            direct_elem: Some(p2),
        }
    );
}

#[test]
fn sendable_literal_buffer_ref_name_pair_and_static_arkts_override_extract_bridge_exports() {
    let mut m = Module::new();
    let g_sym = m.sym.intern("_GLOBAL");
    m.classes.push(ClassData::new(g_sym, g_sym));
    let cid = ClassId::new(0);

    // 1) Sendable `UITurboModule` subclass whose buffer is wrapped in 20 `LiteralBufferRef` hops
    //    and carries:
    //    - instance method `"invokeSync"` (`pair_index = 0 < nonStaticNum = 2`)
    //    - `StaticArkTS` `Modifiers::STATIC` `"getName"` (`pair_index = 1 < nonStaticNum = 2`,
    //      proving the `StaticArkTS` static modifier overrides buffer placement)
    //    - static `"NAME"` string data pair (`pair_index = 2 >= nonStaticNum = 2`)
    //    - trailing `Int32(2)` `nonStaticNum` + sendable field-layout `LiteralBufferRef`
    let (ctor_send, b_csend, _) = push_fn(
        &mut m,
        cid,
        "SendablePayModule",
        FunctionKind::Constructor,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    emit_void(&mut m, b_csend, Op::Return { value: None });

    let (m_invoke, b_inv, _) = push_fn(
        &mut m,
        cid,
        "invokeSync",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        4,
    );
    emit_void(&mut m, b_inv, Op::Return { value: None });

    let (m_static_gn, b_sgn, _) = push_fn(
        &mut m,
        cid,
        "getName",
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        0,
    );
    m.func_mut(m_static_gn).unwrap().frame_abi = FrameAbi::for_static_arkts(true);
    let c_override_name = m
        .consts
        .push(Const::String(m.sym.intern("StaticOverrideBridge")));
    let v_override_name = emit_val(&mut m, b_sgn, Op::LoadConst(c_override_name));
    emit_void(
        &mut m,
        b_sgn,
        Op::Return {
            value: Some(v_override_name),
        },
    );

    let c_k_invoke = m.consts.push(Const::String(m.sym.intern("invokeSync")));
    let c_m_invoke = m.consts.push(Const::MethodRef {
        func: m_invoke,
        kind: LitMethodKind::Method,
    });
    let c_aff1 = m.consts.push(Const::MethodAffiliate(1));

    let c_k_get_name = m.consts.push(Const::String(m.sym.intern("getName")));
    let c_m_get_name = m.consts.push(Const::MethodRef {
        func: m_static_gn,
        kind: LitMethodKind::Method,
    });
    let c_aff0 = m.consts.push(Const::MethodAffiliate(0));

    let c_k_name = m.consts.push(Const::String(m.sym.intern("NAME")));
    let c_v_send_name = m
        .consts
        .push(Const::String(m.sym.intern("SendableDataBridge")));
    let c_non_static = m.consts.push(Const::Int32(2));

    let c_layout_field = m.consts.push(Const::String(m.sym.intern("token")));
    let c_layout_ty = m.consts.push(Const::Int32(0));
    let c_layout_arr = m.consts.push_array(vec![c_layout_field, c_layout_ty]);
    let c_layout_ref = m.consts.push(Const::LiteralBufferRef(c_layout_arr));

    let mut members_send = m.consts.push_array(vec![
        c_k_invoke,
        c_m_invoke,
        c_aff1,
        c_k_get_name,
        c_m_get_name,
        c_aff0,
        c_k_name,
        c_v_send_name,
        c_non_static,
        c_layout_ref,
    ]);
    for _ in 0..20 {
        members_send = m.consts.push(Const::LiteralBufferRef(members_send));
    }

    // 2) `ObjectLiteral`-backed `UITurboModule` subclass with `"NAME"` data pair,
    //    instance `"ping"` method, and static `"helper"` method.
    let (ctor_obj, b_cobj, _) = push_fn(
        &mut m,
        cid,
        "ObjectLitModule",
        FunctionKind::Constructor,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    emit_void(&mut m, b_cobj, Op::Return { value: None });

    let (m_ping, b_ping, _) = push_fn(
        &mut m,
        cid,
        "ping",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    emit_void(&mut m, b_ping, Op::Return { value: None });

    let (m_helper, b_help, _) = push_fn(
        &mut m,
        cid,
        "helper",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    emit_void(&mut m, b_help, Op::Return { value: None });

    let c_v_obj_name = m
        .consts
        .push(Const::String(m.sym.intern("ObjectLiteralBridge")));
    let c_k_ping = m.consts.push(Const::String(m.sym.intern("ping")));
    let c_m_ping = m.consts.push(Const::MethodRef {
        func: m_ping,
        kind: LitMethodKind::Method,
    });
    let c_k_helper = m.consts.push(Const::String(m.sym.intern("helper")));
    let c_m_helper = m.consts.push(Const::MethodRef {
        func: m_helper,
        kind: LitMethodKind::Method,
    });
    let members_obj = m.consts.push_object([
        ObjectEntry::new(c_k_name, c_v_obj_name),
        ObjectEntry::new(c_k_ping, c_m_ping),
        ObjectEntry::new(c_k_helper, c_m_helper),
    ]);

    let (_, b_main, _) = push_fn(
        &mut m,
        cid,
        "func_main_0",
        FunctionKind::Function,
        Dialect::DynamicEcma,
        Modifiers::PUBLIC,
        3,
    );
    let s_tb = m.sym.intern("UITurboModule");
    let tb_base = emit_val(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_tb,
            default: None,
        },
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: ctor_send,
            heritage: Some(tb_base),
            members: members_send,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let _ = emit_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_obj,
            heritage: Some(tb_base),
            members: members_obj,
            member_attrs: vec![
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
            ],
            count: 0,
        })),
    );
    emit_void(&mut m, b_main, Op::Return { value: None });

    assert!(verify_module(&m).is_ok());

    let surface = extract_ohos_bridge_surface(&m);
    let find_export = |reg_name: &str| {
        surface
            .module_exports
            .iter()
            .find(|e| e.registered_names.iter().any(|n| n == reg_name))
            .unwrap_or_else(|| panic!("missing bridge export `{reg_name}` in {surface:?}"))
    };

    for send_name in ["SendableDataBridge", "StaticOverrideBridge"] {
        let exp = find_export(send_name);
        assert_eq!(exp.class_name, "SendablePayModule");
        assert_eq!(exp.ctor, Some(ctor_send));
        assert_eq!(exp.methods.get("invokeSync"), Some(&vec![m_invoke]));
        assert!(
            !exp.methods.contains_key("getName"),
            "StaticArkTS static `getName` must not be exposed as an instance bridge method"
        );
    }

    let obj_exp = find_export("ObjectLiteralBridge");
    assert_eq!(obj_exp.class_name, "ObjectLitModule");
    assert_eq!(obj_exp.ctor, Some(ctor_obj));
    assert_eq!(obj_exp.methods.get("ping"), Some(&vec![m_ping]));
    assert!(!obj_exp.methods.contains_key("helper"));
}
