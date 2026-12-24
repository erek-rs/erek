//! Hermetic L1 integration tests for `Dialect::StaticArkTS` IFDS taint analysis,
//! virtual dispatch PTA receiver narrowing, `D5` singleton strong-update field
//! overwrite sanitization, static fields (`<cctor>`, inheritance, & external stub
//! canonicalization), typed arrays, casts/null-checks/async ops, engine-neutral
//! static stdlib summaries (`StringBuilder`, `String`, `escompat.JSON`,
//! `Promise.then` + static lambda closures), bidirectional cross-dialect
//! `DynamicEcma` <-> `StaticArkTS` calls, `PlatformNameRules::static_callee_candidates`,
//! witness path replay, and `256 KiB`-stack scaling.

use std::sync::Arc;

use erek_analysis::module_link::merge_ir_modules;
use erek_ir::consts::Const;
use erek_ir::frame::FrameAbi;
use erek_ir::function::{
    Block, Catch, Edge, EdgeKind, FunctionData, Inst, TryRegion, Value, ValueDef,
};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, Dialect, FieldData, FuncRole, FunctionKind, Modifiers, Module, Signature,
    SourceLang,
};
use erek_ir::op::{
    CallKind, EtsAsyncKind, Op, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy, StaticScalarTy,
};
use erek_ir::ty::{StaticTy, Ty};
use erek_taint::{
    AnalysisPlatform, CompositeNameRules, PlatformNameRules, SinkSpec, SourceSpec, SummaryRule,
    TaintConfig, TaintPlatformModel, run_taint,
};

fn new_static_module() -> Module {
    Module::with_dialect(Dialect::StaticArkTS)
}

fn add_static_class(
    m: &mut Module,
    descriptor: &str,
    name: &str,
    modifiers: Modifiers,
    role: ClassRole,
    super_class: Option<ClassId>,
    interfaces: Vec<ClassId>,
) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let desc_sym = m.sym.intern(descriptor);
    let name_sym = m.sym.intern(name);
    let mut cls = ClassData::new(desc_sym, name_sym);
    cls.modifiers = modifiers;
    cls.source_lang = SourceLang::ArkTS;
    cls.role = role;
    cls.super_class = super_class;
    cls.interfaces = interfaces;
    m.classes.push(cls);
    cid
}

fn add_static_field(
    m: &mut Module,
    class_id: ClassId,
    name: &str,
    ty: Ty,
    is_static: bool,
) -> FieldId {
    let fid = FieldId::new(m.classes[class_id.index()].fields.len() as u32);
    let name_sym = m.sym.intern(name);
    let modifiers = if is_static {
        Modifiers::PUBLIC.union(Modifiers::STATIC)
    } else {
        Modifiers::PUBLIC
    };
    m.classes[class_id.index()].fields.push(FieldData {
        name: name_sym,
        ty,
        modifiers,
        initial_value: None,
        annotations: Vec::new(),
    });
    fid
}

#[expect(
    clippy::too_many_arguments,
    reason = "test fixture builder mirrors full static method metadata"
)]
fn add_static_method(
    m: &mut Module,
    class_id: ClassId,
    name: &str,
    kind: FunctionKind,
    modifiers: Modifiers,
    role: FuncRole,
    explicit_param_tys: Vec<Ty>,
    return_ty: Option<Ty>,
) -> (FuncId, Vec<ValueId>, Option<BlockId>) {
    let fid = FuncId::new(m.functions.len() as u32);
    let name_sym = m.sym.intern(name);
    let is_static = modifiers.contains(Modifiers::STATIC);
    let mut fd = FunctionData::with_dialect_and_modifiers(
        class_id,
        name_sym,
        kind,
        Dialect::StaticArkTS,
        modifiers,
    );
    fd.role = role;
    fd.frame_abi = FrameAbi::for_static_arkts(is_static);

    let mut full_param_tys = Vec::with_capacity(usize::from(!is_static) + explicit_param_tys.len());
    if !is_static {
        full_param_tys.push(Ty::Static(StaticTy::Reference(class_id)));
    }
    full_param_tys.extend(explicit_param_tys);

    let mut param_vals = Vec::with_capacity(full_param_tys.len());
    for (idx, pty) in full_param_tys.iter().enumerate() {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx as u16),
            ty: pty.clone(),
        });
        param_vals.push(vid);
    }
    fd.params = param_vals.clone();
    fd.sig = Some(Signature {
        return_ty,
        param_tys: full_param_tys,
    });
    let is_bodyless = fd.is_bodyless();
    m.functions.push(fd);
    m.classes[class_id.index()].methods.push(fid);

    let entry_bb = if is_bodyless {
        None
    } else {
        Some(alloc_block(m, fid))
    };
    (fid, param_vals, entry_bb)
}

fn alloc_block(m: &mut Module, fid: FuncId) -> BlockId {
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(fid).expect("func").blocks.push(bid);
    bid
}

fn link_edge(m: &mut Module, from: BlockId, to: BlockId, kind: EdgeKind) {
    m.block_mut(to)
        .expect("block")
        .preds
        .push(Edge { from, kind });
}

fn emit_typed(m: &mut Module, b: BlockId, op: Op, ty: Ty) -> (InstId, ValueId) {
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
        ty,
    });
    m.block_mut(b).expect("block").insts.push(iid);
    (iid, vid)
}

fn emit_no_res(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.block_mut(b).expect("block").insts.push(iid);
    iid
}

fn emit_i32_const(m: &mut Module, b: BlockId, val: i32) -> ValueId {
    let cid = m.consts.push(Const::Int32(val as u32));
    emit_typed(m, b, Op::LoadConst(cid), Ty::Static(StaticTy::I32)).1
}

fn emit_string_const(m: &mut Module, b: BlockId, text: &str, str_cid: ClassId) -> ValueId {
    let sym = m.sym.intern(text);
    let cid = m.consts.push(Const::String(sym));
    emit_typed(
        m,
        b,
        Op::LoadConst(cid),
        Ty::Static(StaticTy::Reference(str_cid)),
    )
    .1
}

fn assert_valid_ir(m: &Module, label: &str) {
    let report = erek_ir::verify_module(m);
    assert!(
        report.is_ok(),
        "{label} failed verify_module: {:?}",
        report.errors
    );
}

// ── 1. Virtual Dispatch PTA Narrowing, EtsCallByName, Param ABI & D5 Strong Update ──

#[test]
fn static_virtual_dispatch_pta_narrowing_and_d5_strong_update_sanitization() {
    let mut m = new_static_module();
    let glob_cid = add_static_class(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let void_ty = Ty::Static(StaticTy::Void);

    let src_cid = add_static_class(
        &mut m,
        "Lpkg/Source;",
        "pkg.Source",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (read_secret_fid, _, _) = add_static_method(
        &mut m,
        src_cid,
        "readSecret",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let audit_cid = add_static_class(
        &mut m,
        "Lpkg/Audit;",
        "pkg.Audit",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut make_sink = |name: &str| -> FuncId {
        add_static_method(
            &mut m,
            audit_cid,
            name,
            FunctionKind::Function,
            Modifiers::PUBLIC
                .union(Modifiers::STATIC)
                .union(Modifiers::EXTERNAL),
            FuncRole::Normal,
            vec![str_ty.clone()],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_a_fid = make_sink("sinkA");
    let sink_b_fid = make_sink("sinkB");
    let sink_by_name_fid = make_sink("sinkByName");
    let sink_sanitized_fid = make_sink("sinkSanitized");
    let sink_clean_inst_fid = make_sink("sinkCleanInstance");
    let sink_param_user_fid = make_sink("sinkParamUser");
    let sink_param_this_fid = make_sink("sinkParamThis");

    // Base class `Lpkg/Sender;` with virtual `send(this)`
    let sender_cid = add_static_class(
        &mut m,
        "Lpkg/Sender;",
        "pkg.Sender",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (base_send_fid, _, b_base_send) = add_static_method(
        &mut m,
        sender_cid,
        "send",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    emit_no_res(&mut m, b_base_send.unwrap(), Op::Return { value: None });

    // `ImplA extends Sender` with `payload: String`
    let impl_a_cid = add_static_class(
        &mut m,
        "Lpkg/ImplA;",
        "pkg.ImplA",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(sender_cid),
        Vec::new(),
    );
    let payload_field = add_static_field(&mut m, impl_a_cid, "payload", str_ty.clone(), false);
    let (impl_a_ctor, a_ctor_params, b_a_ctor) = add_static_method(
        &mut m,
        impl_a_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ac = b_a_ctor.unwrap();
    emit_no_res(
        &mut m,
        b_ac,
        Op::StoreField {
            obj: a_ctor_params[0],
            class: impl_a_cid,
            field: payload_field,
            val: a_ctor_params[1],
        },
    );
    emit_no_res(&mut m, b_ac, Op::Return { value: None });

    let (_impl_a_send, a_send_params, b_a_send) = add_static_method(
        &mut m,
        impl_a_cid,
        "send",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_as = b_a_send.unwrap();
    let (_, loaded_a) = emit_typed(
        &mut m,
        b_as,
        Op::LoadField {
            obj: a_send_params[0],
            class: impl_a_cid,
            field: payload_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_as,
        Op::CallStatic {
            callee: sink_a_fid,
            args: Box::new([loaded_a]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_as, Op::Return { value: None });

    let (_impl_a_deliver, a_deliv_params, b_a_deliv) = add_static_method(
        &mut m,
        impl_a_cid,
        "deliver",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ad = b_a_deliv.unwrap();
    let payload_sym = m.sym.intern("payload");
    let (_, loaded_by_name) = emit_typed(
        &mut m,
        b_ad,
        Op::EtsLoadByName {
            obj: a_deliv_params[0],
            field: payload_sym,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_ad,
        Op::CallStatic {
            callee: sink_by_name_fid,
            args: Box::new([loaded_by_name]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_ad, Op::Return { value: None });

    // Sibling `ImplB extends Sender` overriding `send(this)` -> `sinkB`
    let impl_b_cid = add_static_class(
        &mut m,
        "Lpkg/ImplB;",
        "pkg.ImplB",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(sender_cid),
        Vec::new(),
    );
    let b_field = add_static_field(&mut m, impl_b_cid, "payload", str_ty.clone(), false);
    let (_impl_b_send, b_send_params, b_b_send) = add_static_method(
        &mut m,
        impl_b_cid,
        "send",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_bs = b_b_send.unwrap();
    let (_, loaded_b) = emit_typed(
        &mut m,
        b_bs,
        Op::LoadField {
            obj: b_send_params[0],
            class: impl_b_cid,
            field: b_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_bs,
        Op::CallStatic {
            callee: sink_b_fid,
            args: Box::new([loaded_b]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_bs, Op::Return { value: None });

    // Instance method `handleInput(this, userArg)` testing `SourceSpec::FunctionParams { params: Some([0]) }`
    // where `params[0]` is `this` and `params[1]` is visible user formal `0` (`implicit_this = 1`).
    let (_handle_fid, h_params, b_handle) = add_static_method(
        &mut m,
        impl_a_cid,
        "handleInput",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_h = b_handle.unwrap();
    let (_, this_payload) = emit_typed(
        &mut m,
        b_h,
        Op::LoadField {
            obj: h_params[0],
            class: impl_a_cid,
            field: payload_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_h,
        Op::CallStatic {
            callee: sink_param_this_fid,
            args: Box::new([this_payload]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_h,
        Op::CallStatic {
            callee: sink_param_user_fid,
            args: Box::new([h_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_h, Op::Return { value: None });

    // Single-execution module initializer `ETSGLOBAL.<cctor>()` (`FuncRole::ModuleInit`)
    let (_, _, b_main_opt) = add_static_method(
        &mut m,
        glob_cid,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_main = b_main_opt.unwrap();
    let (_, secret) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: read_secret_fid,
            args: Box::new([]),
        },
        str_ty.clone(),
    );

    // 1) `a1 = new ImplA(secret)` upcast via `CheckCast` to `Sender`, dispatched via `CallVirt(Sender.send)`
    //    and `EtsCallByName("deliver")`.
    let (_, a1) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: impl_a_cid },
        Ty::Static(StaticTy::Reference(impl_a_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_a_ctor,
            args: Box::new([a1, secret]),
        },
        void_ty.clone(),
    );
    let (_, a1_as_sender) = emit_typed(
        &mut m,
        b_main,
        Op::CheckCast {
            val: a1,
            target: sender_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(sender_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: base_send_fid,
            receiver: a1_as_sender,
            args: Box::new([]),
        },
        void_ty.clone(),
    );
    let clean_tag = emit_string_const(&mut m, b_main, "tag", str_cid);
    let deliver_sym = m.sym.intern("deliver");
    emit_typed(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: a1_as_sender,
            method: deliver_sym,
            args: Box::new([clean_tag]),
        },
        void_ty.clone(),
    );

    // 2) `a2 = new ImplA(secret); a2.payload = "clean"` (`D5` singleton strong-update overwrite!)
    let (_, a2) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: impl_a_cid },
        Ty::Static(StaticTy::Reference(impl_a_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_a_ctor,
            args: Box::new([a2, secret]),
        },
        void_ty.clone(),
    );
    let clean_str = emit_string_const(&mut m, b_main, "sanitized", str_cid);
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: a2,
            class: impl_a_cid,
            field: payload_field,
            val: clean_str,
        },
    );
    let (_, after_overwrite) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: a2,
            class: impl_a_cid,
            field: payload_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_sanitized_fid,
            args: Box::new([after_overwrite]),
        },
        void_ty.clone(),
    );

    // 2b) `a2_aliased = new ImplA(secret); a2_cast = CheckCast(EtsNullCheck(Mov(a2_aliased)));`
    //     `a2_cast.payload = "sanitized"` must strong-kill BOTH `Local(a2_aliased).payload`
    //     and `Heap(Site { site: new_a2_aliased, weak: false }).payload` (`D5`)!
    let impl_a_ref_ty = Ty::Static(StaticTy::Reference(impl_a_cid));
    let (_, a2_aliased) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: impl_a_cid },
        impl_a_ref_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_a_ctor,
            args: Box::new([a2_aliased, secret]),
        },
        void_ty.clone(),
    );
    let (_, a2_mov) = emit_typed(
        &mut m,
        b_main,
        Op::Mov { src: a2_aliased },
        impl_a_ref_ty.clone(),
    );
    emit_no_res(&mut m, b_main, Op::EtsNullCheck { val: a2_mov });
    let (_, a2_cast) = emit_typed(
        &mut m,
        b_main,
        Op::CheckCast {
            val: a2_mov,
            target: impl_a_cid,
            non_null: true,
        },
        impl_a_ref_ty,
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: a2_cast,
            class: impl_a_cid,
            field: payload_field,
            val: clean_str,
        },
    );
    let (_, after_alias_on_orig) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: a2_aliased,
            class: impl_a_cid,
            field: payload_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_sanitized_fid,
            args: Box::new([after_alias_on_orig]),
        },
        void_ty.clone(),
    );
    let (_, after_alias_on_cast) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: a2_cast,
            class: impl_a_cid,
            field: payload_field,
        },
        str_ty,
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_sanitized_fid,
            args: Box::new([after_alias_on_cast]),
        },
        void_ty.clone(),
    );

    // 3) `a3 = new ImplA("clean")` must NOT receive cross-instance constructor taint from `a1`/`a2`!
    let (_, a3) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: impl_a_cid },
        Ty::Static(StaticTy::Reference(impl_a_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_a_ctor,
            args: Box::new([a3, clean_str]),
        },
        void_ty.clone(),
    );
    let (_, clean_inst_payload) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: a3,
            class: impl_a_cid,
            field: payload_field,
        },
        Ty::Static(StaticTy::Reference(str_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_clean_inst_fid,
            args: Box::new([clean_inst_payload]),
        },
        void_ty,
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert_valid_ir(&m, "virtual dispatch & D5 strong update module");

    for rung in [1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::CallReturn {
                    name: "pkg.Source.readSecret".to_owned(),
                },
                SourceSpec::FunctionParams {
                    name: "pkg.ImplA.handleInput".to_owned(),
                    params: Some(vec![0]),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "pkg.Audit.sinkA".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkB".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkByName".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkSanitized".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkCleanInstance".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkParamUser".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkParamThis".to_owned(),
                },
            ],
            alias_rung: rung,
            seed_all_functions: true,
            ..TaintConfig::default()
        };
        let report = run_taint(&m, &cfg);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        assert!(
            hit_sinks.contains(&"pkg.Audit.sinkA"),
            "rung {rung}: ImplA::send must receive taint via CallVirt: {hit_sinks:?}"
        );
        assert!(
            hit_sinks.contains(&"pkg.Audit.sinkByName"),
            "rung {rung}: ImplA::deliver must receive taint via EtsCallByName: {hit_sinks:?}"
        );
        assert!(
            hit_sinks.contains(&"pkg.Audit.sinkParamUser"),
            "rung {rung}: visible user formal 0 (params[1]) must be seeded on instance method: {hit_sinks:?}"
        );
        assert!(
            !hit_sinks.contains(&"pkg.Audit.sinkB"),
            "rung {rung}: sibling ImplB::send must NOT receive ImplA receiver taint: {hit_sinks:?}"
        );
        assert!(
            !hit_sinks.contains(&"pkg.Audit.sinkSanitized"),
            "rung {rung}: D5 singleton StoreField overwrite must sanitize a2.payload: {hit_sinks:?}"
        );
        assert!(
            !hit_sinks.contains(&"pkg.Audit.sinkCleanInstance"),
            "rung {rung}: clean new ImplA(clean) instance must NOT be polluted by sibling ctor call: {hit_sinks:?}"
        );
        assert!(
            !hit_sinks.contains(&"pkg.Audit.sinkParamThis"),
            "rung {rung}: FunctionParams([0]) must NOT seed implicit `this` (params[0]): {hit_sinks:?}"
        );
    }
}

// ── 2. Static Fields, Typed Arrays, Casts/NullCheck/Async, & Negative Controls ──

#[test]
fn static_fields_typed_arrays_casts_async_and_scalar_negative_controls() {
    let mut m = new_static_module();
    let glob_cid = add_static_class(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let void_ty = Ty::Static(StaticTy::Void);
    let bool_ty = Ty::Static(StaticTy::U1);
    let i32_ty = Ty::Static(StaticTy::I32);

    let src_cid = add_static_class(
        &mut m,
        "Lpkg/Source;",
        "pkg.Source",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (src_str_fid, _, _) = add_static_method(
        &mut m,
        src_cid,
        "secretToken",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (src_len_fid, _, _) = add_static_method(
        &mut m,
        src_cid,
        "taintedLen",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(i32_ty.clone()),
    );

    let audit_cid = add_static_class(
        &mut m,
        "Lpkg/Audit;",
        "pkg.Audit",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut make_sink = |name: &str, arg_ty: Ty| -> FuncId {
        add_static_method(
            &mut m,
            audit_cid,
            name,
            FunctionKind::Function,
            Modifiers::PUBLIC
                .union(Modifiers::STATIC)
                .union(Modifiers::EXTERNAL),
            FuncRole::Normal,
            vec![arg_ty],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_static_tok = make_sink("sinkStaticTok", str_ty.clone());
    let sink_static_safe = make_sink("sinkStaticSafe", str_ty.clone());
    let sink_arr_tok = make_sink("sinkArrTok", str_ty.clone());
    let sink_arr_safe = make_sink("sinkArrSafe", str_ty.clone());
    let sink_tainted_len_arr = make_sink("sinkTaintedLenArr", str_ty.clone());
    let sink_cast_async_tok = make_sink("sinkCastAsyncTok", str_ty.clone());
    let sink_cast_async_safe = make_sink("sinkCastAsyncSafe", str_ty.clone());
    let sink_caught_reject = make_sink("sinkCaughtReject", str_ty.clone());
    let sink_neg_bool = make_sink("sinkNegBool", bool_ty.clone());
    let sink_neg_i32 = make_sink("sinkNegI32", i32_ty.clone());
    let sink_neg_typeof = make_sink("sinkNegTypeof", str_ty.clone());

    // Carrier class `Lpkg/Credential;` with `.token` and `.safe`
    let cred_base_cid = add_static_class(
        &mut m,
        "Lpkg/CredBase;",
        "pkg.CredBase",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let cred_cid = add_static_class(
        &mut m,
        "Lpkg/Credential;",
        "pkg.Credential",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(cred_base_cid),
        Vec::new(),
    );
    let cred_ty = Ty::Static(StaticTy::Reference(cred_cid));
    let tok_field = add_static_field(&mut m, cred_cid, "token", str_ty.clone(), false);
    let safe_field = add_static_field(&mut m, cred_cid, "safe", str_ty.clone(), false);

    // Static field holder hierarchy: `BaseHolder` declares `static current: Credential`,
    // `SubHolder extends BaseHolder`, plus an `EXTERNAL` duplicate stub of `BaseHolder`!
    let base_holder_cid = add_static_class(
        &mut m,
        "Lpkg/BaseHolder;",
        "pkg.BaseHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let _base_static_field =
        add_static_field(&mut m, base_holder_cid, "current", cred_ty.clone(), true);
    let sub_holder_cid = add_static_class(
        &mut m,
        "Lpkg/SubHolder;",
        "pkg.SubHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(base_holder_cid),
        Vec::new(),
    );
    let sub_inherited_field =
        add_static_field(&mut m, sub_holder_cid, "current", cred_ty.clone(), true);
    let ext_holder_stub = add_static_class(
        &mut m,
        "Lpkg/BaseHolder;",
        "pkg.BaseHolder",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let ext_stub_field =
        add_static_field(&mut m, ext_holder_stub, "current", cred_ty.clone(), true);

    // `<cctor>` on `BaseHolder` initializes `SubHolder.current` with a tainted `Credential`!
    let (_, _, b_cctor_opt) = add_static_method(
        &mut m,
        base_holder_cid,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_cctor = b_cctor_opt.unwrap();
    let (_, cctor_sec) = emit_typed(
        &mut m,
        b_cctor,
        Op::CallStatic {
            callee: src_str_fid,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let clean_cctor = emit_string_const(&mut m, b_cctor, "public", str_cid);
    let (_, cred_obj) = emit_typed(
        &mut m,
        b_cctor,
        Op::NewObject { class: cred_cid },
        cred_ty.clone(),
    );
    emit_no_res(
        &mut m,
        b_cctor,
        Op::StoreField {
            obj: cred_obj,
            class: cred_cid,
            field: tok_field,
            val: cctor_sec,
        },
    );
    emit_no_res(
        &mut m,
        b_cctor,
        Op::StoreField {
            obj: cred_obj,
            class: cred_cid,
            field: safe_field,
            val: clean_cctor,
        },
    );
    emit_no_res(
        &mut m,
        b_cctor,
        Op::StoreStaticField {
            class: sub_holder_cid,
            field: sub_inherited_field,
            val: cred_obj,
        },
    );
    emit_no_res(&mut m, b_cctor, Op::Return { value: None });

    // Helper function reading `LoadStaticField` via duplicate `EXTERNAL` stub `ext_holder_stub`
    let (read_static_helper, _, b_rsh_opt) = add_static_method(
        &mut m,
        glob_cid,
        "readStaticState",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_rsh = b_rsh_opt.unwrap();
    let (_, loaded_cred_stub) = emit_typed(
        &mut m,
        b_rsh,
        Op::LoadStaticField {
            class: ext_holder_stub,
            field: ext_stub_field,
        },
        cred_ty.clone(),
    );
    let (_, st_tok) = emit_typed(
        &mut m,
        b_rsh,
        Op::LoadField {
            obj: loaded_cred_stub,
            class: cred_cid,
            field: tok_field,
        },
        str_ty.clone(),
    );
    let (_, st_safe) = emit_typed(
        &mut m,
        b_rsh,
        Op::LoadField {
            obj: loaded_cred_stub,
            class: cred_cid,
            field: safe_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_rsh,
        Op::CallStatic {
            callee: sink_static_tok,
            args: Box::new([st_tok]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_rsh,
        Op::CallStatic {
            callee: sink_static_safe,
            args: Box::new([st_safe]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_rsh, Op::Return { value: None });

    // Main entrypoint exercising arrays, casts, null checks, async ops, try/catch Reject, and scalar queries
    let (main_fid, _, b_main_opt) = add_static_method(
        &mut m,
        glob_cid,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_main = b_main_opt.unwrap();
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: read_static_helper,
            args: Box::new([]),
        },
        void_ty.clone(),
    );

    let (_, sec) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: src_str_fid,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let clean = emit_string_const(&mut m, b_main, "clean_val", str_cid);
    let idx0 = emit_i32_const(&mut m, b_main, 0);

    // Negative control A: `NewArray` with TAINTED `len` storing clean element must NOT taint elements!
    let (_, tainted_len) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: src_len_fid,
            args: Box::new([]),
        },
        i32_ty.clone(),
    );
    let arr_str_cid = add_static_class(
        &mut m,
        "[Lstd/core/String;",
        "std.core.String[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let arr_str_ty = Ty::Static(StaticTy::Reference(arr_str_cid));
    let (_, arr_clean) = emit_typed(
        &mut m,
        b_main,
        Op::NewArray {
            array_class: arr_str_cid,
            len: tainted_len,
        },
        arr_str_ty,
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_clean,
            idx: idx0,
            val: clean,
        },
    );
    let (_, elem_from_tainted_len) = emit_typed(
        &mut m,
        b_main,
        Op::LoadElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_clean,
            idx: idx0,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_tainted_len_arr,
            args: Box::new([elem_from_tainted_len]),
        },
        void_ty.clone(),
    );

    // Typed array `Credential[]`: `StoreElem` + `LoadElem` preserves `.token` vs `.safe` field chain!
    let arr_cred_cid = add_static_class(
        &mut m,
        "[Lpkg/Credential;",
        "pkg.Credential[]",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let arr_cred_ty = Ty::Static(StaticTy::Reference(arr_cred_cid));
    let len1 = emit_i32_const(&mut m, b_main, 1);
    let (_, item) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: cred_cid },
        cred_ty.clone(),
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: item,
            class: cred_cid,
            field: tok_field,
            val: sec,
        },
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: item,
            class: cred_cid,
            field: safe_field,
            val: clean,
        },
    );
    let (_, cred_arr) = emit_typed(
        &mut m,
        b_main,
        Op::NewArray {
            array_class: arr_cred_cid,
            len: len1,
        },
        arr_cred_ty,
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: cred_arr,
            idx: idx0,
            val: item,
        },
    );
    let (_, loaded_elem) = emit_typed(
        &mut m,
        b_main,
        Op::LoadElem {
            elem_ty: StaticElemTy::Ref,
            arr: cred_arr,
            idx: idx0,
        },
        cred_ty.clone(),
    );
    let (_, arr_tok) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: loaded_elem,
            class: cred_cid,
            field: tok_field,
        },
        str_ty.clone(),
    );
    let (_, arr_safe) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: loaded_elem,
            class: cred_cid,
            field: safe_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_arr_tok,
            args: Box::new([arr_tok]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_arr_safe,
            args: Box::new([arr_safe]),
        },
        void_ty.clone(),
    );

    // `CheckCast` + `EtsNullCheck` + `EtsAsyncOp(Resolve -> Await)` preserve `.token` field chain!
    emit_no_res(&mut m, b_main, Op::EtsNullCheck { val: loaded_elem });
    let (_, casted_base) = emit_typed(
        &mut m,
        b_main,
        Op::CheckCast {
            val: loaded_elem,
            target: cred_base_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(cred_base_cid)),
    );
    let (_, casted_back) = emit_typed(
        &mut m,
        b_main,
        Op::CheckCast {
            val: casted_base,
            target: cred_cid,
            non_null: false,
        },
        cred_ty.clone(),
    );
    let (_, resolved_async) = emit_typed(
        &mut m,
        b_main,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Resolve,
            arg: Some(casted_back),
        },
        cred_ty.clone(),
    );
    let (_, awaited_cred) = emit_typed(
        &mut m,
        b_main,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Await,
            arg: Some(resolved_async),
        },
        cred_ty,
    );
    let (_, ca_tok) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: awaited_cred,
            class: cred_cid,
            field: tok_field,
        },
        str_ty.clone(),
    );
    let (_, ca_safe) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: awaited_cred,
            class: cred_cid,
            field: safe_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_cast_async_tok,
            args: Box::new([ca_tok]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_cast_async_safe,
            args: Box::new([ca_safe]),
        },
        void_ty.clone(),
    );

    // Negative controls B: `StaticInstanceOf`, `EtsTypeOf`, `EtsEquals`, `EtsIsTrue`,
    // `EtsIsNullValue`, `ArrayLen`, `StaticCompare`, `StaticBinary(Cmp)` MUST NOT leak taint!
    let (_, is_inst) = emit_typed(
        &mut m,
        b_main,
        Op::StaticInstanceOf {
            val: item,
            target: cred_cid,
        },
        bool_ty.clone(),
    );
    let (_, eq_res) = emit_typed(
        &mut m,
        b_main,
        Op::EtsEquals {
            strict: true,
            lhs: sec,
            rhs: clean,
        },
        bool_ty.clone(),
    );
    let (_, is_null) = emit_typed(
        &mut m,
        b_main,
        Op::EtsIsNullValue { val: sec },
        bool_ty.clone(),
    );
    let (_, is_true) = emit_typed(&mut m, b_main, Op::EtsIsTrue { val: sec }, bool_ty.clone());
    let (_, cmp_res) = emit_typed(
        &mut m,
        b_main,
        Op::StaticCompare {
            ty: StaticCmpTy::I32,
            op: StaticCmpOp::Eq,
            lhs: tainted_len,
            rhs: idx0,
        },
        bool_ty,
    );
    for bv in [is_inst, eq_res, is_null, is_true, cmp_res] {
        emit_typed(
            &mut m,
            b_main,
            Op::CallStatic {
                callee: sink_neg_bool,
                args: Box::new([bv]),
            },
            void_ty.clone(),
        );
    }
    let (_, arr_len_v) = emit_typed(
        &mut m,
        b_main,
        Op::ArrayLen { arr: cred_arr },
        i32_ty.clone(),
    );
    let (_, three_way) = emit_typed(
        &mut m,
        b_main,
        Op::StaticBinary {
            ty: StaticScalarTy::I32,
            op: StaticBinOp::Cmp,
            lhs: tainted_len,
            rhs: idx0,
        },
        i32_ty,
    );
    for iv in [arr_len_v, three_way] {
        emit_typed(
            &mut m,
            b_main,
            Op::CallStatic {
                callee: sink_neg_i32,
                args: Box::new([iv]),
            },
            void_ty.clone(),
        );
    }
    let (_, typeof_v) = emit_typed(&mut m, b_main, Op::EtsTypeOf { val: sec }, str_ty.clone());
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_neg_typeof,
            args: Box::new([typeof_v]),
        },
        void_ty.clone(),
    );

    // Protected `TryRegion` catching `EtsAsyncOp(Reject, Some(sec))`!
    let b_try = alloc_block(&mut m, main_fid);
    let b_catch = alloc_block(&mut m, main_fid);
    let b_done = alloc_block(&mut m, main_fid);
    emit_no_res(&mut m, b_main, Op::Branch { dest: b_try });
    link_edge(&mut m, b_main, b_try, EdgeKind::Normal);

    emit_typed(
        &mut m,
        b_try,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Reject,
            arg: Some(sec),
        },
        str_ty.clone(),
    );
    emit_no_res(&mut m, b_try, Op::Branch { dest: b_done });
    link_edge(&mut m, b_try, b_done, EdgeKind::Normal);
    link_edge(&mut m, b_try, b_catch, EdgeKind::Exceptional);

    let exc_val = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: str_ty,
    });
    m.func_mut(main_fid).unwrap().try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            type_class: None,
            handler: b_catch,
            exception: exc_val,
        }],
    });
    emit_typed(
        &mut m,
        b_catch,
        Op::CallStatic {
            callee: sink_caught_reject,
            args: Box::new([exc_val]),
        },
        void_ty,
    );
    emit_no_res(&mut m, b_catch, Op::Branch { dest: b_done });
    link_edge(&mut m, b_catch, b_done, EdgeKind::Normal);
    emit_no_res(&mut m, b_done, Op::Return { value: None });

    assert_valid_ir(
        &m,
        "static fields, arrays, casts, async, & negative controls",
    );

    for rung in [0u8, 1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::CallReturn {
                    name: "pkg.Source.secretToken".to_owned(),
                },
                SourceSpec::CallReturn {
                    name: "pkg.Source.taintedLen".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "pkg.Audit.sinkStaticTok".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkStaticSafe".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkArrTok".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkArrSafe".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkTaintedLenArr".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkCastAsyncTok".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkCastAsyncSafe".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkCaughtReject".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkNegBool".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkNegI32".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkNegTypeof".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let report = run_taint(&m, &cfg);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        for expected in [
            "pkg.Audit.sinkStaticTok",
            "pkg.Audit.sinkArrTok",
            "pkg.Audit.sinkCastAsyncTok",
            "pkg.Audit.sinkCaughtReject",
        ] {
            assert!(
                hit_sinks.contains(&expected),
                "rung {rung}: expected hit on {expected}, got {hit_sinks:?}"
            );
        }
        for forbidden in [
            "pkg.Audit.sinkStaticSafe",
            "pkg.Audit.sinkArrSafe",
            "pkg.Audit.sinkTaintedLenArr",
            "pkg.Audit.sinkCastAsyncSafe",
            "pkg.Audit.sinkNegBool",
            "pkg.Audit.sinkNegI32",
            "pkg.Audit.sinkNegTypeof",
        ] {
            assert!(
                !hit_sinks.contains(&forbidden),
                "rung {rung}: unexpected false-positive leak on {forbidden}: {hit_sinks:?}"
            );
        }
    }
}

// ── 3. Static Stdlib Summaries (`StringBuilder`, `String`, `JSON`, `Promise.then`) & Lambda Captures ──

#[test]
fn static_stdlib_summaries_and_lambda_closure_callback_gaps() {
    let mut m = new_static_module();
    let glob_cid = add_static_class(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let sb_cid = add_static_class(
        &mut m,
        "Lstd/core/StringBuilder;",
        "std.core.StringBuilder",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let json_cid = add_static_class(
        &mut m,
        "Lescompat/JSON;",
        "escompat.JSON",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let prom_cid = add_static_class(
        &mut m,
        "Lstd/core/Promise;",
        "std.core.Promise",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );

    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let sb_ty = Ty::Static(StaticTy::Reference(sb_cid));
    let prom_ty = Ty::Static(StaticTy::Reference(prom_cid));
    let void_ty = Ty::Static(StaticTy::Void);

    // External stdlib declarations
    let (sb_ctor0, _, _) = add_static_method(
        &mut m,
        sb_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let (sb_ctor1, _, _) = add_static_method(
        &mut m,
        sb_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let (sb_append, _, _) = add_static_method(
        &mut m,
        sb_cid,
        "append",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(sb_ty.clone()),
    );
    let (sb_to_string, _, _) = add_static_method(
        &mut m,
        sb_cid,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (str_concat, _, _) = add_static_method(
        &mut m,
        str_cid,
        "concat",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(str_ty.clone()),
    );
    let (json_stringify, _, _) = add_static_method(
        &mut m,
        json_cid,
        "stringify",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(str_ty.clone()),
    );
    let (json_parse, _, _) = add_static_method(
        &mut m,
        json_cid,
        "parse",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(str_ty.clone()),
    );

    // Static lambda class `Lpkg/ThenLambda;` with captured field `captured: String` and `invoke(this, payload)`
    let lambda_cid = add_static_class(
        &mut m,
        "Lpkg/ThenLambda;",
        "pkg.ThenLambda",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let lambda_ty = Ty::Static(StaticTy::Reference(lambda_cid));
    let cap_field = add_static_field(&mut m, lambda_cid, "captured", str_ty.clone(), false);

    let (prom_then, _, _) = add_static_method(
        &mut m,
        prom_cid,
        "then",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![lambda_ty.clone()],
        Some(prom_ty.clone()),
    );

    // Sources & sinks
    let src_cid = add_static_class(
        &mut m,
        "Lpkg/Source;",
        "pkg.Source",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (src_secret_fid, _, _) = add_static_method(
        &mut m,
        src_cid,
        "readSecret",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (src_promise_fid, _, _) = add_static_method(
        &mut m,
        src_cid,
        "fetchPromise",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(prom_ty.clone()),
    );

    let audit_cid = add_static_class(
        &mut m,
        "Lpkg/Audit;",
        "pkg.Audit",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut make_sink = |name: &str, arg_ty: Ty| -> FuncId {
        add_static_method(
            &mut m,
            audit_cid,
            name,
            FunctionKind::Function,
            Modifiers::PUBLIC
                .union(Modifiers::STATIC)
                .union(Modifiers::EXTERNAL),
            FuncRole::Normal,
            vec![arg_ty],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_sb_append = make_sink("sinkSbAppend", str_ty.clone());
    let sink_sb_ctor = make_sink("sinkSbCtor", str_ty.clone());
    let sink_lambda_cap = make_sink("sinkLambdaCaptured", str_ty.clone());
    let sink_lambda_payload = make_sink("sinkLambdaPayload", str_ty.clone());
    let sink_promise_chain = make_sink("sinkPromiseChained", prom_ty.clone());

    // `ThenLambda.<ctor>(this, cap)` and `ThenLambda.invoke(this, payload)`
    let (lam_ctor, lc_params, b_lc_opt) = add_static_method(
        &mut m,
        lambda_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_lc = b_lc_opt.unwrap();
    emit_no_res(
        &mut m,
        b_lc,
        Op::StoreField {
            obj: lc_params[0],
            class: lambda_cid,
            field: cap_field,
            val: lc_params[1],
        },
    );
    emit_no_res(&mut m, b_lc, Op::Return { value: None });

    let (_lam_invoke, li_params, b_li_opt) = add_static_method(
        &mut m,
        lambda_cid,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(str_ty.clone()),
    );
    let b_li = b_li_opt.unwrap();
    let (_, cap_loaded) = emit_typed(
        &mut m,
        b_li,
        Op::LoadField {
            obj: li_params[0],
            class: lambda_cid,
            field: cap_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_li,
        Op::CallStatic {
            callee: sink_lambda_cap,
            args: Box::new([cap_loaded]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_li,
        Op::CallStatic {
            callee: sink_lambda_payload,
            args: Box::new([li_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(
        &mut m,
        b_li,
        Op::Return {
            value: Some(li_params[1]),
        },
    );

    // `ETSGLOBAL.main()`
    let (_, _, b_main_opt) = add_static_method(
        &mut m,
        glob_cid,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_main = b_main_opt.unwrap();
    let (_, secret) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: src_secret_fid,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let prefix = emit_string_const(&mut m, b_main, "hdr:", str_cid);

    // Flow A: `sb = new StringBuilder(); sb.append(secret); s = prefix.concat(sb.toString()); JSON.parse(JSON.stringify(s))`
    let (_, sb1) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: sb_cid },
        sb_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sb_ctor0,
            args: Box::new([sb1]),
        },
        void_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: sb_append,
            receiver: sb1,
            args: Box::new([secret]),
        },
        sb_ty.clone(),
    );
    let (_, sb1_str) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: sb_to_string,
            receiver: sb1,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let (_, cat_str) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: str_concat,
            receiver: prefix,
            args: Box::new([sb1_str]),
        },
        str_ty.clone(),
    );
    let (_, json_s) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: json_stringify,
            args: Box::new([cat_str]),
        },
        str_ty.clone(),
    );
    let (_, parsed_s) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: json_parse,
            args: Box::new([json_s]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_sb_append,
            args: Box::new([parsed_s]),
        },
        void_ty.clone(),
    );

    // Flow B: `sb2 = new StringBuilder(secret); sb2.toString()`
    let (_, sb2) = emit_typed(&mut m, b_main, Op::NewObject { class: sb_cid }, sb_ty);
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sb_ctor1,
            args: Box::new([sb2, secret]),
        },
        void_ty.clone(),
    );
    let (_, sb2_str) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: sb_to_string,
            receiver: sb2,
            args: Box::new([]),
        },
        str_ty,
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_sb_ctor,
            args: Box::new([sb2_str]),
        },
        void_ty.clone(),
    );

    // Flow C: `prom = Source.fetchPromise(); lam = new ThenLambda(secret); prom2 = prom.then(lam)`
    let (_, prom) = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: src_promise_fid,
            args: Box::new([]),
        },
        prom_ty.clone(),
    );
    let (_, lam) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: lambda_cid },
        lambda_ty,
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: lam_ctor,
            args: Box::new([lam, secret]),
        },
        void_ty.clone(),
    );
    let (_, prom2) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: prom_then,
            receiver: prom,
            args: Box::new([lam]),
        },
        prom_ty,
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: sink_promise_chain,
            args: Box::new([prom2]),
        },
        void_ty,
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert_valid_ir(&m, "static stdlib summaries & lambda callback gap");

    for rung in [0u8, 1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::CallReturn {
                    name: "pkg.Source.readSecret".to_owned(),
                },
                SourceSpec::CallReturn {
                    name: "pkg.Source.fetchPromise".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "pkg.Audit.sinkSbAppend".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkSbCtor".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkLambdaCaptured".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkLambdaPayload".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.Audit.sinkPromiseChained".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let report = run_taint(&m, &cfg);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        for expected in [
            "pkg.Audit.sinkSbAppend",
            "pkg.Audit.sinkSbCtor",
            "pkg.Audit.sinkLambdaCaptured",
            "pkg.Audit.sinkLambdaPayload",
            "pkg.Audit.sinkPromiseChained",
        ] {
            assert!(
                hit_sinks.contains(&expected),
                "rung {rung}: missing expected stdlib/lambda hit {expected}; got {hit_sinks:?}"
            );
        }
    }
}

// ── 4. Cross-Dialect `Dialect::DynamicEcma` <-> `Dialect::StaticArkTS` Propagation ──

#[test]
fn cross_dialect_dynamic_ecma_and_static_methods_propagate_bidirectionally() {
    let mut m_dyn = Module::with_dialect(Dialect::DynamicEcma);
    let dyn_glob_desc = m_dyn.sym.intern("Ldyn/Entry;");
    let dyn_glob_name = m_dyn.sym.intern("dyn.Entry");
    let mut dyn_cls = ClassData::new(dyn_glob_desc, dyn_glob_name);
    dyn_cls.role = ClassRole::ModuleRecord;
    m_dyn.classes.push(dyn_cls);

    // Dynamic helper `dynTransform(func, newTarget, this, x)` (`FrameAbi::DYNAMIC_DEFAULT` = `ARCH_3`, 3 hidden slots!)
    let dyn_helper_sym = m_dyn.sym.intern("dynTransform");
    let mut dyn_helper_fd =
        FunctionData::new(ClassId::new(0), dyn_helper_sym, FunctionKind::Function);
    for idx in 0..4u16 {
        let pv = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        dyn_helper_fd.params.push(pv);
    }
    let dyn_x = dyn_helper_fd.params[3];
    let dyn_helper_fid = FuncId::new(m_dyn.functions.len() as u32);
    m_dyn.functions.push(dyn_helper_fd);
    m_dyn.classes[0].methods.push(dyn_helper_fid);
    let b_dh = alloc_block(&mut m_dyn, dyn_helper_fid);
    emit_no_res(&mut m_dyn, b_dh, Op::Return { value: Some(dyn_x) });

    // Dynamic entry `dynMain(func, newTarget, this)`
    let dyn_main_sym = m_dyn.sym.intern("dynMain");
    let mut dyn_main_fd = FunctionData::new(ClassId::new(0), dyn_main_sym, FunctionKind::Function);
    dyn_main_fd.role = FuncRole::ModuleInit;
    for idx in 0..3u16 {
        let pv = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        dyn_main_fd.params.push(pv);
    }
    let dyn_main_fid = FuncId::new(m_dyn.functions.len() as u32);
    m_dyn.functions.push(dyn_main_fd);
    m_dyn.classes[0].methods.push(dyn_main_fid);
    let b_dm = alloc_block(&mut m_dyn, dyn_main_fid);
    emit_no_res(&mut m_dyn, b_dm, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "standalone dynamic module");

    // Static module
    let mut m_stat = new_static_module();
    let stat_glob = add_static_class(
        &mut m_stat,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid_local = add_static_class(
        &mut m_stat,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let str_ty_local = Ty::Static(StaticTy::Reference(str_cid_local));
    let void_ty = Ty::Static(StaticTy::Void);

    // Static function `staticEcho(arg0)` (`FrameSlots::NONE`, `implicit_this = 0`)
    let (_stat_echo_local, se_params, b_se) = add_static_method(
        &mut m_stat,
        stat_glob,
        "staticEcho",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![str_ty_local.clone()],
        Some(str_ty_local.clone()),
    );
    emit_no_res(
        &mut m_stat,
        b_se.unwrap(),
        Op::Return {
            value: Some(se_params[0]),
        },
    );

    // Static instance method `Box.unwrapWith(this, suffix)` (`FrameSlots::NONE`, `params[0] == this`, `params[1] == suffix`)
    let box_cid_local = add_static_class(
        &mut m_stat,
        "Lpkg/Box;",
        "pkg.Box",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (_box_unwrap_local, bu_params, b_bu) = add_static_method(
        &mut m_stat,
        box_cid_local,
        "unwrapWith",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty_local.clone()],
        Some(str_ty_local),
    );
    emit_no_res(
        &mut m_stat,
        b_bu.unwrap(),
        Op::Return {
            value: Some(bu_params[1]),
        },
    );

    let (_stat_entry_local, _, b_st_entry) = add_static_method(
        &mut m_stat,
        stat_glob,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty),
    );
    emit_no_res(&mut m_stat, b_st_entry.unwrap(), Op::Return { value: None });
    assert_valid_ir(&m_stat, "standalone static module");

    let mut merged = merge_ir_modules(&[("dyn_entry", &m_dyn), ("stat_pkg", &m_stat)]);
    assert_valid_ir(&merged, "initial merged module");

    let f_dyn_transform = FuncId::new(0);
    let f_dyn_main = FuncId::new(1);
    let f_stat_echo = FuncId::new(2);
    let f_box_unwrap = FuncId::new(3);
    let f_stat_cctor = FuncId::new(4);
    let merged_str_cid = ClassId::new(2);
    let merged_box_cid = ClassId::new(3);
    let merged_str_ty = Ty::Static(StaticTy::Reference(merged_str_cid));
    let merged_void_ty = Ty::Static(StaticTy::Void);

    let ext_io_cid = add_static_class(
        &mut merged,
        "Lpkg/BridgeIo;",
        "pkg.BridgeIo",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (f_stat_src, _, _) = add_static_method(
        &mut merged,
        ext_io_cid,
        "staticSource",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(merged_str_ty.clone()),
    );
    let (f_stat_sink, _, _) = add_static_method(
        &mut merged,
        ext_io_cid,
        "sinkFromDynamic",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![merged_str_ty.clone()],
        Some(merged_void_ty.clone()),
    );

    // Direction A (`DynamicEcma -> StaticArkTS -> DynamicEcma`):
    let b_dyn_entry = merged.func(f_dyn_main).unwrap().blocks[0];
    merged.block_mut(b_dyn_entry).unwrap().insts.clear();
    let dyn_sec_sym = merged.sym.intern("DYN_SECRET");
    let (_, v_dyn_sec) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::TryGetGlobal {
            name: dyn_sec_sym,
            default: None,
        },
        Ty::Any,
    );
    let echo_key_sym = merged.sym.intern("echo");
    let unwrap_key_sym = merged.sym.intern("unwrap");
    let c_echo_key = merged.consts.push(Const::String(echo_key_sym));
    let c_unwrap_key = merged.consts.push(Const::String(unwrap_key_sym));
    let c_echo_ref = merged.consts.push(Const::MethodRef {
        func: f_stat_echo,
        kind: erek_ir::consts::LitMethodKind::Method,
    });
    let c_unwrap_ref = merged.consts.push(Const::MethodRef {
        func: f_box_unwrap,
        kind: erek_ir::consts::LitMethodKind::Method,
    });
    let bridge_shape = merged.consts.push(Const::ObjectLiteral(vec![
        erek_ir::ObjectEntry::new(c_echo_key, c_echo_ref),
        erek_ir::ObjectEntry::new(c_unwrap_key, c_unwrap_ref),
    ]));
    let (_, v_bridge_obj) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::AllocObject {
            shape: bridge_shape,
        },
        Ty::Any,
    );
    let (_, v_echo_fn) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::LoadProp {
            object: v_bridge_obj,
            name: echo_key_sym,
        },
        Ty::Any,
    );
    let (_, v_r1) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::Call {
            callee: v_echo_fn,
            this: None,
            args: vec![v_dyn_sec],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, v_dummy_box) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::NewObject {
            class: merged_box_cid,
        },
        Ty::Static(StaticTy::Reference(merged_box_cid)),
    );
    let (_, v_unwrap_fn) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::LoadProp {
            object: v_bridge_obj,
            name: unwrap_key_sym,
        },
        Ty::Any,
    );
    let (_, v_r2) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::Call {
            callee: v_unwrap_fn,
            this: Some(v_dummy_box),
            args: vec![v_r1],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let dyn_sink_sym = merged.sym.intern("dynSinkFromStatic");
    let (_, v_dyn_sink) = emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::TryGetGlobal {
            name: dyn_sink_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut merged,
        b_dyn_entry,
        Op::Call {
            callee: v_dyn_sink,
            this: None,
            args: vec![v_r2],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(&mut merged, b_dyn_entry, Op::Return { value: None });

    // Direction B (`StaticArkTS -> DynamicEcma ARCH_3 -> StaticArkTS`):
    let b_stat_cctor = merged.func(f_stat_cctor).unwrap().blocks[0];
    merged.block_mut(b_stat_cctor).unwrap().insts.clear();
    let (_, v_stat_sec) = emit_typed(
        &mut merged,
        b_stat_cctor,
        Op::CallStatic {
            callee: f_stat_src,
            args: Box::new([]),
        },
        merged_str_ty.clone(),
    );
    let (_, v_from_dyn) = emit_typed(
        &mut merged,
        b_stat_cctor,
        Op::CallStatic {
            callee: f_dyn_transform,
            args: Box::new([v_stat_sec]),
        },
        merged_str_ty,
    );
    emit_typed(
        &mut merged,
        b_stat_cctor,
        Op::CallStatic {
            callee: f_stat_sink,
            args: Box::new([v_from_dyn]),
        },
        merged_void_ty,
    );
    emit_no_res(&mut merged, b_stat_cctor, Op::Return { value: None });

    assert_valid_ir(&merged, "bidirectional cross-dialect module");

    for rung in [0u8, 1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "DYN_SECRET".to_owned(),
                },
                SourceSpec::CallReturn {
                    name: "pkg.BridgeIo.staticSource".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "dynSinkFromStatic".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.BridgeIo.sinkFromDynamic".to_owned(),
                },
            ],
            alias_rung: rung,
            ..TaintConfig::default()
        };
        let report = run_taint(&merged, &cfg);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        assert!(
            hit_sinks.contains(&"dynSinkFromStatic"),
            "rung {rung}: DynamicEcma -> StaticArkTS (static & instance) -> DynamicEcma must propagate: {hit_sinks:?}"
        );
        assert!(
            hit_sinks.contains(&"pkg.BridgeIo.sinkFromDynamic"),
            "rung {rung}: StaticArkTS -> DynamicEcma (ARCH_3) -> StaticArkTS must propagate: {hit_sinks:?}"
        );
    }
}

#[test]
fn unbalanced_seed_inside_dynamic_callee_esvalue_summaries_and_native_sink_witness_replay() {
    // Dynamic module (`dyn_provider`):
    // - `readDynamicSecret(func, newTarget, this)` (`Dialect::DynamicEcma`, `ARCH_3`, `Modifiers::NONE`):
    //   `SourceSpec::CallReturn` (`readNativeSecret`) fires INSIDE `readDynamicSecret` (no taint
    //   enters from its static caller!) and returns the tainted value.
    // - `forwardToJsSink(func, newTarget, this, secretVal)` (`Dialect::DynamicEcma`, `ARCH_3`,
    //   `Modifiers::NONE`): receives `secretVal` from a static caller via `Op::CallStatic` and
    //   forwards it to `jsNativeSink(secretVal)`.
    let mut m_dyn = Module::with_dialect(Dialect::DynamicEcma);
    let dyn_desc = m_dyn.sym.intern("Ldyn/Provider;");
    let dyn_name = m_dyn.sym.intern("dyn.Provider");
    let mut dyn_cls = ClassData::new(dyn_desc, dyn_name);
    dyn_cls.role = ClassRole::ModuleRecord;
    m_dyn.classes.push(dyn_cls);

    let read_dyn_sym = m_dyn.sym.intern("readDynamicSecret");
    let mut read_dyn_fd = FunctionData::new(ClassId::new(0), read_dyn_sym, FunctionKind::Function);
    read_dyn_fd.frame_abi = FrameAbi::from_call_type_bits(0xF);
    for idx in 0..3u16 {
        let pv = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        read_dyn_fd.params.push(pv);
    }
    let f_read_dyn_local = FuncId::new(m_dyn.functions.len() as u32);
    m_dyn.functions.push(read_dyn_fd);
    m_dyn.classes[0].methods.push(f_read_dyn_local);
    let b_rd = alloc_block(&mut m_dyn, f_read_dyn_local);
    let read_native_sym = m_dyn.sym.intern("readNativeSecret");
    let (_, v_rn_fn) = emit_typed(
        &mut m_dyn,
        b_rd,
        Op::TryGetGlobal {
            name: read_native_sym,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_dyn_secret) = emit_typed(
        &mut m_dyn,
        b_rd,
        Op::Call {
            callee: v_rn_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_rd,
        Op::Return {
            value: Some(v_dyn_secret),
        },
    );

    let fwd_dyn_sym = m_dyn.sym.intern("forwardToJsSink");
    let mut fwd_dyn_fd = FunctionData::new(ClassId::new(0), fwd_dyn_sym, FunctionKind::Function);
    fwd_dyn_fd.frame_abi = FrameAbi::from_call_type_bits(0xF);
    for idx in 0..4u16 {
        let pv = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        fwd_dyn_fd.params.push(pv);
    }
    let fwd_param_secret = fwd_dyn_fd.params[3];
    let f_fwd_dyn_local = FuncId::new(m_dyn.functions.len() as u32);
    m_dyn.functions.push(fwd_dyn_fd);
    m_dyn.classes[0].methods.push(f_fwd_dyn_local);
    let b_fd = alloc_block(&mut m_dyn, f_fwd_dyn_local);
    let js_sink_sym = m_dyn.sym.intern("jsNativeSink");
    let (_, v_js_sink) = emit_typed(
        &mut m_dyn,
        b_fd,
        Op::TryGetGlobal {
            name: js_sink_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_fd,
        Op::Call {
            callee: v_js_sink,
            this: None,
            args: vec![fwd_param_secret],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_fd, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "standalone dyn_provider module");

    // Static module (`stat_consumer`) with 0-caller `public static` methods on `ETSGLOBAL`:
    // - `ETSGLOBAL.bridgeFromDynamic()` (`FuncRole::Normal`, 0 callers)
    // - `ETSGLOBAL.bridgeToDynamic()` (`FuncRole::Normal`, 0 callers)
    let mut m_stat = new_static_module();
    let stat_glob = add_static_class(
        &mut m_stat,
        "Lentry/ETSGLOBAL;",
        "entry.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let void_ty_local = Ty::Static(StaticTy::Void);
    let (_, _, b_bfd_local) = add_static_method(
        &mut m_stat,
        stat_glob,
        "bridgeFromDynamic",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty_local.clone()),
    );
    emit_no_res(
        &mut m_stat,
        b_bfd_local.unwrap(),
        Op::Return { value: None },
    );
    let (_, _, b_btd_local) = add_static_method(
        &mut m_stat,
        stat_glob,
        "bridgeToDynamic",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty_local),
    );
    emit_no_res(
        &mut m_stat,
        b_btd_local.unwrap(),
        Op::Return { value: None },
    );
    assert_valid_ir(&m_stat, "standalone stat_consumer module");

    let mut merged = merge_ir_modules(&[("dyn_provider", &m_dyn), ("stat_consumer", &m_stat)]);
    let f_read_dyn = FuncId::new(0);
    let f_fwd_dyn = FuncId::new(1);
    let f_bridge_from_dyn = FuncId::new(2);
    let f_bridge_to_dyn = FuncId::new(3);

    let str_cid = add_static_class(
        &mut merged,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let obj_cid = add_static_class(
        &mut merged,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let esval_cid = add_static_class(
        &mut merged,
        "Lstd/interop/ESValue;",
        "std.interop.ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cid),
        Vec::new(),
    );
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let esval_ty = Ty::Static(StaticTy::Reference(esval_cid));
    let bool_ty = Ty::Static(StaticTy::U1);
    let void_ty = Ty::Static(StaticTy::Void);

    let (esval_to_string, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "toString",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (esval_get_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "getProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_set_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "setProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone(), esval_ty.clone()],
        Some(void_ty.clone()),
    );
    let (esval_unwrap, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "unwrap",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(obj_ty.clone()),
    );
    let (esval_is_string, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "isString",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(bool_ty.clone()),
    );
    let (esval_wrap_string, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "wrapString",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_inst_empty, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "instantiateEmptyObject",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(esval_ty.clone()),
    );

    let stat_src_cid = add_static_class(
        &mut merged,
        "Lentry/StaticSecretProvider;",
        "entry.StaticSecretProvider",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (f_get_stat_secret, _, _) = add_static_method(
        &mut merged,
        stat_src_cid,
        "getStaticSecret",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let audit_cid = add_static_class(
        &mut merged,
        "Lentry/StaticAuditSink;",
        "entry.StaticAuditSink",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (f_send_native, _, _) = add_static_method(
        &mut merged,
        audit_cid,
        "sendToNativeSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let (f_send_prop_native, _, _) = add_static_method(
        &mut merged,
        audit_cid,
        "sendPropToNativeSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let (f_send_mut_native, _, _) = add_static_method(
        &mut merged,
        audit_cid,
        "sendMutatedToNativeSink",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![obj_ty],
        Some(void_ty.clone()),
    );
    let (f_sink_pred_clean, _, _) = add_static_method(
        &mut merged,
        audit_cid,
        "sinkPredicateClean",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![bool_ty],
        Some(void_ty.clone()),
    );

    // Populate `ETSGLOBAL.bridgeFromDynamic()` (0 callers!):
    let b_from = merged.func(f_bridge_from_dyn).unwrap().blocks[0];
    merged.block_mut(b_from).unwrap().insts.clear();
    let (_, v_dyn_esval) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: f_read_dyn,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    // 1) `ESValue.toString` on `Op::CallVirt` -> `<native, static>` `sendToNativeSink`
    let (_, v_str_virt) = emit_typed(
        &mut merged,
        b_from,
        Op::CallVirt {
            callee: esval_to_string,
            receiver: v_dyn_esval,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let (send_native_iid, _) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: f_send_native,
            args: Box::new([v_str_virt]),
        },
        void_ty.clone(),
    );
    // 2) `ESValue.getProperty` + `ESValue.toString` on `Op::CallStatic` (`final class ESValue`)
    let k_tok = emit_string_const(&mut merged, b_from, "token", str_cid);
    let (_, v_prop_esval) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_dyn_esval, k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_prop_mov) = emit_typed(
        &mut merged,
        b_from,
        Op::Mov { src: v_prop_esval },
        esval_ty.clone(),
    );
    let (_, v_str_stat) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_prop_mov]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: f_send_prop_native,
            args: Box::new([v_str_stat]),
        },
        void_ty.clone(),
    );
    // 3) `ESValue.setProperty(box, "k", v_dyn_esval)` (`Param(1) -> Base`) + `ESValue.unwrap`
    let (_, v_empty_box) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: esval_inst_empty,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_empty_box, k_tok, v_dyn_esval]),
        },
        void_ty.clone(),
    );
    let (_, v_unwrapped) = emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: esval_unwrap,
            args: Box::new([v_empty_box]),
        },
        Ty::Static(StaticTy::Reference(obj_cid)),
    );
    emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: f_send_mut_native,
            args: Box::new([v_unwrapped]),
        },
        void_ty.clone(),
    );
    // 4) Negative control: `ESValue.isString` pure boolean predicate must NOT propagate taint!
    let (_, v_is_str) = emit_typed(
        &mut merged,
        b_from,
        Op::CallVirt {
            callee: esval_is_string,
            receiver: v_dyn_esval,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::U1),
    );
    emit_typed(
        &mut merged,
        b_from,
        Op::CallStatic {
            callee: f_sink_pred_clean,
            args: Box::new([v_is_str]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut merged, b_from, Op::Return { value: None });

    // Populate `ETSGLOBAL.bridgeToDynamic()` (0 callers!):
    let b_to = merged.func(f_bridge_to_dyn).unwrap().blocks[0];
    merged.block_mut(b_to).unwrap().insts.clear();
    let (_, v_stat_sec) = emit_typed(
        &mut merged,
        b_to,
        Op::CallStatic {
            callee: f_get_stat_secret,
            args: Box::new([]),
        },
        str_ty,
    );
    let (_, v_wrapped_sec) = emit_typed(
        &mut merged,
        b_to,
        Op::CallStatic {
            callee: esval_wrap_string,
            args: Box::new([v_stat_sec]),
        },
        esval_ty,
    );
    emit_typed(
        &mut merged,
        b_to,
        Op::CallStatic {
            callee: f_fwd_dyn,
            args: Box::new([v_wrapped_sec]),
        },
        void_ty,
    );
    emit_no_res(&mut merged, b_to, Op::Return { value: None });

    assert_valid_ir(&merged, "unbalanced cross-dialect ESValue interop module");

    for rung in [0u8, 1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::CallReturn {
                    name: "readNativeSecret".to_owned(),
                },
                SourceSpec::CallReturn {
                    name: "getStaticSecret".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sendToNativeSink".to_owned(),
                },
                SinkSpec::Call {
                    name: "sendPropToNativeSink".to_owned(),
                },
                SinkSpec::Call {
                    name: "sendMutatedToNativeSink".to_owned(),
                },
                SinkSpec::Call {
                    name: "sinkPredicateClean".to_owned(),
                },
                SinkSpec::Call {
                    name: "jsNativeSink".to_owned(),
                },
            ],
            alias_rung: rung,
            // Disable `native_identity` so only genuine `std.interop.ESValue` summaries succeed!
            native_identity: false,
            follow_returns_past_seeds: true,
            ..TaintConfig::default()
        };
        let report = run_taint(&merged, &cfg);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        for expected in [
            "sendToNativeSink",
            "sendPropToNativeSink",
            "sendMutatedToNativeSink",
            "jsNativeSink",
        ] {
            let hit = report
                .hits
                .iter()
                .find(|h| h.sink == expected)
                .unwrap_or_else(|| {
                    panic!("rung {rung}: missing expected hit {expected}; got {hit_sinks:?}")
                });
            assert!(
                !hit.path.is_empty(),
                "rung {rung}: hit {expected} must carry a non-empty witness path"
            );
        }
        assert!(
            !hit_sinks.contains(&"sinkPredicateClean"),
            "rung {rung}: pure ESValue.isString predicate must NOT propagate taint: {hit_sinks:?}"
        );

        let dyn_to_stat_hit = report
            .hits
            .iter()
            .find(|h| h.sink == "sendToNativeSink")
            .unwrap();
        assert_eq!(dyn_to_stat_hit.call, send_native_iid);
        let dyn_to_stat_ops: Vec<&str> =
            dyn_to_stat_hit.path.iter().map(|s| s.op.as_str()).collect();
        assert!(
            dyn_to_stat_ops.contains(&"Call")
                && dyn_to_stat_ops.contains(&"Return")
                && dyn_to_stat_ops.contains(&"CallVirt")
                && dyn_to_stat_ops.last() == Some(&"CallStatic"),
            "rung {rung}: witness path for Dynamic (seed inside callee) -> Static must replay Call -> Return -> CallVirt -> CallStatic: {dyn_to_stat_ops:?}"
        );

        let stat_to_dyn_hit = report
            .hits
            .iter()
            .find(|h| h.sink == "jsNativeSink")
            .unwrap();
        let stat_to_dyn_ops: Vec<&str> =
            stat_to_dyn_hit.path.iter().map(|s| s.op.as_str()).collect();
        assert!(
            stat_to_dyn_ops.first() == Some(&"CallStatic")
                && stat_to_dyn_ops.last() == Some(&"Call")
                && stat_to_dyn_ops.len() >= 3,
            "rung {rung}: witness path for Static -> Dynamic must span CallStatic -> Call: {stat_to_dyn_ops:?}"
        );
    }
}

// ── 5. PlatformNameRules::static_callee_candidates, Native Matching, Witness Replay & 256 KiB Stack ──

#[derive(Debug)]
struct VendorStaticRuleA;

impl PlatformNameRules for VendorStaticRuleA {
    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        is_static: bool,
        is_native: bool,
        out: &mut Vec<String>,
    ) {
        if class_descriptor == "Lcom/vendor/NetClient;" && method_name == "request" && !is_static {
            out.push("vendor.net.sharedRequest".to_owned());
            out.push("vendor.net.clientRequest".to_owned());
        }
        if class_descriptor == "Lcom/vendor/NativeBridge;"
            && method_name == "nativeSend"
            && is_static
            && is_native
        {
            out.push("vendor.native.send".to_owned());
        }
    }
}

#[derive(Debug)]
struct VendorStaticRuleB;

impl PlatformNameRules for VendorStaticRuleB {
    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        _is_static: bool,
        _is_native: bool,
        out: &mut Vec<String>,
    ) {
        if class_descriptor == "Lcom/vendor/NetClient;" && method_name == "request" {
            out.push("vendor.net.sharedRequest".to_owned());
            out.push("vendor.net.secondaryRequest".to_owned());
        }
    }
}

#[derive(Debug)]
struct LeafPlatformA;
impl AnalysisPlatform for LeafPlatformA {}
impl TaintPlatformModel for LeafPlatformA {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &VendorStaticRuleA
    }
}

#[derive(Debug)]
struct LeafPlatformB;
impl AnalysisPlatform for LeafPlatformB {}
impl TaintPlatformModel for LeafPlatformB {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &VendorStaticRuleB
    }
}

#[derive(Debug)]
struct CustomStaticPlatform {
    rules: CompositeNameRules,
}

impl AnalysisPlatform for CustomStaticPlatform {}

impl TaintPlatformModel for CustomStaticPlatform {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &self.rules
    }
}

#[test]
fn platform_static_callee_candidates_native_matching_and_witness_path_replay() {
    let composite_rules = CompositeNameRules::new(Box::new([
        Arc::new(LeafPlatformA) as Arc<dyn TaintPlatformModel>,
        Arc::new(LeafPlatformB) as Arc<dyn TaintPlatformModel>,
    ]));
    let mut direct_cands = Vec::new();
    composite_rules.static_callee_candidates(
        "Lcom/vendor/NetClient;",
        "request",
        false,
        false,
        &mut direct_cands,
    );
    assert_eq!(
        direct_cands,
        vec![
            "vendor.net.sharedRequest".to_owned(),
            "vendor.net.clientRequest".to_owned(),
            "vendor.net.secondaryRequest".to_owned(),
        ],
        "CompositeNameRules::static_callee_candidates must preserve order and deduplicate"
    );

    let mut m = new_static_module();
    let glob_cid = add_static_class(
        &mut m,
        "Lcom/vendor/ETSGLOBAL;",
        "com.vendor.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let void_ty = Ty::Static(StaticTy::Void);

    let net_cid = add_static_class(
        &mut m,
        "Lcom/vendor/NetClient;",
        "com.vendor.NetClient",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (net_ctor, _, _) = add_static_method(
        &mut m,
        net_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let (net_request, _, _) = add_static_method(
        &mut m,
        net_cid,
        "request",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let native_cid = add_static_class(
        &mut m,
        "Lcom/vendor/NativeBridge;",
        "com.vendor.NativeBridge",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (native_send, _, _) = add_static_method(
        &mut m,
        native_cid,
        "nativeSend",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    let pkt_cid = add_static_class(
        &mut m,
        "Lcom/vendor/Packet;",
        "com.vendor.Packet",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let body_field = add_static_field(&mut m, pkt_cid, "body", str_ty.clone(), false);
    let (relay_fid, r_params, b_relay_opt) = add_static_method(
        &mut m,
        pkt_cid,
        "relay",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_relay = b_relay_opt.unwrap();
    let (_, loaded_body) = emit_typed(
        &mut m,
        b_relay,
        Op::LoadField {
            obj: r_params[0],
            class: pkt_cid,
            field: body_field,
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut m,
        b_relay,
        Op::CallStatic {
            callee: native_send,
            args: Box::new([loaded_body]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_relay, Op::Return { value: None });

    let (_, _, b_main_opt) = add_static_method(
        &mut m,
        glob_cid,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_main = b_main_opt.unwrap();
    let (_, client) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: net_cid },
        Ty::Static(StaticTy::Reference(net_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: net_ctor,
            args: Box::new([client]),
        },
        void_ty.clone(),
    );
    let (_, resp) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: net_request,
            receiver: client,
            args: Box::new([]),
        },
        str_ty,
    );
    let (_, pkt) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: pkt_cid },
        Ty::Static(StaticTy::Reference(pkt_cid)),
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: pkt,
            class: pkt_cid,
            field: body_field,
            val: resp,
        },
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: relay_fid,
            receiver: pkt,
            args: Box::new([]),
        },
        void_ty,
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert_valid_ir(
        &m,
        "platform static_callee_candidates & native witness module",
    );

    let platform: Arc<dyn TaintPlatformModel> = Arc::new(CustomStaticPlatform {
        rules: composite_rules,
    });
    for sink_name in [
        "nativeSend",
        "NativeBridge.nativeSend",
        "com.vendor.NativeBridge.nativeSend",
        "vendor.native.send",
    ] {
        let cfg = TaintConfig {
            sources: vec![SourceSpec::CallReturn {
                name: "vendor.net.secondaryRequest".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: sink_name.to_owned(),
            }],
            platform_model: Some(Arc::clone(&platform)),
            ..TaintConfig::default()
        };
        let report = run_taint(&m, &cfg);
        assert_eq!(
            report.hits.len(),
            1,
            "expected exact hit for native sink `{sink_name}`, got {:?}",
            report.hits
        );
        let hit = &report.hits[0];
        assert_eq!(hit.position, "arg 0");
        assert!(
            hit.path.len() >= 4,
            "witness path for `{sink_name}` must be non-empty and multi-step, got {:?}",
            hit.path
        );
        let ops: Vec<&str> = hit.path.iter().map(|s| s.op.as_str()).collect();
        assert!(
            ops.contains(&"CallVirt")
                && ops.contains(&"StoreField")
                && ops.contains(&"LoadField")
                && ops.last() == Some(&"CallStatic"),
            "witness path must replay static ops end-to-end, got {ops:?}"
        );
    }
}

#[test]
fn deep_static_inheritance_and_call_chain_fits_in_256kib_stack() {
    let handle = std::thread::Builder::new()
        .name("static-taint-256k".to_owned())
        .stack_size(256 * 1024)
        .spawn(|| {
            const DEPTH: usize = 48;
            let mut m = new_static_module();
            let glob_cid = add_static_class(
                &mut m,
                "Lpkg/ETSGLOBAL;",
                "pkg.ETSGLOBAL",
                Modifiers::PUBLIC,
                ClassRole::Global,
                None,
                Vec::new(),
            );
            let str_cid = add_static_class(
                &mut m,
                "Lstd/core/String;",
                "std.core.String",
                Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
                ClassRole::Normal,
                None,
                Vec::new(),
            );
            let str_ty = Ty::Static(StaticTy::Reference(str_cid));
            let void_ty = Ty::Static(StaticTy::Void);

            let io_cid = add_static_class(
                &mut m,
                "Lpkg/Io;",
                "pkg.Io",
                Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
                ClassRole::Normal,
                None,
                Vec::new(),
            );
            let (src_fid, _, _) = add_static_method(
                &mut m,
                io_cid,
                "source",
                FunctionKind::Function,
                Modifiers::PUBLIC
                    .union(Modifiers::STATIC)
                    .union(Modifiers::EXTERNAL),
                FuncRole::Normal,
                Vec::new(),
                Some(str_ty.clone()),
            );
            let (sink_fid, _, _) = add_static_method(
                &mut m,
                io_cid,
                "sink",
                FunctionKind::Function,
                Modifiers::PUBLIC
                    .union(Modifiers::STATIC)
                    .union(Modifiers::EXTERNAL),
                FuncRole::Normal,
                vec![str_ty.clone()],
                Some(void_ty.clone()),
            );

            let mut classes = Vec::with_capacity(DEPTH);
            let mut hop_funcs = Vec::with_capacity(DEPTH);
            let mut prev_super = None;
            for idx in 0..DEPTH {
                let desc = format!("Lpkg/Node{idx};");
                let name = format!("pkg.Node{idx}");
                let cid = add_static_class(
                    &mut m,
                    &desc,
                    &name,
                    Modifiers::PUBLIC,
                    ClassRole::Normal,
                    prev_super,
                    Vec::new(),
                );
                add_static_field(&mut m, cid, "stash", str_ty.clone(), true);
                let (hfid, hparams, hb) = add_static_method(
                    &mut m,
                    cid,
                    "forward",
                    FunctionKind::Function,
                    Modifiers::PUBLIC.union(Modifiers::STATIC),
                    FuncRole::Normal,
                    vec![str_ty.clone()],
                    Some(str_ty.clone()),
                );
                classes.push(cid);
                hop_funcs.push((hfid, hparams[0], hb.unwrap()));
                prev_super = Some(cid);
            }

            for idx in 0..DEPTH {
                let (_, param_v, bb) = hop_funcs[idx];
                let ret_v = if idx + 1 < DEPTH {
                    let next_callee = hop_funcs[idx + 1].0;
                    emit_typed(
                        &mut m,
                        bb,
                        Op::CallStatic {
                            callee: next_callee,
                            args: Box::new([param_v]),
                        },
                        str_ty.clone(),
                    )
                    .1
                } else {
                    emit_no_res(
                        &mut m,
                        bb,
                        Op::StoreStaticField {
                            class: classes[DEPTH - 1],
                            field: FieldId::new(0),
                            val: param_v,
                        },
                    );
                    emit_typed(
                        &mut m,
                        bb,
                        Op::LoadStaticField {
                            class: classes[0],
                            field: FieldId::new(0),
                        },
                        str_ty.clone(),
                    )
                    .1
                };
                emit_no_res(&mut m, bb, Op::Return { value: Some(ret_v) });
            }

            let (_, _, b_main_opt) = add_static_method(
                &mut m,
                glob_cid,
                "main",
                FunctionKind::Function,
                Modifiers::PUBLIC.union(Modifiers::STATIC),
                FuncRole::ModuleInit,
                Vec::new(),
                Some(void_ty.clone()),
            );
            let b_main = b_main_opt.unwrap();
            let (_, s0) = emit_typed(
                &mut m,
                b_main,
                Op::CallStatic {
                    callee: src_fid,
                    args: Box::new([]),
                },
                str_ty.clone(),
            );
            let (_, s_out) = emit_typed(
                &mut m,
                b_main,
                Op::CallStatic {
                    callee: hop_funcs[0].0,
                    args: Box::new([s0]),
                },
                str_ty,
            );
            emit_typed(
                &mut m,
                b_main,
                Op::CallStatic {
                    callee: sink_fid,
                    args: Box::new([s_out]),
                },
                void_ty,
            );
            emit_no_res(&mut m, b_main, Op::Return { value: None });

            assert_valid_ir(&m, "256 KiB stack deep static chain");

            let cfg = TaintConfig {
                sources: vec![SourceSpec::CallReturn {
                    name: "pkg.Io.source".to_owned(),
                }],
                sinks: vec![SinkSpec::Call {
                    name: "pkg.Io.sink".to_owned(),
                }],
                ..TaintConfig::default()
            };
            let report = run_taint(&m, &cfg);
            assert_eq!(report.hits.len(), 1);
            assert!(!report.hits[0].path.is_empty());
        })
        .expect("spawn 256 KiB test thread");
    handle
        .join()
        .expect("256 KiB static taint thread must succeed");
}

#[test]
fn json_parse_dynamic_reviver_and_static_type_overload_propagate_cleanly() {
    use erek_ir::op::EnvBase;

    // 1. Dynamic ECMAScript module exercising 2-arg `JSON.parse(text, reviver)`
    //    (both sink inside `reviver(key, val)` and sink on `reviver`'s return)
    //    plus 1-arg `JSON.parse(text)`.
    let mut m_dyn = Module::with_dialect(Dialect::DynamicEcma);
    let dyn_glob_desc = m_dyn.sym.intern("L_GLOBAL;");
    let dyn_glob_name = m_dyn.sym.intern("_GLOBAL");
    let mut dyn_glob_cls = ClassData::new(dyn_glob_desc, dyn_glob_name);
    dyn_glob_cls.role = ClassRole::Global;
    dyn_glob_cls.source_lang = SourceLang::EcmaScript;
    m_dyn.classes.push(dyn_glob_cls);
    let dyn_glob_cid = ClassId::new(0);

    let add_dyn_fn = |m: &mut Module,
                      name: &str,
                      kind: FunctionKind,
                      role: FuncRole,
                      explicit_arity: usize|
     -> (FuncId, Vec<ValueId>, BlockId) {
        let fid = FuncId::new(m.functions.len() as u32);
        let nsym = m.sym.intern(name);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            dyn_glob_cid,
            nsym,
            kind,
            Dialect::DynamicEcma,
            Modifiers::NONE,
        );
        fd.role = role;
        fd.frame_abi = FrameAbi::DYNAMIC_DEFAULT;
        let total = 3 + explicit_arity;
        let mut params = Vec::with_capacity(total);
        for i in 0..total {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty: Ty::Any,
            });
            params.push(v);
        }
        fd.params = params.clone();
        m.functions.push(fd);
        m.classes[dyn_glob_cid.index()].methods.push(fid);
        let bb = alloc_block(m, fid);
        (fid, params, bb)
    };

    // `reviver(key, val) { sinkInReviver(val); return val; }`
    let (f_reviver, rev_params, b_rev) = add_dyn_fn(
        &mut m_dyn,
        "reviver",
        FunctionKind::Arrow,
        FuncRole::Normal,
        2,
    );
    let s_sink_in_rev = m_dyn.sym.intern("sinkInReviver");
    let (_, fn_sink_in_rev) = emit_typed(
        &mut m_dyn,
        b_rev,
        Op::TryGetGlobal {
            name: s_sink_in_rev,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rev,
        Op::Call {
            callee: fn_sink_in_rev,
            this: None,
            args: vec![rev_params[4]],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_rev,
        Op::Return {
            value: Some(rev_params[4]),
        },
    );

    // `mintReviver(key, val) { return REVIVER_MINT_SRC; }`
    let (f_mint_rev, _, b_mint) = add_dyn_fn(
        &mut m_dyn,
        "mintReviver",
        FunctionKind::Arrow,
        FuncRole::Normal,
        2,
    );
    let s_mint_src = m_dyn.sym.intern("REVIVER_MINT_SRC");
    let (_, v_minted) = emit_typed(
        &mut m_dyn,
        b_mint,
        Op::TryGetGlobal {
            name: s_mint_src,
            default: None,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_mint,
        Op::Return {
            value: Some(v_minted),
        },
    );

    let (_, _, b_dyn_main) = add_dyn_fn(
        &mut m_dyn,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        0,
    );
    let s_dyn_src = m_dyn.sym.intern("DYN_JSON_SRC");
    let s_json = m_dyn.sym.intern("JSON");
    let s_parse = m_dyn.sym.intern("parse");
    let s_sink_rev_ret = m_dyn.sym.intern("sinkReviverReturned");
    let s_sink_mint_ret = m_dyn.sym.intern("sinkReviverMinted");

    let (_, v_tainted_json) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::TryGetGlobal {
            name: s_dyn_src,
            default: None,
        },
        Ty::Any,
    );
    let clean_json_sym = m_dyn.sym.intern("{\"ok\":true}");
    let clean_json_cid = m_dyn.consts.push(Const::String(clean_json_sym));
    let (_, v_clean_json) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::LoadConst(clean_json_cid),
        Ty::Any,
    );
    let (_, v_json_obj) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::TryGetGlobal {
            name: s_json,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_parse_fn) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::LoadProp {
            object: v_json_obj,
            name: s_parse,
        },
        Ty::Any,
    );
    let (_, v_cb_rev) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::DefineFunc {
            body: f_reviver,
            length: 2,
            env: EnvBase::Current,
            captures: Vec::new(),
        },
        Ty::Any,
    );
    let (_, v_parsed_with_rev) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::Call {
            callee: v_parse_fn,
            this: Some(v_json_obj),
            args: vec![v_tainted_json, v_cb_rev],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, fn_sink_rev_ret) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::TryGetGlobal {
            name: s_sink_rev_ret,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::Call {
            callee: fn_sink_rev_ret,
            this: None,
            args: vec![v_parsed_with_rev],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );

    let (_, v_cb_mint) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::DefineFunc {
            body: f_mint_rev,
            length: 2,
            env: EnvBase::Current,
            captures: Vec::new(),
        },
        Ty::Any,
    );
    let (_, v_parsed_minted) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::Call {
            callee: v_parse_fn,
            this: Some(v_json_obj),
            args: vec![v_clean_json, v_cb_mint],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, fn_sink_mint_ret) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::TryGetGlobal {
            name: s_sink_mint_ret,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::Call {
            callee: fn_sink_mint_ret,
            this: None,
            args: vec![v_parsed_minted],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_dyn_main, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "dynamic JSON.parse reviver module");

    // 2. Static ArkTS 1.2 module exercising 2-arg `escompat.JSON.parse(text, type)`
    //    and `std.core.JSON.parse(text, type)`.
    let mut m_stat = new_static_module();
    let glob_cid = add_static_class(
        &mut m_stat,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m_stat,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let obj_cid = add_static_class(
        &mut m_stat,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let type_cid = add_static_class(
        &mut m_stat,
        "Lstd/core/Type;",
        "std.core.Type",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let escompat_json_cid = add_static_class(
        &mut m_stat,
        "Lescompat/JSON;",
        "escompat.JSON",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let stdcore_json_cid = add_static_class(
        &mut m_stat,
        "Lstd/core/JSON;",
        "std.core.JSON",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let dto_cid = add_static_class(
        &mut m_stat,
        "Lpkg/Dto;",
        "pkg.Dto",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );

    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let type_ty = Ty::Static(StaticTy::Reference(type_cid));
    let void_ty = Ty::Static(StaticTy::Void);
    let ext_static = Modifiers::PUBLIC
        .union(Modifiers::STATIC)
        .union(Modifiers::EXTERNAL);

    let (f_stat_src, _, _) = add_static_method(
        &mut m_stat,
        glob_cid,
        "staticJsonSource",
        FunctionKind::Function,
        ext_static,
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (f_esc_parse2, _, _) = add_static_method(
        &mut m_stat,
        escompat_json_cid,
        "parse",
        FunctionKind::Function,
        ext_static,
        FuncRole::Normal,
        vec![str_ty.clone(), type_ty.clone()],
        Some(obj_ty.clone()),
    );
    let (f_std_parse2, _, _) = add_static_method(
        &mut m_stat,
        stdcore_json_cid,
        "parse",
        FunctionKind::Function,
        ext_static,
        FuncRole::Normal,
        vec![str_ty.clone(), type_ty.clone()],
        Some(obj_ty.clone()),
    );
    let (f_sink_esc, _, _) = add_static_method(
        &mut m_stat,
        glob_cid,
        "sinkEscompatJson2",
        FunctionKind::Function,
        ext_static,
        FuncRole::Normal,
        vec![obj_ty.clone()],
        Some(void_ty.clone()),
    );
    let (f_sink_std, _, _) = add_static_method(
        &mut m_stat,
        glob_cid,
        "sinkStdCoreJson2",
        FunctionKind::Function,
        ext_static,
        FuncRole::Normal,
        vec![obj_ty.clone()],
        Some(void_ty.clone()),
    );

    let (_, _, b_stat_main_opt) = add_static_method(
        &mut m_stat,
        glob_cid,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_stat_main = b_stat_main_opt.unwrap();
    let (_, v_stat_json) = emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::CallStatic {
            callee: f_stat_src,
            args: Box::new([]),
        },
        str_ty,
    );
    let (_, v_dto_type) = emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::LoadType { class: dto_cid },
        type_ty,
    );
    let (_, v_esc_parsed) = emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::CallStatic {
            callee: f_esc_parse2,
            args: Box::new([v_stat_json, v_dto_type]),
        },
        obj_ty.clone(),
    );
    emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::CallStatic {
            callee: f_sink_esc,
            args: Box::new([v_esc_parsed]),
        },
        void_ty.clone(),
    );
    let (_, v_std_parsed) = emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::CallStatic {
            callee: f_std_parse2,
            args: Box::new([v_stat_json, v_dto_type]),
        },
        obj_ty,
    );
    emit_typed(
        &mut m_stat,
        b_stat_main,
        Op::CallStatic {
            callee: f_sink_std,
            args: Box::new([v_std_parsed]),
        },
        void_ty,
    );
    emit_no_res(&mut m_stat, b_stat_main, Op::Return { value: None });
    assert_valid_ir(&m_stat, "static JSON.parse(text, type) module");

    let merged = merge_ir_modules(&[("dyn_json", &m_dyn), ("stat_json", &m_stat)]);
    assert_valid_ir(&merged, "merged dynamic+static JSON.parse module");

    for rung in [0u8, 1u8, 2u8] {
        let cfg = TaintConfig {
            sources: vec![
                SourceSpec::GlobalLoad {
                    name: "DYN_JSON_SRC".to_owned(),
                },
                SourceSpec::GlobalLoad {
                    name: "REVIVER_MINT_SRC".to_owned(),
                },
                SourceSpec::CallReturn {
                    name: "pkg.ETSGLOBAL.staticJsonSource".to_owned(),
                },
            ],
            sinks: vec![
                SinkSpec::Call {
                    name: "sinkInReviver".to_owned(),
                },
                SinkSpec::Call {
                    name: "sinkReviverReturned".to_owned(),
                },
                SinkSpec::Call {
                    name: "sinkReviverMinted".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.ETSGLOBAL.sinkEscompatJson2".to_owned(),
                },
                SinkSpec::Call {
                    name: "pkg.ETSGLOBAL.sinkStdCoreJson2".to_owned(),
                },
            ],
            alias_rung: rung,
            native_identity: false,
            ..TaintConfig::default()
        };
        let report = run_taint(&merged, &cfg);
        assert_eq!(report.gap_sites_resolved, 2);
        assert_eq!(report.gap_sites_unresolved, 0);
        let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
        for expected in [
            "sinkInReviver",
            "sinkReviverReturned",
            "sinkReviverMinted",
            "pkg.ETSGLOBAL.sinkEscompatJson2",
            "pkg.ETSGLOBAL.sinkStdCoreJson2",
        ] {
            assert!(
                hit_sinks.contains(&expected),
                "rung {rung}: expected hit on {expected}, got {hit_sinks:?}"
            );
        }
        for h in &report.hits {
            assert!(!h.path.is_empty(), "rung {rung}: empty path on {h:?}");
        }
    }
}

// ── 10. Field-Sensitive Cross-Dialect ESValue / JSRuntime Property Projection (#142) ──

#[derive(Debug)]
struct CoarseInteropPlatform {
    base_to_ret: erek_taint::Summary,
    base_to_ret_prim: erek_taint::Summary,
    param0_to_ret: erek_taint::Summary,
    param0_to_ret_prim: erek_taint::Summary,
    param1_to_base: erek_taint::Summary,
    param2_to_param0: erek_taint::Summary,
}

impl CoarseInteropPlatform {
    fn new() -> Self {
        use erek_taint::{Endpoint, Summary};
        Self {
            base_to_ret: Summary::new("coarse platform Base -> Return")
                .flow(Endpoint::Base, Endpoint::Return),
            base_to_ret_prim: Summary::new("coarse platform Base -> Return (prim)")
                .flow(Endpoint::Base, Endpoint::Return)
                .with_returns_primitive(),
            param0_to_ret: Summary::new("coarse platform Param(0) -> Return")
                .flow(Endpoint::Param(0), Endpoint::Return),
            param0_to_ret_prim: Summary::new("coarse platform Param(0) -> Return (prim)")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .with_returns_primitive(),
            param1_to_base: Summary::new("coarse platform Param(1) -> Base")
                .flow(Endpoint::Param(1), Endpoint::Base),
            param2_to_param0: Summary::new("coarse platform Param(2) -> Param(0)")
                .flow(Endpoint::Param(2), Endpoint::Param(0)),
        }
    }
}

impl AnalysisPlatform for CoarseInteropPlatform {}

impl TaintPlatformModel for CoarseInteropPlatform {
    fn lookup_framework_summary(&self, name: &str, _argc: usize) -> Option<&erek_taint::Summary> {
        match name {
            "std.interop.ESValue.getProperty"
            | "std.interop.ESValue.getPropertySafe"
            | "std.interop.ESValue.getIndex"
            | "std.interop.ESValue.unwrap" => Some(&self.base_to_ret),
            "std.interop.ESValue.toString" => Some(&self.base_to_ret_prim),
            "std.interop.ESValue.wrapString" => Some(&self.param0_to_ret),
            "std.interop.ESValue.setProperty" | "std.interop.ESValue.setIndex" => {
                Some(&self.param1_to_base)
            }
            "std.interop.js.JSRuntime.getPropertyString"
            | "std.interop.js.JSRuntime.getElementString" => Some(&self.param0_to_ret_prim),
            "std.interop.js.JSRuntime.setPropertyString" => Some(&self.param2_to_param0),
            _ => None,
        }
    }
}

#[test]
fn cross_dialect_esvalue_and_jsruntime_field_sensitive_property_projection() {
    use erek_taint::Summary;

    // 1. Dynamic 1.1 module (`dyn_prop_box`) WITH `func_main_0` (`ModuleInit`), so merging with
    //    `static_prop_reader` (which also has `_cctor_` `ModuleInit`) synthesizes `LifecycleHarness`
    //    and leaves uncalled `ETSGLOBAL.pullDynamicProperty` unscanned in Rung-2 PTA (mirroring
    //    `exports/static-corpus/hybrid/dyn_prop_to_static_sink.hap`).
    let mut m_dyn = Module::with_dialect(Dialect::DynamicEcma);
    let dyn_desc = m_dyn.sym.intern("Ldyn_prop_box;");
    let dyn_name = m_dyn.sym.intern("dyn_prop_box");
    let mut dyn_cls = ClassData::new(dyn_desc, dyn_name);
    dyn_cls.role = ClassRole::ModuleRecord;
    m_dyn.classes.push(dyn_cls);

    let add_dyn_fn =
        |m: &mut Module, name: &str, role: FuncRole, n_params: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
            fd.role = role;
            fd.frame_abi = FrameAbi::from_call_type_bits(0xF);
            for idx in 0..n_params {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(idx),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let fid = FuncId::new(m.functions.len() as u32);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            let bb = alloc_block(m, fid);
            (fid, bb)
        };

    // f0: `func_main_0` (`ModuleInit`)
    let (_, b_dyn_main) = add_dyn_fn(&mut m_dyn, "func_main_0", FuncRole::ModuleInit, 3);
    emit_no_res(&mut m_dyn, b_dyn_main, Op::Return { value: None });

    // f1: `buildSecretObject()` -> `{ token: globalThis.__erek_dyn_prop_source__(), safe: "ok" }`
    let (_, b_build_obj) = add_dyn_fn(&mut m_dyn, "buildSecretObject", FuncRole::Normal, 3);
    let empty_obj_shape = m_dyn.consts.push(Const::ObjectLiteral(Vec::new()));
    let (_, v_obj) = emit_typed(
        &mut m_dyn,
        b_build_obj,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        Ty::Any,
    );
    let (_, v_g) = emit_typed(&mut m_dyn, b_build_obj, Op::LoadGlobalObject, Ty::Any);
    let src_fn_sym = m_dyn.sym.intern("__erek_dyn_prop_source__");
    let (_, v_src_fn) = emit_typed(
        &mut m_dyn,
        b_build_obj,
        Op::LoadProp {
            object: v_g,
            name: src_fn_sym,
        },
        Ty::Any,
    );
    let (_, v_secret) = emit_typed(
        &mut m_dyn,
        b_build_obj,
        Op::Call {
            callee: v_src_fn,
            this: Some(v_g),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let tok_sym = m_dyn.sym.intern("token");
    emit_no_res(
        &mut m_dyn,
        b_build_obj,
        Op::StoreProp {
            object: v_obj,
            name: tok_sym,
            value: v_secret,
        },
    );
    let safe_sym = m_dyn.sym.intern("safe");
    let ok_sym = m_dyn.sym.intern("ok");
    let ok_cid = m_dyn.consts.push(Const::String(ok_sym));
    let (_, v_ok) = emit_typed(&mut m_dyn, b_build_obj, Op::LoadConst(ok_cid), Ty::Any);
    emit_no_res(
        &mut m_dyn,
        b_build_obj,
        Op::StoreProp {
            object: v_obj,
            name: safe_sym,
            value: v_ok,
        },
    );
    emit_no_res(&mut m_dyn, b_build_obj, Op::Return { value: Some(v_obj) });

    // f2: `buildNestedObject()` -> `{ outer: { inner: globalThis.__erek_dyn_prop_source__() } }`
    let (_, b_build_nested) = add_dyn_fn(&mut m_dyn, "buildNestedObject", FuncRole::Normal, 3);
    let empty_nested_shape = m_dyn.consts.push(Const::ObjectLiteral(Vec::new()));
    let (_, v_inner) = emit_typed(
        &mut m_dyn,
        b_build_nested,
        Op::AllocObject {
            shape: empty_nested_shape,
        },
        Ty::Any,
    );
    let (_, v_g2) = emit_typed(&mut m_dyn, b_build_nested, Op::LoadGlobalObject, Ty::Any);
    let (_, v_src_fn2) = emit_typed(
        &mut m_dyn,
        b_build_nested,
        Op::LoadProp {
            object: v_g2,
            name: src_fn_sym,
        },
        Ty::Any,
    );
    let (_, v_secret2) = emit_typed(
        &mut m_dyn,
        b_build_nested,
        Op::Call {
            callee: v_src_fn2,
            this: Some(v_g2),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let inner_sym = m_dyn.sym.intern("inner");
    emit_no_res(
        &mut m_dyn,
        b_build_nested,
        Op::StoreProp {
            object: v_inner,
            name: inner_sym,
            value: v_secret2,
        },
    );
    let (_, v_outer) = emit_typed(
        &mut m_dyn,
        b_build_nested,
        Op::AllocObject {
            shape: empty_nested_shape,
        },
        Ty::Any,
    );
    let outer_sym = m_dyn.sym.intern("outer");
    emit_no_res(
        &mut m_dyn,
        b_build_nested,
        Op::StoreProp {
            object: v_outer,
            name: outer_sym,
            value: v_inner,
        },
    );
    emit_no_res(
        &mut m_dyn,
        b_build_nested,
        Op::Return {
            value: Some(v_outer),
        },
    );

    // f3: `buildSecretArray()` -> `[globalThis.__erek_dyn_prop_source__()]`
    let (_, b_build_arr) = add_dyn_fn(&mut m_dyn, "buildSecretArray", FuncRole::Normal, 3);
    let (_, v_arr) = emit_typed(
        &mut m_dyn,
        b_build_arr,
        Op::AllocArray { shape: None },
        Ty::Any,
    );
    let (_, v_g3) = emit_typed(&mut m_dyn, b_build_arr, Op::LoadGlobalObject, Ty::Any);
    let (_, v_src_fn3) = emit_typed(
        &mut m_dyn,
        b_build_arr,
        Op::LoadProp {
            object: v_g3,
            name: src_fn_sym,
        },
        Ty::Any,
    );
    let (_, v_secret3) = emit_typed(
        &mut m_dyn,
        b_build_arr,
        Op::Call {
            callee: v_src_fn3,
            this: Some(v_g3),
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let c_zero_arr = m_dyn.consts.push(Const::Int32(0));
    let (_, v_zero_arr) = emit_typed(&mut m_dyn, b_build_arr, Op::LoadConst(c_zero_arr), Ty::Any);
    emit_no_res(
        &mut m_dyn,
        b_build_arr,
        Op::StorePropIdx {
            object: v_arr,
            index: v_zero_arr,
            value: v_secret3,
        },
    );
    emit_no_res(&mut m_dyn, b_build_arr, Op::Return { value: Some(v_arr) });

    // f4: `buildCleanSingletonBox()` -> `{}` (allocated once when called from `_cctor_`)
    let (_, b_build_sbox) = add_dyn_fn(&mut m_dyn, "buildCleanSingletonBox", FuncRole::Normal, 3);
    let (_, v_sbox) = emit_typed(
        &mut m_dyn,
        b_build_sbox,
        Op::AllocObject {
            shape: empty_obj_shape,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_build_sbox,
        Op::Return {
            value: Some(v_sbox),
        },
    );

    // f5: `consumeStaticMutatedObj(func, newTarget, this, obj)` ->
    //     `dynMutatedSecretSink(obj.secretField)` + `dynMutatedOtherCleanSink(obj.otherField)`
    let (f_consume_local, b_consume) =
        add_dyn_fn(&mut m_dyn, "consumeStaticMutatedObj", FuncRole::Normal, 4);
    let p_mut_obj = m_dyn.func(f_consume_local).expect("consume").params[3];
    let secret_field_sym = m_dyn.sym.intern("secretField");
    let other_field_sym = m_dyn.sym.intern("otherField");
    let (_, v_read_sec) = emit_typed(
        &mut m_dyn,
        b_consume,
        Op::LoadProp {
            object: p_mut_obj,
            name: secret_field_sym,
        },
        Ty::Any,
    );
    let dyn_hit_sym = m_dyn.sym.intern("dynMutatedSecretSink");
    let (_, v_dyn_hit_fn) = emit_typed(
        &mut m_dyn,
        b_consume,
        Op::TryGetGlobal {
            name: dyn_hit_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_consume,
        Op::Call {
            callee: v_dyn_hit_fn,
            this: None,
            args: vec![v_read_sec],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, v_read_oth) = emit_typed(
        &mut m_dyn,
        b_consume,
        Op::LoadProp {
            object: p_mut_obj,
            name: other_field_sym,
        },
        Ty::Any,
    );
    let dyn_clean_sym = m_dyn.sym.intern("dynMutatedOtherCleanSink");
    let (_, v_dyn_clean_fn) = emit_typed(
        &mut m_dyn,
        b_consume,
        Op::TryGetGlobal {
            name: dyn_clean_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_consume,
        Op::Call {
            callee: v_dyn_clean_fn,
            this: None,
            args: vec![v_read_oth],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_consume, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "dyn_prop_box standalone module");

    // 2. Static 1.2 module (`static_prop_reader`):
    //    - `_cctor_` (`ModuleInit`, scanned in Rung 2)
    //    - `pullDynamicProperty` (`Normal`, uncalled 0-caller exported static function,
    //      unscanned in Rung 2 when `LifecycleHarness` is active)
    let mut m_stat = new_static_module();
    let stat_glob_local = add_static_class(
        &mut m_stat,
        "Lstatic_prop_reader/ETSGLOBAL;",
        "static_prop_reader.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let void_local = Ty::Static(StaticTy::Void);
    let (_, _, b_cctor_local) = add_static_method(
        &mut m_stat,
        stat_glob_local,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_local.clone()),
    );
    emit_no_res(
        &mut m_stat,
        b_cctor_local.expect("cctor bb"),
        Op::Return { value: None },
    );
    let (_, _, b_pull_local) = add_static_method(
        &mut m_stat,
        stat_glob_local,
        "pullDynamicProperty",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        Vec::new(),
        Some(void_local),
    );
    emit_no_res(
        &mut m_stat,
        b_pull_local.expect("pull bb"),
        Op::Return { value: None },
    );
    assert_valid_ir(&m_stat, "static_prop_reader standalone module");

    let mut merged = merge_ir_modules(&[("dyn_prop_box", &m_dyn), ("static_prop_reader", &m_stat)]);
    let f_build_secret_obj = FuncId::new(1);
    let f_build_nested_obj = FuncId::new(2);
    let f_build_secret_arr = FuncId::new(3);
    let f_build_singleton_box = FuncId::new(4);
    let f_consume_mut_obj = FuncId::new(5);
    let f_stat_cctor = FuncId::new(6);
    let f_pull_dyn_prop = FuncId::new(7);

    let str_cid = add_static_class(
        &mut merged,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let obj_cid = add_static_class(
        &mut merged,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let esval_cid = add_static_class(
        &mut merged,
        "Lstd/interop/ESValue;",
        "std.interop.ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cid),
        Vec::new(),
    );
    let jsval_cid = add_static_class(
        &mut merged,
        "Lstd/interop/js/JSValue;",
        "std.interop.js.JSValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let jsr_cid = add_static_class(
        &mut merged,
        "Lstd/interop/js/JSRuntime;",
        "std.interop.js.JSRuntime",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cid),
        Vec::new(),
    );

    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let esval_ty = Ty::Static(StaticTy::Reference(esval_cid));
    let jsval_ty = Ty::Static(StaticTy::Reference(jsval_cid));
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);

    let ext_inst = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
    let ext_stat = Modifiers::PUBLIC
        .union(Modifiers::STATIC)
        .union(Modifiers::EXTERNAL);

    let (esval_get_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "getProperty",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_get_prop_esv, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "getProperty",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![esval_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_get_index, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "getIndex",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![i32_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_set_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "setProperty",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![str_ty.clone(), esval_ty.clone()],
        Some(void_ty.clone()),
    );
    let (esval_to_string, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "toString",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let (esval_wrap_str, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "wrapString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_unwrap, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "unwrap",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        Vec::new(),
        Some(obj_ty.clone()),
    );
    let (esval_inst_empty, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "instantiateEmptyObject",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(esval_ty.clone()),
    );

    let (jsr_create_obj, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "createObject",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(jsval_ty.clone()),
    );
    let (jsr_get_prop_str, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "getPropertyString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![jsval_ty.clone(), str_ty.clone()],
        Some(str_ty.clone()),
    );
    let (jsr_set_prop_str, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "setPropertyString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![jsval_ty.clone(), str_ty.clone(), str_ty.clone()],
        Some(void_ty.clone()),
    );

    let stat_src_cid = add_static_class(
        &mut merged,
        "Lstatic_prop_reader/StaticPropSource;",
        "static_prop_reader.StaticPropSource",
        ext_inst,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (stat_read_secret, _, _) = add_static_method(
        &mut merged,
        stat_src_cid,
        "readSecret",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let stat_sink_cid = add_static_class(
        &mut merged,
        "Lstatic_prop_reader/StaticPropSink;",
        "static_prop_reader.StaticPropSink",
        ext_inst,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut add_sink_fn = |name: &str| -> FuncId {
        add_static_method(
            &mut merged,
            stat_sink_cid,
            name,
            FunctionKind::Function,
            ext_stat,
            FuncRole::Normal,
            vec![str_ty.clone()],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_prop_leak = add_sink_fn("auditPropertyLeak");
    let sink_clean_unrelated = add_sink_fn("cleanUnrelatedSink");
    let sink_clean_safe = add_sink_fn("cleanSafePropSink");
    let sink_nested_leak = add_sink_fn("auditNestedLeak");
    let sink_clean_nested_wrong = add_sink_fn("cleanNestedWrongSink");
    let sink_wrapped_key_leak = add_sink_fn("auditWrappedKeyLeak");
    let sink_clean_wrapped_key = add_sink_fn("cleanWrappedKeySink");
    let sink_jsr_prop_leak = add_sink_fn("auditJsRuntimePropLeak");
    let sink_clean_jsr_unrelated = add_sink_fn("cleanJsRuntimeUnrelatedSink");
    let sink_indexed_leak = add_sink_fn("auditIndexedLeak");
    let sink_set_prop_readback = add_sink_fn("auditSetPropReadback");
    let sink_clean_set_other = add_sink_fn("cleanSetPropOtherField");
    let sink_clean_sep_box = add_sink_fn("cleanSeparateEmptyBox");
    let sink_jsr_set_get_leak = add_sink_fn("auditJsrSetGetLeak");
    let sink_clean_jsr_set_other = add_sink_fn("cleanJsrSetGetOther");
    let sink_scanned_cctor_leak = add_sink_fn("auditScannedCctorLeak");
    let sink_clean_scanned_unrelated = add_sink_fn("cleanScannedUnrelatedSink");
    let sink_clean_singleton_overwritten = add_sink_fn("cleanSingletonOverwritten");

    // Populate `pullDynamicProperty` (uncalled exported StaticArkTS function — unscanned in Rung 2):
    let b_pull = merged.func(f_pull_dyn_prop).expect("pull").blocks[0];
    merged.block_mut(b_pull).expect("pull bb").insts.clear();

    let (_, v_dyn_obj) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: f_build_secret_obj,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let k_tok = emit_string_const(&mut merged, b_pull, "token", str_cid);
    let k_unrel = emit_string_const(&mut merged, b_pull, "unrelated", str_cid);
    let k_safe = emit_string_const(&mut merged, b_pull, "safe", str_cid);

    // Positive: `objVal.getProperty("token").toString()` -> `auditPropertyLeak`
    let (_, v_tok_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_dyn_obj, k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_tok_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_tok_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_prop_leak,
            args: Box::new([v_tok_str]),
        },
        void_ty.clone(),
    );

    // Negative 1: `objVal.getProperty("unrelated").toString()` -> `cleanUnrelatedSink`
    let (_, v_unrel_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_dyn_obj, k_unrel]),
        },
        esval_ty.clone(),
    );
    let (_, v_unrel_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_unrel_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_unrelated,
            args: Box::new([v_unrel_str]),
        },
        void_ty.clone(),
    );

    // Negative 2: `objVal.getProperty("safe").toString()` -> `cleanSafePropSink`
    let (_, v_safe_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_dyn_obj, k_safe]),
        },
        esval_ty.clone(),
    );
    let (_, v_safe_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_safe_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_safe,
            args: Box::new([v_safe_str]),
        },
        void_ty.clone(),
    );

    // Chained nested object: `nested.getProperty("outer").getProperty("inner" / "wrong")`
    let (_, v_nested_obj) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: f_build_nested_obj,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let k_outer = emit_string_const(&mut merged, b_pull, "outer", str_cid);
    let k_inner = emit_string_const(&mut merged, b_pull, "inner", str_cid);
    let k_wrong = emit_string_const(&mut merged, b_pull, "wrong", str_cid);
    let (_, v_outer_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_nested_obj, k_outer]),
        },
        esval_ty.clone(),
    );
    let (_, v_inner_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_outer_esv, k_inner]),
        },
        esval_ty.clone(),
    );
    let (_, v_inner_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_inner_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_nested_leak,
            args: Box::new([v_inner_str]),
        },
        void_ty.clone(),
    );
    let (_, v_wrong_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_outer_esv, k_wrong]),
        },
        esval_ty.clone(),
    );
    let (_, v_wrong_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_wrong_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_nested_wrong,
            args: Box::new([v_wrong_str]),
        },
        void_ty.clone(),
    );

    // Boxed `ESValue.wrapString` key overload: `objVal.getProperty(ESValue.wrapString("token" / "unrelated"))`
    let (_, v_wrapped_tok_k) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_wtok_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop_esv,
            args: Box::new([v_dyn_obj, v_wrapped_tok_k]),
        },
        esval_ty.clone(),
    );
    let (_, v_wtok_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_wtok_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_wrapped_key_leak,
            args: Box::new([v_wtok_str]),
        },
        void_ty.clone(),
    );
    let (_, v_wrapped_unrel_k) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([k_unrel]),
        },
        esval_ty.clone(),
    );
    let (_, v_wunrel_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop_esv,
            args: Box::new([v_dyn_obj, v_wrapped_unrel_k]),
        },
        esval_ty.clone(),
    );
    let (_, v_wunrel_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_wunrel_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_wrapped_key,
            args: Box::new([v_wunrel_str]),
        },
        void_ty.clone(),
    );

    // `JSRuntime.getPropertyString(obj, "token" / "unrelated")`
    let (_, v_jsr_obj) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: f_build_secret_obj,
            args: Box::new([]),
        },
        jsval_ty.clone(),
    );
    let (_, v_jsr_tok) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_obj, k_tok]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_jsr_prop_leak,
            args: Box::new([v_jsr_tok]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr_unrel) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_obj, k_unrel]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_jsr_unrelated,
            args: Box::new([v_jsr_unrel]),
        },
        void_ty.clone(),
    );

    // Indexed array `arrVal.getIndex(0).toString()`
    let (_, v_dyn_arr) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: f_build_secret_arr,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let idx_zero = emit_i32_const(&mut merged, b_pull, 0);
    let (_, v_idx0_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_index,
            args: Box::new([v_dyn_arr, idx_zero]),
        },
        esval_ty.clone(),
    );
    let (_, v_idx0_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_idx0_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_indexed_leak,
            args: Box::new([v_idx0_str]),
        },
        void_ty.clone(),
    );

    // `ESValue.instantiateEmptyObject()` + `ESValue.setProperty` field-sensitive write + cross-box isolation
    let (_, v_stat_sec) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: stat_read_secret,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let (_, v_stat_sec_esv) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([v_stat_sec]),
        },
        esval_ty.clone(),
    );
    let (_, v_box_a) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_inst_empty,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let (_, v_box_b) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_inst_empty,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let k_sec_field = emit_string_const(&mut merged, b_pull, "secretField", str_cid);
    let k_oth_field = emit_string_const(&mut merged, b_pull, "otherField", str_cid);
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_box_a, k_sec_field, v_stat_sec_esv]),
        },
        void_ty.clone(),
    );
    let (_, v_box_a_sec) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_box_a, k_sec_field]),
        },
        esval_ty.clone(),
    );
    let (_, v_box_a_sec_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_box_a_sec]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_set_prop_readback,
            args: Box::new([v_box_a_sec_str]),
        },
        void_ty.clone(),
    );
    let (_, v_box_a_oth) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_box_a, k_oth_field]),
        },
        esval_ty.clone(),
    );
    let (_, v_box_a_oth_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_box_a_oth]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_set_other,
            args: Box::new([v_box_a_oth_str]),
        },
        void_ty.clone(),
    );
    let (_, v_box_b_sec) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_box_b, k_sec_field]),
        },
        esval_ty.clone(),
    );
    let (_, v_box_b_sec_str) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_box_b_sec]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_sep_box,
            args: Box::new([v_box_b_sec_str]),
        },
        void_ty.clone(),
    );

    // Unwrap `boxA` and pass into DynamicEcma `consumeStaticMutatedObj(unwrapped)`
    let (_, v_unwrapped_a) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: esval_unwrap,
            args: Box::new([v_box_a]),
        },
        obj_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: f_consume_mut_obj,
            args: Box::new([v_unwrapped_a]),
        },
        Ty::Any,
    );

    // `JSRuntime.createObject()` + `JSRuntime.setPropertyString` + `JSRuntime.getPropertyString`
    let (_, v_jsr_box) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_create_obj,
            args: Box::new([]),
        },
        jsval_ty.clone(),
    );
    let k_jsr_sec = emit_string_const(&mut merged, b_pull, "jsrSecret", str_cid);
    let k_jsr_oth = emit_string_const(&mut merged, b_pull, "jsrOther", str_cid);
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_set_prop_str,
            args: Box::new([v_jsr_box, k_jsr_sec, v_stat_sec]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr_got_sec) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box, k_jsr_sec]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_jsr_set_get_leak,
            args: Box::new([v_jsr_got_sec]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr_got_oth) = emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box, k_jsr_oth]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_pull,
        Op::CallStatic {
            callee: sink_clean_jsr_set_other,
            args: Box::new([v_jsr_got_oth]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut merged, b_pull, Op::Return { value: None });

    // Populate `_cctor_` (`ModuleInit` — scanned in Rung 2 PTA & `D5` concrete singleton scope!):
    let b_cctor = merged.func(f_stat_cctor).expect("cctor").blocks[0];
    merged.block_mut(b_cctor).expect("cctor bb").insts.clear();

    let (_, v_scanned_obj) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: f_build_secret_obj,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let c_k_tok = emit_string_const(&mut merged, b_cctor, "token", str_cid);
    let c_k_unrel = emit_string_const(&mut merged, b_cctor, "unrelated", str_cid);
    let (_, v_sc_tok_esv) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_scanned_obj, c_k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_sc_tok_str) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_sc_tok_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: sink_scanned_cctor_leak,
            args: Box::new([v_sc_tok_str]),
        },
        void_ty.clone(),
    );
    let (_, v_sc_unrel_esv) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_scanned_obj, c_k_unrel]),
        },
        esval_ty.clone(),
    );
    let (_, v_sc_unrel_str) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_sc_unrel_esv]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: sink_clean_scanned_unrelated,
            args: Box::new([v_sc_unrel_str]),
        },
        void_ty.clone(),
    );

    // `D5` concrete-singleton overwrite sanitization via `ESValue.setProperty`
    // (allocated directly inside `_cctor_` `ModuleInit`, which executes at most once):
    let _ = f_build_singleton_box;
    let (_, v_sbox_esv) = emit_typed(
        &mut merged,
        b_cctor,
        Op::NewObject { class: esval_cid },
        esval_ty.clone(),
    );
    let (_, v_c_sec) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: stat_read_secret,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let (_, v_c_sec_esv) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([v_c_sec]),
        },
        esval_ty.clone(),
    );
    let c_k_sec = emit_string_const(&mut merged, b_cctor, "secretField", str_cid);
    emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_sbox_esv, c_k_sec, v_c_sec_esv]),
        },
        void_ty.clone(),
    );
    let c_clean_str = emit_string_const(&mut merged, b_cctor, "sanitized", str_cid);
    let (_, v_c_clean_esv) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([c_clean_str]),
        },
        esval_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_sbox_esv, c_k_sec, v_c_clean_esv]),
        },
        void_ty.clone(),
    );
    let (_, v_sbox_after) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_sbox_esv, c_k_sec]),
        },
        esval_ty,
    );
    let (_, v_sbox_after_str) = emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_sbox_after]),
        },
        str_ty,
    );
    emit_typed(
        &mut merged,
        b_cctor,
        Op::CallStatic {
            callee: sink_clean_singleton_overwritten,
            args: Box::new([v_sbox_after_str]),
        },
        void_ty,
    );
    emit_no_res(&mut merged, b_cctor, Op::Return { value: None });
    assert_valid_ir(
        &merged,
        "merged cross-dialect ESValue/JSRuntime property projection module",
    );

    let sources = vec![
        SourceSpec::CallReturn {
            name: "__erek_dyn_prop_source__".to_owned(),
        },
        SourceSpec::CallReturn {
            name: "static_prop_reader.StaticPropSource.readSecret".to_owned(),
        },
    ];
    let all_sinks = vec![
        "static_prop_reader.StaticPropSink.auditPropertyLeak",
        "static_prop_reader.StaticPropSink.cleanUnrelatedSink",
        "static_prop_reader.StaticPropSink.cleanSafePropSink",
        "static_prop_reader.StaticPropSink.auditNestedLeak",
        "static_prop_reader.StaticPropSink.cleanNestedWrongSink",
        "static_prop_reader.StaticPropSink.auditWrappedKeyLeak",
        "static_prop_reader.StaticPropSink.cleanWrappedKeySink",
        "static_prop_reader.StaticPropSink.auditJsRuntimePropLeak",
        "static_prop_reader.StaticPropSink.cleanJsRuntimeUnrelatedSink",
        "static_prop_reader.StaticPropSink.auditIndexedLeak",
        "static_prop_reader.StaticPropSink.auditSetPropReadback",
        "static_prop_reader.StaticPropSink.cleanSetPropOtherField",
        "static_prop_reader.StaticPropSink.cleanSeparateEmptyBox",
        "static_prop_reader.StaticPropSink.auditJsrSetGetLeak",
        "static_prop_reader.StaticPropSink.cleanJsrSetGetOther",
        "static_prop_reader.StaticPropSink.auditScannedCctorLeak",
        "static_prop_reader.StaticPropSink.cleanScannedUnrelatedSink",
        "static_prop_reader.StaticPropSink.cleanSingletonOverwritten",
        "dynMutatedSecretSink",
        "dynMutatedOtherCleanSink",
    ];
    let sinks: Vec<SinkSpec> = all_sinks
        .iter()
        .map(|s| SinkSpec::Call {
            name: (*s).to_owned(),
        })
        .collect();

    let expected_positive = [
        "static_prop_reader.StaticPropSink.auditPropertyLeak",
        "static_prop_reader.StaticPropSink.auditNestedLeak",
        "static_prop_reader.StaticPropSink.auditWrappedKeyLeak",
        "static_prop_reader.StaticPropSink.auditJsRuntimePropLeak",
        "static_prop_reader.StaticPropSink.auditIndexedLeak",
        "static_prop_reader.StaticPropSink.auditSetPropReadback",
        "static_prop_reader.StaticPropSink.auditJsrSetGetLeak",
        "static_prop_reader.StaticPropSink.auditScannedCctorLeak",
        "dynMutatedSecretSink",
    ];
    let expected_negative = [
        "static_prop_reader.StaticPropSink.cleanUnrelatedSink",
        "static_prop_reader.StaticPropSink.cleanSafePropSink",
        "static_prop_reader.StaticPropSink.cleanNestedWrongSink",
        "static_prop_reader.StaticPropSink.cleanWrappedKeySink",
        "static_prop_reader.StaticPropSink.cleanJsRuntimeUnrelatedSink",
        "static_prop_reader.StaticPropSink.cleanSetPropOtherField",
        "static_prop_reader.StaticPropSink.cleanSeparateEmptyBox",
        "static_prop_reader.StaticPropSink.cleanJsrSetGetOther",
        "static_prop_reader.StaticPropSink.cleanScannedUnrelatedSink",
        "static_prop_reader.StaticPropSink.cleanSingletonOverwritten",
        "dynMutatedOtherCleanSink",
    ];

    let platform: Arc<dyn TaintPlatformModel> = Arc::new(CoarseInteropPlatform::new());

    for with_platform in [false, true] {
        for rung in [0u8, 1u8, 2u8] {
            let cfg = TaintConfig {
                sources: sources.clone(),
                sinks: sinks.clone(),
                alias_rung: rung,
                native_identity: false,
                platform_model: with_platform.then(|| Arc::clone(&platform)),
                ..TaintConfig::default()
            };
            let report = run_taint(&merged, &cfg);
            let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();

            for pos in expected_positive {
                let matching: Vec<_> = report.hits.iter().filter(|h| h.sink == pos).collect();
                assert!(
                    !matching.is_empty(),
                    "with_platform={with_platform}, rung={rung}: expected hit on {pos}, got {hit_sinks:?}"
                );
                for h in matching {
                    assert!(
                        h.path.len() >= 3,
                        "with_platform={with_platform}, rung={rung}: expected non-trivial witness path on {pos}, got {:?}",
                        h.path
                    );
                }
            }
            for neg in expected_negative {
                assert!(
                    !hit_sinks.contains(&neg),
                    "with_platform={with_platform}, rung={rung}: unexpected false positive on {neg} (hits: {hit_sinks:?})"
                );
            }
        }
    }

    // Tier-1 user override precedence: registering a pure sanitizer user summary on
    // `std.interop.ESValue.getProperty` must override builtin field projection!
    let cfg_override = TaintConfig {
        sources,
        sinks,
        alias_rung: 2,
        native_identity: false,
        platform_model: Some(platform),
        extra_summaries: vec![SummaryRule::any(
            "std.interop.ESValue.getProperty",
            Summary::new("user-override-block-getProperty").exclusive(),
        )],
        ..TaintConfig::default()
    };
    let override_report = run_taint(&merged, &cfg_override);
    let override_sinks: Vec<&str> = override_report
        .hits
        .iter()
        .map(|h| h.sink.as_str())
        .collect();
    assert!(
        !override_sinks.contains(&"static_prop_reader.StaticPropSink.auditPropertyLeak"),
        "Tier-1 user summary on ESValue.getProperty must override builtin projection, got {override_sinks:?}"
    );
    assert!(
        override_sinks.contains(&"static_prop_reader.StaticPropSink.auditJsRuntimePropLeak"),
        "Non-overridden JSRuntime.getPropertyString must still fire, got {override_sinks:?}"
    );
}

/// Issue `#142` blind-review regression:
/// (a) Soundness: general `fresh_result_site` objects (`CreateObjectWithExcludedKeys`,
///     `CopyRestArgs`, `GetIterator`, and Rung-2 0-flow summary-fresh call results) passed to
///     an unresolved/unknown-target callee that performs a tainted property store to an unknown
///     receiver (`HeapKey::Unknown.[Named("token")]`) still taint a subsequent property load
///     (`fresh.token`) in the caller across Rungs `0`/`1`/`2` (while an unescaped Rung-2
///     summary-fresh call result still prunes `HeapKey::Unknown` on Rung `2`).
/// (b) Precision: in the exact same module while `HeapKey::Unknown.[Named("token")]` is live,
///     `ESValue.instantiateEmptyObject` and `JSRuntime.createObject` field-sensitive
///     `InteropPropAccess` across Rungs `0`/`1`/`2` still isolate `Named("safe")` vs
///     `Named("token")` with zero false positives.
#[test]
fn fresh_container_wildcard_guard_scoped_to_interop_containers() {
    use erek_taint::Summary;

    let mut m_dyn = Module::with_dialect(Dialect::DynamicEcma);
    let dyn_desc = m_dyn.sym.intern("Ldyn_fresh_wildcard;");
    let dyn_name = m_dyn.sym.intern("dyn_fresh_wildcard");
    let mut dyn_cls = ClassData::new(dyn_desc, dyn_name);
    dyn_cls.role = ClassRole::ModuleRecord;
    m_dyn.classes.push(dyn_cls);

    let add_dyn_fn =
        |m: &mut Module, name: &str, role: FuncRole, n_params: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
            fd.role = role;
            fd.frame_abi = FrameAbi::from_call_type_bits(0xF);
            for idx in 0..n_params {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(idx),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let fid = FuncId::new(m.functions.len() as u32);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            let bb = alloc_block(m, fid);
            (fid, bb)
        };

    // f0: `func_main_0` (`ModuleInit`)
    let (_, b_dyn_main) = add_dyn_fn(&mut m_dyn, "func_main_0", FuncRole::ModuleInit, 3);

    // f1: `opaqueUnknownWriter(func, newTarget, this, arg)` — resolves an unknown store target
    // via an unmodeled external helper `__opaque_unwrap__(arg)` and writes `target.token = source()`,
    // producing `TaintBase::Heap(HeapKey::Unknown).[Named("token")]`.
    let (f_opaque_writer, b_writer) =
        add_dyn_fn(&mut m_dyn, "opaqueUnknownWriter", FuncRole::Normal, 4);
    let p_writer_arg = m_dyn.func(f_opaque_writer).expect("writer").params[3];
    let unwrap_sym = m_dyn.sym.intern("__opaque_unwrap__");
    let (_, v_unwrap_fn) = emit_typed(
        &mut m_dyn,
        b_writer,
        Op::TryGetGlobal {
            name: unwrap_sym,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_unk_target) = emit_typed(
        &mut m_dyn,
        b_writer,
        Op::Call {
            callee: v_unwrap_fn,
            this: None,
            args: vec![p_writer_arg],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let src_sym = m_dyn.sym.intern("__erek_dyn_prop_source__");
    let (_, v_src_fn) = emit_typed(
        &mut m_dyn,
        b_writer,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_secret) = emit_typed(
        &mut m_dyn,
        b_writer,
        Op::Call {
            callee: v_src_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let tok_sym = m_dyn.sym.intern("token");
    emit_no_res(
        &mut m_dyn,
        b_writer,
        Op::StoreProp {
            object: v_unk_target,
            name: tok_sym,
            value: v_secret,
        },
    );
    emit_no_res(&mut m_dyn, b_writer, Op::Return { value: None });

    // f2: `benignNoop(func, newTarget, this, arg)` — second branch target for indirect `fnPtr`
    // so `fnPtr(fresh)` is an unresolved/polymorphic indirect call site.
    let (f_benign_noop, b_noop) = add_dyn_fn(&mut m_dyn, "benignNoop", FuncRole::Normal, 4);
    emit_no_res(&mut m_dyn, b_noop, Op::Return { value: None });

    // f3: `unknownStoreOnly()` — writes `globalThis.__opaque_box__().token = source()` so
    // `Heap(HeapKey::Unknown).[Named("token")]` is also live across unresolved external
    // registration calls (`__unresolved_register__(freshRest)`) and inside StaticArkTS callers.
    let (f_unk_store_only, b_unk_only) =
        add_dyn_fn(&mut m_dyn, "unknownStoreOnly", FuncRole::Normal, 3);
    let opaque_box_sym = m_dyn.sym.intern("__opaque_box__");
    let (_, v_box_fn) = emit_typed(
        &mut m_dyn,
        b_unk_only,
        Op::TryGetGlobal {
            name: opaque_box_sym,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_unk_box) = emit_typed(
        &mut m_dyn,
        b_unk_only,
        Op::Call {
            callee: v_box_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, v_src_fn2) = emit_typed(
        &mut m_dyn,
        b_unk_only,
        Op::TryGetGlobal {
            name: src_sym,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_secret2) = emit_typed(
        &mut m_dyn,
        b_unk_only,
        Op::Call {
            callee: v_src_fn2,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_unk_only,
        Op::StoreProp {
            object: v_unk_box,
            name: tok_sym,
            value: v_secret2,
        },
    );
    emit_no_res(&mut m_dyn, b_unk_only, Op::Return { value: None });

    // f4: `exerciseUncalledSpreadAndRest(...freshRest)` — uncalled exported JS entrypoint
    // (unscanned by `LifecycleHarness`-rooted Rung-2 PTA, so `site_info_at` falls back to
    // `has_unknown == true` even at Rung 2): tests BOTH `CopyRestArgs` and
    // `CreateObjectWithExcludedKeys` passed to unresolved/unknown-target callees across Rungs 0/1/2!
    let (_, b_rest) = add_dyn_fn(
        &mut m_dyn,
        "exerciseUncalledSpreadAndRest",
        FuncRole::Normal,
        3,
    );
    let (_, v_fresh_rest) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::CopyRestArgs { start_index: 0 },
        Ty::Any,
    );
    let empty_rest_shape = m_dyn.consts.push(Const::ObjectLiteral(Vec::new()));
    let (_, v_rest_seed) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::AllocObject {
            shape: empty_rest_shape,
        },
        Ty::Any,
    );
    let (_, v_uncalled_spread) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::CreateObjectWithExcludedKeys {
            obj: v_rest_seed,
            keys: Vec::new(),
        },
        Ty::Any,
    );
    let unres_reg_sym = m_dyn.sym.intern("__unresolved_register__");
    let (_, v_unres_reg) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::TryGetGlobal {
            name: unres_reg_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rest,
        Op::Call {
            callee: v_unres_reg,
            this: None,
            args: vec![v_fresh_rest],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rest,
        Op::Call {
            callee: v_unres_reg,
            this: None,
            args: vec![v_uncalled_spread],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let (_, v_unk_only_ref) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::DefineFunc {
            body: f_unk_store_only,
            length: 0,
            env: erek_ir::op::EnvBase::Current,
            captures: Vec::new(),
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rest,
        Op::Call {
            callee: v_unk_only_ref,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, v_rest_tok) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::LoadProp {
            object: v_fresh_rest,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_rest_sink = m_dyn.sym.intern("dynRestFreshHitSink");
    let (_, v_rest_sink) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::TryGetGlobal {
            name: s_rest_sink,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rest,
        Op::Call {
            callee: v_rest_sink,
            this: None,
            args: vec![v_rest_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    let (_, v_uncalled_spread_tok) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::LoadProp {
            object: v_uncalled_spread,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_uncalled_spread_sink = m_dyn.sym.intern("dynUncalledSpreadFreshHitSink");
    let (_, v_uncalled_spread_sink) = emit_typed(
        &mut m_dyn,
        b_rest,
        Op::TryGetGlobal {
            name: s_uncalled_spread_sink,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_rest,
        Op::Call {
            callee: v_uncalled_spread_sink,
            this: None,
            args: vec![v_uncalled_spread_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_rest, Op::Return { value: None });

    // Populate `func_main_0`:
    // Build indirect `fnPtr = cond ? opaqueUnknownWriter : benignNoop`, then test:
    //   1) `freshSpread = CreateObjectWithExcludedKeys(seed, [])` -> `fnPtr(freshSpread)` -> `dynSpreadFreshHitSink(freshSpread.token)`
    //   2) `freshIter = GetIterator(seed)` -> `fnPtr(freshIter)` -> `dynIterFreshHitSink(freshIter.token)`
    //   3) `freshCustom = customEmptyBox()` (Rung-2 0-flow summary) -> `fnPtr(freshCustom)` -> `dynSummaryFreshEscapedHitSink(freshCustom.token)`
    //   4) `unescapedCustom = customEmptyBox()` (NOT passed to any call) -> `dynUnescapedSummaryFreshCleanSink(unescapedCustom.token)`
    //   5) call `exerciseRestFresh()`
    let b_t = alloc_block(&mut m_dyn, FuncId::new(0));
    let b_f = alloc_block(&mut m_dyn, FuncId::new(0));
    let b_join = alloc_block(&mut m_dyn, FuncId::new(0));
    let cond_sym = m_dyn.sym.intern("__dyn_cond__");
    let (_, v_cond) = emit_typed(
        &mut m_dyn,
        b_dyn_main,
        Op::TryGetGlobal {
            name: cond_sym,
            default: None,
        },
        Ty::Any,
    );
    emit_no_res(
        &mut m_dyn,
        b_dyn_main,
        Op::CondBranch {
            cond: v_cond,
            true_dest: b_t,
            false_dest: b_f,
        },
    );
    m_dyn.block_mut(b_t).expect("b_t").preds.push(Edge {
        from: b_dyn_main,
        kind: EdgeKind::Normal,
    });
    m_dyn.block_mut(b_f).expect("b_f").preds.push(Edge {
        from: b_dyn_main,
        kind: EdgeKind::Normal,
    });
    let (_, v_writer_ref) = emit_typed(
        &mut m_dyn,
        b_t,
        Op::DefineFunc {
            body: f_opaque_writer,
            length: 1,
            env: erek_ir::op::EnvBase::Current,
            captures: Vec::new(),
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_t, Op::Branch { dest: b_join });
    let (_, v_noop_ref) = emit_typed(
        &mut m_dyn,
        b_f,
        Op::DefineFunc {
            body: f_benign_noop,
            length: 1,
            env: erek_ir::op::EnvBase::Current,
            captures: Vec::new(),
        },
        Ty::Any,
    );
    emit_no_res(&mut m_dyn, b_f, Op::Branch { dest: b_join });
    m_dyn.block_mut(b_join).expect("b_join").preds.extend([
        Edge {
            from: b_t,
            kind: EdgeKind::Normal,
        },
        Edge {
            from: b_f,
            kind: EdgeKind::Normal,
        },
    ]);
    let (_, v_fn_ptr) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::normal(b_t, v_writer_ref),
                erek_ir::PhiInput::normal(b_f, v_noop_ref),
            ],
        },
        Ty::Any,
    );

    let empty_shape = m_dyn.consts.push(Const::ObjectLiteral(Vec::new()));
    let (_, v_seed) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::AllocObject { shape: empty_shape },
        Ty::Any,
    );

    // 1) `CreateObjectWithExcludedKeys`
    let (_, v_fresh_spread) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::CreateObjectWithExcludedKeys {
            obj: v_seed,
            keys: Vec::new(),
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_fn_ptr,
            this: None,
            args: vec![v_fresh_spread],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let (_, v_spread_tok) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::LoadProp {
            object: v_fresh_spread,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_spread_sink = m_dyn.sym.intern("dynSpreadFreshHitSink");
    let (_, v_spread_sink) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::TryGetGlobal {
            name: s_spread_sink,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_spread_sink,
            this: None,
            args: vec![v_spread_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );

    // 2) `GetIterator`
    let (_, v_fresh_iter) =
        emit_typed(&mut m_dyn, b_join, Op::GetIterator { obj: v_seed }, Ty::Any);
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_fn_ptr,
            this: None,
            args: vec![v_fresh_iter],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let (_, v_iter_tok) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::LoadProp {
            object: v_fresh_iter,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_iter_sink = m_dyn.sym.intern("dynIterFreshHitSink");
    let (_, v_iter_sink) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::TryGetGlobal {
            name: s_iter_sink,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_iter_sink,
            this: None,
            args: vec![v_iter_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );

    // 3) Escaped Rung-2 0-flow summary-fresh call (`customEmptyBox()`)
    let s_custom_box = m_dyn.sym.intern("customEmptyBox");
    let (_, v_custom_fn) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::TryGetGlobal {
            name: s_custom_box,
            default: None,
        },
        Ty::Any,
    );
    let (_, v_fresh_custom) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_custom_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_fn_ptr,
            this: None,
            args: vec![v_fresh_custom],
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let (_, v_custom_tok) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::LoadProp {
            object: v_fresh_custom,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_custom_hit = m_dyn.sym.intern("dynSummaryFreshEscapedHitSink");
    let (_, v_custom_hit) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::TryGetGlobal {
            name: s_custom_hit,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_custom_hit,
            this: None,
            args: vec![v_custom_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );

    // 4) Unescaped Rung-2 0-flow summary-fresh call (`customEmptyBox()`): never passed to any
    //    callee, so Rung 2 still prunes `Heap(HeapKey::Unknown)` (`e13` invariant).
    let (_, v_unesc_custom) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_custom_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        Ty::Any,
    );
    let (_, v_unesc_tok) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::LoadProp {
            object: v_unesc_custom,
            name: tok_sym,
        },
        Ty::Any,
    );
    let s_unesc_clean = m_dyn.sym.intern("dynUnescapedSummaryFreshCleanSink");
    let (_, v_unesc_clean) = emit_typed(
        &mut m_dyn,
        b_join,
        Op::TryGetGlobal {
            name: s_unesc_clean,
            default: None,
        },
        Ty::Any,
    );
    emit_typed(
        &mut m_dyn,
        b_join,
        Op::Call {
            callee: v_unesc_clean,
            this: None,
            args: vec![v_unesc_tok],
            kind: CallKind::Direct,
        },
        Ty::Any,
    );

    emit_no_res(&mut m_dyn, b_join, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "dyn_fresh_wildcard standalone module");

    // Static 1.2 module (`static_interop_box_isolation`):
    // Calls `unknownStoreOnly()` so `Heap(HeapKey::Unknown).[Named("token")]` is live right inside
    // `verifyInteropIsolation`, then verifies `ESValue.instantiateEmptyObject` and
    // `JSRuntime.createObject` still isolate `Named("safe")` vs `Named("token")` across Rungs 0/1/2!
    let mut m_stat = new_static_module();
    let stat_glob_local = add_static_class(
        &mut m_stat,
        "Lstatic_interop_box/ETSGLOBAL;",
        "static_interop_box.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let void_local = Ty::Static(StaticTy::Void);
    let (_, _, b_cctor_local) = add_static_method(
        &mut m_stat,
        stat_glob_local,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_local.clone()),
    );
    emit_no_res(
        &mut m_stat,
        b_cctor_local.expect("cctor bb"),
        Op::Return { value: None },
    );
    let (_, _, b_iso_local) = add_static_method(
        &mut m_stat,
        stat_glob_local,
        "verifyInteropIsolation",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        Vec::new(),
        Some(void_local),
    );
    emit_no_res(
        &mut m_stat,
        b_iso_local.expect("iso bb"),
        Op::Return { value: None },
    );
    assert_valid_ir(&m_stat, "static_interop_box standalone module");

    let mut merged = merge_ir_modules(&[
        ("dyn_fresh_wildcard", &m_dyn),
        ("static_interop_box", &m_stat),
    ]);
    let f_merged_unk_store = FuncId::new(3);
    let f_verify_iso = FuncId::new(6);

    let str_cid = add_static_class(
        &mut merged,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let obj_cid = add_static_class(
        &mut merged,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let esval_cid = add_static_class(
        &mut merged,
        "Lstd/interop/ESValue;",
        "std.interop.ESValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cid),
        Vec::new(),
    );
    let jsval_cid = add_static_class(
        &mut merged,
        "Lstd/interop/js/JSValue;",
        "std.interop.js.JSValue",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let jsr_cid = add_static_class(
        &mut merged,
        "Lstd/interop/js/JSRuntime;",
        "std.interop.js.JSRuntime",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cid),
        Vec::new(),
    );

    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let esval_ty = Ty::Static(StaticTy::Reference(esval_cid));
    let jsval_ty = Ty::Static(StaticTy::Reference(jsval_cid));
    let void_ty = Ty::Static(StaticTy::Void);
    let ext_inst = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
    let ext_stat = Modifiers::PUBLIC
        .union(Modifiers::STATIC)
        .union(Modifiers::EXTERNAL);

    let (esval_inst_empty, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "instantiateEmptyObject",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(esval_ty.clone()),
    );
    let (esval_set_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "setProperty",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![str_ty.clone(), esval_ty.clone()],
        Some(void_ty.clone()),
    );
    let (esval_get_prop, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "getProperty",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_wrap_str, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "wrapString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(esval_ty.clone()),
    );
    let (esval_to_string, _, _) = add_static_method(
        &mut merged,
        esval_cid,
        "toString",
        FunctionKind::Function,
        ext_inst,
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let (jsr_create_obj, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "createObject",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(jsval_ty.clone()),
    );
    let (jsr_set_prop_str, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "setPropertyString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![jsval_ty.clone(), str_ty.clone(), str_ty.clone()],
        Some(void_ty.clone()),
    );
    let (jsr_get_prop_str, _, _) = add_static_method(
        &mut merged,
        jsr_cid,
        "getPropertyString",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        vec![jsval_ty.clone(), str_ty.clone()],
        Some(str_ty.clone()),
    );

    let stat_src_cid = add_static_class(
        &mut merged,
        "Lstatic_interop_box/StaticSource;",
        "static_interop_box.StaticSource",
        ext_inst,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (stat_read_secret, _, _) = add_static_method(
        &mut merged,
        stat_src_cid,
        "readSecret",
        FunctionKind::Function,
        ext_stat,
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let stat_sink_cid = add_static_class(
        &mut merged,
        "Lstatic_interop_box/StaticSink;",
        "static_interop_box.StaticSink",
        ext_inst,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut add_sink_fn = |name: &str| -> FuncId {
        add_static_method(
            &mut merged,
            stat_sink_cid,
            name,
            FunctionKind::Function,
            ext_stat,
            FuncRole::Normal,
            vec![str_ty.clone()],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_es_safe_hit = add_sink_fn("auditEsBoxSafeHit");
    let sink_es_tok_clean = add_sink_fn("cleanEsBoxTokenIsolated");
    let sink_es_tok_hit = add_sink_fn("auditEsBoxTokenHit");
    let sink_es_safe_clean = add_sink_fn("cleanEsBoxSafeIsolated");
    let sink_jsr_safe_hit = add_sink_fn("auditJsrBoxSafeHit");
    let sink_jsr_tok_clean = add_sink_fn("cleanJsrBoxTokenIsolated");
    let sink_jsr_tok_hit = add_sink_fn("auditJsrBoxTokenHit");
    let sink_jsr_safe_clean = add_sink_fn("cleanJsrBoxSafeIsolated");

    let b_iso = merged.func(f_verify_iso).expect("verify_iso").blocks[0];
    merged.block_mut(b_iso).expect("iso bb").insts.clear();

    // Bring `Heap(HeapKey::Unknown).[Named("token")]` live into `verifyInteropIsolation`!
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: f_merged_unk_store,
            args: Box::new([]),
        },
        void_ty.clone(),
    );

    let k_tok = emit_string_const(&mut merged, b_iso, "token", str_cid);
    let k_safe = emit_string_const(&mut merged, b_iso, "safe", str_cid);
    let (_, v_stat_sec) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: stat_read_secret,
            args: Box::new([]),
        },
        str_ty.clone(),
    );
    let (_, v_stat_sec_esv) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_wrap_str,
            args: Box::new([v_stat_sec]),
        },
        esval_ty.clone(),
    );

    // ESValue Box 1: taint `"safe"` only -> `"safe"` hits, `"token"` stays clean (despite live `HeapKey::Unknown.token`)!
    let (_, v_es_box1_raw) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_inst_empty,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    let (_, v_es_box1) = emit_typed(
        &mut merged,
        b_iso,
        Op::Mov { src: v_es_box1_raw },
        esval_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_es_box1, k_safe, v_stat_sec_esv]),
        },
        void_ty.clone(),
    );
    let (_, v_es1_safe) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_es_box1_raw, k_safe]),
        },
        esval_ty.clone(),
    );
    let (_, v_es1_safe_s) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_es1_safe]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_es_safe_hit,
            args: Box::new([v_es1_safe_s]),
        },
        void_ty.clone(),
    );
    let (_, v_es1_tok) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_es_box1, k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_es1_tok_s) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_es1_tok]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_es_tok_clean,
            args: Box::new([v_es1_tok_s]),
        },
        void_ty.clone(),
    );

    // ESValue Box 2: taint `"token"` only -> `"token"` hits, `"safe"` stays clean!
    let (_, v_es_box2) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_inst_empty,
            args: Box::new([]),
        },
        esval_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_set_prop,
            args: Box::new([v_es_box2, k_tok, v_stat_sec_esv]),
        },
        void_ty.clone(),
    );
    let (_, v_es2_tok) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_es_box2, k_tok]),
        },
        esval_ty.clone(),
    );
    let (_, v_es2_tok_s) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_es2_tok]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_es_tok_hit,
            args: Box::new([v_es2_tok_s]),
        },
        void_ty.clone(),
    );
    let (_, v_es2_safe) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_get_prop,
            args: Box::new([v_es_box2, k_safe]),
        },
        esval_ty.clone(),
    );
    let (_, v_es2_safe_s) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: esval_to_string,
            args: Box::new([v_es2_safe]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_es_safe_clean,
            args: Box::new([v_es2_safe_s]),
        },
        void_ty.clone(),
    );

    // JSRuntime Box 1: taint `"safe"` only -> `"safe"` hits, `"token"` stays clean!
    let (_, v_jsr_box1) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_create_obj,
            args: Box::new([]),
        },
        jsval_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_set_prop_str,
            args: Box::new([v_jsr_box1, k_safe, v_stat_sec]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr1_safe) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box1, k_safe]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_jsr_safe_hit,
            args: Box::new([v_jsr1_safe]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr1_tok) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box1, k_tok]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_jsr_tok_clean,
            args: Box::new([v_jsr1_tok]),
        },
        void_ty.clone(),
    );

    // JSRuntime Box 2: taint `"token"` only -> `"token"` hits, `"safe"` stays clean!
    let (_, v_jsr_box2) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_create_obj,
            args: Box::new([]),
        },
        jsval_ty,
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_set_prop_str,
            args: Box::new([v_jsr_box2, k_tok, v_stat_sec]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr2_tok) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box2, k_tok]),
        },
        str_ty.clone(),
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_jsr_tok_hit,
            args: Box::new([v_jsr2_tok]),
        },
        void_ty.clone(),
    );
    let (_, v_jsr2_safe) = emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: jsr_get_prop_str,
            args: Box::new([v_jsr_box2, k_safe]),
        },
        str_ty,
    );
    emit_typed(
        &mut merged,
        b_iso,
        Op::CallStatic {
            callee: sink_jsr_safe_clean,
            args: Box::new([v_jsr2_safe]),
        },
        void_ty,
    );
    emit_no_res(&mut merged, b_iso, Op::Return { value: None });
    assert_valid_ir(
        &merged,
        "merged general-fresh soundness vs interop-fresh precision module",
    );

    let sources = vec![
        SourceSpec::CallReturn {
            name: "__erek_dyn_prop_source__".to_owned(),
        },
        SourceSpec::CallReturn {
            name: "static_interop_box.StaticSource.readSecret".to_owned(),
        },
    ];
    let all_sinks = [
        "dynSpreadFreshHitSink",
        "dynUncalledSpreadFreshHitSink",
        "dynIterFreshHitSink",
        "dynRestFreshHitSink",
        "dynSummaryFreshEscapedHitSink",
        "dynUnescapedSummaryFreshCleanSink",
        "static_interop_box.StaticSink.auditEsBoxSafeHit",
        "static_interop_box.StaticSink.cleanEsBoxTokenIsolated",
        "static_interop_box.StaticSink.auditEsBoxTokenHit",
        "static_interop_box.StaticSink.cleanEsBoxSafeIsolated",
        "static_interop_box.StaticSink.auditJsrBoxSafeHit",
        "static_interop_box.StaticSink.cleanJsrBoxTokenIsolated",
        "static_interop_box.StaticSink.auditJsrBoxTokenHit",
        "static_interop_box.StaticSink.cleanJsrBoxSafeIsolated",
    ];
    let sinks: Vec<SinkSpec> = all_sinks
        .iter()
        .map(|s| SinkSpec::Call {
            name: (*s).to_owned(),
        })
        .collect();

    let expected_positive_all_rungs = [
        "dynUncalledSpreadFreshHitSink",
        "dynIterFreshHitSink",
        "dynRestFreshHitSink",
        "dynSummaryFreshEscapedHitSink",
        "static_interop_box.StaticSink.auditEsBoxSafeHit",
        "static_interop_box.StaticSink.auditEsBoxTokenHit",
        "static_interop_box.StaticSink.auditJsrBoxSafeHit",
        "static_interop_box.StaticSink.auditJsrBoxTokenHit",
    ];
    let expected_negative_all_rungs = [
        "static_interop_box.StaticSink.cleanEsBoxTokenIsolated",
        "static_interop_box.StaticSink.cleanEsBoxSafeIsolated",
        "static_interop_box.StaticSink.cleanJsrBoxTokenIsolated",
        "static_interop_box.StaticSink.cleanJsrBoxSafeIsolated",
    ];

    let platform: Arc<dyn TaintPlatformModel> = Arc::new(CoarseInteropPlatform::new());
    for with_platform in [false, true] {
        for rung in [0u8, 1u8, 2u8] {
            let cfg = TaintConfig {
                sources: sources.clone(),
                sinks: sinks.clone(),
                alias_rung: rung,
                native_identity: false,
                platform_model: with_platform.then(|| Arc::clone(&platform)),
                extra_summaries: vec![SummaryRule::exact(
                    "customEmptyBox",
                    0,
                    Summary::new("custom 0-flow fresh container"),
                )],
                ..TaintConfig::default()
            };
            let report = run_taint(&merged, &cfg);
            let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();

            for pos in expected_positive_all_rungs {
                let matching: Vec<_> = report.hits.iter().filter(|h| h.sink == pos).collect();
                assert!(
                    !matching.is_empty(),
                    "with_platform={with_platform}, rung={rung}: expected hit on {pos}, got {hit_sinks:?}"
                );
                for h in matching {
                    assert!(
                        h.path.len() >= 3,
                        "with_platform={with_platform}, rung={rung}: expected witness path on {pos}, got {:?}",
                        h.path
                    );
                }
            }
            if rung < 2 {
                assert!(
                    hit_sinks.contains(&"dynSpreadFreshHitSink"),
                    "with_platform={with_platform}, rung={rung}: expected hit on dynSpreadFreshHitSink, got {hit_sinks:?}"
                );
            }
            for neg in expected_negative_all_rungs {
                assert!(
                    !hit_sinks.contains(&neg),
                    "with_platform={with_platform}, rung={rung}: unexpected false positive on {neg} (hits: {hit_sinks:?})"
                );
            }
            if rung == 2 {
                assert!(
                    !hit_sinks.contains(&"dynUnescapedSummaryFreshCleanSink"),
                    "with_platform={with_platform}, rung=2: unescaped summary-fresh container must still prune HeapKey::Unknown (hits: {hit_sinks:?})"
                );
            }
        }
    }
}

#[derive(Debug)]
struct MultiInterfaceNativeRules;

impl PlatformNameRules for MultiInterfaceNativeRules {
    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        is_static: bool,
        is_native: bool,
        out: &mut Vec<String>,
    ) {
        if is_static || !is_native {
            return;
        }
        match (class_descriptor, method_name) {
            ("Lpkg/ImplOverride;", "nativeVirtSource") => {
                out.push("platform.iface.virtSource".to_owned());
            }
            ("Lpkg/ImplOverride;", "nativeVirtSink") => {
                out.push("platform.iface.virtSink".to_owned());
            }
            ("Lpkg/ImplOverride;", "nativeNamedSink") => {
                out.push("platform.iface.namedSink".to_owned());
            }
            ("Lpkg/ImplBaseOnly;", "cleanOnlyVirt" | "cleanOnlyNamed") => {
                out.push("platform.iface.unexpectedBaseNative".to_owned());
            }
            _ => {}
        }
    }
}

#[derive(Debug)]
struct MultiInterfacePlatform;

impl AnalysisPlatform for MultiInterfacePlatform {}

impl TaintPlatformModel for MultiInterfacePlatform {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &MultiInterfaceNativeRules
    }
}

/// Regression test (`#146`): `CallVirt` and `EtsCallByName` native and concrete
/// default-interface candidate resolution across a multi-interface overriding
/// default-interface hierarchy (`InterfaceB extends InterfaceA`) flows
/// end-to-end through `TaintProblem` using `CallGraph`'s pre-indexed static
/// type tables.
#[test]
fn multi_interface_default_override_native_and_body_dispatch_taint_flow() {
    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::heap::Rung0AliasOracle;
    use erek_analysis::dataflow::ifds::{IfdsConfig, IfdsSolver};
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_taint::{Fact, GapCallGraph, Oracle, SummaryRegistry, TaintProblem};

    let mut m = new_static_module();
    let glob_cid = add_static_class(
        &mut m,
        "Lpkg/ETSGLOBAL;",
        "pkg.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let str_cid = add_static_class(
        &mut m,
        "Lstd/core/String;",
        "std.core.String",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let void_ty = Ty::Static(StaticTy::Void);

    let audit_cid = add_static_class(
        &mut m,
        "Lpkg/Audit;",
        "pkg.Audit",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mut make_audit_sink = |name: &str| -> FuncId {
        add_static_method(
            &mut m,
            audit_cid,
            name,
            FunctionKind::Function,
            Modifiers::PUBLIC
                .union(Modifiers::STATIC)
                .union(Modifiers::EXTERNAL),
            FuncRole::Normal,
            vec![str_ty.clone()],
            Some(void_ty.clone()),
        )
        .0
    };
    let sink_base_default = make_audit_sink("sinkBaseDefault");
    let sink_override_virt = make_audit_sink("sinkOverrideVirt");
    let sink_override_named = make_audit_sink("sinkOverrideNamed");

    // `InterfaceA` declares non-native external default interface methods (`EXTERNAL`, `!NATIVE`,
    // `!ABSTRACT`, bodyless so `resolved_callees` is empty and native candidate emission depends
    // strictly on `CallGraph::resolve_static_{virtual,named}_method_on_class`) alongside concrete
    // `relayVirt` / `relayNamed` default bodies.
    let iface_a_cid = add_static_class(
        &mut m,
        "Lpkg/InterfaceA;",
        "pkg.InterfaceA",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (ia_native_virt_src, _, _) = add_static_method(
        &mut m,
        iface_a_cid,
        "nativeVirtSource",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );

    let (ia_native_virt_sink, _, _) = add_static_method(
        &mut m,
        iface_a_cid,
        "nativeVirtSink",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    let _ = add_static_method(
        &mut m,
        iface_a_cid,
        "nativeNamedSink",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    let (ia_relay_virt, ia_rv_params, b_ia_rv) = add_static_method(
        &mut m,
        iface_a_cid,
        "relayVirt",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ia_rv = b_ia_rv.expect("InterfaceA::relayVirt body");
    emit_typed(
        &mut m,
        b_ia_rv,
        Op::CallStatic {
            callee: sink_base_default,
            args: Box::new([ia_rv_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_ia_rv, Op::Return { value: None });

    let (_, ia_rn_params, b_ia_rn) = add_static_method(
        &mut m,
        iface_a_cid,
        "relayNamed",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ia_rn = b_ia_rn.expect("InterfaceA::relayNamed body");
    emit_typed(
        &mut m,
        b_ia_rn,
        Op::CallStatic {
            callee: sink_base_default,
            args: Box::new([ia_rn_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_ia_rn, Op::Return { value: None });

    let (ia_clean_virt, _, _) = add_static_method(
        &mut m,
        iface_a_cid,
        "cleanOnlyVirt",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    let _ = add_static_method(
        &mut m,
        iface_a_cid,
        "cleanOnlyNamed",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    // `InterfaceB extends InterfaceA` overrides `nativeVirtSource`, `nativeVirtSink`, and
    // `nativeNamedSink` as `Modifiers::NATIVE` default interface methods, and overrides
    // `relayVirt` / `relayNamed` with concrete default bodies forwarding to override sinks.
    let iface_b_cid = add_static_class(
        &mut m,
        "Lpkg/InterfaceB;",
        "pkg.InterfaceB",
        Modifiers::PUBLIC.union(Modifiers::INTERFACE),
        ClassRole::Normal,
        None,
        vec![iface_a_cid],
    );
    let _ = add_static_method(
        &mut m,
        iface_b_cid,
        "nativeVirtSource",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::NATIVE),
        FuncRole::Normal,
        Vec::new(),
        Some(str_ty.clone()),
    );
    let _ = add_static_method(
        &mut m,
        iface_b_cid,
        "nativeVirtSink",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let _ = add_static_method(
        &mut m,
        iface_b_cid,
        "nativeNamedSink",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::NATIVE),
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );

    let (_, ib_rv_params, b_ib_rv) = add_static_method(
        &mut m,
        iface_b_cid,
        "relayVirt",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ib_rv = b_ib_rv.expect("InterfaceB::relayVirt body");
    let (ib_rv_sink_iid, _) = emit_typed(
        &mut m,
        b_ib_rv,
        Op::CallStatic {
            callee: sink_override_virt,
            args: Box::new([ib_rv_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_ib_rv, Op::Return { value: None });

    let (_, ib_rn_params, b_ib_rn) = add_static_method(
        &mut m,
        iface_b_cid,
        "relayNamed",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![str_ty.clone()],
        Some(void_ty.clone()),
    );
    let b_ib_rn = b_ib_rn.expect("InterfaceB::relayNamed body");
    let (ib_rn_sink_iid, _) = emit_typed(
        &mut m,
        b_ib_rn,
        Op::CallStatic {
            callee: sink_override_named,
            args: Box::new([ib_rn_params[1]]),
        },
        void_ty.clone(),
    );
    emit_no_res(&mut m, b_ib_rn, Op::Return { value: None });

    // `ImplOverride` deliberately lists `InterfaceA` before `InterfaceB` so `CallGraph`'s
    // pre-indexed `StaticTypeIndex` subtyping (`InterfaceB <: InterfaceA`) must select `InterfaceB`.
    let impl_override_cid = add_static_class(
        &mut m,
        "Lpkg/ImplOverride;",
        "pkg.ImplOverride",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        vec![iface_a_cid, iface_b_cid],
    );
    let (impl_override_ctor, _, b_impl_ctor) = add_static_method(
        &mut m,
        impl_override_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    emit_no_res(
        &mut m,
        b_impl_ctor.expect("ImplOverride::<ctor> body"),
        Op::Return { value: None },
    );

    // Negative control: `ImplBaseOnly` implements only `InterfaceA` (`!NATIVE` defaults).
    let impl_base_cid = add_static_class(
        &mut m,
        "Lpkg/ImplBaseOnly;",
        "pkg.ImplBaseOnly",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        vec![iface_a_cid],
    );
    let (impl_base_ctor, _, b_base_ctor) = add_static_method(
        &mut m,
        impl_base_cid,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(void_ty.clone()),
    );
    emit_no_res(
        &mut m,
        b_base_ctor.expect("ImplBaseOnly::<ctor> body"),
        Op::Return { value: None },
    );

    let (_, _, b_main_opt) = add_static_method(
        &mut m,
        glob_cid,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(void_ty.clone()),
    );
    let b_main = b_main_opt.expect("cctor body");

    let (_, over_obj) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject {
            class: impl_override_cid,
        },
        Ty::Static(StaticTy::Reference(impl_override_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_override_ctor,
            args: Box::new([over_obj]),
        },
        void_ty.clone(),
    );

    // Source via `CallVirt` against `InterfaceA::nativeVirtSource`, overridden as `NATIVE` on `InterfaceB`.
    let (_, secret) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ia_native_virt_src,
            receiver: over_obj,
            args: Box::new([]),
        },
        str_ty,
    );

    let (virt_native_sink_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ia_native_virt_sink,
            receiver: over_obj,
            args: Box::new([secret]),
        },
        void_ty.clone(),
    );

    let native_named_sym = m.sym.intern("nativeNamedSink");
    let (named_native_sink_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: over_obj,
            method: native_named_sym,
            args: Box::new([secret]),
        },
        void_ty.clone(),
    );

    emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ia_relay_virt,
            receiver: over_obj,
            args: Box::new([secret]),
        },
        void_ty.clone(),
    );

    let relay_named_sym = m.sym.intern("relayNamed");
    emit_typed(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: over_obj,
            method: relay_named_sym,
            args: Box::new([secret]),
        },
        void_ty.clone(),
    );

    let (_, base_obj) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject {
            class: impl_base_cid,
        },
        Ty::Static(StaticTy::Reference(impl_base_cid)),
    );
    emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: impl_base_ctor,
            args: Box::new([base_obj]),
        },
        void_ty.clone(),
    );
    let (clean_virt_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ia_clean_virt,
            receiver: base_obj,
            args: Box::new([secret]),
        },
        void_ty.clone(),
    );
    let clean_named_sym = m.sym.intern("cleanOnlyNamed");
    let (clean_named_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: base_obj,
            method: clean_named_sym,
            args: Box::new([secret]),
        },
        void_ty,
    );
    emit_no_res(&mut m, b_main, Op::Return { value: None });

    assert_valid_ir(
        &m,
        "multi-interface default override CallVirt & EtsCallByName module (#146)",
    );

    // 1) Direct `TaintProblem` + `CallGraph` verification with `PlatformNameRules`
    //    (renamed native leaves verify `build_sink_call_sites`, `call_matches_sink_leaf`,
    //    `compute_class`, and `SourceSpec::CallReturn` indexing all thread `Some(callgraph)`).
    let platform: Arc<dyn TaintPlatformModel> = Arc::new(MultiInterfacePlatform);
    let direct_cfg = TaintConfig {
        sources: vec![SourceSpec::CallReturn {
            name: "platform.iface.virtSource".to_owned(),
        }],
        sinks: vec![
            SinkSpec::Call {
                name: "platform.iface.virtSink".to_owned(),
            },
            SinkSpec::Call {
                name: "platform.iface.namedSink".to_owned(),
            },
            SinkSpec::Call {
                name: "pkg.Audit.sinkOverrideVirt".to_owned(),
            },
            SinkSpec::Call {
                name: "pkg.Audit.sinkOverrideNamed".to_owned(),
            },
            SinkSpec::Call {
                name: "pkg.Audit.sinkBaseDefault".to_owned(),
            },
            SinkSpec::Call {
                name: "platform.iface.unexpectedBaseNative".to_owned(),
            },
            SinkSpec::Call {
                name: "cleanOnlyVirt".to_owned(),
            },
            SinkSpec::Call {
                name: "cleanOnlyNamed".to_owned(),
            },
        ],
        platform_model: Some(Arc::clone(&platform)),
        ..TaintConfig::default()
    };
    let links = ModuleLinkTable::build(&m);
    let cg = CallGraph::build_with_links(&m, &links);
    let oracle = Oracle::Rung0(Rung0AliasOracle::with_links_and_graph(
        &m, &links, &cg, None,
    ));
    let registry = SummaryRegistry::with_builtins();
    let prob = TaintProblem::new_with_links(&m, links.clone(), &cg, oracle, &registry, &direct_cfg);
    let gap_cg = GapCallGraph::new(&cg, prob.gap_edges());
    let ifds_res = IfdsSolver::new(&m, &prob, &gap_cg, IfdsConfig::default())
        .with_block_func(links.block_func_slice())
        .solve();
    for pos_iid in [
        virt_native_sink_iid,
        named_native_sink_iid,
        ib_rv_sink_iid,
        ib_rn_sink_iid,
    ] {
        assert!(
            !ifds_res.facts_at(pos_iid, &Fact::Zero).is_empty(),
            "TaintProblem IFDS solve must reach overriding default-interface sink site {pos_iid:?}"
        );
    }
    let _ = (clean_virt_iid, clean_named_iid);

    // 2) End-to-end `run_taint` verification across alias rungs `[0, 1, 2]` both without
    //    `platform_model` (bare native method names) and with `platform_model` (renamed platform rules).
    for with_platform in [false, true] {
        let (src_name, virt_sink_name, named_sink_name) = if with_platform {
            (
                "platform.iface.virtSource",
                "platform.iface.virtSink",
                "platform.iface.namedSink",
            )
        } else {
            ("nativeVirtSource", "nativeVirtSink", "nativeNamedSink")
        };
        for rung in [0u8, 1u8, 2u8] {
            let cfg = TaintConfig {
                sources: vec![SourceSpec::CallReturn {
                    name: src_name.to_owned(),
                }],
                sinks: vec![
                    SinkSpec::Call {
                        name: virt_sink_name.to_owned(),
                    },
                    SinkSpec::Call {
                        name: named_sink_name.to_owned(),
                    },
                    SinkSpec::Call {
                        name: "pkg.Audit.sinkOverrideVirt".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "pkg.Audit.sinkOverrideNamed".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "pkg.Audit.sinkBaseDefault".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "platform.iface.unexpectedBaseNative".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "cleanOnlyVirt".to_owned(),
                    },
                    SinkSpec::Call {
                        name: "cleanOnlyNamed".to_owned(),
                    },
                ],
                alias_rung: rung,
                platform_model: with_platform.then(|| Arc::clone(&platform)),
                ..TaintConfig::default()
            };
            let report = run_taint(&m, &cfg);
            let hit_sinks: Vec<&str> = report.hits.iter().map(|h| h.sink.as_str()).collect();
            for expected in [
                virt_sink_name,
                named_sink_name,
                "pkg.Audit.sinkOverrideVirt",
                "pkg.Audit.sinkOverrideNamed",
            ] {
                assert!(
                    hit_sinks.contains(&expected),
                    "with_platform={with_platform}, rung={rung}: expected hit on {expected}, got {hit_sinks:?}"
                );
            }
            for unexpected in [
                "pkg.Audit.sinkBaseDefault",
                "platform.iface.unexpectedBaseNative",
                "cleanOnlyVirt",
                "cleanOnlyNamed",
            ] {
                assert!(
                    !hit_sinks.contains(&unexpected),
                    "with_platform={with_platform}, rung={rung}: unexpected false positive on {unexpected}, got {hit_sinks:?}"
                );
            }
        }
    }
}
