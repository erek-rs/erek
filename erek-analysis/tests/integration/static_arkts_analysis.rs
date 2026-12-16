//! Hermetic L1 integration tests for `Dialect::StaticArkTS` static CHA/RTA,
//! virtual dispatch signature matching, Rung 0/1/2 static heap & pointer
//! analysis, IFDS supergraph static call dispatch, and cross-dialect
//! `merge_ir_modules` + `EntryPlan` initializer synthesis (`#67`).

use std::collections::BTreeSet;

use erek_analysis::callgraph::{
    CallEdgeKind, CallGraph, CallTargets, ClosedDispatchIndex, is_static_subtype_of,
    resolve_static_named_method_on_class, resolve_static_virtual_method_on_class,
};
use erek_analysis::dataflow::ifds::{CallGraphOracle, FactId, IfdsConfig, IfdsProblem, IfdsSolver};
use erek_analysis::dataflow::pta::{
    PtaConfig, Rung2AliasOracle, analyze, analyze_with_links_and_roots,
};
use erek_analysis::dataflow::{
    Rung0AliasOracle, Rung1AliasOracle, SingletonSiteClassifier, UpdateKind, resolve_alloc_sites,
    value_has_local_phi,
};
use erek_analysis::lifecycle::plan_module_init_entries;
use erek_analysis::module_link::{ModuleLinkTable, merge_ir_modules, merge_ir_modules_owned};
use erek_ir::consts::{Const, ObjectEntry};
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, Dialect, ExportDecl, FieldData, FuncRole, FunctionKind, Modifiers,
    Module, Signature, SourceLang,
};
use erek_ir::op::{CallKind, EtsAsyncKind, Op, StaticBinOp, StaticElemTy, StaticScalarTy};
use erek_ir::ty::{StaticTy, Ty};

// ── Static ArkTS IR fixture builder helpers ─────────────────────────────────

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

/// Add a `Dialect::StaticArkTS` method whose `Signature::param_tys` is indexed
/// 1-to-1 with `FunctionData::params` (`param_tys[0] == Ref(class_id)` when
/// `!Modifiers::STATIC`, followed by `explicit_param_tys`).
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

fn link_normal(m: &mut Module, from: BlockId, to: BlockId) {
    m.block_mut(to).expect("block").preds.push(Edge {
        from,
        kind: EdgeKind::Normal,
    });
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

fn assert_valid_ir(m: &Module, label: &str) {
    let report = erek_ir::verify_module(m);
    assert!(
        report.is_ok(),
        "{label} failed verify_module: {:?}",
        report.errors
    );
}

fn run_rung2<'m>(m: &'m Module, base_cg: &CallGraph) -> (CallGraph, Rung2AliasOracle<'m>) {
    let erek_analysis::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze(m, base_cg, &PtaConfig::default()).into_parts();
    (cg, Rung2AliasOracle::new(m, tables, stats))
}

fn run_rung2_with_roots<'m>(
    m: &'m Module,
    base_cg: &CallGraph,
    roots: &[FuncId],
) -> (CallGraph, Rung2AliasOracle<'m>) {
    let links = ModuleLinkTable::build(m);
    let erek_analysis::dataflow::pta::PtaParts {
        graph: cg,
        tables,
        stats,
    } = analyze_with_links_and_roots(m, &links, base_cg, &PtaConfig::default(), Some(roots))
        .into_parts();
    (cg, Rung2AliasOracle::new(m, tables, stats))
}

// ── 1. Static CHA, PR #135 signature matching, inherited/default methods ────

#[test]
fn static_cha_interface_abstract_override_inherited_default_and_unknown_floor() {
    let mut m = new_static_module();

    // External root `Lstd/core/Object;` with external `<ctor>(this)`.
    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (obj_ctor, _, _) = add_static_method(
        &mut m,
        obj_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );

    // `Lcom/example/pkg/IProcessor;`:
    //   - `process(i32): i32` (ABSTRACT)
    //   - `process(Object): i32` (ABSTRACT overload with distinct explicit param_tys[1])
    //   - `auditTag(): i32` (concrete default interface method)
    let iface_proc = add_static_class(
        &mut m,
        "Lcom/example/pkg/IProcessor;",
        "com.example.pkg.IProcessor",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (iface_process_i32, _, _) = add_static_method(
        &mut m,
        iface_proc,
        "process",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let (iface_process_obj, _, _) = add_static_method(
        &mut m,
        iface_proc,
        "process",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(obj_cls))],
        Some(Ty::Static(StaticTy::I32)),
    );
    let (iface_default_audit, _, b_def_audit) = add_static_method(
        &mut m,
        iface_proc,
        "auditTag",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_def_audit = b_def_audit.expect("default interface method body");
    let c_ten = emit_i32_const(&mut m, b_def_audit, 10);
    emit_no_res(&mut m, b_def_audit, Op::Return { value: Some(c_ten) });

    // Unimplemented interface (`0` concrete implementors -> `UnknownCallees` floor).
    let iface_unimpl = add_static_class(
        &mut m,
        "Lcom/example/pkg/IUnimplemented;",
        "com.example.pkg.IUnimplemented",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (iface_missing_fn, _, _) = add_static_method(
        &mut m,
        iface_unimpl,
        "missing",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );

    // External base class (`0` internal overrides -> `UnknownCallees` floor on `CallVirt`)
    // plus a `Modifiers::NATIVE` static method for `CallGraph::histogram` bodyless classification.
    let ext_base = add_static_class(
        &mut m,
        "Lcom/example/ext/ExternalService;",
        "com.example.ext.ExternalService",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let (ext_virt_fn, _, _) = add_static_method(
        &mut m,
        ext_base,
        "extRun",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );
    let (native_bridge_fn, _, _) = add_static_method(
        &mut m,
        ets_global,
        "nativeTick",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::STATIC)
            .union(Modifiers::NATIVE),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );

    // `AbstractProcessor extends Object implements IProcessor`:
    //   - `baseHelper(): i32` (concrete, inherited by subclasses)
    //   - `process(Object): i32` (concrete implementation of Object overload)
    let abs_proc = add_static_class(
        &mut m,
        "Lcom/example/pkg/AbstractProcessor;",
        "com.example.pkg.AbstractProcessor",
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        Some(obj_cls),
        vec![iface_proc],
    );
    let (abs_base_helper, _, b_abs_helper) = add_static_method(
        &mut m,
        abs_proc,
        "baseHelper",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_abs_helper = b_abs_helper.expect("body");
    let c_one = emit_i32_const(&mut m, b_abs_helper, 1);
    emit_no_res(&mut m, b_abs_helper, Op::Return { value: Some(c_one) });

    let (abs_process_obj, _, b_abs_pobj) = add_static_method(
        &mut m,
        abs_proc,
        "process",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(obj_cls))],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_abs_pobj = b_abs_pobj.expect("body");
    let c_two = emit_i32_const(&mut m, b_abs_pobj, 2);
    emit_no_res(&mut m, b_abs_pobj, Op::Return { value: Some(c_two) });

    // `AlphaProcessor extends AbstractProcessor`: overrides `process(i32): i32`,
    // inherits `baseHelper` from `AbstractProcessor` and `auditTag` from `IProcessor`.
    let alpha_proc = add_static_class(
        &mut m,
        "Lcom/example/pkg/AlphaProcessor;",
        "com.example.pkg.AlphaProcessor",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(abs_proc),
        Vec::new(),
    );
    let (alpha_process_i32, alpha_params, b_alpha) = add_static_method(
        &mut m,
        alpha_proc,
        "process",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_alpha = b_alpha.expect("body");
    emit_no_res(
        &mut m,
        b_alpha,
        Op::Return {
            value: Some(alpha_params[1]),
        },
    );

    // `BetaProcessor extends AbstractProcessor`: overrides `process(i32): i32` AND `auditTag(): i32`.
    let beta_proc = add_static_class(
        &mut m,
        "Lcom/example/pkg/BetaProcessor;",
        "com.example.pkg.BetaProcessor",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(abs_proc),
        Vec::new(),
    );
    let (beta_process_i32, beta_params, b_beta) = add_static_method(
        &mut m,
        beta_proc,
        "process",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_beta = b_beta.expect("body");
    let (_, sum) = emit_typed(
        &mut m,
        b_beta,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: beta_params[1],
            rhs: beta_params[1],
        },
        Ty::Static(StaticTy::I32),
    );
    emit_no_res(&mut m, b_beta, Op::Return { value: Some(sum) });

    let (beta_audit, _, b_beta_audit) = add_static_method(
        &mut m,
        beta_proc,
        "auditTag",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_beta_audit = b_beta_audit.expect("body");
    let c_twenty = emit_i32_const(&mut m, b_beta_audit, 20);
    emit_no_res(
        &mut m,
        b_beta_audit,
        Op::Return {
            value: Some(c_twenty),
        },
    );

    // `FinalWorker` (`Modifiers::FINAL`): `CallVirt` on unconstrained `FinalWorker` param is complete.
    let final_worker = add_static_class(
        &mut m,
        "Lcom/example/pkg/FinalWorker;",
        "com.example.pkg.FinalWorker",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let (final_work_fn, _, b_final) = add_static_method(
        &mut m,
        final_worker,
        "work",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_final = b_final.expect("body");
    let c_seven = emit_i32_const(&mut m, b_final, 7);
    emit_no_res(
        &mut m,
        b_final,
        Op::Return {
            value: Some(c_seven),
        },
    );

    // Internal static helper + driver function exercising all dispatch shapes.
    let (static_helper, helper_p, b_helper) = add_static_method(
        &mut m,
        ets_global,
        "helper",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_helper = b_helper.expect("body");
    emit_no_res(
        &mut m,
        b_helper,
        Op::Return {
            value: Some(helper_p[0]),
        },
    );

    let (driver_fn, driver_p, b_drv) = add_static_method(
        &mut m,
        ets_global,
        "driveAll",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![
            Ty::Static(StaticTy::Reference(iface_proc)),
            Ty::Static(StaticTy::Reference(abs_proc)),
            Ty::Static(StaticTy::Reference(final_worker)),
            Ty::Static(StaticTy::Reference(iface_unimpl)),
            Ty::Static(StaticTy::Reference(ext_base)),
            Ty::Static(StaticTy::Reference(obj_cls)),
        ],
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_drv = b_drv.expect("body");
    let x_arg = emit_i32_const(&mut m, b_drv, 42);

    let (call_static_internal, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallStatic {
            callee: static_helper,
            args: Box::new([x_arg]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_static_ext_ctor, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallStatic {
            callee: obj_ctor,
            args: Box::new([driver_p[5]]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (call_static_native, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallStatic {
            callee: native_bridge_fn,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_iface_i32, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: iface_process_i32,
            receiver: driver_p[0],
            args: Box::new([x_arg]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_iface_obj, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: iface_process_obj,
            receiver: driver_p[0],
            args: Box::new([driver_p[5]]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_default_audit, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: iface_default_audit,
            receiver: driver_p[0],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_inherited_helper, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: abs_base_helper,
            receiver: driver_p[1],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_final, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: final_work_fn,
            receiver: driver_p[2],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (call_virt_unimpl, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: iface_missing_fn,
            receiver: driver_p[3],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (call_virt_ext, _) = emit_typed(
        &mut m,
        b_drv,
        Op::CallVirt {
            callee: ext_virt_fn,
            receiver: driver_p[4],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_no_res(&mut m, b_drv, Op::Return { value: None });

    assert_valid_ir(&m, "valid StaticArkTS IR");

    // Public subtype & virtual method resolution helpers:
    assert!(is_static_subtype_of(&m, alpha_proc, alpha_proc));
    assert!(is_static_subtype_of(&m, alpha_proc, abs_proc));
    assert!(is_static_subtype_of(&m, alpha_proc, iface_proc));
    assert!(is_static_subtype_of(&m, alpha_proc, obj_cls));
    assert!(!is_static_subtype_of(&m, alpha_proc, beta_proc));
    assert!(!is_static_subtype_of(&m, iface_proc, alpha_proc));

    assert_eq!(
        resolve_static_virtual_method_on_class(&m, alpha_proc, iface_process_i32),
        Some(alpha_process_i32)
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, beta_proc, iface_process_i32),
        Some(beta_process_i32)
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, alpha_proc, iface_process_obj),
        Some(abs_process_obj),
        "overload process(Object) must not collide with process(i32)"
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, abs_proc, iface_process_i32),
        None,
        "abstract method unimplemented on AbstractProcessor must return None"
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, alpha_proc, abs_base_helper),
        Some(abs_base_helper)
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, alpha_proc, iface_default_audit),
        Some(iface_default_audit)
    );
    assert_eq!(
        resolve_static_virtual_method_on_class(&m, beta_proc, iface_default_audit),
        Some(beta_audit)
    );

    let audit_sym = m.sym.get("auditTag").expect("interned");
    assert_eq!(
        resolve_static_named_method_on_class(&m, alpha_proc, audit_sym, Some(0)),
        Some(iface_default_audit)
    );

    // CallGraph CHA & soundness floor assertions:
    let cg = CallGraph::build(&m);

    for (iid, expected_target) in [
        (call_static_internal, static_helper),
        (call_static_ext_ctor, obj_ctor),
        (call_static_native, native_bridge_fn),
    ] {
        let edge = cg.edge_at(iid).expect("CallStatic edge");
        assert_eq!(edge.caller, driver_fn);
        assert_eq!(edge.edge_kind, CallEdgeKind::Direct);
        assert_eq!(edge.targets, CallTargets::Resolved(vec![expected_target]));
        assert!(edge.resolution_complete);
    }

    let e_i32 = cg.edge_at(call_virt_iface_i32).expect("edge");
    assert_eq!(e_i32.edge_kind, CallEdgeKind::ResolvedValueFlow);
    assert_eq!(
        e_i32.targets,
        CallTargets::Resolved(vec![alpha_process_i32, beta_process_i32])
    );
    assert!(!e_i32.resolution_complete);

    let e_obj = cg.edge_at(call_virt_iface_obj).expect("edge");
    assert_eq!(e_obj.targets, CallTargets::Resolved(vec![abs_process_obj]));
    assert!(!e_obj.resolution_complete);

    let e_def = cg.edge_at(call_virt_default_audit).expect("edge");
    assert_eq!(
        e_def.targets,
        CallTargets::Resolved(vec![iface_default_audit, beta_audit])
    );
    assert!(!e_def.resolution_complete);

    let e_inh = cg.edge_at(call_virt_inherited_helper).expect("edge");
    assert_eq!(e_inh.targets, CallTargets::Resolved(vec![abs_base_helper]));
    assert!(!e_inh.resolution_complete);

    let e_fin = cg.edge_at(call_virt_final).expect("edge");
    assert_eq!(e_fin.targets, CallTargets::Resolved(vec![final_work_fn]));
    assert!(
        e_fin.resolution_complete,
        "Modifiers::FINAL concrete root is closed under CHA"
    );

    for unknown_iid in [call_virt_unimpl, call_virt_ext] {
        let e = cg.edge_at(unknown_iid).expect("edge");
        assert_eq!(e.edge_kind, CallEdgeKind::UnknownCallees);
        assert_eq!(e.targets, CallTargets::UnknownCallees);
        assert!(!e.resolution_complete);
    }

    let hist = cg.histogram(&m);
    assert_eq!(
        hist.resolved_external, 2,
        "EXTERNAL <ctor> and NATIVE static method must both classify in resolved_external"
    );
    assert_eq!(hist.unknown, 2);
}

// ── 2. Rung 1 & Rung 2 PTA virtual-call narrowing + CheckCast narrowing ─────

#[test]
fn rung1_and_rung2_pta_virtual_dispatch_and_checkcast_narrowing() {
    let mut m = new_static_module();

    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (obj_ctor, _, _) = add_static_method(
        &mut m,
        obj_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );

    let payload_a = add_static_class(
        &mut m,
        "Lcom/example/pkg/PayloadA;",
        "com.example.pkg.PayloadA",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let payload_b = add_static_class(
        &mut m,
        "Lcom/example/pkg/PayloadB;",
        "com.example.pkg.PayloadB",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );

    let ihandler = add_static_class(
        &mut m,
        "Lcom/example/pkg/IHandler;",
        "com.example.pkg.IHandler",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (ihandler_run, _, _) = add_static_method(
        &mut m,
        ihandler,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Reference(obj_cls))),
    );

    let concrete_a = add_static_class(
        &mut m,
        "Lcom/example/pkg/ConcreteA;",
        "com.example.pkg.ConcreteA",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![ihandler],
    );
    let (ctor_a, ctor_a_p, b_ctor_a) = add_static_method(
        &mut m,
        concrete_a,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_ctor_a = b_ctor_a.expect("body");
    let _ = emit_typed(
        &mut m,
        b_ctor_a,
        Op::CallStatic {
            callee: obj_ctor,
            args: Box::new([ctor_a_p[0]]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_no_res(&mut m, b_ctor_a, Op::Return { value: None });

    let (run_a, _, b_run_a) = add_static_method(
        &mut m,
        concrete_a,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Reference(obj_cls))),
    );
    let b_run_a = b_run_a.expect("body");
    let (site_payload_a, val_payload_a) = emit_typed(
        &mut m,
        b_run_a,
        Op::NewObject { class: payload_a },
        Ty::Static(StaticTy::Reference(payload_a)),
    );
    emit_no_res(
        &mut m,
        b_run_a,
        Op::Return {
            value: Some(val_payload_a),
        },
    );

    let concrete_b = add_static_class(
        &mut m,
        "Lcom/example/pkg/ConcreteB;",
        "com.example.pkg.ConcreteB",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![ihandler],
    );
    let (run_b, _, b_run_b) = add_static_method(
        &mut m,
        concrete_b,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Reference(obj_cls))),
    );
    let b_run_b = b_run_b.expect("body");
    let (_site_payload_b, val_payload_b) = emit_typed(
        &mut m,
        b_run_b,
        Op::NewObject { class: payload_b },
        Ty::Static(StaticTy::Reference(payload_b)),
    );
    emit_no_res(
        &mut m,
        b_run_b,
        Op::Return {
            value: Some(val_payload_b),
        },
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );

    // `invoke(h: IHandler): Object { return h.run(); }`
    let (_invoke_fn, invoke_p, b_inv) = add_static_method(
        &mut m,
        ets_global,
        "invoke",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(ihandler))],
        Some(Ty::Static(StaticTy::Reference(obj_cls))),
    );
    let b_inv = b_inv.expect("body");
    let (invoke_call_virt, inv_res) = emit_typed(
        &mut m,
        b_inv,
        Op::CallVirt {
            callee: ihandler_run,
            receiver: invoke_p[0],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    emit_no_res(
        &mut m,
        b_inv,
        Op::Return {
            value: Some(inv_res),
        },
    );

    // `<cctor>()` (`FuncRole::ModuleInit` singleton entry):
    // 1) `const h: IHandler = CheckCast(new ConcreteA(), IHandler); EtsNullCheck(h); invoke(h)`
    // 2) Diamond `Phi(new ConcreteA(), new ConcreteB())` narrowed via `CheckCast(_, ConcreteA)` -> `h_cast.run()`.
    let (_cctor_fn, _, b_entry) = add_static_method(
        &mut m,
        ets_global,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_entry = b_entry.expect("body");
    let (site_a1, a1_val) = emit_typed(
        &mut m,
        b_entry,
        Op::NewObject { class: concrete_a },
        Ty::Static(StaticTy::Reference(concrete_a)),
    );
    let _ = emit_typed(
        &mut m,
        b_entry,
        Op::CallStatic {
            callee: ctor_a,
            args: Box::new([a1_val]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_no_res(&mut m, b_entry, Op::EtsNullCheck { val: a1_val });
    let (_, a1_as_handler) = emit_typed(
        &mut m,
        b_entry,
        Op::CheckCast {
            val: a1_val,
            target: ihandler,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(ihandler)),
    );
    let (_, invoked_out) = emit_typed(
        &mut m,
        b_entry,
        Op::CallStatic {
            callee: _invoke_fn,
            args: Box::new([a1_as_handler]),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );

    let cond_cid = m.consts.push(Const::Bool(true));
    let (_, cond_v) = emit_typed(
        &mut m,
        b_entry,
        Op::LoadConst(cond_cid),
        Ty::Static(StaticTy::U1),
    );
    let b_then = alloc_block(&mut m, _cctor_fn);
    let b_else = alloc_block(&mut m, _cctor_fn);
    let b_join = alloc_block(&mut m, _cctor_fn);
    emit_no_res(
        &mut m,
        b_entry,
        Op::CondBranch {
            cond: cond_v,
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    link_normal(&mut m, b_entry, b_then);
    link_normal(&mut m, b_entry, b_else);

    let (site_a2, a2_val) = emit_typed(
        &mut m,
        b_then,
        Op::NewObject { class: concrete_a },
        Ty::Static(StaticTy::Reference(concrete_a)),
    );
    emit_no_res(&mut m, b_then, Op::Branch { dest: b_join });
    link_normal(&mut m, b_then, b_join);

    let (site_b2, b2_val) = emit_typed(
        &mut m,
        b_else,
        Op::NewObject { class: concrete_b },
        Ty::Static(StaticTy::Reference(concrete_b)),
    );
    emit_no_res(&mut m, b_else, Op::Branch { dest: b_join });
    link_normal(&mut m, b_else, b_join);

    let (_, phi_ab) = emit_typed(
        &mut m,
        b_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::new(
                    Edge {
                        from: b_then,
                        kind: EdgeKind::Normal,
                    },
                    a2_val,
                ),
                erek_ir::PhiInput::new(
                    Edge {
                        from: b_else,
                        kind: EdgeKind::Normal,
                    },
                    b2_val,
                ),
            ],
        },
        Ty::Static(StaticTy::Reference(ihandler)),
    );
    let (cast_iid, casted_a) = emit_typed(
        &mut m,
        b_join,
        Op::CheckCast {
            val: phi_ab,
            target: concrete_a,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(concrete_a)),
    );
    let (cast_virt_call, _) = emit_typed(
        &mut m,
        b_join,
        Op::CallVirt {
            callee: ihandler_run,
            receiver: casted_a,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let ret_join = emit_no_res(&mut m, b_join, Op::Return { value: None });

    assert_valid_ir(&m, "valid StaticArkTS IR");

    // Rung 0: `CheckCast` preserves single-site D5 strong-update precision!
    let site_info = resolve_alloc_sites(&m, a1_as_handler);
    assert_eq!(site_info.sites.iter().collect::<Vec<_>>(), vec![site_a1]);
    assert!(!site_info.has_phi);
    assert!(!site_info.has_unknown);
    assert!(!value_has_local_phi(&m, a1_as_handler));
    assert!(value_has_local_phi(&m, casted_a));

    let base_cg = CallGraph::build(&m);
    let clf = SingletonSiteClassifier::build(&m, &base_cg);
    let r0 = Rung0AliasOracle::new(&m);
    assert_eq!(r0.site_info_at(a1_as_handler, ret_join).sites.len(), 1);
    assert_eq!(clf.update_kind(&site_info), UpdateKind::Strong);

    // Base CG: `invoke`'s `h.run()` has CHA `{run_a, run_b}` with `resolution_complete == false`.
    let base_inv_edge = base_cg.edge_at(invoke_call_virt).expect("CHA edge");
    assert_eq!(
        base_inv_edge.targets,
        CallTargets::Resolved(vec![run_a, run_b])
    );
    assert!(!base_inv_edge.resolution_complete);

    // Base CG bounded closed receiver tracer already narrows `cast_virt_call` (`CheckCast` over `Phi`)!
    let base_cast_edge = base_cg.edge_at(cast_virt_call).expect("cast edge");
    assert_eq!(base_cast_edge.targets, CallTargets::Resolved(vec![run_a]));
    assert!(base_cast_edge.resolution_complete);

    // Rung 1: `CheckCast` filters `{site_a2, site_b2}` -> `{site_a2}`, and `refine_with_points_to`
    // narrows `invoke`'s `h.run()` from `{run_a, run_b}` -> `{run_a}` with `resolution_complete == true`!
    let r1 = Rung1AliasOracle::new(&m, &base_cg);
    let r1_phi = r1.query(phi_ab, cast_iid);
    assert_eq!(
        r1_phi.sites.iter().collect::<Vec<_>>(),
        vec![site_a2, site_b2]
    );
    let r1_cast = r1.query(casted_a, ret_join);
    assert_eq!(r1_cast.sites.iter().collect::<Vec<_>>(), vec![site_a2]);

    let r1_cg = CallGraph::refine_with_points_to(&m, &base_cg, &r1);
    let r1_inv_edge = r1_cg.edge_at(invoke_call_virt).expect("refined edge");
    assert_eq!(r1_inv_edge.targets, CallTargets::Resolved(vec![run_a]));
    assert!(r1_inv_edge.resolution_complete);

    // ClosedDispatchIndex also certifies `invoke_call_virt` closed with `{run_a}`!
    let links = ModuleLinkTable::build(&m);
    let closed = ClosedDispatchIndex::build_default(&m, &links, &base_cg, &r1, None);
    assert!(closed.is_call_closed(invoke_call_virt));
    assert_eq!(
        closed.resolved_callees(invoke_call_virt),
        Some(&[run_a][..])
    );

    // Rung 2 `k=1` Andersen PTA: narrows `invoke_call_virt` to `{run_a}` (`resolution_complete == true`),
    // filters `casted_a` to `{site_a2}`, and flows only `PayloadA` (`site_payload_a`) out of `invoke(h)`!
    let (r2_cg, r2) = run_rung2(&m, &base_cg);
    let r2_inv_edge = r2_cg.edge_at(invoke_call_virt).expect("PTA edge");
    assert_eq!(r2_inv_edge.targets, CallTargets::Resolved(vec![run_a]));
    assert!(r2_inv_edge.resolution_complete);

    let r2_cast = r2.query(casted_a, ret_join);
    assert_eq!(r2_cast.sites.iter().collect::<Vec<_>>(), vec![site_a2]);

    let r2_inv_out = r2.query(invoked_out, ret_join);
    assert_eq!(
        r2_inv_out.sites.iter().collect::<Vec<_>>(),
        vec![site_payload_a],
        "PTA virtual dispatch must only flow ConcreteA::run's return value, never ConcreteB::run's"
    );
}

// ── 3. Rung 0/1/2 static memory (`NewObject`, `<ctor>`, fields, arrays, by-name, async) ──

#[test]
fn rung0_rung1_rung2_static_memory_fields_arrays_byname_and_async() {
    let mut m = new_static_module();

    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (obj_ctor, _, _) = add_static_method(
        &mut m,
        obj_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );

    let token_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/Token;",
        "com.example.pkg.Token",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let elem_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/Elem;",
        "com.example.pkg.Elem",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let endpoint_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/Endpoint;",
        "com.example.pkg.Endpoint",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let arr_cls = add_static_class(
        &mut m,
        "[Lcom/example/pkg/Elem;",
        "com.example.pkg.Elem[]",
        Modifiers::PUBLIC.union(Modifiers::FINAL),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );

    // `Config` + `SubConfig` testing inherited static field + `<cctor>` initialization.
    let config_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/Config;",
        "com.example.pkg.Config",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let cfg_ep_field = add_static_field(
        &mut m,
        config_cls,
        "ENDPOINT",
        Ty::Static(StaticTy::Reference(endpoint_cls)),
        true,
    );
    let (_cfg_cctor, _, b_cfg_cctor) = add_static_method(
        &mut m,
        config_cls,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_cfg_cctor = b_cfg_cctor.expect("body");
    let (site_endpoint, ep_val) = emit_typed(
        &mut m,
        b_cfg_cctor,
        Op::NewObject {
            class: endpoint_cls,
        },
        Ty::Static(StaticTy::Reference(endpoint_cls)),
    );
    emit_no_res(
        &mut m,
        b_cfg_cctor,
        Op::StoreStaticField {
            class: config_cls,
            field: cfg_ep_field,
            val: ep_val,
        },
    );
    emit_no_res(&mut m, b_cfg_cctor, Op::Return { value: None });

    let sub_config_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/SubConfig;",
        "com.example.pkg.SubConfig",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(config_cls),
        Vec::new(),
    );
    // Shadow/inherited static field reference on `SubConfig` with same field name `"ENDPOINT"`:
    // `canonical_static_field_key` walks `super_class` to `(L.../Config;, ENDPOINT)`!
    let sub_cfg_ep_field = add_static_field(
        &mut m,
        sub_config_cls,
        "ENDPOINT",
        Ty::Static(StaticTy::Reference(endpoint_cls)),
        true,
    );

    // `Holder` + `SubHolder` with instance fields `item` and `extra`, `<ctor>(this, item)` (`CallStatic` `H = 1`),
    // and `getExtra()` invoked via `Op::EtsCallByName`.
    let holder_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/Holder;",
        "com.example.pkg.Holder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let holder_item_field = add_static_field(
        &mut m,
        holder_cls,
        "item",
        Ty::Static(StaticTy::Reference(token_cls)),
        false,
    );
    let holder_extra_field = add_static_field(
        &mut m,
        holder_cls,
        "extra",
        Ty::Static(StaticTy::Reference(token_cls)),
        false,
    );
    let (holder_ctor, h_ctor_p, b_hctor) = add_static_method(
        &mut m,
        holder_cls,
        "<ctor>",
        FunctionKind::Constructor,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(token_cls))],
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_hctor = b_hctor.expect("body");
    let _ = emit_typed(
        &mut m,
        b_hctor,
        Op::CallStatic {
            callee: obj_ctor,
            args: Box::new([h_ctor_p[0]]),
        },
        Ty::Static(StaticTy::Void),
    );
    emit_no_res(
        &mut m,
        b_hctor,
        Op::StoreField {
            obj: h_ctor_p[0],
            class: holder_cls,
            field: holder_item_field,
            val: h_ctor_p[1],
        },
    );
    emit_no_res(&mut m, b_hctor, Op::Return { value: None });

    let sub_holder_cls = add_static_class(
        &mut m,
        "Lcom/example/pkg/SubHolder;",
        "com.example.pkg.SubHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(holder_cls),
        Vec::new(),
    );
    let (get_extra_fn, ge_p, b_ge) = add_static_method(
        &mut m,
        sub_holder_cls,
        "getExtra",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::Reference(token_cls))),
    );
    let b_ge = b_ge.expect("body");
    let (_, loaded_extra_in_method) = emit_typed(
        &mut m,
        b_ge,
        Op::LoadField {
            obj: ge_p[0],
            class: holder_cls,
            field: holder_extra_field,
        },
        Ty::Static(StaticTy::Reference(token_cls)),
    );
    emit_no_res(
        &mut m,
        b_ge,
        Op::Return {
            value: Some(loaded_extra_in_method),
        },
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );

    // Async helper returning `EtsAsyncOp { kind: Resolve, arg: Some(v) }` + `Return`.
    let (async_wrap, aw_p, b_aw) = add_static_method(
        &mut m,
        ets_global,
        "asyncWrap",
        FunctionKind::Async,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(elem_cls))],
        Some(Ty::Static(StaticTy::Reference(obj_cls))),
    );
    let b_aw = b_aw.expect("body");
    emit_no_res(
        &mut m,
        b_aw,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Dispatch,
            arg: None,
        },
    );
    let (_, resolved_promise) = emit_typed(
        &mut m,
        b_aw,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Resolve,
            arg: Some(aw_p[0]),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    emit_no_res(
        &mut m,
        b_aw,
        Op::Return {
            value: Some(resolved_promise),
        },
    );

    // Driver `runMemoryScenario()`
    let (scenario_fn, _, b_sc) = add_static_method(
        &mut m,
        ets_global,
        "runMemoryScenario",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_sc = b_sc.expect("body");

    let (site_tok1, tok1) = emit_typed(
        &mut m,
        b_sc,
        Op::NewObject { class: token_cls },
        Ty::Static(StaticTy::Reference(token_cls)),
    );
    let (site_tok2, tok2) = emit_typed(
        &mut m,
        b_sc,
        Op::NewObject { class: token_cls },
        Ty::Static(StaticTy::Reference(token_cls)),
    );
    let (site_holder, holder_val) = emit_typed(
        &mut m,
        b_sc,
        Op::NewObject {
            class: sub_holder_cls,
        },
        Ty::Static(StaticTy::Reference(sub_holder_cls)),
    );
    let _ = emit_typed(
        &mut m,
        b_sc,
        Op::CallStatic {
            callee: holder_ctor,
            args: Box::new([holder_val, tok1]),
        },
        Ty::Static(StaticTy::Void),
    );

    // `EtsStoreByName` on `"extra"`, then read `"item"` via `EtsLoadByName` and `"extra"` via `EtsCallByName("getExtra")`.
    let extra_sym = m.sym.intern("extra");
    let item_sym = m.sym.intern("item");
    let get_extra_sym = m.sym.intern("getExtra");
    emit_no_res(
        &mut m,
        b_sc,
        Op::EtsStoreByName {
            obj: holder_val,
            field: extra_sym,
            val: tok2,
        },
    );
    let (_, loaded_item_byname) = emit_typed(
        &mut m,
        b_sc,
        Op::EtsLoadByName {
            obj: holder_val,
            field: item_sym,
        },
        Ty::Static(StaticTy::Reference(token_cls)),
    );
    let (byname_call_iid, loaded_extra_bycall) = emit_typed(
        &mut m,
        b_sc,
        Op::EtsCallByName {
            receiver: holder_val,
            method: get_extra_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::Reference(token_cls)),
    );

    // `LoadStaticField` via `SubConfig::ENDPOINT` (initialized in `Config::<cctor>`).
    let (_, loaded_endpoint) = emit_typed(
        &mut m,
        b_sc,
        Op::LoadStaticField {
            class: sub_config_cls,
            field: sub_cfg_ep_field,
        },
        Ty::Static(StaticTy::Reference(endpoint_cls)),
    );

    // `NewArray` + `StoreElem` + `LoadElem` + `asyncWrap` + `Await` + `Unpack`.
    let len_v = emit_i32_const(&mut m, b_sc, 4);
    let idx_v = emit_i32_const(&mut m, b_sc, 0);
    let (site_arr, arr_val) = emit_typed(
        &mut m,
        b_sc,
        Op::NewArray {
            array_class: arr_cls,
            len: len_v,
        },
        Ty::Static(StaticTy::Reference(arr_cls)),
    );
    let (site_elem, elem_val) = emit_typed(
        &mut m,
        b_sc,
        Op::NewObject { class: elem_cls },
        Ty::Static(StaticTy::Reference(elem_cls)),
    );
    emit_no_res(
        &mut m,
        b_sc,
        Op::StoreElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_val,
            idx: idx_v,
            val: elem_val,
        },
    );
    let (_, loaded_elem) = emit_typed(
        &mut m,
        b_sc,
        Op::LoadElem {
            elem_ty: StaticElemTy::Ref,
            arr: arr_val,
            idx: idx_v,
        },
        Ty::Static(StaticTy::Reference(elem_cls)),
    );
    let (_, prom_v) = emit_typed(
        &mut m,
        b_sc,
        Op::CallStatic {
            callee: async_wrap,
            args: Box::new([loaded_elem]),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let (_, awaited_v) = emit_typed(
        &mut m,
        b_sc,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Await,
            arg: Some(prom_v),
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let (_, unpacked_v) = emit_typed(
        &mut m,
        b_sc,
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Unpack,
            arg: Some(awaited_v),
        },
        Ty::Static(StaticTy::Reference(elem_cls)),
    );
    let ret_sc = emit_no_res(&mut m, b_sc, Op::Return { value: None });

    assert_valid_ir(&m, "valid StaticArkTS IR");

    // Rung 0: `NewObject` and `NewArray` are keyed allocation sites.
    assert_eq!(
        resolve_alloc_sites(&m, holder_val)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_holder]
    );
    assert_eq!(
        resolve_alloc_sites(&m, arr_val)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_arr]
    );

    let cg = CallGraph::build(&m);
    let byname_edge = cg.edge_at(byname_call_iid).expect("EtsCallByName edge");
    assert_eq!(
        byname_edge.targets,
        CallTargets::Resolved(vec![get_extra_fn])
    );
    assert!(byname_edge.resolution_complete);

    // Rung 1: `EtsAsyncOp` pass-through + `CallStatic` return hopping (`asyncWrap` -> `EtsAsyncKind::Resolve`).
    let r1 = Rung1AliasOracle::new(&m, &cg);
    assert_eq!(
        r1.query(arr_val, ret_sc).sites.iter().collect::<Vec<_>>(),
        vec![site_arr]
    );

    // Rung 2 PTA (both whole-module and root-sliced from `scenario_fn`):
    for (_r2_cg, r2) in [
        run_rung2(&m, &cg),
        run_rung2_with_roots(&m, &cg, &[scenario_fn]),
    ] {
        assert_eq!(
            r2.query(loaded_item_byname, ret_sc)
                .sites
                .iter()
                .collect::<Vec<_>>(),
            vec![site_tok1],
            "Holder::<ctor> StoreField(this.item = tok1) must unify with EtsLoadByName(holder, 'item')"
        );
        assert_eq!(
            r2.query(loaded_extra_bycall, ret_sc)
                .sites
                .iter()
                .collect::<Vec<_>>(),
            vec![site_tok2],
            "EtsStoreByName(holder, 'extra', tok2) must flow through EtsCallByName('getExtra') -> LoadField"
        );
        assert_eq!(
            r2.query(loaded_endpoint, ret_sc)
                .sites
                .iter()
                .collect::<Vec<_>>(),
            vec![site_endpoint],
            "LoadStaticField on SubConfig::ENDPOINT must activate Config::<cctor> and canonicalize to Config::ENDPOINT"
        );
        assert_eq!(
            r2.query(unpacked_v, ret_sc)
                .sites
                .iter()
                .collect::<Vec<_>>(),
            vec![site_elem],
            "StoreElem -> LoadElem -> asyncWrap(Resolve) -> Await -> Unpack must preserve exact element site"
        );
    }
}

// ── 4. Cross-dialect `merge_ir_modules` + `ModuleLinkTable` + `EntryPlan` ───

#[test]
fn cross_dialect_merge_ir_modules_preserves_etsglobal_and_synthesizes_mixed_lifecycle_harness() {
    // Module 0: `Dialect::DynamicEcma` standalone ES module (`L_GLOBAL;` -> normalized to `Lapp/entry;`).
    let mut m_dyn = Module::new();
    let g_desc = m_dyn.sym.intern("L_GLOBAL;");
    let g_name = m_dyn.sym.intern("_GLOBAL");
    let mut g_cls = ClassData::new(g_desc, g_name);
    g_cls.role = ClassRole::Global;
    m_dyn.classes.push(g_cls);
    let exp_sym = m_dyn.sym.intern("boot");
    m_dyn.exports.push(ExportDecl::Local {
        local_name: exp_sym,
        export_name: exp_sym,
    });
    let dyn_main_sym = m_dyn.sym.intern("func_main_0");
    let dyn_main_fid = FuncId::new(0);
    let mut dyn_fd = FunctionData::new(ClassId::new(0), dyn_main_sym, FunctionKind::Function);
    dyn_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    dyn_fd.role = FuncRole::ModuleInit;
    for idx in 0..3u16 {
        let vid = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        dyn_fd.params.push(vid);
    }
    m_dyn.functions.push(dyn_fd);
    m_dyn.classes[0].methods.push(dyn_main_fid);
    let b_dyn = alloc_block(&mut m_dyn, dyn_main_fid);
    emit_no_res(&mut m_dyn, b_dyn, Op::Return { value: None });
    assert_valid_ir(&m_dyn, "valid DynamicEcma module");

    // Module 1: `Dialect::StaticArkTS` single-class package `Lcom/example/alpha/ETSGLOBAL;` (`ClassRole::Global`)!
    // Single-module `merge_ir_modules_owned` and multi-module `merge_ir_modules` must NEVER overwrite its descriptor!
    let mut m_alpha = new_static_module();
    let _alpha_glob = add_static_class(
        &mut m_alpha,
        "Lcom/example/alpha/ETSGLOBAL;",
        "com.example.alpha.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let (_alpha_cctor, _, b_ac) = add_static_method(
        &mut m_alpha,
        ClassId::new(0),
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    emit_no_res(
        &mut m_alpha,
        b_ac.expect("body"),
        Op::Return { value: None },
    );
    assert_valid_ir(&m_alpha, "valid StaticArkTS alpha module");

    // Verify single-element `merge_ir_modules_owned` preserves `Lcom/example/alpha/ETSGLOBAL;` untouched.
    let single_alpha = merge_ir_modules_owned([("alpha_bundle", m_alpha.clone())]);
    assert_eq!(
        single_alpha.sym.resolve(single_alpha.classes[0].descriptor),
        Some("Lcom/example/alpha/ETSGLOBAL;")
    );
    assert_eq!(single_alpha.classes[0].role, ClassRole::Global);

    // Module 2: `Dialect::StaticArkTS` package `beta` with `Lcom/example/beta/ETSGLOBAL;`,
    // `EXTERNAL` stub `Lcom/example/gamma/Shared;` (defined in Module 3), and `Lcom/example/beta/Worker;`
    // carrying a `FuncRole::ClassStaticInit` `<cctor>`.
    let mut m_beta = new_static_module();
    let beta_glob = add_static_class(
        &mut m_beta,
        "Lcom/example/beta/ETSGLOBAL;",
        "com.example.beta.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let (_beta_cctor, _, b_bc) = add_static_method(
        &mut m_beta,
        beta_glob,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    emit_no_res(&mut m_beta, b_bc.expect("body"), Op::Return { value: None });

    let _ext_shared_stub = add_static_class(
        &mut m_beta,
        "Lcom/example/gamma/Shared;",
        "com.example.gamma.Shared",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let beta_worker = add_static_class(
        &mut m_beta,
        "Lcom/example/beta/Worker;",
        "com.example.beta.Worker",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (_worker_cctor, _, b_wc) = add_static_method(
        &mut m_beta,
        beta_worker,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    emit_no_res(&mut m_beta, b_wc.expect("body"), Op::Return { value: None });
    assert_valid_ir(&m_beta, "valid StaticArkTS beta module");

    // Module 3: `Dialect::StaticArkTS` package `gamma` defining concrete `Lcom/example/gamma/Shared;`.
    let mut m_gamma = new_static_module();
    let _gamma_shared = add_static_class(
        &mut m_gamma,
        "Lcom/example/gamma/Shared;",
        "com.example.gamma.Shared",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    assert_valid_ir(&m_gamma, "valid StaticArkTS gamma module");

    let mut merged = merge_ir_modules(&[
        ("app/entry", &m_dyn),
        ("static_alpha", &m_alpha),
        ("static_beta", &m_beta),
        ("static_gamma", &m_gamma),
    ]);
    assert_valid_ir(&merged, "merged cross-dialect module must verify");

    // Dynamic `L_GLOBAL;` was normalized to `Lapp/entry;` (`ClassRole::ModuleRecord`), while
    // static `Lcom/example/alpha/ETSGLOBAL;` and `Lcom/example/beta/ETSGLOBAL;` preserved exact descriptors & `ClassRole::Global`!
    assert_eq!(
        merged.sym.resolve(merged.classes[0].descriptor),
        Some("Lapp/entry;")
    );
    assert_eq!(merged.classes[0].role, ClassRole::ModuleRecord);
    assert_eq!(
        merged.sym.resolve(merged.classes[1].descriptor),
        Some("Lcom/example/alpha/ETSGLOBAL;")
    );
    assert_eq!(merged.classes[1].role, ClassRole::Global);
    assert_eq!(
        merged.sym.resolve(merged.classes[2].descriptor),
        Some("Lcom/example/beta/ETSGLOBAL;")
    );
    assert_eq!(merged.classes[2].role, ClassRole::Global);

    let links = ModuleLinkTable::build(&merged);
    // `ClassId(3)` is beta's `EXTERNAL` stub for `Shared`; `ClassId(5)` is gamma's defined `Shared`!
    assert!(merged.classes[3].is_external());
    assert!(!merged.classes[5].is_external());
    for q in [
        "Lcom/example/gamma/Shared;",
        "com/example/gamma/Shared",
        "com.example.gamma.Shared",
    ] {
        assert_eq!(
            links.static_class_by_descriptor(q),
            Some(ClassId::new(5)),
            "static_class_by_descriptor({q}) must prefer defined class over EXTERNAL stub"
        );
    }
    assert_eq!(
        links.static_class_by_descriptor("Lcom/example/beta/Worker;"),
        Some(ClassId::new(4))
    );

    for spec in [
        "Lcom/example/alpha/ETSGLOBAL;",
        "com/example/alpha/ETSGLOBAL",
        "com/example/alpha",
        "com.example.alpha",
        "com/example/alpha.ets",
    ] {
        assert_eq!(
            links.static_global_classes_for_path(&merged, spec),
            vec![ClassId::new(1)],
            "static_global_classes_for_path({spec})"
        );
    }
    assert_eq!(
        links.static_global_classes_for_path(&merged, "com.example.beta"),
        vec![ClassId::new(2)]
    );

    // `plan_module_init_entries` + `EntryPlan::append` synthesizes `Op::Call` for DynamicEcma `func_main_0`
    // and `Op::CallStatic` (`args: []`) for StaticArkTS `ModuleInit` / `ClassStaticInit` `<cctor>`s!
    let plan = plan_module_init_entries(&merged, &links);
    assert_eq!(
        plan.init_funcs(),
        &[
            FuncId::new(0),
            FuncId::new(1),
            FuncId::new(2),
            FuncId::new(3),
        ]
    );
    assert!(plan.needs_harness());
    let harness = plan.append(&mut merged);
    let hfid = harness.func.expect("synthesized harness");
    assert_valid_ir(
        &merged,
        "mixed-dialect module with synthesized EntryPlan harness must pass verify_module",
    );

    let h_bb = merged.func(hfid).expect("harness").blocks[0];
    let mut dynamic_init_calls = Vec::new();
    let mut static_init_calls = Vec::new();
    for &iid in &merged.block(h_bb).expect("entry block").insts {
        match &merged.inst(iid).expect("inst").op {
            Op::Call {
                kind: CallKind::Direct,
                args,
                ..
            } => {
                assert!(args.is_empty());
                dynamic_init_calls.push(iid);
            }
            Op::CallStatic { callee, args } => {
                assert!(args.is_empty());
                static_init_calls.push(*callee);
            }
            _ => {}
        }
    }
    assert_eq!(dynamic_init_calls.len(), 1);
    assert_eq!(
        static_init_calls,
        vec![FuncId::new(1), FuncId::new(2), FuncId::new(3)]
    );
}

// ── 5. IFDS supergraph & sparse cache over `CallStatic` + `CallVirt` ────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StaticTaintFact {
    Zero,
    Tainted(ValueId),
}

struct StaticCallTaintProblem {
    entry_fn: FuncId,
    source_inst: InstId,
    sparse: bool,
}

impl IfdsProblem for StaticCallTaintProblem {
    type Fact = StaticTaintFact;

    fn zero(&self) -> Self::Fact {
        StaticTaintFact::Zero
    }

    fn initial_seeds(&self) -> Vec<(FuncId, Self::Fact)> {
        vec![(self.entry_fn, StaticTaintFact::Zero)]
    }

    fn sparse_enabled(&self) -> bool {
        self.sparse
    }

    fn is_sparse_relevant(
        &self,
        module: &Module,
        _func: FuncId,
        inst: InstId,
        _fact_id: FactId,
        fact: &Self::Fact,
    ) -> bool {
        match *fact {
            StaticTaintFact::Zero => inst == self.source_inst,
            StaticTaintFact::Tainted(v) => {
                let Some(i) = module.inst(inst) else {
                    return false;
                };
                let mut uses_v = false;
                i.op.for_each_operand(|op_v| {
                    if op_v == v {
                        uses_v = true;
                    }
                });
                uses_v
            }
        }
    }

    fn normal_flow(
        &self,
        module: &Module,
        curr: InstId,
        _succ: InstId,
        source: &Self::Fact,
        out: &mut Vec<Self::Fact>,
    ) {
        out.push(*source);
        match *source {
            StaticTaintFact::Zero => {
                if curr == self.source_inst
                    && let Some(res) = module.inst(curr).and_then(|i| i.result)
                {
                    out.push(StaticTaintFact::Tainted(res));
                }
            }
            StaticTaintFact::Tainted(v) => {
                let Some(inst) = module.inst(curr) else {
                    return;
                };
                let propagates = match &inst.op {
                    Op::Mov { src } | Op::CheckCast { val: src, .. } => *src == v,
                    Op::StaticBinary { lhs, rhs, .. } => *lhs == v || *rhs == v,
                    _ => false,
                };
                if propagates && let Some(res) = inst.result {
                    out.push(StaticTaintFact::Tainted(res));
                }
            }
        }
    }

    fn call_flow(
        &self,
        module: &Module,
        call_site: InstId,
        callee: FuncId,
        source: &Self::Fact,
        out: &mut Vec<Self::Fact>,
    ) {
        let Some(cfd) = module.func(callee) else {
            return;
        };
        let Some(inst) = module.inst(call_site) else {
            return;
        };
        match *source {
            StaticTaintFact::Zero => out.push(StaticTaintFact::Zero),
            StaticTaintFact::Tainted(v) => match &inst.op {
                Op::CallStatic { args, .. } => {
                    for (idx, &arg_v) in args.iter().enumerate() {
                        if arg_v == v
                            && let Some(&pv) = cfd.params.get(idx)
                        {
                            out.push(StaticTaintFact::Tainted(pv));
                        }
                    }
                }
                Op::CallVirt { receiver, args, .. } | Op::EtsCallByName { receiver, args, .. } => {
                    if *receiver == v
                        && let Some(&this_p) = cfd.params.first()
                    {
                        out.push(StaticTaintFact::Tainted(this_p));
                    }
                    for (idx, &arg_v) in args.iter().enumerate() {
                        if arg_v == v
                            && let Some(&pv) = cfd.params.get(1 + idx)
                        {
                            out.push(StaticTaintFact::Tainted(pv));
                        }
                    }
                }
                _ => {}
            },
        }
    }

    fn return_flow(
        &self,
        module: &Module,
        call_site: Option<InstId>,
        _callee: FuncId,
        exit_inst: InstId,
        _return_site: Option<InstId>,
        exit_fact: &Self::Fact,
        out: &mut Vec<Self::Fact>,
    ) {
        if let StaticTaintFact::Tainted(v) = *exit_fact
            && let Some(cs) = call_site
            && let Some(Op::Return { value: Some(rv) }) = module.inst(exit_inst).map(|i| &i.op)
            && *rv == v
            && let Some(call_res) = module.inst(cs).and_then(|i| i.result)
        {
            out.push(StaticTaintFact::Tainted(call_res));
        }
    }

    fn call_to_return_flow(
        &self,
        _module: &Module,
        _call_site: InstId,
        _return_site: InstId,
        source: &Self::Fact,
        out: &mut Vec<Self::Fact>,
    ) {
        // Local SSA variables in the caller survive across static calls.
        out.push(*source);
    }
}

#[test]
fn ifds_solver_propagates_taint_across_call_static_and_call_virt_with_sparse_cache() {
    let mut m = new_static_module();

    let iadapter = add_static_class(
        &mut m,
        "Lcom/example/pkg/IAdapter;",
        "com.example.pkg.IAdapter",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (iadapter_transform, _, _) = add_static_method(
        &mut m,
        iadapter,
        "transform",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );

    let impl_adapter = add_static_class(
        &mut m,
        "Lcom/example/pkg/ImplAdapter;",
        "com.example.pkg.ImplAdapter",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        vec![iadapter],
    );
    let (_impl_transform, impl_p, b_impl) = add_static_method(
        &mut m,
        impl_adapter,
        "transform",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_impl = b_impl.expect("body");
    let one = emit_i32_const(&mut m, b_impl, 1);
    let (_, bumped) = emit_typed(
        &mut m,
        b_impl,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: impl_p[1],
            rhs: one,
        },
        Ty::Static(StaticTy::I32),
    );
    emit_no_res(
        &mut m,
        b_impl,
        Op::Return {
            value: Some(bumped),
        },
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let (step_static, step_p, b_step) = add_static_method(
        &mut m,
        ets_global,
        "stepStatic",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::I32)],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_step = b_step.expect("body");
    emit_no_res(
        &mut m,
        b_step,
        Op::Return {
            value: Some(step_p[0]),
        },
    );

    let (entry_fn, _, b_ent) = add_static_method(
        &mut m,
        ets_global,
        "entry",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_ent = b_ent.expect("body");
    let src_cid = m.consts.push(Const::Int32(99));
    let (source_inst, tainted_seed) = emit_typed(
        &mut m,
        b_ent,
        Op::LoadConst(src_cid),
        Ty::Static(StaticTy::I32),
    );
    let clean_local = emit_i32_const(&mut m, b_ent, 5);
    // Irrelevant arithmetic instructions to exercise sparse CFG jump bypassing:
    let (_, noise1) = emit_typed(
        &mut m,
        b_ent,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: clean_local,
            rhs: clean_local,
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, after_static) = emit_typed(
        &mut m,
        b_ent,
        Op::CallStatic {
            callee: step_static,
            args: Box::new([tainted_seed]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, adapter_obj) = emit_typed(
        &mut m,
        b_ent,
        Op::NewObject {
            class: impl_adapter,
        },
        Ty::Static(StaticTy::Reference(impl_adapter)),
    );
    let (_, after_virt) = emit_typed(
        &mut m,
        b_ent,
        Op::CallVirt {
            callee: iadapter_transform,
            receiver: adapter_obj,
            args: Box::new([after_static]),
        },
        Ty::Static(StaticTy::I32),
    );
    let ret_iid = emit_no_res(
        &mut m,
        b_ent,
        Op::Return {
            value: Some(after_virt),
        },
    );

    assert_valid_ir(&m, "valid StaticArkTS IR");

    let cg = CallGraph::build(&m);
    let dense_problem = StaticCallTaintProblem {
        entry_fn,
        source_inst,
        sparse: false,
    };
    let sparse_problem = StaticCallTaintProblem {
        entry_fn,
        source_inst,
        sparse: true,
    };

    let dense_res = IfdsSolver::new(&m, &dense_problem, &cg, IfdsConfig::default()).solve();
    let sparse_res = IfdsSolver::new(&m, &sparse_problem, &cg, IfdsConfig::default()).solve();

    for res in [&dense_res, &sparse_res] {
        let facts_at_ret: BTreeSet<_> = res
            .facts_at(ret_iid, &StaticTaintFact::Zero)
            .into_iter()
            .collect();
        assert!(
            facts_at_ret.contains(&StaticTaintFact::Tainted(tainted_seed)),
            "caller-local tainted fact must survive call_to_return_flow"
        );
        assert!(
            facts_at_ret.contains(&StaticTaintFact::Tainted(after_static)),
            "taint must flow through CallStatic -> Return"
        );
        assert!(
            facts_at_ret.contains(&StaticTaintFact::Tainted(after_virt)),
            "taint must flow through CallVirt -> ImplAdapter::transform -> Return"
        );
        assert!(!facts_at_ret.contains(&StaticTaintFact::Tainted(clean_local)));
        assert!(!facts_at_ret.contains(&StaticTaintFact::Tainted(noise1)));
    }
    let dense_set: BTreeSet<_> = dense_res
        .facts_at(ret_iid, &StaticTaintFact::Zero)
        .into_iter()
        .collect();
    let sparse_set: BTreeSet<_> = sparse_res
        .facts_at(ret_iid, &StaticTaintFact::Zero)
        .into_iter()
        .collect();
    assert_eq!(dense_set, sparse_set);
}

// ── 6. 256 KiB-stack deep hierarchy safety & N20 bit-exact determinism ──────

#[test]
fn deep_static_hierarchy_256k_stack_safety_and_n20_determinism() {
    const DEPTH: usize = 1024;

    let handle = std::thread::Builder::new()
        .name("static-hierarchy-256k".to_owned())
        .stack_size(256 * 1024)
        .spawn(move || {
            let mut m = new_static_module();

            // Build a 1,024-deep interface chain `I_0 <- I_1 <- ... <- I_1023`.
            let mut prev_iface: Option<ClassId> = None;
            let mut root_iface = ClassId::new(0);
            let mut root_iface_ping = FuncId::new(0);
            for i in 0..DEPTH {
                let parents = prev_iface.into_iter().collect::<Vec<_>>();
                let icid = add_static_class(
                    &mut m,
                    &format!("Lcom/example/deep/Iface{i};"),
                    &format!("com.example.deep.Iface{i}"),
                    Modifiers::PUBLIC
                        .union(Modifiers::INTERFACE)
                        .union(Modifiers::ABSTRACT),
                    ClassRole::Normal,
                    None,
                    parents,
                );
                if i == 0 {
                    root_iface = icid;
                    let (pfid, _, _) = add_static_method(
                        &mut m,
                        icid,
                        "ping",
                        FunctionKind::Function,
                        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
                        FuncRole::Normal,
                        Vec::new(),
                        Some(Ty::Static(StaticTy::I32)),
                    );
                    root_iface_ping = pfid;
                }
                prev_iface = Some(icid);
            }
            let leaf_iface = prev_iface.expect("leaf iface");

            // Build a 1,024-deep class chain `C_0 <- C_1 <- ... <- C_1023`, where `C_0`
            // implements `leaf_iface` with concrete `ping`, and `C_1023` overrides `ping`.
            let mut prev_cls: Option<ClassId> = None;
            let mut root_cls = ClassId::new(0);
            let mut mid_cls = ClassId::new(0);
            let mut root_ping_fn = FuncId::new(0);
            let mut leaf_ping_fn = FuncId::new(0);
            for i in 0..DEPTH {
                let ifaces = if i == 0 { vec![leaf_iface] } else { Vec::new() };
                let ccid = add_static_class(
                    &mut m,
                    &format!("Lcom/example/deep/Node{i};"),
                    &format!("com.example.deep.Node{i}"),
                    Modifiers::PUBLIC,
                    ClassRole::Normal,
                    prev_cls,
                    ifaces,
                );
                if i == 0 {
                    root_cls = ccid;
                    let (rfid, _, b_r) = add_static_method(
                        &mut m,
                        ccid,
                        "ping",
                        FunctionKind::Function,
                        Modifiers::PUBLIC,
                        FuncRole::Normal,
                        Vec::new(),
                        Some(Ty::Static(StaticTy::I32)),
                    );
                    let b_r = b_r.expect("body");
                    let v = emit_i32_const(&mut m, b_r, 100);
                    emit_no_res(&mut m, b_r, Op::Return { value: Some(v) });
                    root_ping_fn = rfid;
                } else if i == DEPTH / 2 {
                    mid_cls = ccid;
                } else if i == DEPTH - 1 {
                    let (lfid, _, b_l) = add_static_method(
                        &mut m,
                        ccid,
                        "ping",
                        FunctionKind::Function,
                        Modifiers::PUBLIC,
                        FuncRole::Normal,
                        Vec::new(),
                        Some(Ty::Static(StaticTy::I32)),
                    );
                    let b_l = b_l.expect("body");
                    let v = emit_i32_const(&mut m, b_l, 200);
                    emit_no_res(&mut m, b_l, Op::Return { value: Some(v) });
                    leaf_ping_fn = lfid;
                }
                prev_cls = Some(ccid);
            }
            let leaf_cls = prev_cls.expect("leaf cls");

            let ets_global = add_static_class(
                &mut m,
                "LETSGLOBAL;",
                "ETSGLOBAL",
                Modifiers::PUBLIC,
                ClassRole::Global,
                None,
                Vec::new(),
            );
            let (_entry, entry_p, b_ent) = add_static_method(
                &mut m,
                ets_global,
                "probe",
                FunctionKind::Function,
                Modifiers::PUBLIC.union(Modifiers::STATIC),
                FuncRole::ModuleInit,
                vec![Ty::Static(StaticTy::Reference(root_iface))],
                Some(Ty::Static(StaticTy::I32)),
            );
            let b_ent = b_ent.expect("body");
            let (cha_call_iid, cha_res) = emit_typed(
                &mut m,
                b_ent,
                Op::CallVirt {
                    callee: root_iface_ping,
                    receiver: entry_p[0],
                    args: Box::new([]),
                },
                Ty::Static(StaticTy::I32),
            );
            let (leaf_site, leaf_obj) = emit_typed(
                &mut m,
                b_ent,
                Op::NewObject { class: leaf_cls },
                Ty::Static(StaticTy::Reference(leaf_cls)),
            );
            let (_, cast_obj) = emit_typed(
                &mut m,
                b_ent,
                Op::CheckCast {
                    val: leaf_obj,
                    target: root_iface,
                    non_null: false,
                },
                Ty::Static(StaticTy::Reference(root_iface)),
            );
            let (closed_call_iid, _) = emit_typed(
                &mut m,
                b_ent,
                Op::CallVirt {
                    callee: root_iface_ping,
                    receiver: cast_obj,
                    args: Box::new([]),
                },
                Ty::Static(StaticTy::I32),
            );
            let ret_iid = emit_no_res(
                &mut m,
                b_ent,
                Op::Return {
                    value: Some(cha_res),
                },
            );

            assert_valid_ir(&m, "valid deep StaticArkTS IR");

            // Iterative 2,048-hop subtype & method resolution on 256 KiB stack:
            assert!(is_static_subtype_of(&m, leaf_cls, root_cls));
            assert!(is_static_subtype_of(&m, leaf_cls, root_iface));
            assert_eq!(
                resolve_static_virtual_method_on_class(&m, mid_cls, root_iface_ping),
                Some(root_ping_fn)
            );
            assert_eq!(
                resolve_static_virtual_method_on_class(&m, leaf_cls, root_iface_ping),
                Some(leaf_ping_fn)
            );

            // Full-cone CHA + Rung 1 + Rung 2 PTA + N20 bit-exact determinism across repeated builds:
            let cg1 = CallGraph::build(&m);
            let cg2 = CallGraph::build(&m);
            assert_eq!(
                cg1.edge_at(cha_call_iid).expect("cha edge"),
                cg2.edge_at(cha_call_iid).expect("cha edge")
            );
            assert_eq!(
                cg1.edge_at(cha_call_iid).expect("cha edge").targets,
                CallTargets::Resolved(vec![root_ping_fn, leaf_ping_fn])
            );
            assert_eq!(
                cg1.edge_at(closed_call_iid).expect("closed edge").targets,
                CallTargets::Resolved(vec![leaf_ping_fn])
            );
            assert!(
                cg1.edge_at(closed_call_iid)
                    .expect("closed edge")
                    .resolution_complete
            );

            let r1_a = Rung1AliasOracle::new(&m, &cg1);
            let r1_b = Rung1AliasOracle::new(&m, &cg2);
            assert_eq!(r1_a.query(cast_obj, ret_iid), r1_b.query(cast_obj, ret_iid));
            assert_eq!(
                r1_a.query(cast_obj, ret_iid)
                    .sites
                    .iter()
                    .collect::<Vec<_>>(),
                vec![leaf_site]
            );

            let (r2_cg_a, r2_a) = run_rung2(&m, &cg1);
            let (r2_cg_b, r2_b) = run_rung2(&m, &cg2);
            assert_eq!(r2_a.query(cast_obj, ret_iid), r2_b.query(cast_obj, ret_iid));
            assert_eq!(
                r2_cg_a.callees_of_call_at(cha_call_iid),
                r2_cg_b.callees_of_call_at(cha_call_iid)
            );
        })
        .expect("spawn 256 KiB thread");

    handle
        .join()
        .expect("256 KiB deep static hierarchy thread must not overflow stack");
}

// ── 7. P0-1: Subtype-cone CheckCast narrowing & store-receiver field sealing ─

#[test]
fn checkcast_on_static_cone_and_open_receiver_store_preserve_complete_virtual_targets() {
    // Part A — Exact P0-1 trigger:
    // `function setIt(o: Object) { (o as Holder).f = new B(); }`
    // `let h = new Holder(); h.f = new A(); setIt(h); h.f.m();`
    // Must include BOTH `A.m` and `B.m` (never `{A.m}` alone with `resolution_complete = true`).
    let mut m = new_static_module();

    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let isvc = add_static_class(
        &mut m,
        "Lcom/example/p0/ISvc;",
        "com.example.p0.ISvc",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (isvc_m, _, _) = add_static_method(
        &mut m,
        isvc,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );

    let cls_a = add_static_class(
        &mut m,
        "Lcom/example/p0/A;",
        "com.example.p0.A",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![isvc],
    );
    let (a_m, _, b_am) = add_static_method(
        &mut m,
        cls_a,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_am = b_am.expect("body");
    let v1 = emit_i32_const(&mut m, b_am, 1);
    emit_no_res(&mut m, b_am, Op::Return { value: Some(v1) });

    let cls_b = add_static_class(
        &mut m,
        "Lcom/example/p0/B;",
        "com.example.p0.B",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![isvc],
    );
    let (b_m, _, b_bm) = add_static_method(
        &mut m,
        cls_b,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_bm = b_bm.expect("body");
    let v2 = emit_i32_const(&mut m, b_bm, 2);
    emit_no_res(&mut m, b_bm, Op::Return { value: Some(v2) });

    let holder_cls = add_static_class(
        &mut m,
        "Lcom/example/p0/Holder;",
        "com.example.p0.Holder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let holder_f = add_static_field(
        &mut m,
        holder_cls,
        "f",
        Ty::Static(StaticTy::Reference(isvc)),
        false,
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );

    // `function setIt(o: Object) { (o as Holder).f = new B(); }`
    let (set_it_fn, set_it_p, b_set) = add_static_method(
        &mut m,
        ets_global,
        "setIt",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(obj_cls))],
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_set = b_set.expect("body");
    let (_, o_as_holder) = emit_typed(
        &mut m,
        b_set,
        Op::CheckCast {
            val: set_it_p[0],
            target: holder_cls,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(holder_cls)),
    );
    let (_, new_b) = emit_typed(
        &mut m,
        b_set,
        Op::NewObject { class: cls_b },
        Ty::Static(StaticTy::Reference(cls_b)),
    );
    emit_no_res(
        &mut m,
        b_set,
        Op::StoreField {
            obj: o_as_holder,
            class: holder_cls,
            field: holder_f,
            val: new_b,
        },
    );
    emit_no_res(&mut m, b_set, Op::Return { value: None });

    // `main`: `let h = new Holder(); h.f = new A(); setIt(h); h.f.m();`
    let (_main_fn, _, b_main) = add_static_method(
        &mut m,
        ets_global,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_main = b_main.expect("body");
    let (_, h_val) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: holder_cls },
        Ty::Static(StaticTy::Reference(holder_cls)),
    );
    let (_, new_a) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: cls_a },
        Ty::Static(StaticTy::Reference(cls_a)),
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreField {
            obj: h_val,
            class: holder_cls,
            field: holder_f,
            val: new_a,
        },
    );
    let (_, h_as_obj) = emit_typed(
        &mut m,
        b_main,
        Op::CheckCast {
            val: h_val,
            target: obj_cls,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(obj_cls)),
    );
    let _ = emit_typed(
        &mut m,
        b_main,
        Op::CallStatic {
            callee: set_it_fn,
            args: Box::new([h_as_obj]),
        },
        Ty::Static(StaticTy::Void),
    );
    let (_, loaded_f) = emit_typed(
        &mut m,
        b_main,
        Op::LoadField {
            obj: h_val,
            class: holder_cls,
            field: holder_f,
        },
        Ty::Static(StaticTy::Reference(isvc)),
    );
    let (virt_call_iid, res_v) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: isvc_m,
            receiver: loaded_f,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let m_sym = m.sym.intern("m");
    let (byname_call_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::EtsCallByName {
            receiver: loaded_f,
            method: m_sym,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    emit_no_res(&mut m, b_main, Op::Return { value: Some(res_v) });

    assert_valid_ir(&m, "P0-1 ConeInst CheckCast narrowing IR");

    let cg = CallGraph::build(&m);
    for call_iid in [virt_call_iid, byname_call_iid] {
        let edge = cg.edge_at(call_iid).expect("edge");
        assert_eq!(
            edge.targets,
            CallTargets::Resolved(vec![a_m, b_m]),
            "virtual dispatch on h.f must include B.m written through (o as Holder).f = new B()"
        );
    }
    let (r2_cg, _r2) = run_rung2(&m, &cg);
    assert_eq!(
        r2_cg.callees_of_call_at(virt_call_iid),
        &[a_m, b_m],
        "Rung 2 PTA must also resolve h.f.m() to both A.m and B.m"
    );

    // Part B — Store to `.f` on an external/uncast receiver (`o: Object` via `EtsStoreByName`
    // without casting to an internal class) MUST unseal `.f` so `LoadField` never claims
    // `resolution_complete = true` with `{A.m}` alone!
    let mut m_open = new_static_module();
    let obj_cls2 = add_static_class(
        &mut m_open,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let isvc2 = add_static_class(
        &mut m_open,
        "Lcom/example/p0/ISvc;",
        "com.example.p0.ISvc",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (isvc2_m, _, _) = add_static_method(
        &mut m_open,
        isvc2,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let cls_a2 = add_static_class(
        &mut m_open,
        "Lcom/example/p0/A;",
        "com.example.p0.A",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls2),
        vec![isvc2],
    );
    let (a2_m, _, b_a2m) = add_static_method(
        &mut m_open,
        cls_a2,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let c1 = emit_i32_const(&mut m_open, b_a2m.expect("body"), 1);
    emit_no_res(
        &mut m_open,
        b_a2m.expect("body"),
        Op::Return { value: Some(c1) },
    );

    let cls_b2 = add_static_class(
        &mut m_open,
        "Lcom/example/p0/B;",
        "com.example.p0.B",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls2),
        vec![isvc2],
    );
    let (b2_m, _, b_b2m) = add_static_method(
        &mut m_open,
        cls_b2,
        "m",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let c2 = emit_i32_const(&mut m_open, b_b2m.expect("body"), 2);
    emit_no_res(
        &mut m_open,
        b_b2m.expect("body"),
        Op::Return { value: Some(c2) },
    );

    let holder2 = add_static_class(
        &mut m_open,
        "Lcom/example/p0/Holder;",
        "com.example.p0.Holder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls2),
        Vec::new(),
    );
    let holder2_f = add_static_field(
        &mut m_open,
        holder2,
        "f",
        Ty::Static(StaticTy::Reference(isvc2)),
        false,
    );
    let g2 = add_static_class(
        &mut m_open,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls2),
        Vec::new(),
    );
    let (_raw_mut_fn, raw_p, b_raw) = add_static_method(
        &mut m_open,
        g2,
        "mutateByNameOnObject",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::Normal,
        vec![Ty::Static(StaticTy::Reference(obj_cls2))],
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_raw = b_raw.expect("body");
    let (_, nb2) = emit_typed(
        &mut m_open,
        b_raw,
        Op::NewObject { class: cls_b2 },
        Ty::Static(StaticTy::Reference(cls_b2)),
    );
    let f_sym = m_open.sym.intern("f");
    emit_no_res(
        &mut m_open,
        b_raw,
        Op::EtsStoreByName {
            obj: raw_p[0],
            field: f_sym,
            val: nb2,
        },
    );
    emit_no_res(&mut m_open, b_raw, Op::Return { value: None });

    let (_m2_fn, _, b_m2) = add_static_method(
        &mut m_open,
        g2,
        "entry",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_m2 = b_m2.expect("body");
    let (_, h2) = emit_typed(
        &mut m_open,
        b_m2,
        Op::NewObject { class: holder2 },
        Ty::Static(StaticTy::Reference(holder2)),
    );
    let (_, na2) = emit_typed(
        &mut m_open,
        b_m2,
        Op::NewObject { class: cls_a2 },
        Ty::Static(StaticTy::Reference(cls_a2)),
    );
    emit_no_res(
        &mut m_open,
        b_m2,
        Op::StoreField {
            obj: h2,
            class: holder2,
            field: holder2_f,
            val: na2,
        },
    );
    let (_, lf2) = emit_typed(
        &mut m_open,
        b_m2,
        Op::LoadField {
            obj: h2,
            class: holder2,
            field: holder2_f,
        },
        Ty::Static(StaticTy::Reference(isvc2)),
    );
    let (open_virt_iid, r2v) = emit_typed(
        &mut m_open,
        b_m2,
        Op::CallVirt {
            callee: isvc2_m,
            receiver: lf2,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    emit_no_res(&mut m_open, b_m2, Op::Return { value: Some(r2v) });

    assert_valid_ir(&m_open, "P0-1 unsealed external receiver store IR");

    let cg_open = CallGraph::build(&m_open);
    let open_edge = cg_open.edge_at(open_virt_iid).expect("edge");
    assert_eq!(
        open_edge.targets,
        CallTargets::Resolved(vec![a2_m, b2_m]),
        "unsealed field must fall back to CHA [A.m, B.m], never [A.m] alone"
    );
    assert!(
        !open_edge.resolution_complete,
        "store on external Object receiver must unseal field f so resolution_complete is false"
    );
}

// ── 8. P1-3 + P2: Cross-dialect 1.2 -> 1.1 `CallStatic` & `EtsCallByName` ───

#[test]
fn cross_dialect_call_static_and_ets_call_by_name_bind_dynamic_frame_slots_in_alias_and_pta() {
    use erek_analysis::dataflow::call_base_value;
    use erek_ir::consts::LitMethodKind;

    let mut m = new_static_module();

    // Dynamic 1.1 record class owning dynamic functions with:
    // 1) Panda explicit 3-implicit-slot ABI `[func, new.target, this, arg0, arg1]` (`formal_base = 3`)
    // 2) Hermes 1-implicit-slot ABI `[this, arg0]` (`this_slot = Some(0), formal_base = 1`)
    // 3) Unannotated non-static `DynamicEcma` ABI (`ParamBinding::OverApproxAll`)
    // 4) Object-literal method invoked via `Op::EtsCallByName` (`this_slot = Some(2), formal_base = 3`)
    let dyn_desc = m.sym.intern("Ldyn/interop;");
    let dyn_name = m.sym.intern("dyn/interop");
    let mut dyn_cls = ClassData::new(dyn_desc, dyn_name);
    dyn_cls.role = ClassRole::ModuleRecord;
    let dyn_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(dyn_cls);

    let mk_dyn_fn = |m: &mut Module,
                     name: &str,
                     modifiers: Modifiers,
                     abi: Option<FrameAbi>,
                     n_params: u16|
     -> (FuncId, Vec<ValueId>, BlockId) {
        let fid = FuncId::new(m.functions.len() as u32);
        let nsym = m.sym.intern(name);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            dyn_cid,
            nsym,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            modifiers,
        );
        if let Some(a) = abi {
            fd.frame_abi = a;
        }
        let mut params = Vec::with_capacity(n_params as usize);
        for idx in 0..n_params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            params.push(vid);
        }
        fd.params = params.clone();
        m.functions.push(fd);
        m.classes[dyn_cid.index()].methods.push(fid);
        let bb = alloc_block(m, fid);
        (fid, params, bb)
    };

    // 1) `dynPanda(arg0, arg1)` with `[func, new.target, this, arg0, arg1]`: returns `arg0` (`params[3]`).
    let (dyn_panda_fn, panda_p, b_panda) = mk_dyn_fn(
        &mut m,
        "dynPanda",
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Some(FrameAbi::from_call_type_bits(0xF)),
        5,
    );
    let ret_panda = emit_no_res(
        &mut m,
        b_panda,
        Op::Return {
            value: Some(panda_p[3]),
        },
    );

    // 2) `dynHermes(arg0)` with `FrameAbi::HERMES_DEFAULT` (`[this, arg0]`): returns `arg0` (`params[1]`).
    let (dyn_hermes_fn, hermes_p, b_hermes) = mk_dyn_fn(
        &mut m,
        "dynHermes",
        Modifiers::PUBLIC,
        Some(FrameAbi::HERMES_DEFAULT),
        2,
    );
    let ret_hermes = emit_no_res(
        &mut m,
        b_hermes,
        Op::Return {
            value: Some(hermes_p[1]),
        },
    );

    // 3) `dynUnannotated` (`explicit == false`, `!Modifiers::STATIC` -> `OverApproxAll`):
    let (dyn_unannot_fn, unannot_p, b_unannot) =
        mk_dyn_fn(&mut m, "dynUnannotated", Modifiers::PUBLIC, None, 4);
    let ret_unannot = emit_no_res(
        &mut m,
        b_unannot,
        Op::Return {
            value: Some(unannot_p[3]),
        },
    );

    // 4) `dynObjMethod` (`[func, new.target, this, arg0]`): attached on `AllocObject` and called via `EtsCallByName`.
    let (dyn_method_fn, method_p, b_method) = mk_dyn_fn(
        &mut m,
        "handle",
        Modifiers::PUBLIC,
        Some(FrameAbi::from_call_type_bits(0xF)),
        4,
    );
    let ret_method = emit_no_res(
        &mut m,
        b_method,
        Op::Return {
            value: Some(method_p[3]),
        },
    );

    // Dynamic helper constructing `{ handle: dyn_method_fn }`:
    let (mk_lit_fn, _, b_mklit) = mk_dyn_fn(
        &mut m,
        "makeLit",
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        Some(FrameAbi::from_call_type_bits(0xF)),
        3,
    );
    let handle_sym = m.sym.intern("handle");
    let k_cid = m.consts.push(Const::String(handle_sym));
    let v_cid = m.consts.push(Const::MethodRef {
        func: dyn_method_fn,
        kind: LitMethodKind::Method,
    });
    let shape_cid = m.consts.push_object([ObjectEntry::new(k_cid, v_cid)]);
    let (site_dyn_lit, lit_val) = emit_typed(
        &mut m,
        b_mklit,
        Op::AllocObject { shape: shape_cid },
        Ty::Any,
    );
    emit_no_res(
        &mut m,
        b_mklit,
        Op::Return {
            value: Some(lit_val),
        },
    );

    // Static 1.2 side calling into 1.1 dynamic functions via `Op::CallStatic` and `Op::EtsCallByName`:
    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let tok_a_cls = add_static_class(
        &mut m,
        "Lcom/example/interop/TokenA;",
        "com.example.interop.TokenA",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let tok_b_cls = add_static_class(
        &mut m,
        "Lcom/example/interop/TokenB;",
        "com.example.interop.TokenB",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );

    let (caller_fn, _, b_caller) = add_static_method(
        &mut m,
        ets_global,
        "runInterop",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_caller = b_caller.expect("body");
    let (site_tok_a, tok_a) = emit_typed(
        &mut m,
        b_caller,
        Op::NewObject { class: tok_a_cls },
        Ty::Static(StaticTy::Reference(tok_a_cls)),
    );
    let (site_tok_b, tok_b) = emit_typed(
        &mut m,
        b_caller,
        Op::NewObject { class: tok_b_cls },
        Ty::Static(StaticTy::Reference(tok_b_cls)),
    );

    let (_call_panda_iid, panda_out) = emit_typed(
        &mut m,
        b_caller,
        Op::CallStatic {
            callee: dyn_panda_fn,
            args: Box::new([tok_a, tok_b]),
        },
        Ty::Any,
    );
    let (call_hermes_iid, hermes_out) = emit_typed(
        &mut m,
        b_caller,
        Op::CallStatic {
            callee: dyn_hermes_fn,
            args: Box::new([tok_a]),
        },
        Ty::Any,
    );
    let _ = emit_typed(
        &mut m,
        b_caller,
        Op::CallStatic {
            callee: dyn_unannot_fn,
            args: Box::new([tok_b]),
        },
        Ty::Any,
    );
    let (_, dyn_recv) = emit_typed(
        &mut m,
        b_caller,
        Op::CallStatic {
            callee: mk_lit_fn,
            args: Box::new([]),
        },
        Ty::Any,
    );
    let (ets_byname_iid, byname_out) = emit_typed(
        &mut m,
        b_caller,
        Op::EtsCallByName {
            receiver: dyn_recv,
            method: handle_sym,
            args: Box::new([tok_a]),
        },
        Ty::Any,
    );
    let ret_caller = emit_no_res(&mut m, b_caller, Op::Return { value: None });

    assert_valid_ir(&m, "cross-dialect 1.2 -> 1.1 CallStatic & EtsCallByName IR");

    // `call_base_value` must NOT treat `args[0]` as `this` on a `DynamicEcma` `HERMES_DEFAULT` callee!
    assert_eq!(
        call_base_value(&m, m.inst(call_hermes_iid).expect("inst")),
        None
    );

    let cg = CallGraph::build(&m);
    assert_eq!(cg.callees_of_call_at(ets_byname_iid), &[dyn_method_fn]);

    // Rung 1 (`alias.rs`) assertions:
    let r1 = Rung1AliasOracle::new(&m, &cg);
    for implicit_slot in [panda_p[0], panda_p[1], panda_p[2]] {
        let ans = r1.query(implicit_slot, ret_panda);
        assert!(
            ans.sites.is_empty() && ans.may_be_non_object && !ans.has_unknown,
            "CallStatic -> DynamicEcma implicit slots [func, new.target, this] must not receive explicit args"
        );
    }
    assert_eq!(
        r1.query(panda_p[3], ret_panda)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );
    assert_eq!(
        r1.query(panda_p[4], ret_panda)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_b]
    );
    assert_eq!(
        r1.query(panda_out, ret_caller)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );

    assert!(r1.query(hermes_p[0], ret_hermes).sites.is_empty());
    assert_eq!(
        r1.query(hermes_p[1], ret_hermes)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );
    assert_eq!(
        r1.query(hermes_out, ret_caller)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );

    assert!(
        r1.query(unannot_p[0], ret_unannot).has_unknown,
        "OverApproxAll dynamic callee must return unknown in Rung 1"
    );

    assert!(r1.query(method_p[0], ret_method).sites.is_empty());
    assert!(r1.query(method_p[1], ret_method).sites.is_empty());
    assert_eq!(
        r1.query(method_p[2], ret_method)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_dyn_lit],
        "EtsCallByName -> DynamicEcma must bind receiver to this_slot (params[2])"
    );
    assert_eq!(
        r1.query(method_p[3], ret_method)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a],
        "EtsCallByName -> DynamicEcma must bind args[0] to formal_base (params[3])"
    );

    // Rung 2 PTA (`pta/ctor_return.rs`) assertions:
    let (_r2_cg, r2) = run_rung2_with_roots(&m, &cg, &[caller_fn]);
    for implicit_slot in [panda_p[0], panda_p[1], panda_p[2]] {
        assert!(
            r2.query(implicit_slot, ret_panda).sites.is_empty(),
            "PTA CallStatic -> DynamicEcma must not wire args into implicit slots"
        );
    }
    assert_eq!(
        r2.query(panda_p[3], ret_panda)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );
    assert_eq!(
        r2.query(panda_p[4], ret_panda)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_b]
    );
    assert_eq!(
        r2.query(panda_out, ret_caller)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );

    assert!(r2.query(hermes_p[0], ret_hermes).sites.is_empty());
    assert_eq!(
        r2.query(hermes_p[1], ret_hermes)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );
    assert_eq!(
        r2.query(hermes_out, ret_caller)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );

    for &up in &unannot_p {
        assert_eq!(
            r2.query(up, ret_unannot).sites.iter().collect::<Vec<_>>(),
            vec![site_tok_b],
            "PTA OverApproxAll must conservatively wire non-scalar args to every dynamic param"
        );
    }

    assert!(r2.query(method_p[0], ret_method).sites.is_empty());
    assert!(r2.query(method_p[1], ret_method).sites.is_empty());
    assert_eq!(
        r2.query(method_p[2], ret_method)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_dyn_lit],
        "PTA EtsCallByName -> DynamicEcma must wire receiver directly to this_slot without CheckCastFilter drop"
    );
    assert_eq!(
        r2.query(method_p[3], ret_method)
            .sites
            .iter()
            .collect::<Vec<_>>(),
        vec![site_tok_a]
    );
    assert!(r2.query(byname_out, ret_caller).sites.contains(site_tok_a));
}

// ── 9. P1-6: Cross-module inherited methods through merged EXTERNAL stubs ───

#[test]
fn merged_external_class_and_interface_stubs_redirect_to_concrete_definitions() {
    // Module A: defines `IDefault` (with default method `tag(): i32`),
    // `GrandBase implements IDefault` (with concrete `grandStep(): i32`),
    // and `MidBase extends GrandBase`.
    let mut mod_a = new_static_module();
    let obj_a = add_static_class(
        &mut mod_a,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let idef_a = add_static_class(
        &mut mod_a,
        "Lcom/example/base/IDefault;",
        "com.example.base.IDefault",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (_idef_tag_a, _, b_tag) = add_static_method(
        &mut mod_a,
        idef_a,
        "tag",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_tag = b_tag.expect("body");
    let c77 = emit_i32_const(&mut mod_a, b_tag, 77);
    emit_no_res(&mut mod_a, b_tag, Op::Return { value: Some(c77) });

    let grand_a = add_static_class(
        &mut mod_a,
        "Lcom/example/base/GrandBase;",
        "com.example.base.GrandBase",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_a),
        vec![idef_a],
    );
    let (_grand_step_a, _, b_gs) = add_static_method(
        &mut mod_a,
        grand_a,
        "grandStep",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_gs = b_gs.expect("body");
    let c11 = emit_i32_const(&mut mod_a, b_gs, 11);
    emit_no_res(&mut mod_a, b_gs, Op::Return { value: Some(c11) });

    let _mid_a = add_static_class(
        &mut mod_a,
        "Lcom/example/base/MidBase;",
        "com.example.base.MidBase",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(grand_a),
        Vec::new(),
    );
    assert_valid_ir(&mod_a, "mod_a");

    // Module B: carries ONLY empty `EXTERNAL` stubs for `MidBase` and `IDefault`
    // (`super_class: None`, `interfaces: []`, stub method `grandStep` on `MidBase_stub`),
    // and defines `LeafSub extends MidBase_stub` + `LeafIfaceOnly implements IDefault_stub`.
    let mut mod_b = new_static_module();
    let obj_b = add_static_class(
        &mut mod_b,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let mid_stub_b = add_static_class(
        &mut mod_b,
        "Lcom/example/base/MidBase;",
        "com.example.base.MidBase",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (mid_stub_grand_step, _, _) = add_static_method(
        &mut mod_b,
        mid_stub_b,
        "grandStep",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let idef_stub_b = add_static_class(
        &mut mod_b,
        "Lcom/example/base/IDefault;",
        "com.example.base.IDefault",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT)
            .union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (idef_stub_tag, _, _) = add_static_method(
        &mut mod_b,
        idef_stub_b,
        "tag",
        FunctionKind::Function,
        Modifiers::PUBLIC
            .union(Modifiers::ABSTRACT)
            .union(Modifiers::EXTERNAL),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );

    let leaf_b = add_static_class(
        &mut mod_b,
        "Lcom/example/sub/LeafSub;",
        "com.example.sub.LeafSub",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(mid_stub_b),
        Vec::new(),
    );
    let _leaf_iface_b = add_static_class(
        &mut mod_b,
        "Lcom/example/sub/LeafIfaceOnly;",
        "com.example.sub.LeafIfaceOnly",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_b),
        vec![idef_stub_b],
    );
    let glob_b = add_static_class(
        &mut mod_b,
        "Lcom/example/sub/ETSGLOBAL;",
        "com.example.sub.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_b),
        Vec::new(),
    );
    let (_drv_b, drv_p, b_drv) = add_static_method(
        &mut mod_b,
        glob_b,
        "drive",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        vec![Ty::Static(StaticTy::Reference(mid_stub_b))],
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_drv = b_drv.expect("body");
    let (_, leaf_obj) = emit_typed(
        &mut mod_b,
        b_drv,
        Op::NewObject { class: leaf_b },
        Ty::Static(StaticTy::Reference(leaf_b)),
    );
    let (_, r_closed) = emit_typed(
        &mut mod_b,
        b_drv,
        Op::CallVirt {
            callee: mid_stub_grand_step,
            receiver: leaf_obj,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, _) = emit_typed(
        &mut mod_b,
        b_drv,
        Op::CallVirt {
            callee: mid_stub_grand_step,
            receiver: drv_p[0],
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, _) = emit_typed(
        &mut mod_b,
        b_drv,
        Op::CallVirt {
            callee: idef_stub_tag,
            receiver: leaf_obj,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    emit_no_res(
        &mut mod_b,
        b_drv,
        Op::Return {
            value: Some(r_closed),
        },
    );
    assert_valid_ir(&mod_b, "mod_b");

    // Verify BOTH merge orders (`(A, B)` and `(B, A)`) resolve identically across external stubs!
    for merged in [
        merge_ir_modules(&[("base", &mod_a), ("sub", &mod_b)]),
        merge_ir_modules(&[("sub", &mod_b), ("base", &mod_a)]),
    ] {
        assert_valid_ir(&merged, "merged P1-6 module");
        let links = ModuleLinkTable::build(&merged);
        let grand_cid = links
            .static_class_by_descriptor("Lcom/example/base/GrandBase;")
            .expect("GrandBase");
        let idef_cid = links
            .static_class_by_descriptor("Lcom/example/base/IDefault;")
            .expect("IDefault");
        let leaf_cid = links
            .static_class_by_descriptor("Lcom/example/sub/LeafSub;")
            .expect("LeafSub");
        let leaf_iface_cid = links
            .static_class_by_descriptor("Lcom/example/sub/LeafIfaceOnly;")
            .expect("LeafIfaceOnly");

        let grand_step_def = merged.classes[grand_cid.index()].methods[0];
        let idef_tag_def = merged.classes[idef_cid.index()].methods[0];
        let gs_sym = merged.sym.get("grandStep").expect("sym");
        let tag_sym = merged.sym.get("tag").expect("sym");

        assert!(is_static_subtype_of(&merged, leaf_cid, grand_cid));
        assert!(is_static_subtype_of(&merged, leaf_cid, idef_cid));
        assert!(is_static_subtype_of(&merged, leaf_iface_cid, idef_cid));

        assert_eq!(
            resolve_static_virtual_method_on_class(&merged, leaf_cid, grand_step_def),
            Some(grand_step_def)
        );
        assert_eq!(
            resolve_static_virtual_method_on_class(&merged, leaf_cid, idef_tag_def),
            Some(idef_tag_def)
        );
        assert_eq!(
            resolve_static_virtual_method_on_class(&merged, leaf_iface_cid, idef_tag_def),
            Some(idef_tag_def)
        );
        assert_eq!(
            resolve_static_named_method_on_class(&merged, leaf_cid, gs_sym, Some(0)),
            Some(grand_step_def)
        );
        assert_eq!(
            resolve_static_named_method_on_class(&merged, leaf_cid, tag_sym, Some(0)),
            Some(idef_tag_def)
        );
        assert_eq!(
            resolve_static_named_method_on_class(&merged, leaf_iface_cid, tag_sym, Some(0)),
            Some(idef_tag_def)
        );

        let cg = CallGraph::build(&merged);
        let drive_fid = merged
            .functions
            .iter()
            .enumerate()
            .find_map(|(i, f)| {
                (merged.sym.resolve(f.name) == Some("drive")).then_some(FuncId::new(i as u32))
            })
            .expect("drive");
        let drive_bb = merged.func(drive_fid).expect("drive").blocks[0];
        let call_iids: Vec<InstId> = merged
            .block(drive_bb)
            .expect("bb")
            .insts
            .iter()
            .copied()
            .filter(|&iid| matches!(merged.inst(iid).map(|i| &i.op), Some(Op::CallVirt { .. })))
            .collect();
        assert_eq!(call_iids.len(), 3);
        assert_eq!(
            cg.edge_at(call_iids[0]).expect("closed").targets,
            CallTargets::Resolved(vec![grand_step_def])
        );
        assert!(
            cg.edge_at(call_iids[0])
                .expect("closed")
                .resolution_complete
        );
        assert_eq!(
            cg.edge_at(call_iids[1]).expect("cha").targets,
            CallTargets::Resolved(vec![grand_step_def])
        );
        assert_eq!(
            cg.edge_at(call_iids[2]).expect("iface default").targets,
            CallTargets::Resolved(vec![idef_tag_def])
        );
        assert!(
            cg.edge_at(call_iids[2])
                .expect("iface default")
                .resolution_complete
        );
    }
}

// ── 10. P1-7: `LoadStaticField` on external declaring class stays unsealed ──

#[test]
fn load_static_field_on_external_declaring_class_is_never_sealed() {
    let mut m = new_static_module();
    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let ihook = add_static_class(
        &mut m,
        "Lcom/example/p17/IHook;",
        "com.example.p17.IHook",
        Modifiers::PUBLIC
            .union(Modifiers::INTERFACE)
            .union(Modifiers::ABSTRACT),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let (ihook_run, _, _) = add_static_method(
        &mut m,
        ihook,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::ABSTRACT),
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );

    let local_hook = add_static_class(
        &mut m,
        "Lcom/example/p17/LocalHook;",
        "com.example.p17.LocalHook",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![ihook],
    );
    let (local_run, _, b_lr) = add_static_method(
        &mut m,
        local_hook,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let c1 = emit_i32_const(&mut m, b_lr.expect("body"), 1);
    emit_no_res(&mut m, b_lr.expect("body"), Op::Return { value: Some(c1) });

    let other_hook = add_static_class(
        &mut m,
        "Lcom/example/p17/OtherHook;",
        "com.example.p17.OtherHook",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        vec![ihook],
    );
    let (other_run, _, b_or) = add_static_method(
        &mut m,
        other_hook,
        "run",
        FunctionKind::Function,
        Modifiers::PUBLIC,
        FuncRole::Normal,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let c2 = emit_i32_const(&mut m, b_or.expect("body"), 2);
    emit_no_res(&mut m, b_or.expect("body"), Op::Return { value: Some(c2) });

    // Genuine `EXTERNAL` declaring class `ExtRegistry` + internal `SubRegistry extends ExtRegistry`.
    let ext_reg = add_static_class(
        &mut m,
        "Lcom/example/ext/ExtRegistry;",
        "com.example.ext.ExtRegistry",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let ext_hook_field = add_static_field(
        &mut m,
        ext_reg,
        "HOOK",
        Ty::Static(StaticTy::Reference(ihook)),
        true,
    );
    let sub_reg = add_static_class(
        &mut m,
        "Lcom/example/p17/SubRegistry;",
        "com.example.p17.SubRegistry",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(ext_reg),
        Vec::new(),
    );
    let sub_hook_field = add_static_field(
        &mut m,
        sub_reg,
        "HOOK",
        Ty::Static(StaticTy::Reference(ihook)),
        true,
    );

    let ets_global = add_static_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        Some(obj_cls),
        Vec::new(),
    );
    let (_main_fn, _, b_main) = add_static_method(
        &mut m,
        ets_global,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::I32)),
    );
    let b_main = b_main.expect("body");
    let (_, lh_val) = emit_typed(
        &mut m,
        b_main,
        Op::NewObject { class: local_hook },
        Ty::Static(StaticTy::Reference(local_hook)),
    );
    emit_no_res(
        &mut m,
        b_main,
        Op::StoreStaticField {
            class: ext_reg,
            field: ext_hook_field,
            val: lh_val,
        },
    );
    let (_, loaded_direct) = emit_typed(
        &mut m,
        b_main,
        Op::LoadStaticField {
            class: ext_reg,
            field: ext_hook_field,
        },
        Ty::Static(StaticTy::Reference(ihook)),
    );
    let (call_direct_iid, r_dir) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ihook_run,
            receiver: loaded_direct,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let (_, loaded_inh) = emit_typed(
        &mut m,
        b_main,
        Op::LoadStaticField {
            class: sub_reg,
            field: sub_hook_field,
        },
        Ty::Static(StaticTy::Reference(ihook)),
    );
    let (call_inh_iid, _) = emit_typed(
        &mut m,
        b_main,
        Op::CallVirt {
            callee: ihook_run,
            receiver: loaded_inh,
            args: Box::new([]),
        },
        Ty::Static(StaticTy::I32),
    );
    let ret_iid = emit_no_res(&mut m, b_main, Op::Return { value: Some(r_dir) });

    assert_valid_ir(&m, "P1-7 external LoadStaticField IR");

    let cg = CallGraph::build(&m);
    for call_iid in [call_direct_iid, call_inh_iid] {
        let edge = cg.edge_at(call_iid).expect("edge");
        assert_eq!(
            edge.targets,
            CallTargets::Resolved(vec![local_run, other_run]),
            "external static field must fall back to full CHA [local_run, other_run]"
        );
        assert!(
            !edge.resolution_complete,
            "LoadStaticField declared on EXTERNAL class must never mark virtual call resolution_complete"
        );
    }

    let (_r2_cg, r2) = run_rung2(&m, &cg);
    assert!(
        r2.query(loaded_direct, ret_iid).has_unknown,
        "PTA must mark direct LoadStaticField on external class unknown"
    );
    assert!(
        r2.query(loaded_inh, ret_iid).has_unknown,
        "PTA must mark inherited LoadStaticField declared on external superclass unknown"
    );
}

// ── 11. Merge-order-independent `ModuleLinkTable` (`1.1 + 1.2` vs `1.2 + 1.1`) ──

#[test]
fn module_link_table_static_class_indexing_is_merge_order_independent() {
    // `m_dyn`: 1.1 DynamicEcma module with `L_GLOBAL;` + `func_main_0` + JSON asset record.
    let mut m_dyn = Module::new();
    let g_desc = m_dyn.sym.intern("L_GLOBAL;");
    let g_name = m_dyn.sym.intern("_GLOBAL");
    let mut g_cls = ClassData::new(g_desc, g_name);
    g_cls.role = ClassRole::Global;
    m_dyn.classes.push(g_cls);
    let exp_sym = m_dyn.sym.intern("boot");
    m_dyn.exports.push(ExportDecl::Local {
        local_name: exp_sym,
        export_name: exp_sym,
    });
    let main_sym = m_dyn.sym.intern("func_main_0");
    let mut dyn_fd = FunctionData::new(ClassId::new(0), main_sym, FunctionKind::Function);
    dyn_fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    dyn_fd.role = FuncRole::ModuleInit;
    for idx in 0..3u16 {
        let vid = ValueId::new(m_dyn.values.len() as u32);
        m_dyn.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        dyn_fd.params.push(vid);
    }
    m_dyn.functions.push(dyn_fd);
    m_dyn.classes[0].methods.push(FuncId::new(0));
    let b_dyn = alloc_block(&mut m_dyn, FuncId::new(0));
    emit_no_res(&mut m_dyn, b_dyn, Op::Return { value: None });

    // `m_static`: 1.2 StaticArkTS module with `Lcom/example/order/ETSGLOBAL;`,
    // `EXTERNAL` stub `Lcom/example/order/Model;`, and defined `Lcom/example/order/Service;`.
    let mut m_static = new_static_module();
    let s_glob = add_static_class(
        &mut m_static,
        "Lcom/example/order/ETSGLOBAL;",
        "com.example.order.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    let (_sc, _, b_sc) = add_static_method(
        &mut m_static,
        s_glob,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    emit_no_res(
        &mut m_static,
        b_sc.expect("body"),
        Op::Return { value: None },
    );
    let _ext_model = add_static_class(
        &mut m_static,
        "Lcom/example/order/Model;",
        "com.example.order.Model",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let _svc = add_static_class(
        &mut m_static,
        "Lcom/example/order/Service;",
        "com.example.order.Service",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );

    let merged_dyn_first = merge_ir_modules(&[("app/entry", &m_dyn), ("static_order", &m_static)]);
    let merged_static_first =
        merge_ir_modules(&[("static_order", &m_static), ("app/entry", &m_dyn)]);

    assert_eq!(merged_dyn_first.dialect, Dialect::DynamicEcma);
    assert_eq!(merged_static_first.dialect, Dialect::StaticArkTS);
    assert_valid_ir(&merged_dyn_first, "1.1 then 1.2");
    assert_valid_ir(&merged_static_first, "1.2 then 1.1");

    for merged in [&merged_dyn_first, &merged_static_first] {
        let links = ModuleLinkTable::build(merged);

        // Dynamic ES module record `Lapp/entry;` and `L_GLOBAL;` must NEVER be indexed as static classes!
        assert_eq!(links.static_class_by_descriptor("Lapp/entry;"), None);
        assert_eq!(links.static_class_by_descriptor("app/entry"), None);
        assert_eq!(links.static_class_by_descriptor("L_GLOBAL;"), None);

        // Static classes & `ETSGLOBAL` resolve identically in both merge orders!
        let svc_cid = links
            .static_class_by_descriptor("Lcom/example/order/Service;")
            .expect("Service indexed");
        assert_eq!(
            merged
                .sym
                .resolve(merged.classes[svc_cid.index()].descriptor),
            Some("Lcom/example/order/Service;")
        );
        let model_cid = links
            .static_class_by_descriptor("Lcom/example/order/Model;")
            .expect("Model indexed");
        assert_eq!(
            merged
                .sym
                .resolve(merged.classes[model_cid.index()].descriptor),
            Some("Lcom/example/order/Model;")
        );
        let globals = links.static_global_classes_for_path(merged, "com.example.order");
        assert_eq!(globals.len(), 1);
        assert_eq!(
            merged
                .sym
                .resolve(merged.classes[globals[0].index()].descriptor),
            Some("Lcom/example/order/ETSGLOBAL;")
        );
    }
}

// ── 12. Static `<cctor>` hierarchy & external-stub ordering ahead of `ETSGLOBAL.main` ─

#[test]
fn init_order_schedules_super_and_sub_cctors_across_external_stubs_before_etsglobal_main() {
    // Variant A: `ClassId(0)` is `ETSGLOBAL` (`main`, `FuncRole::ModuleInit`),
    // `ClassId(4)` is an `EXTERNAL` stub for `BaseHolder`, `ClassId(5)` is
    // `SubHolder extends BaseHolder(EXTERNAL stub)`, and `ClassId(6)` is the
    // concrete `!EXTERNAL` `BaseHolder` definition (`ClassId(6) > ClassId(5) > ClassId(0)`).
    let mut m = new_static_module();

    // ClassId(0): ETSGLOBAL
    let ets_global = add_static_class(
        &mut m,
        "Lcom/example/init/ETSGLOBAL;",
        "com.example.init.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    assert_eq!(ets_global, ClassId::new(0));

    // ClassId(1..=3): object root & payload classes so `SubHolder` lands on `ClassId(5)`.
    let obj_cls = add_static_class(
        &mut m,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let payload_cls = add_static_class(
        &mut m,
        "Lcom/example/init/Payload;",
        "com.example.init.Payload",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let _filler_cls = add_static_class(
        &mut m,
        "Lcom/example/init/Filler;",
        "com.example.init.Filler",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );

    // ClassId(4): `EXTERNAL` stub for `BaseHolder` (as left after merging two `.abc` modules).
    let ext_base_stub = add_static_class(
        &mut m,
        "Lcom/example/init/BaseHolder;",
        "com.example.init.BaseHolder",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let ext_base_current_fld = add_static_field(
        &mut m,
        ext_base_stub,
        "current",
        Ty::Static(StaticTy::Reference(payload_cls)),
        true,
    );

    // ClassId(5): `SubHolder extends BaseHolder` referencing the `EXTERNAL` stub `ClassId(4)`.
    let sub_holder = add_static_class(
        &mut m,
        "Lcom/example/init/SubHolder;",
        "com.example.init.SubHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(ext_base_stub),
        Vec::new(),
    );
    assert_eq!(sub_holder, ClassId::new(5));
    let sub_cached_fld = add_static_field(
        &mut m,
        sub_holder,
        "cached",
        Ty::Static(StaticTy::Reference(payload_cls)),
        true,
    );

    // ClassId(6): Concrete `!EXTERNAL` `BaseHolder` placed AFTER `SubHolder` in `ClassId` order.
    let concrete_base = add_static_class(
        &mut m,
        "Lcom/example/init/BaseHolder;",
        "com.example.init.BaseHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj_cls),
        Vec::new(),
    );
    let concrete_base_current_fld = add_static_field(
        &mut m,
        concrete_base,
        "current",
        Ty::Static(StaticTy::Reference(payload_cls)),
        true,
    );

    // Emit `ETSGLOBAL.main` first (`FuncId(0)` on `ClassId(0)`), reading `SubHolder.cached`.
    let (ets_main, _, b_main) = add_static_method(
        &mut m,
        ets_global,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_main = b_main.expect("body");
    let (_, loaded_in_main) = emit_typed(
        &mut m,
        b_main,
        Op::LoadStaticField {
            class: sub_holder,
            field: sub_cached_fld,
        },
        Ty::Static(StaticTy::Reference(payload_cls)),
    );
    let main_ret_iid = emit_no_res(&mut m, b_main, Op::Return { value: None });

    // Emit `SubHolder.<cctor>` (`FuncId(1)` on `ClassId(5)`), reading `BaseHolder.current`
    // via `ext_base_stub` and storing `SubHolder.cached`.
    let (sub_cctor, _, b_sub) = add_static_method(
        &mut m,
        sub_holder,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_sub = b_sub.expect("body");
    let (_, from_base) = emit_typed(
        &mut m,
        b_sub,
        Op::LoadStaticField {
            class: ext_base_stub,
            field: ext_base_current_fld,
        },
        Ty::Static(StaticTy::Reference(payload_cls)),
    );
    emit_no_res(
        &mut m,
        b_sub,
        Op::StoreStaticField {
            class: sub_holder,
            field: sub_cached_fld,
            val: from_base,
        },
    );
    emit_no_res(&mut m, b_sub, Op::Return { value: None });

    // Emit `BaseHolder.<cctor>` (`FuncId(2)` on `ClassId(6)`), allocating `Payload` and
    // storing `BaseHolder.current`.
    let (base_cctor, _, b_base) = add_static_method(
        &mut m,
        concrete_base,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_base = b_base.expect("body");
    let (payload_alloc_iid, payload_val) = emit_typed(
        &mut m,
        b_base,
        Op::NewObject { class: payload_cls },
        Ty::Static(StaticTy::Reference(payload_cls)),
    );
    emit_no_res(
        &mut m,
        b_base,
        Op::StoreStaticField {
            class: concrete_base,
            field: concrete_base_current_fld,
            val: payload_val,
        },
    );
    emit_no_res(&mut m, b_base, Op::Return { value: None });

    assert_valid_ir(&m, "external-stub superclass cctor ordering module");

    let mut links = ModuleLinkTable::build(&m);
    assert_eq!(
        links.init_order(),
        &[base_cctor, sub_cctor, ets_main],
        "BaseHolder.<cctor> -> SubHolder.<cctor> -> ETSGLOBAL.main across EXTERNAL superclass stub"
    );

    // Appending the lifecycle harness must invoke `[base_cctor, sub_cctor, ets_main]` in order,
    // allowing Rung-2 PTA to propagate `Payload` cleanly from `BaseHolder.<cctor>` through
    // `SubHolder.<cctor>` into `ETSGLOBAL.main`.
    let harness = plan_module_init_entries(&m, &links).append(&mut m);
    links.extend_appended(&m);
    assert_eq!(harness.init_funcs, vec![base_cctor, sub_cctor, ets_main]);
    let base_cg = CallGraph::build_with_links(&m, &links);
    let (_, r2) = run_rung2_with_roots(&m, &base_cg, &harness.entry_funcs);
    let main_ans = r2.query(loaded_in_main, main_ret_iid);
    assert!(
        !main_ans.has_unknown,
        "concrete BaseHolder static field must remain sealed"
    );
    assert_eq!(
        main_ans.sites.iter().collect::<Vec<_>>(),
        vec![payload_alloc_iid],
        "Payload allocated in BaseHolder.<cctor> must reach ETSGLOBAL.main via SubHolder.<cctor>"
    );

    // Variant B: Direct `ClassId` superclass (`SubHolder extends BaseHolder` without stub)
    // AND `ETSGLOBAL` (`ClassId(0)`) owning BOTH `ETSGLOBAL.<cctor>` (read by `BaseHolder.<cctor>`)
    // and `ETSGLOBAL.main` (reading `SubHolder`). `ETSGLOBAL.main` must NOT create a false cycle
    // against `BaseHolder.<cctor> -> ETSGLOBAL.<cctor>`.
    let mut m2 = new_static_module();
    let g2 = add_static_class(
        &mut m2,
        "Lcom/example/direct/ETSGLOBAL;",
        "com.example.direct.ETSGLOBAL",
        Modifiers::PUBLIC,
        ClassRole::Global,
        None,
        Vec::new(),
    );
    assert_eq!(g2, ClassId::new(0));
    let obj2 = add_static_class(
        &mut m2,
        "Lstd/core/Object;",
        "std.core.Object",
        Modifiers::PUBLIC.union(Modifiers::EXTERNAL),
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    let seed_cls = add_static_class(
        &mut m2,
        "Lcom/example/direct/Seed;",
        "com.example.direct.Seed",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj2),
        Vec::new(),
    );
    for idx in 0..2 {
        let _ = add_static_class(
            &mut m2,
            &format!("Lcom/example/direct/Pad{idx};"),
            &format!("com.example.direct.Pad{idx}"),
            Modifiers::PUBLIC,
            ClassRole::Normal,
            Some(obj2),
            Vec::new(),
        );
    }
    // Put `SubHolder` at `ClassId(5)` and `BaseHolder` at `ClassId(6)`, with `SubHolder.super_class = Some(ClassId(6))`.
    let sub2 = add_static_class(
        &mut m2,
        "Lcom/example/direct/SubHolder;",
        "com.example.direct.SubHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        None,
        Vec::new(),
    );
    assert_eq!(sub2, ClassId::new(5));
    let base2 = add_static_class(
        &mut m2,
        "Lcom/example/direct/BaseHolder;",
        "com.example.direct.BaseHolder",
        Modifiers::PUBLIC,
        ClassRole::Normal,
        Some(obj2),
        Vec::new(),
    );
    m2.classes[sub2.index()].super_class = Some(base2);

    let g2_seed_fld = add_static_field(
        &mut m2,
        g2,
        "SEED",
        Ty::Static(StaticTy::Reference(seed_cls)),
        true,
    );
    let sub2_val_fld = add_static_field(
        &mut m2,
        sub2,
        "val",
        Ty::Static(StaticTy::Reference(seed_cls)),
        true,
    );

    let (g2_main, _, b_g2_main) = add_static_method(
        &mut m2,
        g2,
        "main",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ModuleInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_g2_main = b_g2_main.expect("body");
    let _ = emit_typed(
        &mut m2,
        b_g2_main,
        Op::LoadStaticField {
            class: sub2,
            field: sub2_val_fld,
        },
        Ty::Static(StaticTy::Reference(seed_cls)),
    );
    emit_no_res(&mut m2, b_g2_main, Op::Return { value: None });

    let (g2_cctor, _, b_g2_cctor) = add_static_method(
        &mut m2,
        g2,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_g2_cctor = b_g2_cctor.expect("body");
    let (_, seed_obj) = emit_typed(
        &mut m2,
        b_g2_cctor,
        Op::NewObject { class: seed_cls },
        Ty::Static(StaticTy::Reference(seed_cls)),
    );
    emit_no_res(
        &mut m2,
        b_g2_cctor,
        Op::StoreStaticField {
            class: g2,
            field: g2_seed_fld,
            val: seed_obj,
        },
    );
    emit_no_res(&mut m2, b_g2_cctor, Op::Return { value: None });

    let (sub2_cctor, _, b_sub2) = add_static_method(
        &mut m2,
        sub2,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    emit_no_res(&mut m2, b_sub2.expect("body"), Op::Return { value: None });

    let (base2_cctor, _, b_base2) = add_static_method(
        &mut m2,
        base2,
        "<cctor>",
        FunctionKind::Function,
        Modifiers::PUBLIC.union(Modifiers::STATIC),
        FuncRole::ClassStaticInit,
        Vec::new(),
        Some(Ty::Static(StaticTy::Void)),
    );
    let b_base2 = b_base2.expect("body");
    let _ = emit_typed(
        &mut m2,
        b_base2,
        Op::LoadStaticField {
            class: g2,
            field: g2_seed_fld,
        },
        Ty::Static(StaticTy::Reference(seed_cls)),
    );
    emit_no_res(&mut m2, b_base2, Op::Return { value: None });

    assert_valid_ir(&m2, "direct superclass + ETSGLOBAL cctor & main module");
    let links2 = ModuleLinkTable::build(&m2);
    assert_eq!(
        links2.init_order(),
        &[g2_cctor, base2_cctor, sub2_cctor, g2_main],
        "ETSGLOBAL.<cctor> -> BaseHolder.<cctor> -> SubHolder.<cctor> -> ETSGLOBAL.main"
    );
}
