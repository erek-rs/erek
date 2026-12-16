//! Hermetic L1 integration tests for Typed ArkTS 1.2 (`Dialect::StaticArkTS`)
//! decompilation, closure-class arrow folding, `%%get-*` / `%%set-*` accessors,
//! stackless `ets.async.*` coroutines, typed `catch (e: T)`, `DecompileExtension`
//! static class hooks, `--split-modules` `.ets` grouping, and `256 KiB`-stack
//! safety (`#68`).

use std::sync::Arc;

use erek_decompile::{
    DecompileExtension, EmitOptions, Emitter, decompile_module, decompile_module_split,
};
use erek_ir::consts::Const;
use erek_ir::frame::FrameAbi;
use erek_ir::function::{
    Block, Catch, DebugData, Edge, EdgeKind, FunctionData, Inst, TryRegion, Value, ValueDef,
};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, ClassRole, Dialect, FieldData, FuncRole, FunctionKind,
    Modifiers, Module, Signature, SourceLang,
};
use erek_ir::op::{
    EtsAsyncKind, Op, PhiInput, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy,
    StaticScalarTy, StaticUnOp,
};
use erek_ir::ty::{StaticTy, Ty};

// ── Hermetic StaticArkTS IR Builder Helpers ──────────────────────────────────

fn new_static_module() -> Module {
    Module::with_dialect(Dialect::StaticArkTS)
}

fn add_class(
    m: &mut Module,
    descriptor: &str,
    name: &str,
    role: ClassRole,
    modifiers: Modifiers,
) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let d_sym = m.sym.intern(descriptor);
    let n_sym = m.sym.intern(name);
    let mut cls = ClassData::new(d_sym, n_sym);
    cls.role = role;
    cls.modifiers = modifiers;
    cls.source_lang = SourceLang::ArkTS;
    m.classes.push(cls);
    cid
}

fn add_field(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    ty: Ty,
    modifiers: Modifiers,
    initial_value: Option<erek_ir::ConstId>,
) -> FieldId {
    let fid = FieldId::new(m.classes[cid.index()].fields.len() as u32);
    let n_sym = m.sym.intern(name);
    m.classes[cid.index()].fields.push(FieldData {
        name: n_sym,
        ty,
        modifiers,
        initial_value,
        annotations: Vec::new(),
    });
    fid
}

#[expect(
    clippy::too_many_arguments,
    reason = "synthetic static IR builder helper takes full signature fields"
)]
fn add_static_func(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    role: FuncRole,
    modifiers: Modifiers,
    param_tys: Vec<Ty>,
    return_ty: Ty,
    param_names: &[&str],
) -> (FuncId, Vec<ValueId>) {
    let fid = FuncId::new(m.functions.len() as u32);
    let n_sym = m.sym.intern(name);
    let is_static = modifiers.contains(Modifiers::STATIC);
    let is_external = modifiers.contains(Modifiers::EXTERNAL);
    let mut fd =
        FunctionData::with_dialect_and_modifiers(cid, n_sym, kind, Dialect::StaticArkTS, modifiers);
    fd.role = role;
    fd.is_external = is_external;
    fd.frame_abi = FrameAbi::for_static_arkts(is_static);
    fd.sig = Some(Signature {
        return_ty: Some(return_ty),
        param_tys: param_tys.clone(),
    });
    if !param_names.is_empty() {
        let syms = param_names.iter().map(|s| m.sym.intern(s)).collect();
        fd.debug = Some(DebugData {
            param_names: syms,
            ..DebugData::default()
        });
    }
    let mut param_vids = Vec::with_capacity(param_tys.len());
    for (idx, pty) in param_tys.into_iter().enumerate() {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx as u16),
            ty: pty,
        });
        fd.params.push(vid);
        param_vids.push(vid);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, param_vids)
}

fn add_block(m: &mut Module, f: FuncId) -> BlockId {
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(bid);
    bid
}

fn add_edge(m: &mut Module, from: BlockId, to: BlockId, kind: EdgeKind) {
    m.block_mut(to).unwrap().preds.push(Edge { from, kind });
}

fn add_normal_edge(m: &mut Module, from: BlockId, to: BlockId) {
    add_edge(m, from, to, EdgeKind::Normal);
}

fn add_exc_edge(m: &mut Module, from: BlockId, to: BlockId) {
    add_edge(m, from, to, EdgeKind::Exceptional);
}

fn push_val(m: &mut Module, b: BlockId, ty: Ty, op: Op) -> ValueId {
    assert!(op.has_result(), "{op:?} has no result");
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
    m.block_mut(b).unwrap().insts.push(iid);
    vid
}

fn push_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
    assert!(!op.has_result(), "{op:?} produces a result");
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.block_mut(b).unwrap().insts.push(iid);
    iid
}

fn const_i32(m: &mut Module, b: BlockId, v: i32) -> ValueId {
    let cid = m.consts.intern(Const::Int64(i64::from(v)));
    push_val(m, b, Ty::Static(StaticTy::I32), Op::LoadConst(cid))
}

fn const_f64(m: &mut Module, b: BlockId, v: f64) -> ValueId {
    let cid = m.consts.intern(Const::Number(v.to_bits()));
    push_val(m, b, Ty::Static(StaticTy::F64), Op::LoadConst(cid))
}

fn const_str(m: &mut Module, b: BlockId, cls_str: ClassId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let cid = m.consts.intern(Const::String(sym));
    push_val(
        m,
        b,
        Ty::Static(StaticTy::Reference(cls_str)),
        Op::LoadConst(cid),
    )
}

fn assert_verified(m: &Module) {
    let report = erek_ir::verify_module(m);
    assert!(
        report.errors.is_empty(),
        "IR verification failed: {:?}",
        report.errors
    );
}

// ── 1. Classes, Interfaces, Annotations, Inheritance, `super`, `<cctor>` ─────

#[test]
fn static_arkts_oop_interfaces_inheritance_super_annotations_and_cctor_hoist() {
    let mut m = new_static_module();

    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_obj_ctor, _) = add_static_func(
        &mut m,
        cls_obj,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_obj))],
        Ty::Static(StaticTy::Void),
        &[],
    );

    // External non-stdlib Logger class -> must produce `import { Logger } from "ext/logging";`
    let cls_logger = add_class(
        &mut m,
        "Lext/logging/Logger;",
        "Logger",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_logger_init, _) = add_static_func(
        &mut m,
        cls_logger,
        "init",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_str))],
        Ty::Static(StaticTy::Void),
        &[],
    );

    // Annotation `@Track`
    let cls_track = add_class(
        &mut m,
        "Lext/meta/Track;",
        "Track",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );

    // Interfaces: `Serializable` and `export interface Measurable extends Serializable`
    let cls_serializable = add_class(
        &mut m,
        "Lgeom/Serializable;",
        "Serializable",
        ClassRole::Normal,
        Modifiers::INTERFACE,
    );
    let cls_measurable = add_class(
        &mut m,
        "Lgeom/Measurable;",
        "Measurable",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE,
    );
    m.classes[cls_measurable.index()]
        .interfaces
        .push(cls_serializable);
    let _ = add_static_func(
        &mut m,
        cls_measurable,
        "area",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
        vec![
            Ty::Static(StaticTy::Reference(cls_measurable)),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::F64),
        &["scale"],
    );

    // Abstract base class `Shape`
    let cls_shape = add_class(
        &mut m,
        "Lgeom/Shape;",
        "Shape",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
    );
    m.classes[cls_shape.index()].super_class = Some(cls_obj);
    let fld_shape_id = add_field(
        &mut m,
        cls_shape,
        "id",
        Ty::Static(StaticTy::I32),
        Modifiers::PROTECTED,
        None,
    );
    let (fn_shape_ctor, shape_ctor_p) = add_static_func(
        &mut m,
        cls_shape,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_shape)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &["id"],
    );
    {
        let b = add_block(&mut m, fn_shape_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_obj_ctor,
                args: Box::new([shape_ctor_p[0]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: shape_ctor_p[0],
                class: cls_shape,
                field: fld_shape_id,
                val: shape_ctor_p[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_shape_desc, shape_desc_p) = add_static_func(
        &mut m,
        cls_shape,
        "describe",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_shape))],
        Ty::Static(StaticTy::Reference(cls_str)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_shape_desc);
        let _ = shape_desc_p;
        let s = const_str(&mut m, b, cls_str, "shape");
        push_void(&mut m, b, Op::Return { value: Some(s) });
    }
    let _ = add_static_func(
        &mut m,
        cls_shape,
        "area",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
        vec![
            Ty::Static(StaticTy::Reference(cls_shape)),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::F64),
        &["scale"],
    );
    let _ = add_static_func(
        &mut m,
        cls_shape,
        "syncNative",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::NATIVE,
        vec![Ty::Static(StaticTy::Reference(cls_shape))],
        Ty::Static(StaticTy::Void),
        &[],
    );

    // Derived class `Circle extends Shape implements Measurable`
    let cls_circle = add_class(
        &mut m,
        "Lgeom/Circle;",
        "Circle",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::FINAL,
    );
    m.classes[cls_circle.index()].super_class = Some(cls_shape);
    m.classes[cls_circle.index()]
        .interfaces
        .push(cls_measurable);
    let sym_tag = m.sym.intern("tag");
    let sym_core = m.sym.intern("core");
    let cid_core = m.consts.intern(Const::String(sym_core));
    m.classes[cls_circle.index()].annotations.push(Annotation {
        class: cls_track,
        elements: vec![(sym_tag, AnnValue::Const(cid_core))],
    });

    let fld_def_rad = add_field(
        &mut m,
        cls_circle,
        "defaultRadius",
        Ty::Static(StaticTy::F64),
        Modifiers::PUBLIC | Modifiers::STATIC,
        None,
    );
    let fld_rad = add_field(
        &mut m,
        cls_circle,
        "radius",
        Ty::Static(StaticTy::F64),
        Modifiers::PRIVATE,
        None,
    );
    let cid_px = {
        let s = m.sym.intern("px");
        m.consts.intern(Const::String(s))
    };
    let _fld_unit = add_field(
        &mut m,
        cls_circle,
        "unit",
        Ty::Static(StaticTy::Reference(cls_str)),
        Modifiers::PUBLIC | Modifiers::READONLY,
        Some(cid_px),
    );

    // `<cctor>`: hoists `Circle.defaultRadius = 1.5;` AND keeps `Logger.init("Circle");` in `static { ... }`!
    let (fn_circle_cctor, _) = add_static_func(
        &mut m,
        cls_circle,
        "<cctor>",
        FunctionKind::Function,
        FuncRole::ClassStaticInit,
        Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_circle_cctor);
        let c15 = const_f64(&mut m, b, 1.5);
        push_void(
            &mut m,
            b,
            Op::StoreStaticField {
                class: cls_circle,
                field: fld_def_rad,
                val: c15,
            },
        );
        let cname = const_str(&mut m, b, cls_str, "Circle");
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_logger_init,
                args: Box::new([cname]),
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    // Primary `<ctor>(id: int, radius: double)` calling `super(id)`
    let (fn_circle_ctor, cctor_p) = add_static_func(
        &mut m,
        cls_circle,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_circle)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::Void),
        &["id", "radius"],
    );
    {
        let b = add_block(&mut m, fn_circle_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_shape_ctor,
                args: Box::new([cctor_p[0], cctor_p[1]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: cctor_p[0],
                class: cls_circle,
                field: fld_rad,
                val: cctor_p[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    // Secondary `<ctor>(radius: double)` delegating to `this(0, radius)`
    let (fn_circle_ctor2, cctor2_p) = add_static_func(
        &mut m,
        cls_circle,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_circle)),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::Void),
        &["radius"],
    );
    {
        let b = add_block(&mut m, fn_circle_ctor2);
        let z = const_i32(&mut m, b, 0);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_circle_ctor,
                args: Box::new([cctor2_p[0], z, cctor2_p[1]]),
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    // `area(scale: double): double` & `describe(): string` calling `super.describe()`
    let (fn_circle_area, area_p) = add_static_func(
        &mut m,
        cls_circle,
        "area",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_circle)),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::F64),
        &["scale"],
    );
    {
        let b = add_block(&mut m, fn_circle_area);
        let r = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::LoadField {
                obj: area_p[0],
                class: cls_circle,
                field: fld_rad,
            },
        );
        let sq = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Mul,
                ty: StaticScalarTy::F64,
                lhs: r,
                rhs: r,
            },
        );
        let scaled = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Mul,
                ty: StaticScalarTy::F64,
                lhs: sq,
                rhs: area_p[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(scaled),
            },
        );
    }

    let (fn_circle_desc, cdesc_p) = add_static_func(
        &mut m,
        cls_circle,
        "describe",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_circle))],
        Ty::Static(StaticTy::Reference(cls_str)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_circle_desc);
        let base_s = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_str)),
            Op::CallStatic {
                callee: fn_shape_desc,
                args: Box::new([cdesc_p[0]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(base_s),
            },
        );
    }

    // `*ETSGLOBAL;` constructing `new Circle(1, 2.5)` via `NewObject` + `<ctor>` `CallStatic`.
    let cls_glob = add_class(
        &mut m,
        "Lgeom/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_make, _) = add_static_func(
        &mut m,
        cls_glob,
        "makeCircle",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::F64),
        &[],
    );
    {
        let b = add_block(&mut m, fn_make);
        let raw = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_circle)),
            Op::NewObject { class: cls_circle },
        );
        let id1 = const_i32(&mut m, b, 1);
        let r25 = const_f64(&mut m, b, 2.5);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_circle_ctor,
                args: Box::new([raw, id1, r25]),
            },
        );
        let sc = const_f64(&mut m, b, 3.0);
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::CallVirt {
                callee: fn_circle_area,
                receiver: raw,
                args: Box::new([sc]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains(
            "import { Logger } from \"ext/logging\";\nimport { Track } from \"ext/meta\";"
        ),
        "missing sorted external imports:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export interface Measurable extends Serializable {\n  area(scale: double): double;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains("export abstract class Shape {\n  protected id: int;\n  constructor(id: int) {\n    this.id = id;\n  }"),
        "root class ctor must elide implicit Object.<ctor>(this):\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  abstract area(scale: double): double;\n  native syncNative(): void;"),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains("@Track({ tag: \"core\" })\nexport final class Circle extends Shape implements Measurable {"),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains("  static defaultRadius: double = 1.5;\n  private radius: double;\n  readonly unit: string = \"px\";"),
        "{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  static {\n    Logger.init(\"Circle\");\n  }"),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains("  constructor(id: int, radius: double) {\n    super(id);\n    this.radius = radius;\n  }"),
        "{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  constructor(radius: double) {\n    this(0, radius);\n  }"),
        "{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  describe(): string {\n    return super.describe();\n  }"),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function makeCircle(): double {\n  return new Circle(1, 2.5).area(3.0);\n}"
        ),
        "{}",
        dec.text
    );
}

// ── 2. 3-Way Comparisons, Casts, Non-Null, and Array-Literal Folds ───────────

#[test]
fn static_arkts_three_way_cmp_casts_arrays_and_array_literal_fold() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_box = add_class(
        &mut m,
        "Lutil/Box;",
        "Box",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_val = add_field(
        &mut m,
        cls_box,
        "val",
        Ty::Static(StaticTy::I64),
        Modifiers::PUBLIC,
        None,
    );
    let cls_int_arr = add_class(
        &mut m,
        "[I",
        "[I",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_glob = add_class(
        &mut m,
        "Lutil/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    let (fn_eval, p) = add_static_func(
        &mut m,
        cls_glob,
        "compute",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::I64),
            Ty::Static(StaticTy::I64),
            Ty::Static(StaticTy::Reference(cls_obj)),
        ],
        Ty::Static(StaticTy::I32),
        &["a", "b", "raw"],
    );
    {
        let b0 = add_block(&mut m, fn_eval);
        let b_then = add_block(&mut m, fn_eval);
        let b_else = add_block(&mut m, fn_eval);
        add_edge(&mut m, b0, b_then, EdgeKind::Normal);
        add_edge(&mut m, b0, b_else, EdgeKind::Normal);

        // Paired 3-way `Cmp(a, b) < 0` -> `a < b`!
        let cmp3 = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Cmp,
                ty: StaticScalarTy::I64,
                lhs: p[0],
                rhs: p[1],
            },
        );
        let z0 = const_i32(&mut m, b0, 0);
        let is_lt = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: cmp3,
                rhs: z0,
            },
        );
        push_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: is_lt,
                true_dest: b_then,
                false_dest: b_else,
            },
        );

        // `b_then`: array literal fold `new int[3]` + `arr[0..3] = ...` -> `[10, 20, ((raw! as Box).val as int)]`
        let c3 = const_i32(&mut m, b_then, 3);
        let arr = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Reference(cls_int_arr)),
            Op::NewArray {
                array_class: cls_int_arr,
                len: c3,
            },
        );
        let i0 = const_i32(&mut m, b_then, 0);
        let v10 = const_i32(&mut m, b_then, 10);
        push_void(
            &mut m,
            b_then,
            Op::StoreElem {
                arr,
                idx: i0,
                val: v10,
                elem_ty: StaticElemTy::I32,
            },
        );
        let i1 = const_i32(&mut m, b_then, 1);
        let v20 = const_i32(&mut m, b_then, 20);
        push_void(
            &mut m,
            b_then,
            Op::StoreElem {
                arr,
                idx: i1,
                val: v20,
                elem_ty: StaticElemTy::I32,
            },
        );
        let non_null_raw = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CheckCast {
                val: p[2],
                target: cls_obj,
                non_null: true,
            },
        );
        let as_box = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Reference(cls_box)),
            Op::CheckCast {
                val: non_null_raw,
                target: cls_box,
                non_null: false,
            },
        );
        let box_val = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I64),
            Op::LoadField {
                obj: as_box,
                class: cls_box,
                field: fld_val,
            },
        );
        let as_i32 = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::I32,
                src: box_val,
            },
        );
        let i2 = const_i32(&mut m, b_then, 2);
        push_void(
            &mut m,
            b_then,
            Op::StoreElem {
                arr,
                idx: i2,
                val: as_i32,
                elem_ty: StaticElemTy::I32,
            },
        );
        let len = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::ArrayLen { arr },
        );
        let idx0 = const_i32(&mut m, b_then, 0);
        let elem0 = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::LoadElem {
                arr,
                idx: idx0,
                elem_ty: StaticElemTy::I32,
            },
        );
        let sum = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: elem0,
                rhs: len,
            },
        );
        push_void(&mut m, b_then, Op::Return { value: Some(sum) });

        // `b_else`: standalone 3-way `UCmp(a, b)` -> ternary `a < b ? -1 : a > b ? 1 : 0`
        let standalone_cmp = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::UCmp,
                ty: StaticScalarTy::U64,
                lhs: p[0],
                rhs: p[1],
            },
        );
        let bit_not = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::I32),
            Op::StaticUnary {
                op: StaticUnOp::BitNot,
                ty: StaticScalarTy::I32,
                src: standalone_cmp,
            },
        );
        push_void(
            &mut m,
            b_else,
            Op::Return {
                value: Some(bit_not),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(dec.text.contains("if (a < b) {"), "{}", dec.text);
    assert!(
        dec.text
            .contains("[10, 20, ((raw as Object) as Box).val.toInt()] as FixedArray<int>"),
        "expected folded FixedArray<int> literal with .toInt() & CheckCast `as Object`:\n{}",
        dec.text
    );
    assert!(dec.text.contains(".length"), "{}", dec.text);
    assert!(
        dec.text.contains(
            "(a ^ (-9223372036854775807 - 1)) < (b ^ (-9223372036854775807 - 1)) ? -1 : (a ^ (-9223372036854775807 - 1)) > (b ^ (-9223372036854775807 - 1)) ? 1 : 0"
        ),
        "expected unsigned-honest standalone 3-way UCmp ternary on signed long operands:\n{}",
        dec.text
    );
}

// ── 3. Accessors (`%%get-*` / `%%set-*`) & `%%property-*` Backing Honesty ────

#[test]
fn static_arkts_accessors_get_set_and_backing_field_honesty() {
    let mut m = new_static_module();
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    // 1. `Counter`: has `_count` accessed by `%%get-count` / `%%set-count`, AND
    //    an unused synthetic `%%property-count` that MUST be stripped!
    let cls_counter = add_class(
        &mut m,
        "Lacc/Counter;",
        "Counter",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_real = add_field(
        &mut m,
        cls_counter,
        "_count",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE,
        None,
    );
    let _fld_unused_synth = add_field(
        &mut m,
        cls_counter,
        "%%property-count",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_get_count, gp) = add_static_func(
        &mut m,
        cls_counter,
        "%%get-count",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_counter))],
        Ty::Static(StaticTy::I32),
        &[],
    );
    {
        let b = add_block(&mut m, fn_get_count);
        let v = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: gp[0],
                class: cls_counter,
                field: fld_real,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(v) });
    }
    let (fn_set_count, sp) = add_static_func(
        &mut m,
        cls_counter,
        "%%set-count",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_counter)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &["next"],
    );
    {
        let b = add_block(&mut m, fn_set_count);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: sp[0],
                class: cls_counter,
                field: fld_real,
                val: sp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    // 2. `AutoProp`: `%%get-title` directly loads `%%property-title`, so
    //    `%%property-title` MUST be kept honest as `__property_title: string;`!
    let cls_auto = add_class(
        &mut m,
        "Lacc/AutoProp;",
        "AutoProp",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_backing = add_field(
        &mut m,
        cls_auto,
        "%%property-title",
        Ty::Static(StaticTy::Reference(cls_str)),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_get_title, gtp) = add_static_func(
        &mut m,
        cls_auto,
        "%%get-title",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_auto))],
        Ty::Static(StaticTy::Reference(cls_str)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_get_title);
        let v = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_str)),
            Op::LoadField {
                obj: gtp[0],
                class: cls_auto,
                field: fld_backing,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(v) });
    }

    // Callers using `CallVirt` (`%%get-count` / `%%set-count`) and `EtsLoadByName`/`EtsStoreByName`
    let cls_glob = add_class(
        &mut m,
        "Lacc/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_use, up) = add_static_func(
        &mut m,
        cls_glob,
        "bump",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_counter)),
            Ty::Static(StaticTy::Reference(cls_auto)),
        ],
        Ty::Static(StaticTy::I32),
        &["c", "a"],
    );
    {
        let b = add_block(&mut m, fn_use);
        let cur = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallVirt {
                callee: fn_get_count,
                receiver: up[0],
                args: Box::new([]),
            },
        );
        let one = const_i32(&mut m, b, 1);
        let inc = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: cur,
                rhs: one,
            },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallVirt {
                callee: fn_set_count,
                receiver: up[0],
                args: Box::new([inc]),
            },
        );
        let sym_prop_title = m.sym.intern("%%property-title");
        let hi = const_str(&mut m, b, cls_str, "ready");
        push_void(
            &mut m,
            b,
            Op::EtsStoreByName {
                obj: up[1],
                field: sym_prop_title,
                val: hi,
            },
        );
        let after = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallVirt {
                callee: fn_get_count,
                receiver: up[0],
                args: Box::new([]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(after) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("__property_count"),
        "unused paired %%property-count must be stripped:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("  private _count: int;\n  get count(): int {\n    return this._count;\n  }\n  set count(next: int) {\n    this._count = next;\n  }"),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains("  private __property_title: string;\n  get title(): string {\n    return this.__property_title;\n  }"),
        "directly accessed %%property-title must remain declared honestly:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  c.count = c.count + 1;\n  a.title = \"ready\";\n  return c.count;"),
        "{}",
        dec.text
    );
}

// ── 4. Typed `try / catch (e: ErrorType) / catch (e)` ────────────────────────

#[test]
fn static_arkts_typed_try_catch_multiple_handlers_and_catch_all() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_io_err = add_class(
        &mut m,
        "Lerr/IoFailure;",
        "IoFailure",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_code = add_field(
        &mut m,
        cls_io_err,
        "code",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_parse_err = add_class(
        &mut m,
        "Lerr/ParseFailure;",
        "ParseFailure",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let cls_glob = add_class(
        &mut m,
        "Lerr/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_risky, _) = add_static_func(
        &mut m,
        cls_glob,
        "riskyOp",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );

    let (fn_handle, _) = add_static_func(
        &mut m,
        cls_glob,
        "runProtected",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    {
        let b_try = add_block(&mut m, fn_handle);
        let h_io = add_block(&mut m, fn_handle);
        let h_parse = add_block(&mut m, fn_handle);
        let h_all = add_block(&mut m, fn_handle);

        add_edge(&mut m, b_try, h_io, EdgeKind::Exceptional);
        add_edge(&mut m, b_try, h_parse, EdgeKind::Exceptional);
        add_edge(&mut m, b_try, h_all, EdgeKind::Exceptional);

        let r = push_val(
            &mut m,
            b_try,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_risky,
                args: Box::new([]),
            },
        );
        push_void(&mut m, b_try, Op::Return { value: Some(r) });

        let exc_io = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_io),
            ty: Ty::Static(StaticTy::Reference(cls_io_err)),
        });
        let io_code = push_val(
            &mut m,
            h_io,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: exc_io,
                class: cls_io_err,
                field: fld_code,
            },
        );
        push_void(
            &mut m,
            h_io,
            Op::Return {
                value: Some(io_code),
            },
        );

        let exc_parse = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_parse),
            ty: Ty::Static(StaticTy::Reference(cls_parse_err)),
        });
        let c_neg1 = const_i32(&mut m, h_parse, -1);
        push_void(
            &mut m,
            h_parse,
            Op::Return {
                value: Some(c_neg1),
            },
        );

        let exc_all = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_all),
            ty: Ty::Static(StaticTy::Reference(cls_obj)),
        });
        let c_neg2 = const_i32(&mut m, h_all, -2);
        push_void(
            &mut m,
            h_all,
            Op::Return {
                value: Some(c_neg2),
            },
        );

        m.func_mut(fn_handle).unwrap().try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![
                Catch {
                    type_class: Some(cls_io_err),
                    handler: h_io,
                    exception: exc_io,
                },
                Catch {
                    type_class: Some(cls_parse_err),
                    handler: h_parse,
                    exception: exc_parse,
                },
                Catch {
                    type_class: Some(cls_obj),
                    handler: h_all,
                    exception: exc_all,
                },
            ],
        });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert_eq!(dec.stats.structure.multi_catch, 0, "{}", dec.text);
    assert!(
        !dec.text.contains("no JS surface"),
        "StaticArkTS must never emit dynamic JS multi-catch merge comments:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "  try {\n    return riskyOp();\n  } catch (e) {\n    if (e instanceof IoFailure) {\n      return e.code;\n    } else if (e instanceof ParseFailure) {\n      return -1;\n    } else {\n      return -2;\n    }\n  }"
        ),
        "expected untyped catch (e) with instanceof chaining + catch-all:\n{}",
        dec.text
    );
}

// ── 5. `ets2panda` Closure-Class Fold (Direct & Delegated `lambda_invoke`) ───

#[test]
fn static_arkts_closure_class_fold_direct_and_delegated_lambda_invoke() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_obj_ctor, _) = add_static_func(
        &mut m,
        cls_obj,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_obj))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    let cls_fn_iface = add_class(
        &mut m,
        "Lstd/core/Function1;",
        "Function1",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::EXTERNAL,
    );

    let cls_glob = add_class(
        &mut m,
        "Llam/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    // Pattern A: Direct instance `$_invoke` on `LambdaObject-scale`
    let cls_lam_a = add_class(
        &mut m,
        "Llam/LambdaObject-scale;",
        "LambdaObject-scale",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_lam_a.index()].super_class = Some(cls_obj);
    m.classes[cls_lam_a.index()].interfaces.push(cls_fn_iface);
    let fld_factor = add_field(
        &mut m,
        cls_lam_a,
        "factor",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let fld_bias = add_field(
        &mut m,
        cls_lam_a,
        "bias",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_lam_a_ctor, lap) = add_static_func(
        &mut m,
        cls_lam_a,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_a)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_lam_a_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_obj_ctor,
                args: Box::new([lap[0]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: lap[0],
                class: cls_lam_a,
                field: fld_factor,
                val: lap[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: lap[0],
                class: cls_lam_a,
                field: fld_bias,
                val: lap[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_lam_a_invoke, lai) = add_static_func(
        &mut m,
        cls_lam_a,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_a)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_lam_a_invoke);
        let fval = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: lai[0],
                class: cls_lam_a,
                field: fld_factor,
            },
        );
        let bval = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: lai[0],
                class: cls_lam_a,
                field: fld_bias,
            },
        );
        let prod = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Mul,
                ty: StaticScalarTy::I32,
                lhs: lai[1],
                rhs: fval,
            },
        );
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: prod,
                rhs: bval,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    // Pattern B: Delegated static `ETSGLOBAL.lambda_invoke$0(capStep: int, n: int): int`
    let (fn_helper_b, hbp) = add_static_func(
        &mut m,
        cls_glob,
        "lambda_invoke$0",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PRIVATE | Modifiers::STATIC | Modifiers::SYNTHETIC,
        vec![Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["capStep", "n"],
    );
    {
        let b = add_block(&mut m, fn_helper_b);
        let sum = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: hbp[1],
                rhs: hbp[0],
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(sum) });
    }
    let cls_lam_b = add_class(
        &mut m,
        "Llam/%%lambda-lambda_invoke-0;",
        "%%lambda-lambda_invoke-0",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_lam_b.index()].super_class = Some(cls_obj);
    m.classes[cls_lam_b.index()].interfaces.push(cls_fn_iface);
    let fld_step = add_field(
        &mut m,
        cls_lam_b,
        "cap0",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_lam_b_ctor, lbp) = add_static_func(
        &mut m,
        cls_lam_b,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_b)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_lam_b_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: lbp[0],
                class: cls_lam_b,
                field: fld_step,
                val: lbp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_lam_b_invoke, lbi) = add_static_func(
        &mut m,
        cls_lam_b,
        "invoke1",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_b)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["n"],
    );
    {
        let b = add_block(&mut m, fn_lam_b_invoke);
        let c0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: lbi[0],
                class: cls_lam_b,
                field: fld_step,
            },
        );
        let r = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_helper_b,
                args: Box::new([c0, lbi[1]]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(r) });
    }

    let (fn_apply, _) = add_static_func(
        &mut m,
        cls_glob,
        "applyFn",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_fn_iface)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &[],
    );

    let (fn_driver, dp) = add_static_func(
        &mut m,
        cls_glob,
        "runLambdas",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["k", "offset"],
    );
    {
        let b = add_block(&mut m, fn_driver);
        // 1. Construct `LambdaObject-scale(k, offset)` and call `$_invoke(7)` on it!
        let la = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_a)),
            Op::NewObject { class: cls_lam_a },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_a_ctor,
                args: Box::new([la, dp[0], dp[1]]),
            },
        );
        let c7 = const_i32(&mut m, b, 7);
        let r1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallVirt {
                callee: fn_lam_a_invoke,
                receiver: la,
                args: Box::new([c7]),
            },
        );

        // 2. Construct `%%lambda-lambda_invoke-0(k)` and pass directly to `applyFn(..., r1)`!
        let lb = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_b)),
            Op::NewObject { class: cls_lam_b },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_b_ctor,
                args: Box::new([lb, dp[0]]),
            },
        );
        let lb_cast = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn_iface)),
            Op::CheckCast {
                val: lb,
                target: cls_fn_iface,
                non_null: false,
            },
        );
        let r2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_apply,
                args: Box::new([lb_cast, r1]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(r2) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("class LambdaObject"),
        "folded LambdaObject class must be suppressed:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("lambda_invoke"),
        "folded delegated lambda_invoke helper must be suppressed:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("(x: int): int => {\n    return x * k + offset;\n  }"),
        "expected inline typed arrow with `this.<cap>` capture substitution:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("applyFn((n: int): int => {\n    return n + k;\n  }"),
        "expected inline delegated arrow with leading captured param stripped & substituted:\n{}",
        dec.text
    );
}

// ── 6. Stackless Coroutine `ets.async.*` -> `async` / `await` Fold ───────────

#[test]
fn static_arkts_stackless_coroutine_async_await_resolve_reject_fold() {
    let mut m = new_static_module();
    let cls_promise = add_class(
        &mut m,
        "Lstd/core/Promise;",
        "Promise",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_err = add_class(
        &mut m,
        "Lstd/core/Error;",
        "Error",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_err_ctor, _) = add_static_func(
        &mut m,
        cls_err,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_err))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    let cls_async_ann = add_class(
        &mut m,
        "Larkruntime/annotation/Async;",
        "Async",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let cls_glob = add_class(
        &mut m,
        "Lcoro/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    // 1. Value-returning `async function fetchScore(p: Promise): Promise<int>`
    let (fn_fetch, fp) = add_static_func(
        &mut m,
        cls_glob,
        "fetchScore",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::Reference(cls_promise))],
        Ty::Static(StaticTy::Reference(cls_promise)),
        &["task"],
    );
    m.func_mut(fn_fetch).unwrap().annotations.push(Annotation {
        class: cls_async_ann,
        elements: Vec::new(),
    });
    {
        let b0 = add_block(&mut m, fn_fetch);
        let b_ok = add_block(&mut m, fn_fetch);
        let b_bad = add_block(&mut m, fn_fetch);
        add_edge(&mut m, b0, b_ok, EdgeKind::Normal);
        add_edge(&mut m, b0, b_bad, EdgeKind::Normal);

        push_void(
            &mut m,
            b0,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Dispatch,
                arg: None,
            },
        );
        let aw = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Await,
                arg: Some(fp[0]),
            },
        );
        let unpacked = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Unpack,
                arg: Some(aw),
            },
        );
        let z0 = const_i32(&mut m, b0, 0);
        let pos = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ge,
                ty: StaticCmpTy::I32,
                lhs: unpacked,
                rhs: z0,
            },
        );
        push_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: pos,
                true_dest: b_ok,
                false_dest: b_bad,
            },
        );

        let resolved = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Resolve,
                arg: Some(unpacked),
            },
        );
        push_void(
            &mut m,
            b_ok,
            Op::Return {
                value: Some(resolved),
            },
        );

        let err_obj = push_val(
            &mut m,
            b_bad,
            Ty::Static(StaticTy::Reference(cls_err)),
            Op::NewObject { class: cls_err },
        );
        let _ = push_val(
            &mut m,
            b_bad,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_err_ctor,
                args: Box::new([err_obj]),
            },
        );
        let rejected = push_val(
            &mut m,
            b_bad,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Reject,
                arg: Some(err_obj),
            },
        );
        push_void(
            &mut m,
            b_bad,
            Op::Return {
                value: Some(rejected),
            },
        );
    }

    // 2. Void-returning `async function ping(p: Promise): Promise<void>` resolving `EtsNullValue`
    let (fn_ping, pp) = add_static_func(
        &mut m,
        cls_glob,
        "ping",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::STATIC,
        vec![Ty::Static(StaticTy::Reference(cls_promise))],
        Ty::Static(StaticTy::Reference(cls_promise)),
        &["p"],
    );
    m.func_mut(fn_ping).unwrap().annotations.push(Annotation {
        class: cls_async_ann,
        elements: Vec::new(),
    });
    {
        let b = add_block(&mut m, fn_ping);
        push_void(
            &mut m,
            b,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Dispatch,
                arg: None,
            },
        );
        let aw = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Await,
                arg: Some(pp[0]),
            },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Unpack,
                arg: Some(aw),
            },
        );
        let nv = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsNullValue,
        );
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_promise)),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Resolve,
                arg: Some(nv),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    assert_verified(&m);
    let opts = EmitOptions {
        suppress_elided_comments: true,
        ..EmitOptions::default()
    };
    let dec = decompile_module(&m, &opts);
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("@Async"),
        "internal Larkruntime/annotation/Async; marker must fold into `async` keyword:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("export async function fetchScore(task: Promise<Any>): Promise<int> {"),
        "{}",
        dec.text
    );
    assert!(dec.text.contains("await task"), "{}", dec.text);
    assert!(dec.text.contains("return "), "{}", dec.text);
    assert!(dec.text.contains("throw new Error();"), "{}", dec.text);
    assert!(
        dec.text.contains(
            "async function ping(p: Promise<Any>): Promise<void> {\n  await p;\n  return;\n}"
        ),
        "{}",
        dec.text
    );
}

// ── 7. `DecompileExtension` Static Class Hooks (`#68` §3.3) ──────────────────

#[derive(Debug)]
struct MockWidgetExtension {
    suppressed_helper: ClassId,
    widget_class: ClassId,
}

impl DecompileExtension for MockWidgetExtension {
    fn suppress_static_class(&self, _module: &Module, class_id: ClassId) -> bool {
        class_id == self.suppressed_helper
    }

    fn try_emit_static_class(
        &self,
        em: &mut Emitter<'_>,
        class_id: ClassId,
        out: &mut String,
    ) -> bool {
        if class_id != self.widget_class {
            return false;
        }
        let cls = em.module().class(class_id).unwrap().clone();
        let name = em.format_static_class_ty(class_id);
        out.push_str(&format!("@Widget\nstruct {name} {{\n"));
        for fld in &cls.fields {
            let fname = erek_decompile::sugar::sym_str(em.module(), fld.name);
            let fty = em.format_static_ty(&fld.ty);
            out.push_str(&format!("  {fname}: {fty};\n"));
        }
        for &fid in &cls.methods {
            let fd = em.module().func(fid).unwrap();
            let mname = erek_decompile::sugar::sym_str(em.module(), fd.name);
            if mname == "render" {
                out.push_str("  render() {\n");
                em.emit_static_method_body(fid, 2, out);
                out.push_str("  }\n");
            }
        }
        out.push_str("}\n");
        true
    }
}

#[test]
fn static_arkts_extension_hooks_suppress_and_try_emit_static_class() {
    let mut m = new_static_module();
    let cls_helper = add_class(
        &mut m,
        "Lui/SyntheticCarrier;",
        "SyntheticCarrier",
        ClassRole::Normal,
        Modifiers::SYNTHETIC,
    );
    let _ = add_field(
        &mut m,
        cls_helper,
        "slot",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );

    let cls_widget = add_class(
        &mut m,
        "Lui/CounterCard;",
        "CounterCard",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_step = add_field(
        &mut m,
        cls_widget,
        "step",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let (fn_render, rp) = add_static_func(
        &mut m,
        cls_widget,
        "render",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_widget))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_render);
        let cur = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: rp[0],
                class: cls_widget,
                field: fld_step,
            },
        );
        let one = const_i32(&mut m, b, 1);
        let nxt = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: cur,
                rhs: one,
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: rp[0],
                class: cls_widget,
                field: fld_step,
                val: nxt,
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    assert_verified(&m);
    let opts = EmitOptions {
        extension: Some(Arc::new(MockWidgetExtension {
            suppressed_helper: cls_helper,
            widget_class: cls_widget,
        })),
        ..EmitOptions::default()
    };
    let dec = decompile_module(&m, &opts);
    assert!(!dec.text.contains("SyntheticCarrier"), "{}", dec.text);
    assert!(
        dec.text.contains("@Widget\nstruct CounterCard {\n  step: int;\n  render() {\n    this.step = this.step + 1;\n  }\n}"),
        "{}",
        dec.text
    );
}

// ── 8. `--split-modules` `.ets` Package Grouping & Relative Imports ──────────

#[test]
fn static_arkts_split_modules_ets_packages_and_cross_package_imports() {
    let mut m = new_static_module();
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_ext_client = add_class(
        &mut m,
        "Lnet/http/Client;",
        "Client",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    // Package 1: `app/models` -> `app/models.ets` (`Lapp/models/Account;` + `Lapp/models/ETSGLOBAL;`)
    let cls_account = add_class(
        &mut m,
        "Lapp/models/Account;",
        "Account",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let _ = add_field(
        &mut m,
        cls_account,
        "id",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let (fn_acc_ctor, ap) = add_static_func(
        &mut m,
        cls_account,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_account)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &["id"],
    );
    {
        let b = add_block(&mut m, fn_acc_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: ap[0],
                class: cls_account,
                field: FieldId::new(0),
                val: ap[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    let cls_models_glob = add_class(
        &mut m,
        "Lapp/models/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let cid_guest = {
        let s = m.sym.intern("guest");
        m.consts.intern(Const::String(s))
    };
    let fld_def_role = add_field(
        &mut m,
        cls_models_glob,
        "defaultRole",
        Ty::Static(StaticTy::Reference(cls_str)),
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::READONLY,
        Some(cid_guest),
    );

    // Package 2: `app/services` -> `app/services.ets` referencing `Account`, `defaultRole`, and external `Client`
    let cls_svc = add_class(
        &mut m,
        "Lapp/services/AccountService;",
        "AccountService",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let _ = add_field(
        &mut m,
        cls_svc,
        "client",
        Ty::Static(StaticTy::Reference(cls_ext_client)),
        Modifiers::PRIVATE,
        None,
    );
    let (fn_create, _) = add_static_func(
        &mut m,
        cls_svc,
        "createDefault",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::Reference(cls_account)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_create);
        let _role = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_str)),
            Op::LoadStaticField {
                class: cls_models_glob,
                field: fld_def_role,
            },
        );
        let obj = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_account)),
            Op::NewObject { class: cls_account },
        );
        let c1 = const_i32(&mut m, b, 1);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_acc_ctor,
                args: Box::new([obj, c1]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(obj) });
    }

    // Package 3: nested `app/services/auth` -> `app/services/auth.ets` importing `../../models`
    let cls_auth = add_class(
        &mut m,
        "Lapp/services/auth/AuthGuard;",
        "AuthGuard",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let _ = add_field(
        &mut m,
        cls_auth,
        "owner",
        Ty::Static(StaticTy::Reference(cls_account)),
        Modifiers::PUBLIC,
        None,
    );

    // Root `LETSGLOBAL;` -> `index.ets`
    let cls_root_glob = add_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_main, _) = add_static_func(
        &mut m,
        cls_root_glob,
        "main",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::Reference(cls_account)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_main);
        let acc = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_account)),
            Op::CallStatic {
                callee: fn_create,
                args: Box::new([]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(acc) });
    }

    assert_verified(&m);
    let split1 = decompile_module_split(&m, &EmitOptions::default());
    let split2 = decompile_module_split(&m, &EmitOptions::default());
    assert_eq!(split1.files, split2.files);
    assert_eq!(split1.stats, split2.stats);

    let paths: Vec<&str> = split1.files.iter().map(|f| f.rel_path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "app/models.ets",
            "app/services.ets",
            "app/services/auth.ets",
            "index.ets"
        ]
    );

    let models_file = &split1.files[0];
    assert!(
        models_file.text.contains("export class Account {"),
        "{}",
        models_file.text
    );
    assert!(
        models_file
            .text
            .contains("export const defaultRole: string = \"guest\";"),
        "{}",
        models_file.text
    );

    let svc_file = &split1.files[1];
    assert!(
        svc_file
            .text
            .contains("import { Account, defaultRole } from \"./models\";"),
        "expected sibling-package relative import in app/services.ets:\n{}",
        svc_file.text
    );
    assert!(
        svc_file
            .text
            .contains("import { Client } from \"net/http\";"),
        "expected external import in app/services.ets:\n{}",
        svc_file.text
    );
    assert!(
        svc_file.text.contains("return new Account(1);"),
        "{}",
        svc_file.text
    );

    let auth_file = &split1.files[2];
    assert!(
        auth_file
            .text
            .contains("import { Account } from \"../models\";"),
        "expected parent-package relative import in app/services/auth.ets:\n{}",
        auth_file.text
    );

    let root_file = &split1.files[3];
    assert!(
        root_file
            .text
            .contains("import { Account } from \"./app/models\";\nimport { AccountService } from \"./app/services\";"),
        "{}",
        root_file.text
    );
    assert!(
        root_file.text.contains(
            "export function main(): Account {\n  return AccountService.createDefault();\n}"
        ),
        "{}",
        root_file.text
    );
}

// ── 9. `256 KiB`-Stack Safety on Deep Static Expressions & Control Flow ──────

#[test]
fn static_arkts_256k_stack_deep_expressions_control_flow_and_phis() {
    let mut m = new_static_module();
    let cls_glob = add_class(
        &mut m,
        "Ldeep/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    // Function 1: 2,500-deep `StaticBinary` + `StaticCast` + `StaticUnary` single-block expression tree
    let (fn_expr, ep) = add_static_func(
        &mut m,
        cls_glob,
        "deepStaticExpr",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["seed"],
    );
    {
        let b = add_block(&mut m, fn_expr);
        let mut acc = ep[0];
        for step in 0..2_500i32 {
            let k = const_i32(&mut m, b, (step % 7) + 1);
            let sum = push_val(
                &mut m,
                b,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: if step % 2 == 0 {
                        StaticBinOp::Add
                    } else {
                        StaticBinOp::BitXor
                    },
                    ty: StaticScalarTy::I32,
                    lhs: acc,
                    rhs: k,
                },
            );
            if step % 5 == 0 {
                let wide = push_val(
                    &mut m,
                    b,
                    Ty::Static(StaticTy::I64),
                    Op::StaticCast {
                        from: StaticScalarTy::I32,
                        to: StaticScalarTy::I64,
                        src: sum,
                    },
                );
                acc = push_val(
                    &mut m,
                    b,
                    Ty::Static(StaticTy::I32),
                    Op::StaticCast {
                        from: StaticScalarTy::I64,
                        to: StaticScalarTy::I32,
                        src: wide,
                    },
                );
            } else {
                acc = sum;
            }
        }
        push_void(&mut m, b, Op::Return { value: Some(acc) });
    }

    // Function 2: 500-deep nested `if / else` + `Phi` chain (verifies zero stack overflow
    // AND typed `let ...: int; /* phi */` with ZERO `var` keywords!).
    let (fn_cfg, cp) = add_static_func(
        &mut m,
        cls_glob,
        "deepStaticCfg",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["x"],
    );
    {
        let mut cur_b = add_block(&mut m, fn_cfg);
        let mut cur_v = cp[0];
        for i in 0..200i32 {
            let b_t = add_block(&mut m, fn_cfg);
            let b_f = add_block(&mut m, fn_cfg);
            let b_join = add_block(&mut m, fn_cfg);
            add_edge(&mut m, cur_b, b_t, EdgeKind::Normal);
            add_edge(&mut m, cur_b, b_f, EdgeKind::Normal);
            add_edge(&mut m, b_t, b_join, EdgeKind::Normal);
            add_edge(&mut m, b_f, b_join, EdgeKind::Normal);

            let c_lim = const_i32(&mut m, cur_b, i);
            let cond = push_val(
                &mut m,
                cur_b,
                Ty::Static(StaticTy::U1),
                Op::StaticCompare {
                    op: StaticCmpOp::Gt,
                    ty: StaticCmpTy::I32,
                    lhs: cur_v,
                    rhs: c_lim,
                },
            );
            push_void(
                &mut m,
                cur_b,
                Op::CondBranch {
                    cond,
                    true_dest: b_t,
                    false_dest: b_f,
                },
            );

            let c1 = const_i32(&mut m, b_t, 1);
            let vt = push_val(
                &mut m,
                b_t,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: cur_v,
                    rhs: c1,
                },
            );
            push_void(&mut m, b_t, Op::Branch { dest: b_join });

            let c2 = const_i32(&mut m, b_f, 2);
            let vf = push_val(
                &mut m,
                b_f,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: StaticBinOp::Sub,
                    ty: StaticScalarTy::I32,
                    lhs: cur_v,
                    rhs: c2,
                },
            );
            push_void(&mut m, b_f, Op::Branch { dest: b_join });

            cur_v = push_val(
                &mut m,
                b_join,
                Ty::Static(StaticTy::I32),
                Op::Phi {
                    entries: vec![PhiInput::normal(b_t, vt), PhiInput::normal(b_f, vf)],
                },
            );
            cur_b = b_join;
        }
        push_void(&mut m, cur_b, Op::Return { value: Some(cur_v) });
    }

    assert_verified(&m);

    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("static-arkts-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let dec = decompile_module(&m, &EmitOptions::default());
                assert!(dec.stats.fallback_comments.is_empty());
                assert!(
                    dec.text
                        .contains("export function deepStaticExpr(seed: int): int")
                );
                assert!(
                    dec.text
                        .contains("export function deepStaticCfg(x: int): int")
                );
                assert!(
                    !dec.text.contains("\n  var "),
                    "ArkTS 1.2 emission must never emit `var` declarations:\n{}",
                    &dec.text[..dec.text.len().min(1000)]
                );
            })
            .expect("spawn 256k thread");
        handle
            .join()
            .expect("256 KiB stack thread must not overflow");
    });
}

// ── 10. IEEE-754 `FCmpg` / `FCmpl` `NaN` Exactness & `UCmp` Unsigned Honesty ─

#[test]
fn static_arkts_ieee754_fcmpg_fcmpl_nan_exact_and_ucmp_unsigned_honesty() {
    let mut m = new_static_module();
    let cls_glob = add_class(
        &mut m,
        "Lfp/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    let cmp_ops = [
        ("eq", StaticCmpOp::Eq),
        ("ne", StaticCmpOp::Ne),
        ("lt", StaticCmpOp::Lt),
        ("le", StaticCmpOp::Le),
        ("gt", StaticCmpOp::Gt),
        ("ge", StaticCmpOp::Ge),
    ];

    // All 6 `StaticCmpOp`s on `FCmpg` (`NaN -> +1`) in un-negated return position:
    for (suffix, cop) in cmp_ops {
        let (fid, p) = add_static_func(
            &mut m,
            cls_glob,
            &format!("fcmpg_{suffix}"),
            FunctionKind::Function,
            FuncRole::Normal,
            Modifiers::PUBLIC | Modifiers::STATIC,
            vec![Ty::Static(StaticTy::F64), Ty::Static(StaticTy::F64)],
            Ty::Static(StaticTy::U1),
            &["a", "b"],
        );
        let b = add_block(&mut m, fid);
        let c3 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::FCmpg,
                ty: StaticScalarTy::F64,
                lhs: p[0],
                rhs: p[1],
            },
        );
        let z = const_i32(&mut m, b, 0);
        let cmp = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: cop,
                ty: StaticCmpTy::I32,
                lhs: c3,
                rhs: z,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(cmp) });
    }

    // All 6 `StaticCmpOp`s on `FCmpl` (`NaN -> -1`) in un-negated return position:
    for (suffix, cop) in cmp_ops {
        let (fid, p) = add_static_func(
            &mut m,
            cls_glob,
            &format!("fcmpl_{suffix}"),
            FunctionKind::Function,
            FuncRole::Normal,
            Modifiers::PUBLIC | Modifiers::STATIC,
            vec![Ty::Static(StaticTy::F64), Ty::Static(StaticTy::F64)],
            Ty::Static(StaticTy::U1),
            &["a", "b"],
        );
        let b = add_block(&mut m, fid);
        let c3 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::FCmpl,
                ty: StaticScalarTy::F64,
                lhs: p[0],
                rhs: p[1],
            },
        );
        let z = const_i32(&mut m, b, 0);
        let cmp = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: cop,
                ty: StaticCmpTy::I32,
                lhs: c3,
                rhs: z,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(cmp) });
    }

    // Negated `if`-branch idiom (`ets2panda` lowers `if (a < b) return 1; else return 2;`
    // as `fcmpg a, b; jgez ELSE` -> `CondBranch(fcmpg >= 0, b_else, b_then)`):
    // Stage A recovers `!(a < b)`, Stage B negates for `then` to `!(!(a < b))`,
    // and `!!` cancellation produces `if (a < b)`!
    let (fn_branch, bp) = add_static_func(
        &mut m,
        cls_glob,
        "floatIfAndStandalone",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::F64), Ty::Static(StaticTy::F64)],
        Ty::Static(StaticTy::I32),
        &["a", "b"],
    );
    {
        let b_entry = add_block(&mut m, fn_branch);
        let b_guard = add_block(&mut m, fn_branch);
        let b_after_guard = add_block(&mut m, fn_branch);
        let b_then = add_block(&mut m, fn_branch);
        let b_else = add_block(&mut m, fn_branch);
        add_normal_edge(&mut m, b_entry, b_after_guard);
        add_normal_edge(&mut m, b_entry, b_guard);
        add_normal_edge(&mut m, b_after_guard, b_else);
        add_normal_edge(&mut m, b_after_guard, b_then);

        // 1-armed `if (a > b) return 9;` compiled via `fcmpl a, b; jlez AFTER`:
        // Stage A recovers `!(a > b)`, Stage B negates for the 1-arm `then` to
        // `!(!(a > b))`, and `!!` cancellation produces `if (a > b) { return 9; }`!
        let cmpl = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::FCmpl,
                ty: StaticScalarTy::F64,
                lhs: bp[0],
                rhs: bp[1],
            },
        );
        let z_g = const_i32(&mut m, b_entry, 0);
        let jlez = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Le,
                ty: StaticCmpTy::I32,
                lhs: cmpl,
                rhs: z_g,
            },
        );
        push_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: jlez,
                true_dest: b_after_guard,
                false_dest: b_guard,
            },
        );
        let c9 = const_i32(&mut m, b_guard, 9);
        push_void(&mut m, b_guard, Op::Return { value: Some(c9) });

        // 2-armed `if (a < b) return 1; else return standalone_fcmpg(a, b);`
        let c3 = push_val(
            &mut m,
            b_after_guard,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::FCmpg,
                ty: StaticScalarTy::F64,
                lhs: bp[0],
                rhs: bp[1],
            },
        );
        let z = const_i32(&mut m, b_after_guard, 0);
        let jgez = push_val(
            &mut m,
            b_after_guard,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ge,
                ty: StaticCmpTy::I32,
                lhs: c3,
                rhs: z,
            },
        );
        push_void(
            &mut m,
            b_after_guard,
            Op::CondBranch {
                cond: jgez,
                true_dest: b_else,
                false_dest: b_then,
            },
        );

        let c1 = const_i32(&mut m, b_then, 1);
        push_void(&mut m, b_then, Op::Return { value: Some(c1) });

        // Standalone `FCmpg` in `else` arm (`NaN -> +1`):
        let raw_fcmpg = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::FCmpg,
                ty: StaticScalarTy::F64,
                lhs: bp[0],
                rhs: bp[1],
            },
        );
        push_void(
            &mut m,
            b_else,
            Op::Return {
                value: Some(raw_fcmpg),
            },
        );
    }

    // `UCmp` unsigned 3-way comparison honesty on signed `int` vs unsigned `uint`:
    let (fn_ucmp, up) = add_static_func(
        &mut m,
        cls_glob,
        "unsignedCmpCheck",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::U32),
            Ty::Static(StaticTy::U32),
        ],
        Ty::Static(StaticTy::U1),
        &["sx", "sy", "ux", "uy"],
    );
    {
        let b_entry = add_block(&mut m, fn_ucmp);
        let b_then = add_block(&mut m, fn_ucmp);
        let b_else = add_block(&mut m, fn_ucmp);
        add_normal_edge(&mut m, b_entry, b_then);
        add_normal_edge(&mut m, b_entry, b_else);

        let uc_signed = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::UCmp,
                ty: StaticScalarTy::U32,
                lhs: up[0],
                rhs: up[1],
            },
        );
        let z0 = const_i32(&mut m, b_entry, 0);
        let cond_s = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: uc_signed,
                rhs: z0,
            },
        );
        push_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: cond_s,
                true_dest: b_then,
                false_dest: b_else,
            },
        );

        // Already-unsigned `uint` operands need zero casts!
        let uc_unsigned = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::UCmp,
                ty: StaticScalarTy::U32,
                lhs: up[2],
                rhs: up[3],
            },
        );
        let z1 = const_i32(&mut m, b_then, 0);
        let res_u = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: uc_unsigned,
                rhs: z1,
            },
        );
        push_void(&mut m, b_then, Op::Return { value: Some(res_u) });

        // Equality on `UCmp` is sign-independent (`sx == sy`).
        let uc_eq = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::UCmp,
                ty: StaticScalarTy::U32,
                lhs: up[0],
                rhs: up[1],
            },
        );
        let z2 = const_i32(&mut m, b_else, 0);
        let res_eq = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::I32,
                lhs: uc_eq,
                rhs: z2,
            },
        );
        push_void(
            &mut m,
            b_else,
            Op::Return {
                value: Some(res_eq),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);

    // Verify all 6 `FCmpg` (`NaN -> +1`) outputs:
    assert!(
        dec.text.contains(
            "export function fcmpg_eq(a: double, b: double): boolean {\n  return a == b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpg_ne(a: double, b: double): boolean {\n  return a != b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpg_lt(a: double, b: double): boolean {\n  return a < b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpg_le(a: double, b: double): boolean {\n  return a <= b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpg_gt(a: double, b: double): boolean {\n  return !(a <= b);\n}"
        ),
        "FCmpg > 0 must emit NaN-preserving `!(a <= b)`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpg_ge(a: double, b: double): boolean {\n  return !(a < b);\n}"
        ),
        "FCmpg >= 0 must emit NaN-preserving `!(a < b)`:\n{}",
        dec.text
    );

    // Verify all 6 `FCmpl` (`NaN -> -1`) outputs:
    assert!(
        dec.text.contains(
            "export function fcmpl_eq(a: double, b: double): boolean {\n  return a == b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpl_ne(a: double, b: double): boolean {\n  return a != b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpl_gt(a: double, b: double): boolean {\n  return a > b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpl_ge(a: double, b: double): boolean {\n  return a >= b;\n}"
        ),
        "{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpl_lt(a: double, b: double): boolean {\n  return !(a >= b);\n}"
        ),
        "FCmpl < 0 must emit NaN-preserving `!(a >= b)`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function fcmpl_le(a: double, b: double): boolean {\n  return !(a > b);\n}"
        ),
        "FCmpl <= 0 must emit NaN-preserving `!(a > b)`:\n{}",
        dec.text
    );

    // 1-arm `fcmpl <= 0` simplifies via `!!` cancellation to `if (a > b)`,
    // 2-arm `fcmpg >= 0` swaps cleanly to `if (a < b)`, and standalone `FCmpg`
    // emits NaN-exact `a < b ? -1 : a == b ? 0 : 1`:
    assert!(
        dec.text.contains("  if (a > b) {\n    return 9;\n  } else {\n    if (a < b) {\n      return 1;\n    } else {\n      return a < b ? -1 : a == b ? 0 : 1;\n    }\n  }"),
        "expected clean `if (a > b)` + `if (a < b)` and NaN-exact standalone FCmpg:\n{}",
        dec.text
    );

    // `UCmp` unsigned honesty (ArkTS 1.2 32-bit zero-extension bitmask):
    assert!(
        dec.text.contains(
            "  if ((sx.toLong() & 4294967295) < (sy.toLong() & 4294967295)) {\n    return (ux.toLong() & 4294967295) < (uy.toLong() & 4294967295);\n  } else {\n    return sx == sy;\n  }"
        ),
        "expected `(sx.toLong() & 4294967295) < (sy.toLong() & 4294967295)` on 32-bit unsigned compare and `sx == sy` on Eq:\n{}",
        dec.text
    );
}

// ── 11. Irreducible Multi-Handler & Shared-Block Union Typed Catches ─────────

#[test]
fn static_arkts_irreducible_multi_handler_and_shared_union_typed_catches() {
    let mut m = new_static_module();
    let cls_err_a = add_class(
        &mut m,
        "Lerr/FirstError;",
        "FirstError",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_a = add_field(
        &mut m,
        cls_err_a,
        "codeA",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_err_b = add_class(
        &mut m,
        "Lerr/SecondError;",
        "SecondError",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_b = add_field(
        &mut m,
        cls_err_b,
        "codeB",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_err_c = add_class(
        &mut m,
        "Lerr/NestedError;",
        "NestedError",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let cls_glob = add_class(
        &mut m,
        "Lerr/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_step, _) = add_static_func(
        &mut m,
        cls_glob,
        "mayThrowStep",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );

    // 1. Multi-entry irreducible core `{b_left, b_right, h_a, h_b}` where `b_left`
    //    is protected by a 2-handler `TryRegion` (`FirstError -> h_a`, `SecondError -> h_b`)
    //    with BOTH handlers inside the irreducible core!
    let (fn_irr, ip) = add_static_func(
        &mut m,
        cls_glob,
        "irreducibleTwoHandlers",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::U1)],
        Ty::Static(StaticTy::I32),
        &["flag"],
    );
    {
        let b_entry = add_block(&mut m, fn_irr);
        let b_left = add_block(&mut m, fn_irr);
        let b_right = add_block(&mut m, fn_irr);
        let h_a = add_block(&mut m, fn_irr);
        let h_b = add_block(&mut m, fn_irr);

        // Multi-entry cycle: `b_entry -> b_left | b_right`, `b_left -> b_right`, `b_right -> b_left`
        // plus normal edges into `h_a`/`h_b` and back so `{b_left, b_right, h_a, h_b}` is one
        // irreducible state-machine SCC!
        add_normal_edge(&mut m, b_entry, b_left);
        add_normal_edge(&mut m, b_entry, b_right);
        add_normal_edge(&mut m, b_left, b_right);
        add_normal_edge(&mut m, b_right, b_left);
        add_normal_edge(&mut m, b_right, h_a);
        add_normal_edge(&mut m, h_a, b_right);
        add_normal_edge(&mut m, b_left, h_b);
        add_normal_edge(&mut m, h_b, b_right);

        add_exc_edge(&mut m, b_left, h_a);
        add_exc_edge(&mut m, b_left, h_b);

        push_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: ip[0],
                true_dest: b_left,
                false_dest: b_right,
            },
        );

        let v_call = push_val(
            &mut m,
            b_left,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_step,
                args: Box::new([]),
            },
        );
        let z0 = const_i32(&mut m, b_left, 0);
        let c_pos = push_val(
            &mut m,
            b_left,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Gt,
                ty: StaticCmpTy::I32,
                lhs: v_call,
                rhs: z0,
            },
        );
        push_void(
            &mut m,
            b_left,
            Op::CondBranch {
                cond: c_pos,
                true_dest: b_right,
                false_dest: h_b,
            },
        );

        push_void(
            &mut m,
            b_right,
            Op::CondBranch {
                cond: ip[0],
                true_dest: b_left,
                false_dest: h_a,
            },
        );

        let exc_a = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_a),
            ty: Ty::Static(StaticTy::Reference(cls_err_a)),
        });
        let ca = push_val(
            &mut m,
            h_a,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: exc_a,
                class: cls_err_a,
                field: fld_a,
            },
        );
        let z1 = const_i32(&mut m, h_a, 0);
        let ca_ok = push_val(
            &mut m,
            h_a,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::I32,
                lhs: ca,
                rhs: z1,
            },
        );
        let b_ret_a = add_block(&mut m, fn_irr);
        add_normal_edge(&mut m, h_a, b_ret_a);
        push_void(
            &mut m,
            h_a,
            Op::CondBranch {
                cond: ca_ok,
                true_dest: b_ret_a,
                false_dest: b_right,
            },
        );
        push_void(&mut m, b_ret_a, Op::Return { value: Some(ca) });

        let exc_b = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_b),
            ty: Ty::Static(StaticTy::Reference(cls_err_b)),
        });
        let cb = push_val(
            &mut m,
            h_b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: exc_b,
                class: cls_err_b,
                field: fld_b,
            },
        );
        let z2 = const_i32(&mut m, h_b, 0);
        let cb_ok = push_val(
            &mut m,
            h_b,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::I32,
                lhs: cb,
                rhs: z2,
            },
        );
        let b_ret_b = add_block(&mut m, fn_irr);
        add_normal_edge(&mut m, h_b, b_ret_b);
        push_void(
            &mut m,
            h_b,
            Op::CondBranch {
                cond: cb_ok,
                true_dest: b_ret_b,
                false_dest: b_right,
            },
        );
        push_void(&mut m, b_ret_b, Op::Return { value: Some(cb) });

        m.func_mut(fn_irr).unwrap().try_regions.push(TryRegion {
            protected: vec![b_left],
            catches: vec![
                Catch {
                    type_class: Some(cls_err_a),
                    handler: h_a,
                    exception: exc_a,
                },
                Catch {
                    type_class: Some(cls_err_b),
                    handler: h_b,
                    exception: exc_b,
                },
            ],
        });
    }

    // 2. Shared handler block targeted by TWO distinct exception classes (`FirstError | SecondError`)
    //    plus a nested `TryRegion` inside that handler shim catching `NestedError` (`P2-5`):
    let (fn_union, _) = add_static_func(
        &mut m,
        cls_glob,
        "sharedUnionAndNestedShimCatch",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    {
        let b_entry = add_block(&mut m, fn_union);
        let b_try = add_block(&mut m, fn_union);
        let h_shared = add_block(&mut m, fn_union);
        let h_nested = add_block(&mut m, fn_union);

        add_normal_edge(&mut m, b_entry, b_try);
        add_exc_edge(&mut m, b_try, h_shared);
        add_exc_edge(&mut m, h_shared, h_nested);

        push_void(&mut m, b_entry, Op::Branch { dest: b_try });
        let r0 = push_val(
            &mut m,
            b_try,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_step,
                args: Box::new([]),
            },
        );
        push_void(&mut m, b_try, Op::Return { value: Some(r0) });

        let exc_u1 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_shared),
            ty: Ty::Static(StaticTy::Reference(cls_err_a)),
        });
        let exc_u2 = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_shared),
            ty: Ty::Static(StaticTy::Reference(cls_err_b)),
        });
        let r_inner = push_val(
            &mut m,
            h_shared,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_step,
                args: Box::new([]),
            },
        );
        push_void(
            &mut m,
            h_shared,
            Op::Return {
                value: Some(r_inner),
            },
        );

        let exc_nested = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(h_nested),
            ty: Ty::Static(StaticTy::Reference(cls_err_c)),
        });
        let c_fallback = const_i32(&mut m, h_nested, -99);
        push_void(
            &mut m,
            h_nested,
            Op::Return {
                value: Some(c_fallback),
            },
        );

        m.func_mut(fn_union).unwrap().try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![
                Catch {
                    type_class: Some(cls_err_a),
                    handler: h_shared,
                    exception: exc_u1,
                },
                Catch {
                    type_class: Some(cls_err_b),
                    handler: h_shared,
                    exception: exc_u2,
                },
            ],
        });
        m.func_mut(fn_union).unwrap().try_regions.push(TryRegion {
            protected: vec![h_shared],
            catches: vec![Catch {
                type_class: Some(cls_err_c),
                handler: h_nested,
                exception: exc_nested,
            }],
        });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert_eq!(dec.stats.structure.multi_catch, 0, "{}", dec.text);
    // Irreducible try region emits untyped `catch` with `instanceof` chaining for BOTH handlers:
    assert!(
        dec.text.contains("instanceof FirstError)") && dec.text.contains("instanceof SecondError)"),
        "irreducible multi-handler TryRegion must preserve both FirstError and SecondError instanceof guards:\n{}",
        dec.text
    );
    // Shared handler emits `e instanceof FirstError || e instanceof SecondError` and nested shim emits `NestedError`:
    assert!(
        dec.text
            .contains("if (e instanceof FirstError || e instanceof SecondError)"),
        "shared multi-type handler must emit union instanceof guard:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("instanceof NestedError)"),
        "nested try inside catch shim must resolve its own TryRegion catch type `NestedError`:\n{}",
        dec.text
    );
}

// ── 12. Array-Literal Fold Side-Effect Ordering Safety (`P1-2`) ──────────────

#[test]
fn static_arkts_array_literal_fold_never_reorders_intervening_side_effects() {
    let mut m = new_static_module();
    let cls_arr_i32 = add_class(
        &mut m,
        "[I",
        "[I",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_glob = add_class(
        &mut m,
        "Larr/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_foo, _) = add_static_func(
        &mut m,
        cls_glob,
        "fooEffect",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    let (fn_bar, _) = add_static_func(
        &mut m,
        cls_glob,
        "barEffect",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );

    let (fn_hazard, _) = add_static_func(
        &mut m,
        cls_glob,
        "noReorderSideEffects",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::Reference(cls_arr_i32)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_hazard);
        let len2 = const_i32(&mut m, b, 2);
        let arr = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_arr_i32)),
            Op::NewArray {
                array_class: cls_arr_i32,
                len: len2,
            },
        );
        let idx0 = const_i32(&mut m, b, 0);
        let v_foo = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_foo,
                args: Box::new([]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreElem {
                arr,
                idx: idx0,
                val: v_foo,
                elem_ty: StaticElemTy::I32,
            },
        );
        // Intervening side-effecting call `barEffect()` (used twice so it stays a `Declare`
        // statement between `arr[0] = ...` and `arr[1] = ...`):
        let v_bar = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_bar,
                args: Box::new([]),
            },
        );
        let idx1 = const_i32(&mut m, b, 1);
        push_void(
            &mut m,
            b,
            Op::StoreElem {
                arr,
                idx: idx1,
                val: v_bar,
                elem_ty: StaticElemTy::I32,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(arr) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    let foo_pos = dec
        .text
        .find("fooEffect()")
        .expect("fooEffect() must appear in output");
    let bar_pos = dec
        .text
        .find("barEffect()")
        .expect("barEffect() must appear in output");
    assert!(
        foo_pos < bar_pos,
        "`fooEffect()` MUST be evaluated before `barEffect()` (never reordered by array-literal fold):\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("new FixedArray<int>(2)"),
        "intervening side-effecting `barEffect()` between `arr[0]` and `arr[1]` must prevent unsafe array-literal fold:\n{}",
        dec.text
    );
}

// ── 13. Closure-Class Capture Evaluation Timing & Mutation Safety (`P1-7`) ───

#[test]
fn static_arkts_closure_capture_eval_timing_and_post_capture_mutation() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_obj_ctor, _) = add_static_func(
        &mut m,
        cls_obj,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_obj))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    let cls_fn_iface = add_class(
        &mut m,
        "Lstd/core/Function1;",
        "Function1",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::EXTERNAL,
    );
    let cls_holder = add_class(
        &mut m,
        "Lcap/Holder;",
        "Holder",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_holder_val = add_field(
        &mut m,
        cls_holder,
        "val",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_glob = add_class(
        &mut m,
        "Lcap/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_impure, _) = add_static_func(
        &mut m,
        cls_glob,
        "impureCall",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    let (fn_sink, _) = add_static_func(
        &mut m,
        cls_glob,
        "registerFn",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_fn_iface))],
        Ty::Static(StaticTy::Void),
        &[],
    );

    // Helper to build a 1-capture or 2-capture synthetic `LambdaObject-*` carrier.
    let make_lambda_1 = |m: &mut Module, desc: &str, name: &str| -> (ClassId, FuncId) {
        let cid = add_class(
            m,
            desc,
            name,
            ClassRole::Normal,
            Modifiers::FINAL | Modifiers::SYNTHETIC,
        );
        m.classes[cid.index()].super_class = Some(cls_obj);
        m.classes[cid.index()].interfaces.push(cls_fn_iface);
        let f_cap = add_field(
            m,
            cid,
            "cap0",
            Ty::Static(StaticTy::I32),
            Modifiers::PRIVATE | Modifiers::SYNTHETIC,
            None,
        );
        let (ctor_fid, cp) = add_static_func(
            m,
            cid,
            "<ctor>",
            FunctionKind::Constructor,
            FuncRole::Normal,
            Modifiers::PUBLIC | Modifiers::SYNTHETIC,
            vec![
                Ty::Static(StaticTy::Reference(cid)),
                Ty::Static(StaticTy::I32),
            ],
            Ty::Static(StaticTy::Void),
            &[],
        );
        {
            let b = add_block(m, ctor_fid);
            let _ = push_val(
                m,
                b,
                Ty::Static(StaticTy::Void),
                Op::CallStatic {
                    callee: fn_obj_ctor,
                    args: Box::new([cp[0]]),
                },
            );
            push_void(
                m,
                b,
                Op::StoreField {
                    obj: cp[0],
                    class: cid,
                    field: f_cap,
                    val: cp[1],
                },
            );
            push_void(m, b, Op::Return { value: None });
        }
        let (inv_fid, ip) = add_static_func(
            m,
            cid,
            "$_invoke",
            FunctionKind::Function,
            FuncRole::Normal,
            Modifiers::PUBLIC | Modifiers::SYNTHETIC,
            vec![
                Ty::Static(StaticTy::Reference(cid)),
                Ty::Static(StaticTy::I32),
            ],
            Ty::Static(StaticTy::I32),
            &["x"],
        );
        {
            let b = add_block(m, inv_fid);
            let c0 = push_val(
                m,
                b,
                Ty::Static(StaticTy::I32),
                Op::LoadField {
                    obj: ip[0],
                    class: cid,
                    field: f_cap,
                },
            );
            let sum = push_val(
                m,
                b,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: ip[1],
                    rhs: c0,
                },
            );
            push_void(m, b, Op::Return { value: Some(sum) });
        }
        (cid, ctor_fid)
    };

    let (cls_lam_field, fn_lam_field_ctor) =
        make_lambda_1(&mut m, "Lcap/LambdaObject-field;", "LambdaObject-field");
    let (cls_lam_loop, fn_lam_loop_ctor) =
        make_lambda_1(&mut m, "Lcap/LambdaObject-loop;", "LambdaObject-loop");
    let (cls_lam_call, fn_lam_call_ctor) =
        make_lambda_1(&mut m, "Lcap/LambdaObject-call;", "LambdaObject-call");

    // 2-capture pure lambda `LambdaObject-pure(immutableParam, 42)`:
    let cls_lam_pure = add_class(
        &mut m,
        "Lcap/LambdaObject-pure;",
        "LambdaObject-pure",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_lam_pure.index()].super_class = Some(cls_obj);
    m.classes[cls_lam_pure.index()]
        .interfaces
        .push(cls_fn_iface);
    let fld_p0 = add_field(
        &mut m,
        cls_lam_pure,
        "p0",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let fld_p1 = add_field(
        &mut m,
        cls_lam_pure,
        "p1",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_lam_pure_ctor, pcp) = add_static_func(
        &mut m,
        cls_lam_pure,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_pure)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_lam_pure_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: pcp[0],
                class: cls_lam_pure,
                field: fld_p0,
                val: pcp[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: pcp[0],
                class: cls_lam_pure,
                field: fld_p1,
                val: pcp[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (_, pip) = add_static_func(
        &mut m,
        cls_lam_pure,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_pure)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["x"],
    );
    {
        let inv_fid = FuncId::new((m.functions.len() - 1) as u32);
        let b = add_block(&mut m, inv_fid);
        let v0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: pip[0],
                class: cls_lam_pure,
                field: fld_p0,
            },
        );
        let v1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: pip[0],
                class: cls_lam_pure,
                field: fld_p1,
            },
        );
        let s1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: pip[1],
                rhs: v0,
            },
        );
        let s2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: s1,
                rhs: v1,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(s2) });
    }

    // Function A: `new LambdaObject-field(holder.val)` followed by `holder.val = 0;`
    // MUST NOT inline `holder.val` lazily into `() => x + holder.val`!
    let (fn_field_case, fp) = add_static_func(
        &mut m,
        cls_glob,
        "captureMutableField",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::Reference(cls_holder))],
        Ty::Static(StaticTy::Reference(cls_fn_iface)),
        &["holder"],
    );
    {
        let b = add_block(&mut m, fn_field_case);
        let obj = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_field)),
            Op::NewObject {
                class: cls_lam_field,
            },
        );
        let hv = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: fp[0],
                class: cls_holder,
                field: fld_holder_val,
            },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_field_ctor,
                args: Box::new([obj, hv]),
            },
        );
        let z0 = const_i32(&mut m, b, 0);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: fp[0],
                class: cls_holder,
                field: fld_holder_val,
                val: z0,
            },
        );
        let as_fn = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn_iface)),
            Op::CheckCast {
                val: obj,
                target: cls_fn_iface,
                non_null: false,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(as_fn) });
    }

    // Function B: `new LambdaObject-loop(i)` inside a loop where `i` (`Op::Phi`) is mutated
    // MUST NOT fold to `() => x + i` sharing mutable `let i`!
    let (fn_loop_case, lp) = add_static_func(
        &mut m,
        cls_glob,
        "captureLoopPhi",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Void),
        &["limit"],
    );
    {
        let b_entry = add_block(&mut m, fn_loop_case);
        let b_head = add_block(&mut m, fn_loop_case);
        let b_body = add_block(&mut m, fn_loop_case);
        let b_exit = add_block(&mut m, fn_loop_case);
        add_normal_edge(&mut m, b_entry, b_head);
        add_normal_edge(&mut m, b_head, b_body);
        add_normal_edge(&mut m, b_head, b_exit);
        add_normal_edge(&mut m, b_body, b_head);

        let z0 = const_i32(&mut m, b_entry, 0);
        push_void(&mut m, b_entry, Op::Branch { dest: b_head });

        let phi_i = push_val(
            &mut m,
            b_head,
            Ty::Static(StaticTy::I32),
            Op::Phi {
                entries: Vec::new(),
            },
        );
        let cmp = push_val(
            &mut m,
            b_head,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: phi_i,
                rhs: lp[0],
            },
        );
        push_void(
            &mut m,
            b_head,
            Op::CondBranch {
                cond: cmp,
                true_dest: b_body,
                false_dest: b_exit,
            },
        );

        let obj = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::Reference(cls_lam_loop)),
            Op::NewObject {
                class: cls_lam_loop,
            },
        );
        let _ = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_loop_ctor,
                args: Box::new([obj, phi_i]),
            },
        );
        let _ = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_sink,
                args: Box::new([obj]),
            },
        );
        let c1 = const_i32(&mut m, b_body, 1);
        let next_i = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: phi_i,
                rhs: c1,
            },
        );
        push_void(&mut m, b_body, Op::Branch { dest: b_head });

        // Wire `phi_i` incoming edges:
        let phi_iid = m.blocks[b_head.index()].insts[0];
        m.insts[phi_iid.index()].op = Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, z0),
                PhiInput::normal(b_body, next_i),
            ],
        };

        push_void(&mut m, b_exit, Op::Return { value: None });
    }

    // Function C: `new LambdaObject-call(impureCall())` + `new LambdaObject-pure(immutableParam, 42)`
    let (fn_eager_and_pure, ep) = add_static_func(
        &mut m,
        cls_glob,
        "captureImpureAndPure",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Reference(cls_fn_iface)),
        &["immutableParam"],
    );
    {
        let b = add_block(&mut m, fn_eager_and_pure);
        let obj_c = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_call)),
            Op::NewObject {
                class: cls_lam_call,
            },
        );
        let seed = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_impure,
                args: Box::new([]),
            },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_call_ctor,
                args: Box::new([obj_c, seed]),
            },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_sink,
                args: Box::new([obj_c]),
            },
        );

        let obj_p = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_pure)),
            Op::NewObject {
                class: cls_lam_pure,
            },
        );
        let c42 = const_i32(&mut m, b, 42);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_pure_ctor,
                args: Box::new([obj_p, ep[0], c42]),
            },
        );
        let as_fn = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn_iface)),
            Op::CheckCast {
                val: obj_p,
                target: cls_fn_iface,
                non_null: false,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(as_fn) });
    }

    // Carrier 5 (`LambdaObject-sec-mut`): primary `$_invoke` is pure, while the
    // secondary bridge overload `invoke1` calls `$_invoke` and mutates `this.cap0`.
    let cls_lam_sec = add_class(
        &mut m,
        "Lcap/LambdaObject-sec-mut;",
        "LambdaObject-sec-mut",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_lam_sec.index()].super_class = Some(cls_obj);
    m.classes[cls_lam_sec.index()].interfaces.push(cls_fn_iface);
    let fld_sec_0 = add_field(
        &mut m,
        cls_lam_sec,
        "cap0",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_lam_sec_ctor, lscp) = add_static_func(
        &mut m,
        cls_lam_sec,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_sec)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_lam_sec_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: lscp[0],
                class: cls_lam_sec,
                field: fld_sec_0,
                val: lscp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_lam_sec_primary, lsip) = add_static_func(
        &mut m,
        cls_lam_sec,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_sec)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_lam_sec_primary);
        let c0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: lsip[0],
                class: cls_lam_sec,
                field: fld_sec_0,
            },
        );
        let sum = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: c0,
                rhs: lsip[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(sum) });
    }
    let (fn_lam_sec_bridge, lsbp) = add_static_func(
        &mut m,
        cls_lam_sec,
        "invoke1",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_lam_sec)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_lam_sec_bridge);
        let r = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallVirt {
                callee: fn_lam_sec_primary,
                receiver: lsbp[0],
                args: Box::new([lsbp[1]]),
            },
        );
        let zero = const_i32(&mut m, b, 0);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: lsbp[0],
                class: cls_lam_sec,
                field: fld_sec_0,
                val: zero,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(r) });
    }
    let (fn_use_sec_mut, usmp) = add_static_func(
        &mut m,
        cls_glob,
        "makeSecondaryMutating",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Reference(cls_fn_iface)),
        &["seed"],
    );
    {
        let b = add_block(&mut m, fn_use_sec_mut);
        let obj_s = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_lam_sec)),
            Op::NewObject { class: cls_lam_sec },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lam_sec_ctor,
                args: Box::new([obj_s, usmp[0]]),
            },
        );
        let as_fn = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn_iface)),
            Op::CheckCast {
                val: obj_s,
                target: cls_fn_iface,
                non_null: false,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(as_fn) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);

    // 1. Mutable field load `new LambdaObject_field(holder.val)` skipped folding
    //    and retained its carrier class so `holder.val` is captured BEFORE `holder.val = 0`:
    assert!(
        dec.text
            .contains("class LambdaObject_field implements Function1"),
        "carrier class with unfolded `holder.val` capture must NOT be suppressed:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("new LambdaObject_field(holder.val);\n  holder.val = 0;"),
        "expected eager `new LambdaObject_field(holder.val)` prior to `holder.val = 0`:\n{}",
        dec.text
    );

    // 2. Loop `Op::Phi` variable `new LambdaObject_loop(...)` skipped folding
    //    and retained its carrier class so each loop iteration captures its own `i`:
    assert!(
        dec.text
            .contains("class LambdaObject_loop implements Function1"),
        "carrier class capturing mutated loop Phi variable must NOT be suppressed:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(" = new LambdaObject_loop("),
        "expected eager per-iteration `new LambdaObject_loop(...)` inside loop:\n{}",
        dec.text
    );

    // 3. `impureCall()` executes ONCE eagerly at closure construction (never deferred inside `=>`):
    assert_eq!(
        dec.text.matches("impureCall()").count(),
        1,
        "`impureCall()` must appear once eagerly, never duplicated:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains(" = impureCall();\n  registerFn((x: int): int => {"),
        "`impureCall()` must execute eagerly before `registerFn(...)`, never lazily inside the arrow body:\n{}",
        dec.text
    );

    // 4. `new LambdaObject-pure(immutableParam, 42)` folded cleanly and suppressed `LambdaObject_pure`:
    assert!(
        !dec.text.contains("class LambdaObject_pure"),
        "100%-folded `LambdaObject_pure` must be suppressed:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("return (x: int): int => {\n    return x + immutableParam + 42;\n  };"),
        "expected `(x: int): int => {{ return x + immutableParam + 42; }}`:\n{}",
        dec.text
    );

    // 5. Multi-method carrier whose secondary overload `invoke1` mutates `this.cap0`
    //    is rejected by `invoke_mutates_own_fields` and emitted honestly as a class:
    assert!(
        dec.text
            .contains("class LambdaObject_sec_mut implements Function1"),
        "multi-method carrier whose secondary overload mutates `this.cap0` must NOT be folded:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("new LambdaObject_sec_mut(seed)"),
        "expected `new LambdaObject_sec_mut(seed)`:\n{}",
        dec.text
    );
}

// ── 14. Heterogeneous Constructor & Instance Method Parameter Types ──────────

#[test]
fn static_arkts_heterogeneous_instance_method_and_ctor_param_types() {
    let mut m = new_static_module();
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_iface = add_class(
        &mut m,
        "Lcfg/Checker;",
        "Checker",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE,
    );
    // Bodyless interface method with heterogeneous parameter types `(a: int, b: string, c: boolean)`:
    let _ = add_static_func(
        &mut m,
        cls_iface,
        "check",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
        vec![
            Ty::Static(StaticTy::Reference(cls_iface)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_str)),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::U1),
        &["a", "b", "c"],
    );

    let cls_cfg = add_class(
        &mut m,
        "Lcfg/Entry;",
        "Entry",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_cfg.index()].interfaces.push(cls_iface);
    let fld_id = add_field(
        &mut m,
        cls_cfg,
        "id",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let fld_label = add_field(
        &mut m,
        cls_cfg,
        "label",
        Ty::Static(StaticTy::Reference(cls_str)),
        Modifiers::PUBLIC,
        None,
    );
    let fld_flag = add_field(
        &mut m,
        cls_cfg,
        "flag",
        Ty::Static(StaticTy::U1),
        Modifiers::PUBLIC,
        None,
    );

    let (fn_ctor, cp) = add_static_func(
        &mut m,
        cls_cfg,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_cfg)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_str)),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::Void),
        &["a", "b", "c"],
    );
    {
        let b = add_block(&mut m, fn_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: cp[0],
                class: cls_cfg,
                field: fld_id,
                val: cp[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: cp[0],
                class: cls_cfg,
                field: fld_label,
                val: cp[2],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: cp[0],
                class: cls_cfg,
                field: fld_flag,
                val: cp[3],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }

    let (fn_check, mp) = add_static_func(
        &mut m,
        cls_cfg,
        "check",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_cfg)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_str)),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::U1),
        &["a", "b", "c"],
    );
    {
        let b = add_block(&mut m, fn_check);
        let cur_id = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: mp[0],
                class: cls_cfg,
                field: fld_id,
            },
        );
        let _ = mp[2];
        let _ = mp[3];
        let eq = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::I32,
                lhs: cur_id,
                rhs: mp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(eq) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains(
            "export interface Checker {\n  check(a: int, b: string, c: boolean): boolean;\n}"
        ),
        "expected heterogeneous 1-to-1 parameter types on interface method:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  constructor(a: int, b: string, c: boolean) {"),
        "expected heterogeneous 1-to-1 parameter types on constructor:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("  check(a: int, b: string, c: boolean): boolean {"),
        "expected heterogeneous 1-to-1 parameter types on instance method:\n{}",
        dec.text
    );
}

// ── 15. Nested Lambdas: Non-Capturing Outer & 2-Level Capturing (`P1`) ──────

#[test]
fn static_arkts_nested_lambda_inside_noncapturing_outer_lambda() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_obj_ctor, _) = add_static_func(
        &mut m,
        cls_obj,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_obj))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    let cls_fn0 = add_class(
        &mut m,
        "Lstd/core/Function0;",
        "Function0",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::EXTERNAL,
    );
    let cls_fn1 = add_class(
        &mut m,
        "Lstd/core/Function1;",
        "Function1",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::EXTERNAL,
    );
    let cls_glob = add_class(
        &mut m,
        "Lnest/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_get_k, _) = add_static_func(
        &mut m,
        cls_glob,
        "computeFactor",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );

    // Capturing inner lambda `LambdaObject-inner(k)`: `(v: int): int => v * k`
    let cls_inner = add_class(
        &mut m,
        "Lnest/LambdaObject-inner;",
        "LambdaObject-inner",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_inner.index()].super_class = Some(cls_obj);
    m.classes[cls_inner.index()].interfaces.push(cls_fn1);
    let fld_k = add_field(
        &mut m,
        cls_inner,
        "k",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_inner_ctor, icp) = add_static_func(
        &mut m,
        cls_inner,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_inner)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_inner_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_obj_ctor,
                args: Box::new([icp[0]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: icp[0],
                class: cls_inner,
                field: fld_k,
                val: icp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_inner_inv, iip) = add_static_func(
        &mut m,
        cls_inner,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_inner)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["v"],
    );
    {
        let b = add_block(&mut m, fn_inner_inv);
        let kv = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: iip[0],
                class: cls_inner,
                field: fld_k,
            },
        );
        let prod = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Mul,
                ty: StaticScalarTy::I32,
                lhs: iip[1],
                rhs: kv,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(prod) });
    }

    // Non-capturing outer lambda `LambdaObject-outer()` (`0` fields, `0` captures):
    // `(): Function1 => { const k = computeFactor(); return (v: int): int => v * k; }`
    let cls_outer = add_class(
        &mut m,
        "Lnest/LambdaObject-outer;",
        "LambdaObject-outer",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_outer.index()].super_class = Some(cls_obj);
    m.classes[cls_outer.index()].interfaces.push(cls_fn0);
    let (fn_outer_ctor, ocp) = add_static_func(
        &mut m,
        cls_outer,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![Ty::Static(StaticTy::Reference(cls_outer))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_outer_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_obj_ctor,
                args: Box::new([ocp[0]]),
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_outer_inv, _) = add_static_func(
        &mut m,
        cls_outer,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![Ty::Static(StaticTy::Reference(cls_outer))],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_outer_inv);
        let k = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_get_k,
                args: Box::new([]),
            },
        );
        let inner_obj = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_inner)),
            Op::NewObject { class: cls_inner },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_inner_ctor,
                args: Box::new([inner_obj, k]),
            },
        );
        let as_fn1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CheckCast {
                val: inner_obj,
                target: cls_fn1,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn1),
            },
        );
    }

    let (fn_build, _) = add_static_func(
        &mut m,
        cls_glob,
        "makeFactory",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::Reference(cls_fn0)),
        &[],
    );
    {
        let b = add_block(&mut m, fn_build);
        let outer_obj = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_outer)),
            Op::NewObject { class: cls_outer },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_outer_ctor,
                args: Box::new([outer_obj]),
            },
        );
        let as_fn0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn0)),
            Op::CheckCast {
                val: outer_obj,
                target: cls_fn0,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn0),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("LambdaObject"),
        "both outer and inner lambda carrier classes must be suppressed:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("this."),
        "inner lambda inside non-capturing outer lambda must substitute `this.k` cleanly:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "  return (): (p0: Any) => Any => {\n    const computeFactor$1 = computeFactor();\n    return (v: int): int => {\n      return v * computeFactor$1;\n    };\n  };"
        ),
        "expected nested arrow with inner capture substituted:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_two_level_nested_capturing_lambdas_this_fields_and_delegated() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_obj_ctor, _) = add_static_func(
        &mut m,
        cls_obj,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_obj))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    let cls_fn1 = add_class(
        &mut m,
        "Lstd/core/Function1;",
        "Function1",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::EXTERNAL,
    );
    let cls_glob = add_class(
        &mut m,
        "Lcurry/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    // ── Variant 1: 2-level `ThisFields` nested capturing lambdas ────────────
    // `makeCurriedDirect(seed: int): Function1`
    //   -> `(x: int): Function1 => (y: int): int => seed + x + y`
    let cls_d_inner = add_class(
        &mut m,
        "Lcurry/LambdaObject-dInner;",
        "LambdaObject-dInner",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_d_inner.index()].super_class = Some(cls_obj);
    m.classes[cls_d_inner.index()].interfaces.push(cls_fn1);
    let fld_di_seed = add_field(
        &mut m,
        cls_d_inner,
        "cSeed",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let fld_di_x = add_field(
        &mut m,
        cls_d_inner,
        "cX",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_di_ctor, dicp) = add_static_func(
        &mut m,
        cls_d_inner,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_d_inner)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_di_ctor);
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_obj_ctor,
                args: Box::new([dicp[0]]),
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: dicp[0],
                class: cls_d_inner,
                field: fld_di_seed,
                val: dicp[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: dicp[0],
                class: cls_d_inner,
                field: fld_di_x,
                val: dicp[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_di_inv, diip) = add_static_func(
        &mut m,
        cls_d_inner,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_d_inner)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["y"],
    );
    {
        let b = add_block(&mut m, fn_di_inv);
        let vs = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: diip[0],
                class: cls_d_inner,
                field: fld_di_seed,
            },
        );
        let vx = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: diip[0],
                class: cls_d_inner,
                field: fld_di_x,
            },
        );
        let s1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: vs,
                rhs: vx,
            },
        );
        let s2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: s1,
                rhs: diip[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(s2) });
    }

    let cls_d_outer = add_class(
        &mut m,
        "Lcurry/LambdaObject-dOuter;",
        "LambdaObject-dOuter",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_d_outer.index()].super_class = Some(cls_obj);
    m.classes[cls_d_outer.index()].interfaces.push(cls_fn1);
    let fld_do_seed = add_field(
        &mut m,
        cls_d_outer,
        "outerSeed",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_do_ctor, docp) = add_static_func(
        &mut m,
        cls_d_outer,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_d_outer)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_do_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: docp[0],
                class: cls_d_outer,
                field: fld_do_seed,
                val: docp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_do_inv, doip) = add_static_func(
        &mut m,
        cls_d_outer,
        "$_invoke",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_d_outer)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_do_inv);
        let vs = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: doip[0],
                class: cls_d_outer,
                field: fld_do_seed,
            },
        );
        let inner = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_d_inner)),
            Op::NewObject { class: cls_d_inner },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_di_ctor,
                args: Box::new([inner, vs, doip[1]]),
            },
        );
        let as_fn1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CheckCast {
                val: inner,
                target: cls_fn1,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn1),
            },
        );
    }

    let (fn_make_direct, mdp) = add_static_func(
        &mut m,
        cls_glob,
        "makeCurriedDirect",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &["seed"],
    );
    {
        let b = add_block(&mut m, fn_make_direct);
        let outer = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_d_outer)),
            Op::NewObject { class: cls_d_outer },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_do_ctor,
                args: Box::new([outer, mdp[0]]),
            },
        );
        let as_fn1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CheckCast {
                val: outer,
                target: cls_fn1,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn1),
            },
        );
    }

    // ── Variant 2: 2-level `LeadingParams` delegated `lambda_invoke*` helpers ─
    // `ETSGLOBAL.lambda_invoke$inner(c0: int, c1: int, y: int): int`
    let (fn_h_inner, hip) = add_static_func(
        &mut m,
        cls_glob,
        "lambda_invoke$inner",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PRIVATE | Modifiers::STATIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["c0", "c1", "y"],
    );
    {
        let b = add_block(&mut m, fn_h_inner);
        let s1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: hip[0],
                rhs: hip[1],
            },
        );
        let s2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: s1,
                rhs: hip[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(s2) });
    }

    let cls_l_inner = add_class(
        &mut m,
        "Lcurry/%%lambda-lambda_invoke-inner;",
        "%%lambda-lambda_invoke-inner",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_l_inner.index()].super_class = Some(cls_obj);
    m.classes[cls_l_inner.index()].interfaces.push(cls_fn1);
    let fld_li_0 = add_field(
        &mut m,
        cls_l_inner,
        "f0",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let fld_li_1 = add_field(
        &mut m,
        cls_l_inner,
        "f1",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_li_ctor, licp) = add_static_func(
        &mut m,
        cls_l_inner,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_l_inner)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_li_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: licp[0],
                class: cls_l_inner,
                field: fld_li_0,
                val: licp[1],
            },
        );
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: licp[0],
                class: cls_l_inner,
                field: fld_li_1,
                val: licp[2],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_li_inv, liip) = add_static_func(
        &mut m,
        cls_l_inner,
        "invoke1",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_l_inner)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::I32),
        &["y"],
    );
    {
        let b = add_block(&mut m, fn_li_inv);
        let a0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: liip[0],
                class: cls_l_inner,
                field: fld_li_0,
            },
        );
        let a1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: liip[0],
                class: cls_l_inner,
                field: fld_li_1,
            },
        );
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_h_inner,
                args: Box::new([a0, a1, liip[1]]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    // `ETSGLOBAL.lambda_invoke$outer(capSeed: int, x: int): Function1`
    let (fn_h_outer, hop) = add_static_func(
        &mut m,
        cls_glob,
        "lambda_invoke$outer",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PRIVATE | Modifiers::STATIC | Modifiers::SYNTHETIC,
        vec![Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &["capSeed", "x"],
    );
    {
        let b = add_block(&mut m, fn_h_outer);
        let inner = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_l_inner)),
            Op::NewObject { class: cls_l_inner },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_li_ctor,
                args: Box::new([inner, hop[0], hop[1]]),
            },
        );
        let as_fn1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CheckCast {
                val: inner,
                target: cls_fn1,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn1),
            },
        );
    }

    let cls_l_outer = add_class(
        &mut m,
        "Lcurry/%%lambda-lambda_invoke-outer;",
        "%%lambda-lambda_invoke-outer",
        ClassRole::Normal,
        Modifiers::FINAL | Modifiers::SYNTHETIC,
    );
    m.classes[cls_l_outer.index()].super_class = Some(cls_obj);
    m.classes[cls_l_outer.index()].interfaces.push(cls_fn1);
    let fld_lo_0 = add_field(
        &mut m,
        cls_l_outer,
        "f0",
        Ty::Static(StaticTy::I32),
        Modifiers::PRIVATE | Modifiers::SYNTHETIC,
        None,
    );
    let (fn_lo_ctor, locp) = add_static_func(
        &mut m,
        cls_l_outer,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_l_outer)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = add_block(&mut m, fn_lo_ctor);
        push_void(
            &mut m,
            b,
            Op::StoreField {
                obj: locp[0],
                class: cls_l_outer,
                field: fld_lo_0,
                val: locp[1],
            },
        );
        push_void(&mut m, b, Op::Return { value: None });
    }
    let (fn_lo_inv, loip) = add_static_func(
        &mut m,
        cls_l_outer,
        "invoke1",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_l_outer)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_lo_inv);
        let a0 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: loip[0],
                class: cls_l_outer,
                field: fld_lo_0,
            },
        );
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CallStatic {
                callee: fn_h_outer,
                args: Box::new([a0, loip[1]]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    let (fn_make_deleg, mlp) = add_static_func(
        &mut m,
        cls_glob,
        "makeCurriedDelegated",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::Reference(cls_fn1)),
        &["seed"],
    );
    {
        let b = add_block(&mut m, fn_make_deleg);
        let outer = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_l_outer)),
            Op::NewObject { class: cls_l_outer },
        );
        let _ = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_lo_ctor,
                args: Box::new([outer, mlp[0]]),
            },
        );
        let as_fn1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_fn1)),
            Op::CheckCast {
                val: outer,
                target: cls_fn1,
                non_null: false,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_fn1),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("LambdaObject") && !dec.text.contains("lambda_invoke"),
        "all 4 carrier classes and both delegated helpers must be suppressed:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("this.")
            && !dec.text.contains("param$")
            && !dec.text.contains("capSeed")
            && !dec.text.contains("c0")
            && !dec.text.contains("c1"),
        "nested capturing lambdas must leave zero raw `this.`/`param$`/leading capture params:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function makeCurriedDirect(seed: int): (p0: Any) => Any {\n  return (x: int): (p0: Any) => Any => {\n    return (y: int): int => {\n      return seed + x + y;\n    };\n  };\n}"
        ),
        "expected clean 2-level ThisFields curried arrow:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "export function makeCurriedDelegated(seed: int): (p0: Any) => Any {\n  return (x: int): (p0: Any) => Any => {\n    return (y: int): int => {\n      return seed + x + y;\n    };\n  };\n}"
        ),
        "expected clean 2-level LeadingParams delegated curried arrow:\n{}",
        dec.text
    );
}

// ── 18. Real `ets2panda` `0.1.0.7` Recompilation & VM Equivalence Regressions ─

#[test]
fn static_arkts_lossless_integer_float32_float64_and_boolean_const_recovery() {
    let mut m = new_static_module();
    let cls_glob = add_class(
        &mut m,
        "Lconsts/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let cls_cfg = add_class(
        &mut m,
        "Lconsts/Config;",
        "Config",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );

    // Exact `Const::Int32(4)` (not `Int64`), `Const::Float32(1.5f)`, `Const::Number(2.5)`,
    // `Const::Int32(1)` on `U1`, and `Const::Int32(65)` on `U16`:
    let cid_i32_4 = m.consts.intern(Const::Int32(4));
    let cid_f32_1_5 = m.consts.intern(Const::Float32(1.5_f32.to_bits()));
    let cid_f64_2_5 = m.consts.intern(Const::Number(2.5_f64.to_bits()));
    let cid_u1_1 = m.consts.intern(Const::Int32(1));
    let cid_ch_65 = m.consts.intern(Const::Int32(65));

    add_field(
        &mut m,
        cls_cfg,
        "startDepth",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(cid_i32_4),
    );
    add_field(
        &mut m,
        cls_cfg,
        "ratio",
        Ty::Static(StaticTy::F32),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(cid_f32_1_5),
    );
    add_field(
        &mut m,
        cls_cfg,
        "scale",
        Ty::Static(StaticTy::F64),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(cid_f64_2_5),
    );
    add_field(
        &mut m,
        cls_cfg,
        "enabled",
        Ty::Static(StaticTy::U1),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(cid_u1_1),
    );
    add_field(
        &mut m,
        cls_cfg,
        "grade",
        Ty::Static(StaticTy::U16),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(cid_ch_65),
    );

    let (fn_accept_all, _) = add_static_func(
        &mut m,
        cls_glob,
        "acceptScalars",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I64),
            Ty::Static(StaticTy::F32),
            Ty::Static(StaticTy::F32),
            Ty::Static(StaticTy::F32),
            Ty::Static(StaticTy::F64),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::I32),
        &[],
    );

    let (fn_test, params) = add_static_func(
        &mut m,
        cls_glob,
        "checkLiterals",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["flagInt"],
    );
    {
        let b = add_block(&mut m, fn_test);
        let c_i8 = {
            let cid = m.consts.intern(Const::Int32(7));
            push_val(&mut m, b, Ty::Static(StaticTy::I32), Op::LoadConst(cid))
        };
        let c_neg4 = {
            let cid = m.consts.intern(Const::Int32((-4_i32) as u32));
            push_val(&mut m, b, Ty::Static(StaticTy::I32), Op::LoadConst(cid))
        };
        let c_imin = {
            let cid = m.consts.intern(Const::Int32(i32::MIN as u32));
            push_val(&mut m, b, Ty::Static(StaticTy::I32), Op::LoadConst(cid))
        };
        let c_lmin = {
            let cid = m.consts.intern(Const::Int64(i64::MIN));
            push_val(&mut m, b, Ty::Static(StaticTy::I64), Op::LoadConst(cid))
        };
        let c_f32_neg = {
            let cid = m.consts.intern(Const::Float32((-2.25_f32).to_bits()));
            push_val(&mut m, b, Ty::Static(StaticTy::F32), Op::LoadConst(cid))
        };
        let c_f32_nan = {
            let cid = m.consts.intern(Const::Float32(f32::NAN.to_bits()));
            push_val(&mut m, b, Ty::Static(StaticTy::F32), Op::LoadConst(cid))
        };
        let c_f32_inf = {
            let cid = m.consts.intern(Const::Float32(f32::INFINITY.to_bits()));
            push_val(&mut m, b, Ty::Static(StaticTy::F32), Op::LoadConst(cid))
        };
        let c_f64_ninf = {
            let cid = m.consts.intern(Const::Number(f64::NEG_INFINITY.to_bits()));
            push_val(&mut m, b, Ty::Static(StaticTy::F64), Op::LoadConst(cid))
        };
        let res = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_accept_all,
                args: Box::new([
                    c_i8, c_neg4, c_imin, c_lmin, c_f32_neg, c_f32_nan, c_f32_inf, c_f64_ninf,
                    params[0],
                ]),
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(res) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains("static startDepth: int = 4;"),
        "Const::Int32(4) must emit `4`, never `4.0`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("static ratio: float = 1.5f;"),
        "Const::Float32(1.5) must emit `1.5f`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("static scale: double = 2.5;"),
        "Const::Number(2.5) must emit `2.5`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("static enabled: boolean = true;"),
        "StaticTy::U1 field const init must emit `true`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("static grade: char = (65).toChar();"),
        "StaticTy::U16 field const init must emit `(65).toChar()`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "acceptScalars(7, -4, (-2147483647 - 1), (-9223372036854775807 - 1), -2.25f, Float.NaN, Float.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, flagInt != 0)"
        ),
        "expected exact int/min-int/f32/f64/boolean-coerced literals:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_numeric_static_cast_explicit_conversion_methods_and_checkcast() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_item = add_class(
        &mut m,
        "Lcast/Item;",
        "Item",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_score = add_field(
        &mut m,
        cls_item,
        "score",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_glob = add_class(
        &mut m,
        "Lcast/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    let (fn_casts, params) = add_static_func(
        &mut m,
        cls_glob,
        "convertAll",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::U8),
            Ty::Static(StaticTy::U32),
            Ty::Static(StaticTy::Reference(cls_obj)),
        ],
        Ty::Static(StaticTy::F64),
        &["x", "ub", "ui", "raw"],
    );
    {
        let b = add_block(&mut m, fn_casts);
        let c42 = {
            let cid = m.consts.intern(Const::Int32(42));
            push_val(&mut m, b, Ty::Static(StaticTy::I32), Op::LoadConst(cid))
        };
        let lit_to_long = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::I64,
                src: c42,
            },
        );
        let to_byte = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I8),
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::I8,
                src: params[0],
            },
        );
        let to_short = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I16),
            Op::StaticCast {
                from: StaticScalarTy::I8,
                to: StaticScalarTy::I16,
                src: to_byte,
            },
        );
        let to_char = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U16),
            Op::StaticCast {
                from: StaticScalarTy::I16,
                to: StaticScalarTy::U16,
                src: to_short,
            },
        );
        let back_int = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticCast {
                from: StaticScalarTy::U16,
                to: StaticScalarTy::I32,
                src: to_char,
            },
        );
        let ub_to_int = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticCast {
                from: StaticScalarTy::U8,
                to: StaticScalarTy::I32,
                src: params[1],
            },
        );
        let ui_to_long = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticCast {
                from: StaticScalarTy::U32,
                to: StaticScalarTy::I64,
                src: params[2],
            },
        );
        // Standalone `CheckCast` on `raw` (0 SSA users, just like `ets2panda` `checkcast`!),
        // followed by `LoadField` reading `raw` directly:
        let _unused_cast = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_item)),
            Op::CheckCast {
                val: params[3],
                target: cls_item,
                non_null: true,
            },
        );
        let item_score = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: params[3],
                class: cls_item,
                field: fld_score,
            },
        );
        let sum_int = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: back_int,
                rhs: ub_to_int,
            },
        );
        let sum_int2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: sum_int,
                rhs: item_score,
            },
        );
        let sum_to_long = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::I64,
                src: sum_int2,
            },
        );
        let l1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I64,
                lhs: lit_to_long,
                rhs: ui_to_long,
            },
        );
        let l2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I64,
                lhs: l1,
                rhs: sum_to_long,
            },
        );
        let as_f32 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F32),
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::F32,
                src: l2,
            },
        );
        let as_f64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::F32,
                to: StaticScalarTy::F64,
                src: as_f32,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(as_f64),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    for forbidden in [
        " as byte",
        " as short",
        " as char",
        " as int",
        " as long",
        " as float",
        " as double",
    ] {
        assert!(
            !dec.text.contains(forbidden),
            "numeric StaticCast must never emit `{forbidden}` (ESE123811):\n{}",
            dec.text
        );
    }
    assert!(dec.text.contains("(42).toLong()"), "{}", dec.text);
    assert!(
        dec.text.contains("x.toByte().toShort().toChar().toInt()"),
        "{}",
        dec.text
    );
    assert!(dec.text.contains("(ub.toInt() & 255)"), "{}", dec.text);
    assert!(
        dec.text.contains("(ui.toLong() & 4294967295)"),
        "{}",
        dec.text
    );
    assert!(dec.text.contains(".toFloat().toDouble()"), "{}", dec.text);
    assert!(
        dec.text.contains("(raw as Item).score"),
        "post-CheckCast read of `raw` must narrow to `(raw as Item).score`:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_untyped_catch_single_typed_guard_and_rethrow() {
    let mut m = new_static_module();
    let cls_dom_err = add_class(
        &mut m,
        "Lerr/DomainError;",
        "DomainError",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_status = add_field(
        &mut m,
        cls_dom_err,
        "status",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );
    let cls_glob = add_class(
        &mut m,
        "Lerr/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );
    let (fn_work, _) = add_static_func(
        &mut m,
        cls_glob,
        "doWork",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    let (fn_handle, _) = add_static_func(
        &mut m,
        cls_glob,
        "runSingleTypedCatch",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![],
        Ty::Static(StaticTy::I32),
        &[],
    );
    {
        let b_try = add_block(&mut m, fn_handle);
        let b_catch = add_block(&mut m, fn_handle);
        add_exc_edge(&mut m, b_try, b_catch);

        let r = push_val(
            &mut m,
            b_try,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_work,
                args: Box::new([]),
            },
        );
        push_void(&mut m, b_try, Op::Return { value: Some(r) });

        let exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: Ty::Static(StaticTy::Reference(cls_dom_err)),
        });
        let st = push_val(
            &mut m,
            b_catch,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: exc,
                class: cls_dom_err,
                field: fld_status,
            },
        );
        push_void(&mut m, b_catch, Op::Return { value: Some(st) });

        m.func_mut(fn_handle).unwrap().try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![Catch {
                type_class: Some(cls_dom_err),
                handler: b_catch,
                exception: exc,
            }],
        });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("catch (e:"),
        "typed catch header `catch (e: Type)` must never be emitted (ESE33781):\n{}",
        dec.text
    );
    assert!(
        dec.text.contains(
            "  try {\n    return doWork();\n  } catch (e) {\n    if (e instanceof DomainError) {\n      return e.status;\n    } else {\n      throw e;\n    }\n  }"
        ),
        "single typed `.catch DomainError` must guard with `e instanceof DomainError` and rethrow non-matching errors:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_partial_classes_suppressed_by_default_and_retained_in_forensic() {
    let mut m = new_static_module();
    let cls_partial_obj = add_class(
        &mut m,
        "Lstd/core/__partial_Object;",
        "__partial_Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_pct_partial_obj = add_class(
        &mut m,
        "Lstd/core/%%partial-Object;",
        "%%partial-Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_user = add_class(
        &mut m,
        "Ldemo/Widget;",
        "Widget",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let cid_10 = m.consts.intern(Const::Int32(10));
    add_field(
        &mut m,
        cls_user,
        "width",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        Some(cid_10),
    );
    let cls_partial1 = add_class(
        &mut m,
        "Ldemo/__partial_Widget;",
        "__partial_Widget",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_partial1.index()].super_class = Some(cls_partial_obj);
    let cls_partial2 = add_class(
        &mut m,
        "Ldemo/%%partial-Widget;",
        "%%partial-Widget",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_partial2.index()].super_class = Some(cls_pct_partial_obj);

    assert_verified(&m);
    let default_dec = decompile_module(&m, &EmitOptions::default());
    assert!(
        default_dec.text.contains("export class Widget {"),
        "{}",
        default_dec.text
    );
    assert!(
        !default_dec.text.contains("partial"),
        "default mode must suppress `__partial_*` / `%%partial-*` classes (ESE0371):\n{}",
        default_dec.text
    );

    let forensic_dec = decompile_module(&m, &EmitOptions::default().with_forensic(true));
    assert!(
        forensic_dec
            .text
            .contains("class __partial_Widget extends __partial_Object"),
        "--forensic mode must retain `__partial_Widget`:\n{}",
        forensic_dec.text
    );
    assert!(
        forensic_dec.text.contains("__partial_Widget"),
        "{}",
        forensic_dec.text
    );
}

#[test]
fn static_arkts_loop_and_diamond_phi_hoisting_and_definite_initialization() {
    let mut m = new_static_module();
    let cls_node = add_class(
        &mut m,
        "Ltrees/TreeNode;",
        "TreeNode",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    let fld_next = add_field(
        &mut m,
        cls_node,
        "next",
        Ty::Static(StaticTy::Reference(cls_node)),
        Modifiers::PUBLIC,
        None,
    );
    let cls_glob = add_class(
        &mut m,
        "Ltrees/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    let (fn_walk, params) = add_static_func(
        &mut m,
        cls_glob,
        "countSteps",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_node)),
        ],
        Ty::Static(StaticTy::I32),
        &["startDepth", "head"],
    );
    {
        let b_entry = add_block(&mut m, fn_walk);
        let b_hdr = add_block(&mut m, fn_walk);
        let b_body = add_block(&mut m, fn_walk);
        let b_then = add_block(&mut m, fn_walk);
        let b_else = add_block(&mut m, fn_walk);
        let b_latch = add_block(&mut m, fn_walk);
        let b_exit = add_block(&mut m, fn_walk);

        add_normal_edge(&mut m, b_entry, b_hdr);
        add_normal_edge(&mut m, b_hdr, b_body);
        add_normal_edge(&mut m, b_hdr, b_exit);
        add_normal_edge(&mut m, b_body, b_then);
        add_normal_edge(&mut m, b_body, b_else);
        add_normal_edge(&mut m, b_then, b_latch);
        add_normal_edge(&mut m, b_else, b_latch);
        add_normal_edge(&mut m, b_latch, b_hdr);

        let c0 = const_i32(&mut m, b_entry, 0);
        push_void(&mut m, b_entry, Op::Branch { dest: b_hdr });

        let phi_depth_iid = InstId::new(m.insts.len() as u32);
        let phi_depth = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::Phi { entries: vec![] },
            result: Some(phi_depth),
            block: b_hdr,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(phi_depth_iid),
            ty: Ty::Static(StaticTy::I32),
        });
        m.block_mut(b_hdr).unwrap().insts.push(phi_depth_iid);

        let phi_acc_iid = InstId::new(m.insts.len() as u32);
        let phi_acc = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::Phi { entries: vec![] },
            result: Some(phi_acc),
            block: b_hdr,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(phi_acc_iid),
            ty: Ty::Static(StaticTy::I32),
        });
        m.block_mut(b_hdr).unwrap().insts.push(phi_acc_iid);

        let phi_cur_iid = InstId::new(m.insts.len() as u32);
        let phi_cur = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::Phi { entries: vec![] },
            result: Some(phi_cur),
            block: b_hdr,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(phi_cur_iid),
            ty: Ty::Static(StaticTy::Reference(cls_node)),
        });
        m.block_mut(b_hdr).unwrap().insts.push(phi_cur_iid);

        let zero_hdr = const_i32(&mut m, b_hdr, 0);
        let cmp = push_val(
            &mut m,
            b_hdr,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Gt,
                ty: StaticCmpTy::I32,
                lhs: phi_depth,
                rhs: zero_hdr,
            },
        );
        push_void(
            &mut m,
            b_hdr,
            Op::CondBranch {
                cond: cmp,
                true_dest: b_body,
                false_dest: b_exit,
            },
        );

        let is_null = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::U1),
            Op::EtsIsNullValue { val: phi_cur },
        );
        push_void(
            &mut m,
            b_body,
            Op::CondBranch {
                cond: is_null,
                true_dest: b_then,
                false_dest: b_else,
            },
        );

        let null_node = push_val(&mut m, b_then, Ty::Any, Op::EtsNullValue);
        push_void(&mut m, b_then, Op::Branch { dest: b_latch });

        let next_node = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::Reference(cls_node)),
            Op::LoadField {
                obj: phi_cur,
                class: cls_node,
                field: fld_next,
            },
        );
        push_void(&mut m, b_else, Op::Branch { dest: b_latch });

        let phi_next_cur = push_val(
            &mut m,
            b_latch,
            Ty::Any,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_then, null_node),
                    PhiInput::normal(b_else, next_node),
                ],
            },
        );
        let c1 = const_i32(&mut m, b_latch, 1);
        let next_depth = push_val(
            &mut m,
            b_latch,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Sub,
                ty: StaticScalarTy::I32,
                lhs: phi_depth,
                rhs: c1,
            },
        );
        let next_acc = push_val(
            &mut m,
            b_latch,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: phi_acc,
                rhs: c1,
            },
        );
        push_void(&mut m, b_latch, Op::Branch { dest: b_hdr });

        m.inst_mut(phi_depth_iid).unwrap().op = Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, params[0]),
                PhiInput::normal(b_latch, next_depth),
            ],
        };
        m.inst_mut(phi_acc_iid).unwrap().op = Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, c0),
                PhiInput::normal(b_latch, next_acc),
            ],
        };
        m.inst_mut(phi_cur_iid).unwrap().op = Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, params[1]),
                PhiInput::normal(b_latch, phi_next_cur),
            ],
        };

        push_void(
            &mut m,
            b_exit,
            Op::Return {
                value: Some(phi_acc),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        !dec.text.contains("/* phi */"),
        "phi variables must never be re-declared inside loop bodies (ESE0143):\n{}",
        dec.text
    );
    let while_pos = dec.text.find("while (").expect("expected while loop");
    let before_while = &dec.text[..while_pos];
    let after_while = &dec.text[while_pos..];
    assert!(
        before_while.contains(": int = 0;") && before_while.contains(": TreeNode | null = null;"),
        "all loop & nullable diamond phi declarations must hoist above `while` with valid defaults:\n{}",
        dec.text
    );
    assert!(
        !after_while.contains("\n    let v"),
        "zero `let v*` re-declarations may appear inside the `while` body:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_erased_generics_null_pointer_error_indexing_and_async_0107() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_arr = add_class(
        &mut m,
        "Lstd/core/Array;",
        "Array",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_arr_create, _) = add_static_func(
        &mut m,
        cls_arr,
        "create",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_obj)),
        ],
        Ty::Static(StaticTy::Reference(cls_arr)),
        &[],
    );
    let (fn_arr_get, _) = add_static_func(
        &mut m,
        cls_arr,
        "$_get",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_arr)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(cls_obj)),
        &[],
    );
    let (fn_arr_set, _) = add_static_func(
        &mut m,
        cls_arr,
        "$_set",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_arr)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::Reference(cls_obj)),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );

    let cls_npe = add_class(
        &mut m,
        "Lstd/core/NullPointerError;",
        "NullPointerError",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_npe_ctor, _) = add_static_func(
        &mut m,
        cls_npe,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_npe)),
            Ty::Static(StaticTy::Reference(cls_str)),
            Ty::Static(StaticTy::Reference(cls_obj)),
        ],
        Ty::Static(StaticTy::Void),
        &[],
    );

    let cls_math_glob = add_class(
        &mut m,
        "Lstd/math/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_math_max, _) = add_static_func(
        &mut m,
        cls_math_glob,
        "max",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::I32), Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &[],
    );

    let cls_promise = add_class(
        &mut m,
        "Lstd/core/Promise;",
        "Promise",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_await_res, _) = add_static_func(
        &mut m,
        cls_promise,
        "awaitResolution",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![Ty::Static(StaticTy::Reference(cls_promise))],
        Ty::Static(StaticTy::Reference(cls_obj)),
        &[],
    );

    let cls_glob = add_class(
        &mut m,
        "Ldemo/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    // 1. `mutateAndCheck(items: Array<Any>, len: int): Object`
    let (fn_mutate, mp) = add_static_func(
        &mut m,
        cls_glob,
        "mutateAndCheck",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_arr)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(cls_obj)),
        &["items", "len"],
    );
    {
        let b_entry = add_block(&mut m, fn_mutate);
        let b_ok = add_block(&mut m, fn_mutate);
        let b_err = add_block(&mut m, fn_mutate);
        add_normal_edge(&mut m, b_entry, b_ok);
        add_normal_edge(&mut m, b_entry, b_err);

        let c1 = const_i32(&mut m, b_entry, 1);
        let cap = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::I32),
            Op::CallStatic {
                callee: fn_math_max,
                args: Box::new([mp[1], c1]),
            },
        );
        let c0 = const_i32(&mut m, b_entry, 0);
        let cond = push_val(
            &mut m,
            b_entry,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Gt,
                ty: StaticCmpTy::I32,
                lhs: cap,
                rhs: c0,
            },
        );
        push_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond,
                true_dest: b_ok,
                false_dest: b_err,
            },
        );

        let idx0 = const_i32(&mut m, b_ok, 0);
        let first = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CallVirt {
                callee: fn_arr_get,
                receiver: mp[0],
                args: Box::new([idx0]),
            },
        );
        let fresh = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Reference(cls_arr)),
            Op::CallStatic {
                callee: fn_arr_create,
                args: Box::new([cap, first]),
            },
        );
        let idx0_b = const_i32(&mut m, b_ok, 0);
        let _ = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Void),
            Op::CallVirt {
                callee: fn_arr_set,
                receiver: fresh,
                args: Box::new([idx0_b, first]),
            },
        );
        let idx0_c = const_i32(&mut m, b_ok, 0);
        let out_elem = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CallVirt {
                callee: fn_arr_get,
                receiver: fresh,
                args: Box::new([idx0_c]),
            },
        );
        let out_nonnull = push_val(
            &mut m,
            b_ok,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CheckCast {
                val: out_elem,
                target: cls_obj,
                non_null: true,
            },
        );
        push_void(
            &mut m,
            b_ok,
            Op::Return {
                value: Some(out_nonnull),
            },
        );

        let npe_obj = push_val(
            &mut m,
            b_err,
            Ty::Static(StaticTy::Reference(cls_npe)),
            Op::NewObject { class: cls_npe },
        );
        let raw_undef = {
            let cid = m.consts.intern(Const::Null);
            push_val(&mut m, b_err, Ty::Any, Op::LoadConst(cid))
        };
        let _ = push_val(
            &mut m,
            b_err,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_npe_ctor,
                args: Box::new([npe_obj, raw_undef, raw_undef]),
            },
        );
        push_void(&mut m, b_err, Op::Throw { value: npe_obj });
        push_void(&mut m, b_err, Op::Unreachable);
    }

    // 2. `0.1.0.7` `%%async-loadAsync` + sibling bodyless `native loadAsync` bridge:
    let _fn_native_bridge = add_static_func(
        &mut m,
        cls_glob,
        "loadAsync",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE,
        vec![Ty::Static(StaticTy::Reference(cls_promise))],
        Ty::Static(StaticTy::Reference(cls_promise)),
        &["job"],
    );
    let (fn_async_impl, ap) = add_static_func(
        &mut m,
        cls_glob,
        "%%async-loadAsync",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::STATIC,
        vec![Ty::Static(StaticTy::Reference(cls_promise))],
        Ty::Static(StaticTy::Reference(cls_str)),
        &["job"],
    );
    {
        let b = add_block(&mut m, fn_async_impl);
        let awaited = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CallVirt {
                callee: fn_await_res,
                receiver: ap[0],
                args: Box::new([]),
            },
        );
        let casted = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Reference(cls_str)),
            Op::CheckCast {
                val: awaited,
                target: cls_str,
                non_null: true,
            },
        );
        push_void(
            &mut m,
            b,
            Op::Return {
                value: Some(casted),
            },
        );
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text
            .contains("export function mutateAndCheck(items: Array<Any>, len: int): Object {"),
        "raw Lstd/core/Array; must emit `Array<Any>` (ESE0170):\n{}",
        dec.text
    );
    assert!(dec.text.contains("max(len, 1)"), "{}", dec.text);
    assert!(dec.text.contains("Array.create<Any>("), "{}", dec.text);
    assert!(dec.text.contains("items[0]"), "{}", dec.text);
    assert!(dec.text.contains("[0] = "), "{}", dec.text);
    assert!(
        dec.text.contains("throw new NullPointerError();"),
        "trailing `undefined` args on `new NullPointerError(undefined, undefined)` must be stripped:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("native function loadAsync")
            && !dec.text.contains("%%async-")
            && dec.text.contains(
                "export async function loadAsync(job: Promise<Any>): Promise<string> {\n  const awaitResolution = await job;\n  return awaitResolution as string;\n}"
            ),
        "0.1.0.7 `%%async-*` + sibling `native` bridge + `.awaitResolution()` must fold into a single `export async function` with `await`:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_unsigned_float_and_float_unsigned_static_casts() {
    let mut m = new_static_module();
    let cls_glob = add_class(
        &mut m,
        "Lucast/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC,
    );

    let (fn_next_u64, np) = add_static_func(
        &mut m,
        cls_glob,
        "nextU64",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::U64)],
        Ty::Static(StaticTy::U64),
        &["seed"],
    );
    {
        let b = add_block(&mut m, fn_next_u64);
        push_void(&mut m, b, Op::Return { value: Some(np[0]) });
    }

    let (fn_casts, p) = add_static_func(
        &mut m,
        cls_glob,
        "unsignedFloatRoundTrip",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::U32),
            Ty::Static(StaticTy::U64),
            Ty::Static(StaticTy::F32),
            Ty::Static(StaticTy::F64),
        ],
        Ty::Static(StaticTy::F64),
        &["u32v", "u64v", "f32v", "f64v"],
    );
    {
        let b = add_block(&mut m, fn_casts);
        let u32_to_f32 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F32),
            Op::StaticCast {
                from: StaticScalarTy::U32,
                to: StaticScalarTy::F32,
                src: p[0],
            },
        );
        let u32_to_f64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::U32,
                to: StaticScalarTy::F64,
                src: p[0],
            },
        );
        let u64_to_f32 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F32),
            Op::StaticCast {
                from: StaticScalarTy::U64,
                to: StaticScalarTy::F32,
                src: p[1],
            },
        );
        let called_u64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U64),
            Op::CallStatic {
                callee: fn_next_u64,
                args: vec![p[1]].into_boxed_slice(),
            },
        );
        let u64_to_f64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::U64,
                to: StaticScalarTy::F64,
                src: called_u64,
            },
        );
        let c_neg1 = {
            let cid = m.consts.intern(Const::UInt64(u64::MAX));
            push_val(&mut m, b, Ty::Static(StaticTy::U64), Op::LoadConst(cid))
        };
        let lit_u64_to_f64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::U64,
                to: StaticScalarTy::F64,
                src: c_neg1,
            },
        );
        let f32_to_u32 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U32),
            Op::StaticCast {
                from: StaticScalarTy::F32,
                to: StaticScalarTy::U32,
                src: p[2],
            },
        );
        let f64_to_u32 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U32),
            Op::StaticCast {
                from: StaticScalarTy::F64,
                to: StaticScalarTy::U32,
                src: p[3],
            },
        );
        let f32_to_u64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U64),
            Op::StaticCast {
                from: StaticScalarTy::F32,
                to: StaticScalarTy::U64,
                src: p[2],
            },
        );
        let f64_to_u64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U64),
            Op::StaticCast {
                from: StaticScalarTy::F64,
                to: StaticScalarTy::U64,
                src: p[3],
            },
        );
        let f64_to_u16 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::U16),
            Op::StaticCast {
                from: StaticScalarTy::F64,
                to: StaticScalarTy::U16,
                src: p[3],
            },
        );
        let u16_to_f64 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::U16,
                to: StaticScalarTy::F64,
                src: f64_to_u16,
            },
        );

        let f_pair = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F32,
                lhs: u32_to_f32,
                rhs: u64_to_f32,
            },
        );
        let f_pair_d = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::F32,
                to: StaticScalarTy::F64,
                src: f_pair,
            },
        );
        let u32_sum = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: f32_to_u32,
                rhs: f64_to_u32,
            },
        );
        let u32_sum_d = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::F64,
                src: u32_sum,
            },
        );
        let u64_sum = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::I64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I64,
                lhs: f32_to_u64,
                rhs: f64_to_u64,
            },
        );
        let u64_sum_d = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::F64,
                src: u64_sum,
            },
        );
        let acc1 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: u32_to_f64,
                rhs: u64_to_f64,
            },
        );
        let acc2 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: acc1,
                rhs: lit_u64_to_f64,
            },
        );
        let acc3 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: acc2,
                rhs: f_pair_d,
            },
        );
        let acc4 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: acc3,
                rhs: u32_sum_d,
            },
        );
        let acc5 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: acc4,
                rhs: u64_sum_d,
            },
        );
        let acc6 = push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::F64),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::F64,
                lhs: acc5,
                rhs: u16_to_f64,
            },
        );
        push_void(&mut m, b, Op::Return { value: Some(acc6) });
    }

    // Deep chain of 200 alternating `U64 -> F64 -> U64` multi-ref casts to prove
    // linear O(N) AST size and 256 KiB stack safety:
    let (fn_chain, cp) = add_static_func(
        &mut m,
        cls_glob,
        "deepMultiRefCastChain",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::U64)],
        Ty::Static(StaticTy::U64),
        &["x"],
    );
    {
        let b = add_block(&mut m, fn_chain);
        let mut cur = cp[0];
        for _ in 0..100 {
            let as_f64 = push_val(
                &mut m,
                b,
                Ty::Static(StaticTy::F64),
                Op::StaticCast {
                    from: StaticScalarTy::U64,
                    to: StaticScalarTy::F64,
                    src: cur,
                },
            );
            cur = push_val(
                &mut m,
                b,
                Ty::Static(StaticTy::U64),
                Op::StaticCast {
                    from: StaticScalarTy::F64,
                    to: StaticScalarTy::U64,
                    src: as_f64,
                },
            );
        }
        push_void(&mut m, b, Op::Return { value: Some(cur) });
    }

    assert_verified(&m);
    let dec = std::thread::Builder::new()
        .name("ucast-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(move || decompile_module(&m, &EmitOptions::default()))
        .expect("spawn 256k stack thread")
        .join()
        .expect("256k stack thread must not overflow");

    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains("(u32v.toLong() & 4294967295).toFloat()"),
        "U32 -> F32 must zero-extend via toLong() & 4294967295:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("(u32v.toLong() & 4294967295).toDouble()"),
        "U32 -> F64 must zero-extend via toLong() & 4294967295:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("u64v < 0 ? ((u64v >>> 1 | u64v & 1).toFloat() * 2.0f) : u64v.toFloat()")
            || dec
                .text
                .contains("u64v < 0 ? (u64v >>> 1 | u64v & 1).toFloat() * 2.0f : u64v.toFloat()"),
        "U64 -> F32 must preserve bit-63 unsigned sticky rounding:\n{}",
        dec.text
    );
    assert_eq!(
        dec.text.matches("nextU64(u64v)").count(),
        1,
        "effectful operand into multi-ref StaticCast(U64 -> F64) must remain temp-bound once:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("((-1).toLong() >>> 1"),
        "i32-range negative Const::Int64 into U64 -> F64 must widen via (-1).toLong() before >>> 1:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("f32v.toLong().toInt()") && dec.text.contains("f64v.toLong().toInt()"),
        "F32/F64 -> U32 must convert in-range values via .toLong().toInt():\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("(-1).toLong()") && dec.text.contains("(-9223372036854775807 - 1)"),
        "F32/F64 -> U64 must handle [2^63, 2^64) and >= 2^64 unsigned ranges:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("f64v.toInt().toChar().toDouble()"),
        "F64 -> U16 must convert via .toInt().toChar():\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_nested_try_rethrow_labeled_loop_exit_phi_and_wave2_surfaces() {
    let mut m = new_static_module();

    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_err = add_class(
        &mut m,
        "Lstd/core/Error;",
        "Error",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_nullish_arr = add_class(
        &mut m,
        "[Lstd/core/Object;",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_console = add_class(
        &mut m,
        "Lstd/core/Console;",
        "Console",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_console_log, _) = add_static_func(
        &mut m,
        cls_console,
        "log",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_console)),
            Ty::Static(StaticTy::Reference(cls_str)),
            Ty::Static(StaticTy::Reference(cls_nullish_arr)),
        ],
        Ty::Static(StaticTy::Void),
        &["this", "fmt", "rest"],
    );

    // `@interface Meta { reviewers: FixedArray<String> = [] }` with unresolved `"%%annotation-..."`
    // sentinel string degrading cleanly to `[]`.
    let cls_ann = add_class(
        &mut m,
        "LMeta;",
        "Meta",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ANNOTATION,
    );
    add_field(
        &mut m,
        cls_ann,
        "reviewers",
        Ty::Static(StaticTy::Reference(cls_nullish_arr)),
        Modifiers::PUBLIC,
        None,
    );

    let cls_glob = add_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
    );
    let rev_sym = m.sym.intern("reviewers");
    let sentinel_sym = m.sym.intern("ETSGLOBAL%%annotation-Meta-reviewers-0");
    let sentinel_cid = m.consts.intern(Const::String(sentinel_sym));
    let cls_tagged = add_class(
        &mut m,
        "LTaggedService;",
        "TaggedService",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_tagged.index()].super_class = Some(cls_obj);
    m.classes[cls_tagged.index()].annotations.push(Annotation {
        class: cls_ann,
        elements: vec![(rev_sym, AnnValue::Const(sentinel_cid))],
    });

    // 1. Ref strict equality + boolean BitXor `!flag` + Console varargs spread:
    let (fn_helpers, hp) = add_static_func(
        &mut m,
        cls_glob,
        "checkNullishAndLog",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_console)),
            Ty::Static(StaticTy::Reference(cls_obj)),
            Ty::Static(StaticTy::U1),
            Ty::Static(StaticTy::Reference(cls_nullish_arr)),
        ],
        Ty::Static(StaticTy::U1),
        &["con", "val", "flag", "items"],
    );
    {
        let b0 = add_block(&mut m, fn_helpers);
        let b_then = add_block(&mut m, fn_helpers);
        let b_else = add_block(&mut m, fn_helpers);
        let undef_cid = m.consts.intern(Const::Undefined);
        let undef_v = push_val(&mut m, b0, Ty::Any, Op::LoadConst(undef_cid));
        let is_undef = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Eq,
                ty: StaticCmpTy::Ref,
                lhs: hp[1],
                rhs: undef_v,
            },
        );
        push_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: is_undef,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        add_normal_edge(&mut m, b0, b_then);
        add_normal_edge(&mut m, b0, b_else);

        let fmt_v = const_str(&mut m, b_then, cls_str, "empty");
        let _ = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Void),
            Op::CallVirt {
                callee: fn_console_log,
                receiver: hp[0],
                args: Box::new([fmt_v, hp[3]]),
            },
        );
        let true_cid = m.consts.intern(Const::Int64(1));
        let true_v = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::U1),
            Op::LoadConst(true_cid),
        );
        let neg_flag = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::U1),
            Op::StaticBinary {
                op: StaticBinOp::BitXor,
                ty: StaticScalarTy::U1,
                lhs: hp[2],
                rhs: true_v,
            },
        );
        push_void(
            &mut m,
            b_then,
            Op::Return {
                value: Some(neg_flag),
            },
        );
        push_void(&mut m, b_else, Op::Return { value: Some(hp[2]) });
    }

    // 2. Nested `while` loop with header exit-phi bypassed by an in-body `break` (`c17`):
    let (fn_grid, gp) = add_static_func(
        &mut m,
        cls_glob,
        "countGrid",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![Ty::Static(StaticTy::I32)],
        Ty::Static(StaticTy::I32),
        &["limit"],
    );
    {
        let b_entry = add_block(&mut m, fn_grid);
        let b_hdr = add_block(&mut m, fn_grid);
        let b_body = add_block(&mut m, fn_grid);
        let b_step = add_block(&mut m, fn_grid);
        let b_exit = add_block(&mut m, fn_grid);

        let zero = const_i32(&mut m, b_entry, 0);
        let ten = const_i32(&mut m, b_entry, 10);
        push_void(&mut m, b_entry, Op::Branch { dest: b_hdr });
        add_normal_edge(&mut m, b_entry, b_hdr);

        let i_phi_iid = InstId::new(m.insts.len() as u32);
        let i_phi = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op: Op::Phi {
                entries: Vec::new(),
            },
            result: Some(i_phi),
            block: b_hdr,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(i_phi_iid),
            ty: Ty::Static(StaticTy::I32),
        });
        m.block_mut(b_hdr).unwrap().insts.push(i_phi_iid);

        let cond = push_val(
            &mut m,
            b_hdr,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: i_phi,
                rhs: gp[0],
            },
        );
        push_void(
            &mut m,
            b_hdr,
            Op::CondBranch {
                cond,
                true_dest: b_body,
                false_dest: b_exit,
            },
        );
        add_normal_edge(&mut m, b_hdr, b_body);
        add_normal_edge(&mut m, b_hdr, b_exit);

        let hit_cap = push_val(
            &mut m,
            b_body,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ge,
                ty: StaticCmpTy::I32,
                lhs: i_phi,
                rhs: ten,
            },
        );
        push_void(
            &mut m,
            b_body,
            Op::CondBranch {
                cond: hit_cap,
                true_dest: b_exit,
                false_dest: b_step,
            },
        );
        add_normal_edge(&mut m, b_body, b_exit);
        add_normal_edge(&mut m, b_body, b_step);

        let one = const_i32(&mut m, b_step, 1);
        let next_i = push_val(
            &mut m,
            b_step,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: i_phi,
                rhs: one,
            },
        );
        push_void(&mut m, b_step, Op::Branch { dest: b_hdr });
        add_normal_edge(&mut m, b_step, b_hdr);

        m.inst_mut(i_phi_iid).unwrap().op = Op::Phi {
            entries: vec![
                PhiInput::normal(b_entry, zero),
                PhiInput::normal(b_step, next_i),
            ],
        };

        let out_phi = push_val(
            &mut m,
            b_exit,
            Ty::Static(StaticTy::I32),
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_hdr, i_phi),
                    PhiInput::normal(b_body, ten),
                ],
            },
        );
        push_void(
            &mut m,
            b_exit,
            Op::Return {
                value: Some(out_phi),
            },
        );
    }

    // 3. Multi-level `CutTryPlan` nested `try` with intermediate outer continuation (`c16`):
    let (fn_try, tp) = add_static_func(
        &mut m,
        cls_glob,
        "nestedTryStep",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::U1),
            Ty::Static(StaticTy::Reference(cls_err)),
        ],
        Ty::Static(StaticTy::I32),
        &["fail", "err"],
    );
    {
        let b_head = add_block(&mut m, fn_try);
        let b_throw = add_block(&mut m, fn_try);
        let b_ok = add_block(&mut m, fn_try);
        let b_inner_h = add_block(&mut m, fn_try);
        let b_mid = add_block(&mut m, fn_try);
        let b_outer_h = add_block(&mut m, fn_try);
        let b_join = add_block(&mut m, fn_try);

        push_void(
            &mut m,
            b_head,
            Op::CondBranch {
                cond: tp[0],
                true_dest: b_throw,
                false_dest: b_ok,
            },
        );
        add_normal_edge(&mut m, b_head, b_throw);
        add_normal_edge(&mut m, b_head, b_ok);

        push_void(&mut m, b_throw, Op::Throw { value: tp[1] });
        push_void(&mut m, b_throw, Op::Unreachable);
        let v_one = const_i32(&mut m, b_ok, 1);
        push_void(&mut m, b_ok, Op::Branch { dest: b_mid });
        add_normal_edge(&mut m, b_ok, b_mid);

        let exc_in = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_inner_h),
            ty: Ty::Static(StaticTy::Reference(cls_err)),
        });
        let v_two = const_i32(&mut m, b_inner_h, 2);
        push_void(&mut m, b_inner_h, Op::Branch { dest: b_mid });
        add_normal_edge(&mut m, b_inner_h, b_mid);

        // `b_mid` is protected ONLY by the outer try (`b_outer_h`), NOT the inner try!
        let mid_phi = push_val(
            &mut m,
            b_mid,
            Ty::Static(StaticTy::I32),
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_ok, v_one),
                    PhiInput::normal(b_inner_h, v_two),
                ],
            },
        );
        let ten = const_i32(&mut m, b_mid, 10);
        let mid_add = push_val(
            &mut m,
            b_mid,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: mid_phi,
                rhs: ten,
            },
        );
        push_void(&mut m, b_mid, Op::Branch { dest: b_join });
        add_normal_edge(&mut m, b_mid, b_join);

        let exc_out = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_outer_h),
            ty: Ty::Static(StaticTy::Reference(cls_err)),
        });
        let v_neg = const_i32(&mut m, b_outer_h, -1);
        push_void(&mut m, b_outer_h, Op::Branch { dest: b_join });
        add_normal_edge(&mut m, b_outer_h, b_join);

        let res_phi = push_val(
            &mut m,
            b_join,
            Ty::Static(StaticTy::I32),
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_mid, mid_add),
                    PhiInput::normal(b_outer_h, v_neg),
                ],
            },
        );
        push_void(
            &mut m,
            b_join,
            Op::Return {
                value: Some(res_phi),
            },
        );

        for &pb in &[b_head, b_throw] {
            add_exc_edge(&mut m, pb, b_inner_h);
        }
        for &pb in &[b_head, b_throw, b_ok, b_inner_h, b_mid] {
            add_exc_edge(&mut m, pb, b_outer_h);
        }
        m.func_mut(fn_try).unwrap().try_regions.push(TryRegion {
            protected: vec![b_head, b_throw],
            catches: vec![Catch {
                handler: b_inner_h,
                exception: exc_in,
                type_class: Some(cls_err),
            }],
        });
        m.func_mut(fn_try).unwrap().try_regions.push(TryRegion {
            protected: vec![b_head, b_throw, b_ok, b_inner_h, b_mid],
            catches: vec![Catch {
                handler: b_outer_h,
                exception: exc_out,
                type_class: Some(cls_err),
            }],
        });
    }

    assert_verified(&m);
    let d1 = decompile_module(&m, &EmitOptions::default());
    let d2 = decompile_module(&m, &EmitOptions::default());
    assert_eq!(d1.text, d2.text);
    assert!(
        d1.stats.fallback_comments.is_empty(),
        "expected zero fallbacks:\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("@Meta({ reviewers: [] })"),
        "unresolved %%annotation-* array sentinel must degrade cleanly to `[]`:\n{}",
        d1.text
    );
    assert!(
        (d1.text.contains("val === undefined") || d1.text.contains("val !== undefined"))
            && !d1.text.contains("switch (val)"),
        "StaticCompare(Ref) must emit strict `===`/`!==` without collapsing into `switch`:\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("!flag"),
        "boolean BitXor with true must fold to `!flag`:\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("con.log(\"empty\", ...items)"),
        "Console.log FixedArray varargs must spread `...items`:\n{}",
        d1.text
    );
    // `countGrid` must assign both `i_phi` and `10` to `out_phi` without overwriting `10` after the loop!
    let grid_fn = d1
        .text
        .split("function countGrid")
        .nth(1)
        .expect("countGrid emitted");
    let grid_fn = grid_fn
        .split("export function nestedTryStep")
        .next()
        .unwrap_or(grid_fn);
    assert!(
        grid_fn.contains("= 10;"),
        "in-body break branch must preserve `= 10` exit-phi assignment:\n{grid_fn}"
    );
    // `nestedTryStep` must keep `+ 10` (`b_mid`) inside the outer `try` and after the inner `try/catch`!
    let try_fn = d1
        .text
        .split("function nestedTryStep")
        .nth(1)
        .expect("nestedTryStep emitted");
    assert!(
        try_fn.matches("try {").count() >= 2 && try_fn.contains("+ 10"),
        "nested try blocks and intermediate outer-try continuation `+ 10` must be preserved:\n{try_fn}"
    );
}

#[test]
fn static_arkts_bool_array_narrowing_single_field_value_anno_and_enum_anno_values() {
    use erek_ir::consts::TypedArrayTag;

    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_base_enum = add_class(
        &mut m,
        "Lstd/core/BaseEnum;",
        "BaseEnum",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_boxed_bool = add_class(
        &mut m,
        "Lstd/core/Boolean;",
        "Boolean",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_bool_ctor, _) = add_static_func(
        &mut m,
        cls_boxed_bool,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::Void),
        &["this", "v"],
    );
    let cls_bool_arr = add_class(
        &mut m,
        "[Z",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    // `enum Color { RED = 0, GREEN = 1, BLUE = 2 }`
    let cls_color = add_class(
        &mut m,
        "LColor;",
        "Color",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::FINAL,
    );
    m.classes[cls_color.index()].super_class = Some(cls_base_enum);
    for variant in ["RED", "GREEN", "BLUE"] {
        add_field(
            &mut m,
            cls_color,
            variant,
            Ty::Static(StaticTy::Reference(cls_color)),
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::FINAL,
            None,
        );
    }
    let cls_color_arr = add_class(
        &mut m,
        "[LColor;",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    // 1. `@interface MySize { size: int = 10 }` — sole field named `size` (NOT `value`),
    //    invoked via `@MySize(42)` where `.abc` stores element key `"value"`.
    let cls_my_size = add_class(
        &mut m,
        "LMySize;",
        "MySize",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ANNOTATION,
    );
    let c_ten = m.consts.intern(Const::Int32(10));
    add_field(
        &mut m,
        cls_my_size,
        "size",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        Some(c_ten),
    );

    // 2. `@interface PickColor { %%property-value: Color = Color.GREEN }`
    let cls_pick_color = add_class(
        &mut m,
        "LPickColor;",
        "PickColor",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ANNOTATION,
    );
    let c_one = m.consts.intern(Const::Int32(1));
    add_field(
        &mut m,
        cls_pick_color,
        "%%property-value",
        Ty::Static(StaticTy::Reference(cls_color)),
        Modifiers::PUBLIC,
        Some(c_one),
    );

    // 3. `@interface Palette { primary: Color = Color.BLUE; stops: FixedArray<Color> = [Color.RED, Color.BLUE] }`
    let cls_palette = add_class(
        &mut m,
        "LPalette;",
        "Palette",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ANNOTATION,
    );
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_two = m.consts.intern(Const::Int32(2));
    let c_red_blue = m.consts.intern(Const::ArrayLiteral(vec![c_zero, c_two]));
    let c_green_blue = m.consts.intern(Const::ArrayLiteral(vec![c_one, c_two]));
    add_field(
        &mut m,
        cls_palette,
        "primary",
        Ty::Static(StaticTy::Reference(cls_color)),
        Modifiers::PUBLIC,
        Some(c_two),
    );
    add_field(
        &mut m,
        cls_palette,
        "stops",
        Ty::Static(StaticTy::Reference(cls_color_arr)),
        Modifiers::PUBLIC,
        Some(c_red_blue),
    );

    let sym_val = m.sym.intern("value");
    let sym_primary = m.sym.intern("primary");
    let sym_stops = m.sym.intern("stops");
    let c_forty_two_f64 = m.consts.intern(Const::Number(42.0_f64.to_bits()));

    let cls_widget = add_class(
        &mut m,
        "LWidget;",
        "Widget",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_widget.index()].super_class = Some(cls_obj);
    m.classes[cls_widget.index()].annotations.push(Annotation {
        class: cls_my_size,
        elements: vec![(sym_val, AnnValue::Const(c_forty_two_f64))],
    });
    m.classes[cls_widget.index()].annotations.push(Annotation {
        class: cls_pick_color,
        elements: vec![(sym_val, AnnValue::Const(c_two))],
    });
    m.classes[cls_widget.index()].annotations.push(Annotation {
        class: cls_palette,
        elements: vec![
            (sym_primary, AnnValue::Const(c_zero)),
            (sym_stops, AnnValue::Const(c_green_blue)),
        ],
    });

    let cls_glob = add_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
    );
    let (fn_box, bp) = add_static_func(
        &mut m,
        cls_glob,
        "boxBooleans",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_bool_arr)),
            Ty::Static(StaticTy::U1),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::Reference(cls_boxed_bool)),
        &["flags", "a", "b"],
    );
    {
        let b0 = add_block(&mut m, fn_box);
        let b_then = add_block(&mut m, fn_box);
        let b_else = add_block(&mut m, fn_box);

        // `(a | b) != 0` on two `u1` booleans must fold without `!= 0`.
        let bor = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::BitOr,
                ty: StaticScalarTy::I32,
                lhs: bp[1],
                rhs: bp[2],
            },
        );
        let z0 = const_i32(&mut m, b0, 0);
        let cond_or = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::I32,
                lhs: bor,
                rhs: z0,
            },
        );
        push_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: cond_or,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        add_normal_edge(&mut m, b0, b_then);
        add_normal_edge(&mut m, b0, b_else);

        // `b_then`: `LoadElem` (`StaticElemTy::I8`, i.e. `ldarr.8`) from `[Z` (`FixedArray<boolean>`)
        // passed to `Boolean.<ctor>(this, u1)` must NOT emit `!= 0`.
        let i0 = const_i32(&mut m, b_then, 0);
        let elem_z = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::I32),
            Op::LoadElem {
                arr: bp[0],
                idx: i0,
                elem_ty: StaticElemTy::I8,
            },
        );
        let boxed_z = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Op::NewObject {
                class: cls_boxed_bool,
            },
        );
        let _ = push_val(
            &mut m,
            b_then,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_bool_ctor,
                args: Box::new([boxed_z, elem_z]),
            },
        );
        push_void(
            &mut m,
            b_then,
            Op::Return {
                value: Some(boxed_z),
            },
        );

        // `b_else`: `LoadElem` (`StaticElemTy::I8`) from `Op::AllocArray` (`TypedArrayTag::U1`)
        // passed to `Boolean.<ctor>(this, u1)` must also NOT emit `!= 0`.
        let c_true = m.consts.intern(Const::Int32(1));
        let c_false = m.consts.intern(Const::Int32(0));
        let c_u1_arr = m.consts.intern(Const::TypedArrayLiteral {
            tag: TypedArrayTag::U1,
            items: vec![c_true, c_false],
        });
        let lit_arr = push_val(
            &mut m,
            b_else,
            Ty::Any,
            Op::AllocArray {
                shape: Some(c_u1_arr),
            },
        );
        let j1 = const_i32(&mut m, b_else, 1);
        let elem_lit = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::I32),
            Op::LoadElem {
                arr: lit_arr,
                idx: j1,
                elem_ty: StaticElemTy::I8,
            },
        );
        let boxed_lit = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Op::NewObject {
                class: cls_boxed_bool,
            },
        );
        let _ = push_val(
            &mut m,
            b_else,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_bool_ctor,
                args: Box::new([boxed_lit, elem_lit]),
            },
        );
        push_void(
            &mut m,
            b_else,
            Op::Return {
                value: Some(boxed_lit),
            },
        );
    }

    assert_verified(&m);
    let d1 = decompile_module(&m, &EmitOptions::default());
    let d2 = decompile_module(&m, &EmitOptions::default());
    assert_eq!(d1.text, d2.text);
    assert!(
        d1.stats.fallback_comments.is_empty(),
        "expected zero fallbacks:\n{}",
        d1.text
    );
    assert!(
        !d1.text.contains("!= 0") && !d1.text.contains("== 0"),
        "boolean array loads and `u1 | u1` must never emit `!= 0` / `== 0` against int `0`:\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("@MySize(42)"),
        "single-field `@interface MySize {{ size: int }}` must format `\"value\"` element against sole `int` field (42, not 42.0):\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("value: Color = Color.GREEN")
            && d1.text.contains("@PickColor(Color.BLUE)"),
        "`%%property-value` enum `@interface` must resolve both default initializer and `@PickColor(Color.BLUE)`:\n{}",
        d1.text
    );
    assert!(
        d1.text.contains("primary: Color = Color.BLUE")
            && d1
                .text
                .contains("stops: FixedArray<Color> = [Color.RED, Color.BLUE]")
            && d1
                .text
                .contains("@Palette({ primary: Color.RED, stops: [Color.GREEN, Color.BLUE] })"),
        "enum and FixedArray<Color> `@interface` defaults and `@Palette(...)` values must format as `Color.*`:\n{}",
        d1.text
    );
}

#[test]
fn static_arkts_checkcast_object_vs_nullcheck_string_fixed_array_u8_and_supertype_bool_byname() {
    use erek_ir::consts::TypedArrayTag;

    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_u8_arr = add_class(
        &mut m,
        "[H",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str_arr = add_class(
        &mut m,
        "[Lstd/core/String;",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_boxed_bool = add_class(
        &mut m,
        "Lstd/core/Boolean;",
        "Boolean",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_bool_ctor, _) = add_static_func(
        &mut m,
        cls_boxed_bool,
        "<ctor>",
        FunctionKind::Constructor,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Ty::Static(StaticTy::U1),
        ],
        Ty::Static(StaticTy::Void),
        &["this", "v"],
    );

    let cls_base = add_class(
        &mut m,
        "LBaseToggle;",
        "BaseToggle",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_base.index()].super_class = Some(cls_obj);
    add_field(
        &mut m,
        cls_base,
        "active",
        Ty::Static(StaticTy::U1),
        Modifiers::PUBLIC,
        None,
    );
    let cls_derived = add_class(
        &mut m,
        "LDerivedToggle;",
        "DerivedToggle",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_derived.index()].super_class = Some(cls_base);

    let cls_conf_a = add_class(
        &mut m,
        "LConflictA;",
        "ConflictA",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_conf_a.index()].super_class = Some(cls_obj);
    add_field(
        &mut m,
        cls_conf_a,
        "status",
        Ty::Static(StaticTy::U1),
        Modifiers::PUBLIC,
        None,
    );
    let cls_conf_b = add_class(
        &mut m,
        "LConflictB;",
        "ConflictB",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_conf_b.index()].super_class = Some(cls_obj);
    add_field(
        &mut m,
        cls_conf_b,
        "status",
        Ty::Static(StaticTy::I32),
        Modifiers::PUBLIC,
        None,
    );

    let cls_glob = add_class(
        &mut m,
        "LETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
        Modifiers::PUBLIC | Modifiers::ABSTRACT,
    );

    let (fn_probe, pp) = add_static_func(
        &mut m,
        cls_glob,
        "probeStaticSemantics",
        FunctionKind::Function,
        FuncRole::Normal,
        Modifiers::PUBLIC | Modifiers::STATIC,
        vec![
            Ty::Static(StaticTy::Reference(cls_obj)),
            Ty::Static(StaticTy::Reference(cls_derived)),
            Ty::Static(StaticTy::Reference(cls_u8_arr)),
        ],
        Ty::Static(StaticTy::U1),
        &["anyVal", "derived", "ubytes"],
    );
    {
        let b0 = add_block(&mut m, fn_probe);

        let _cast_obj = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(cls_obj)),
            Op::CheckCast {
                val: pp[0],
                target: cls_obj,
                non_null: true,
            },
        );
        push_void(&mut m, b0, Op::EtsNullCheck { val: pp[1] });

        let s1 = m.sym.intern("one");
        let s2 = m.sym.intern("two");
        let cs1 = m.consts.intern(Const::String(s1));
        let cs2 = m.consts.intern(Const::String(s2));
        let c_str_arr = m.consts.intern(Const::TypedArrayLiteral {
            tag: TypedArrayTag::String,
            items: vec![cs1, cs2],
        });
        let str_arr = push_val(
            &mut m,
            b0,
            Ty::Any,
            Op::AllocArray {
                shape: Some(c_str_arr),
            },
        );
        let is_str_fixed = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticInstanceOf {
                val: str_arr,
                target: cls_str_arr,
            },
        );

        let i0 = const_i32(&mut m, b0, 0);
        let u8_elem = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::LoadElem {
                arr: pp[2],
                idx: i0,
                elem_ty: StaticElemTy::U8,
            },
        );
        let c200 = const_i32(&mut m, b0, 200);
        let u8_lt = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::U32,
                lhs: u8_elem,
                rhs: c200,
            },
        );

        let sym_active = m.sym.intern("active");
        let inherited_active = push_val(
            &mut m,
            b0,
            Ty::Any,
            Op::EtsLoadByName {
                obj: pp[1],
                field: sym_active,
            },
        );
        let box1 = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Op::NewObject {
                class: cls_boxed_bool,
            },
        );
        let _ = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_bool_ctor,
                args: Box::new([box1, inherited_active]),
            },
        );

        let sym_status = m.sym.intern("status");
        let ambig_status = push_val(
            &mut m,
            b0,
            Ty::Any,
            Op::EtsLoadByName {
                obj: pp[0],
                field: sym_status,
            },
        );
        let box2 = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(cls_boxed_bool)),
            Op::NewObject {
                class: cls_boxed_bool,
            },
        );
        let _ = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Void),
            Op::CallStatic {
                callee: fn_bool_ctor,
                args: Box::new([box2, ambig_status]),
            },
        );

        let _ = cls_str;
        let combined = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::BitAnd,
                ty: StaticScalarTy::I32,
                lhs: is_str_fixed,
                rhs: u8_lt,
            },
        );
        let z0 = const_i32(&mut m, b0, 0);
        let ret_b = push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::U1),
            Op::StaticCompare {
                op: StaticCmpOp::Ne,
                ty: StaticCmpTy::I32,
                lhs: combined,
                rhs: z0,
            },
        );
        push_void(&mut m, b0, Op::Return { value: Some(ret_b) });
    }

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains("anyVal as Object;"),
        "`CheckCast(non_null: true, Object)` must emit `anyVal as Object;`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("derived!;"),
        "`Op::EtsNullCheck` must emit `derived!;`:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("[\"one\", \"two\"] as FixedArray<string>"),
        "`TypedArrayTag::String` must emit `as FixedArray<string>`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("new Boolean(derived.active)")
            || dec.text.contains("new Boolean(active)"),
        "inherited supertype boolean field via `EtsLoadByName` must pass without `!= 0`:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("status != 0"),
        "ambiguous `status` (`boolean` vs `int` across classes) on `Object` must keep `!= 0`:\n{}",
        dec.text
    );
}

#[test]
fn static_arkts_annotation_nullptr_and_enum_array_null_rendering() {
    let mut m = new_static_module();
    let cls_obj = add_class(
        &mut m,
        "Lstd/core/Object;",
        "Object",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str = add_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_str_arr = add_class(
        &mut m,
        "[Lstd/core/String;",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let cls_base_enum = add_class(
        &mut m,
        "Lstd/core/BaseEnum;",
        "BaseEnum",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    // `enum MyEnum { A = 0, B = 1 }`
    let cls_enum = add_class(
        &mut m,
        "LMyEnum;",
        "MyEnum",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::FINAL,
    );
    m.classes[cls_enum.index()].super_class = Some(cls_base_enum);
    for variant in ["A", "B"] {
        add_field(
            &mut m,
            cls_enum,
            variant,
            Ty::Static(StaticTy::Reference(cls_enum)),
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::FINAL,
            None,
        );
    }
    let cls_enum_arr = add_class(
        &mut m,
        "[LMyEnum;",
        "FixedArray",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );

    let cls_null_anno = add_class(
        &mut m,
        "LNullMeta;",
        "NullMeta",
        ClassRole::Normal,
        Modifiers::PUBLIC | Modifiers::ANNOTATION,
    );
    let c_zero = m.consts.intern(Const::Int32(0));
    let c_null = m.consts.intern(Const::Null);
    let c_undef = m.consts.intern(Const::Undefined);
    let c_null_arr = m.consts.intern(Const::ArrayLiteral(vec![c_null]));
    let c_enum_and_null = m.consts.intern(Const::ArrayLiteral(vec![c_zero, c_null]));

    add_field(
        &mut m,
        cls_null_anno,
        "label",
        Ty::Static(StaticTy::Reference(cls_str)),
        Modifiers::PUBLIC,
        None,
    );
    add_field(
        &mut m,
        cls_null_anno,
        "voidSlot",
        Ty::Static(StaticTy::Reference(cls_obj)),
        Modifiers::PUBLIC,
        None,
    );
    add_field(
        &mut m,
        cls_null_anno,
        "tags",
        Ty::Static(StaticTy::Reference(cls_str_arr)),
        Modifiers::PUBLIC,
        None,
    );
    add_field(
        &mut m,
        cls_null_anno,
        "choices",
        Ty::Static(StaticTy::Reference(cls_enum_arr)),
        Modifiers::PUBLIC,
        Some(c_enum_and_null),
    );

    let sym_label = m.sym.intern("label");
    let sym_void = m.sym.intern("voidSlot");
    let sym_tags = m.sym.intern("tags");
    let sym_choices = m.sym.intern("choices");

    let cls_holder = add_class(
        &mut m,
        "LHolder;",
        "Holder",
        ClassRole::Normal,
        Modifiers::PUBLIC,
    );
    m.classes[cls_holder.index()].super_class = Some(cls_obj);
    m.classes[cls_holder.index()].annotations.push(Annotation {
        class: cls_null_anno,
        elements: vec![
            (sym_label, AnnValue::Const(c_null)),
            (sym_void, AnnValue::Const(c_undef)),
            (sym_tags, AnnValue::Const(c_null_arr)),
            (sym_choices, AnnValue::Const(c_enum_and_null)),
        ],
    });
    add_field(
        &mut m,
        cls_holder,
        "items",
        Ty::Static(StaticTy::Reference(cls_enum_arr)),
        Modifiers::PUBLIC | Modifiers::STATIC,
        Some(c_enum_and_null),
    );

    assert_verified(&m);
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(dec.stats.fallback_comments.is_empty(), "{}", dec.text);
    assert!(
        dec.text.contains(
            "@NullMeta({ label: null, voidSlot: undefined, tags: [null], choices: [MyEnum.A, null] })"
        ),
        "annotation scalar/array Const::Null must render `null`, Const::Undefined `undefined`, and enum+null `[MyEnum.A, null]`:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("choices: FixedArray<MyEnum> = [MyEnum.A, null]")
            && dec
                .text
                .contains("static items: FixedArray<MyEnum> = [MyEnum.A, null];"),
        "static enum array initializers with `[EnumMember, Const::Null]` must render `[MyEnum.A, null]`:\n{}",
        dec.text
    );
}
