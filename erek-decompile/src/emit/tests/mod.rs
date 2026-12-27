#[allow(
    unused_imports,
    reason = "emit unit tests import sibling submodule items via wildcard"
)]
use super::{decl::*, expr::*, *};
use erek_ir::function::{Block, FunctionData, Inst, Value};
use erek_ir::id::{BlockId, ClassId, InstId, ValueId};
use erek_ir::module::ClassData;
use erek_ir::{Const, PhiInput, SwitchCase as IrSwitchCase};

// ── Hand-built module scaffolding (mirrors tests/common) ─────────

pub(super) fn mk_module() -> Module {
    let mut m = Module::new();
    let name = m.sym.intern("Ltest;");
    m.classes.push(ClassData::new(name, name));
    m
}

/// A fresh function with one empty entry block.
pub(super) fn add_fn(m: &mut Module, name: &str) -> FuncId {
    let sym = m.sym.intern(name);
    let id = FuncId::new(m.functions.len() as u32);
    m.functions.push(FunctionData::new(
        ClassId::new(0),
        sym,
        FunctionKind::Function,
    ));
    let b = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(id).unwrap().blocks.push(b);
    id
}

/// A fresh function whose entry block is `[return]`.
pub(super) fn add_ret_fn(m: &mut Module, name: &str) -> FuncId {
    let id = add_fn(m, name);
    let b = entry_of(m, id);
    push_inst(m, b, Op::Return { value: None });
    id
}

pub(super) fn entry_of(m: &Module, f: FuncId) -> BlockId {
    m.func(f).unwrap().blocks[0]
}

pub(super) fn push_inst(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let id = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.block_mut(b).unwrap().insts.push(id);
    id
}

pub(super) fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
    let inst = push_inst(m, b, op);
    let val = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Inst(inst),
        ty: Ty::Any,
    });
    m.inst_mut(inst).unwrap().result = Some(val);
    val
}

pub(super) fn add_param(m: &mut Module, f: FuncId) -> ValueId {
    let idx = m.func(f).unwrap().params.len() as u16;
    let val = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(idx),
        ty: Ty::Any,
    });
    m.func_mut(f).unwrap().params.push(val);
    val
}

// ── Emitter scaffolding ──────────────────────────────────────────

pub(super) fn emitter<'m>(module: &'m Module, opts: &'m EmitOptions) -> Emitter<'m> {
    Emitter::new_internal(module, None, opts, module.dialect)
}

/// Print one expression at precedence 0 with default options.
pub(super) fn ex(module: &Module, e: &Expr) -> String {
    let opts = EmitOptions::default();
    let mut em = emitter(module, &opts);
    let mut s = String::new();
    em.expr(e, 0, &mut s);
    s
}

pub(super) fn id(s: &str) -> Expr {
    Expr::Ident(s.to_string())
}

pub(super) fn num(x: f64) -> Expr {
    Expr::Lit(Lit::Number(x.to_bits()))
}

pub(super) fn bx(e: Expr) -> Box<Expr> {
    Box::new(e)
}

// ── Unary leaf arms (2077-2088, 2109-2111, 2121-2123) ────────────

#[test]
fn unary_leaf_arms() {
    let m = mk_module();
    assert_eq!(
        ex(
            &m,
            &Expr::Unary {
                op: UnOp::LogicalNot,
                operand: bx(id("x")),
            },
        ),
        "!x"
    );
    assert_eq!(
        ex(
            &m,
            &Expr::Unary {
                op: UnOp::Void,
                operand: bx(id("x")),
            },
        ),
        "void x"
    );
    // A unary operand of the `+`-forms is parenthesized (the
    // `++x`/`--x` ambiguity rule).
    let unary_minus = || Expr::Unary {
        op: UnOp::Minus,
        operand: bx(id("x")),
    };
    assert_eq!(
        ex(
            &m,
            &Expr::Unary {
                op: UnOp::ToNumeric,
                operand: bx(unary_minus()),
            },
        ),
        "-(-(-x)) /*ToNumeric*/"
    );
    assert_eq!(
        ex(
            &m,
            &Expr::Unary {
                op: UnOp::Minus,
                operand: bx(unary_minus()),
            },
        ),
        "-(-x)"
    );
}

// ── `**` with a unary left operand (1476-1478) ───────────────────

#[test]
fn exp_unary_left_parens() {
    let m = mk_module();
    let e = Expr::Binary {
        op: BinOp::Exp,
        left: bx(Expr::Unary {
            op: UnOp::Minus,
            operand: bx(id("x")),
        }),
        right: bx(id("y")),
    };
    assert_eq!(ex(&m, &e), "(-x) ** y");
}

// ── RegExp emission (1491-1500; the emit-level regex golden) ─────

#[test]
fn regexp_emission() {
    let m = mk_module();
    // Plain pool identity: `/` is escaped.
    let e = Expr::RegExp {
        pattern: "a/b".to_string(),
        flags: "gi".to_string(),
    };
    assert_eq!(ex(&m, &e), "/a\\/b/gi");
    let e2 = Expr::RegExp {
        pattern: "\\uD800/b".to_string(),
        flags: String::new(),
    };
    assert_eq!(ex(&m, &e2), "/\\uD800\\/b/");
}

// ── ObjectBuild entry arms (1520-1525, 1530-1533, 1551) ──────────

#[test]
fn object_build_computed_and_proto() {
    let m = mk_module();
    let e = Expr::ObjectBuild {
        entries: vec![
            ObjEntry::Computed(id("k"), num(1.0)),
            ObjEntry::Proto(id("p")),
        ],
    };
    assert_eq!(ex(&m, &e), "{[k]: 1.0, __proto__: p}");
}

#[test]
fn object_build_method_nonclosure() {
    let m = mk_module();
    // A non-closure method value prints as `key: value` (no
    // [[HomeObject]] concern); an illegal key takes string form.
    let e = Expr::ObjectBuild {
        entries: vec![
            ObjEntry::Method("m".to_string(), Expr::Lit(Lit::Null)),
            ObjEntry::Method("1x".to_string(), Expr::Lit(Lit::Null)),
        ],
    };
    assert_eq!(ex(&m, &e), "{m: null, \"1x\": null}");
}

// ── Anonymous non-arrow closure (1638-1639) ──────────────────────

#[test]
fn anonymous_non_arrow_closure() {
    let mut m = mk_module();
    let f = add_ret_fn(&mut m, "f");
    let e = Expr::Closure {
        body: f,
        name: String::new(),
        kind: FunctionKind::Function,
        captures: Vec::new(),
    };
    assert_eq!(ex(&m, &e), "function () {\n  return;\n}");
}

// ── SelfFunction (1739) ──────────────────────────────────────────

#[test]
fn self_function_emission() {
    let m = mk_module();
    assert_eq!(ex(&m, &Expr::SelfFunction("foo".to_string())), "foo");
    // A mangled internal name is sanitized.
    assert_eq!(ex(&m, &Expr::SelfFunction("#*#f".to_string())), "___f");
}

// ── TemplateObject non-string quasis (1764, 1792) ────────────────

#[test]
fn template_object_non_string_quasis() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    // A non-string raw quasi defeats the raw path; a non-string
    // cooked quasi renders via the literal renderer.
    let e = Expr::TemplateObject {
        raw: Some(vec![Lit::Null]),
        cooked: Some(vec![Lit::Number(1.0f64.to_bits())]),
    };
    em.expr(&e, 0, &mut out);
    assert_eq!(out, "\"1.0\" /*template: raw absent, cooked-only*/");
    assert_eq!(em.stats.fallback_comments["GetTemplateObject"], 1);
    assert!(em.current_fn_has_fallback);
}

// ── SetObjectWithProto (1886-1892) ───────────────────────────────

#[test]
fn set_object_with_proto_emission() {
    let m = mk_module();
    let e = Expr::SetObjectWithProto {
        obj: bx(id("o")),
        proto: bx(id("p")),
    };
    assert_eq!(
        ex(&m, &e),
        "Object.setPrototypeOf(o, p) /*NOT identical: no-setter semantics*/"
    );
}

// ── DefineGetterSetter with both accessors (1926) ────────────────

#[test]
fn define_getter_setter_both_accessors() {
    let m = mk_module();
    let e = Expr::DefineGetterSetter {
        obj: bx(id("o")),
        key: bx(Expr::Lit(Lit::String("k".to_string()))),
        getter: bx(id("g")),
        setter: bx(id("s")),
    };
    assert_eq!(
        ex(&m, &e),
        "Object.defineProperty(o, \"k\", { get: g, set: s, configurable: true }) /*DefineGetterSetterByValue: approximate*/"
    );
}

// ── WILD-ONLY arms (1741-1745, 1879-1885, 1893-1898) ─────────────

#[test]
fn wild_only_plumbing_arms() {
    let m = mk_module();
    assert_eq!(
        ex(&m, &Expr::RestArgs { start_index: 1 }),
        "[...arguments].slice(1) /*CopyRestArgs*/"
    );
    let cdp = Expr::CopyDataProps {
        dst: bx(id("d")),
        src: bx(id("s")),
    };
    assert_eq!(
        ex(&m, &cdp),
        "Object.assign(d, s) /*CopyDataProps: approximate outside a literal*/"
    );
    let asp = Expr::ArraySpread {
        dst: bx(id("a")),
        index: bx(num(0.0)),
        src: bx(id("s")),
    };
    assert_eq!(
        ex(&m, &asp),
        "a.push(...s) /*ArraySpread: result=new-index*/"
    );
}

// ── Apply without `this` (2021) + SuperSpread multi-arg (2037) ───

#[test]
fn apply_without_this_and_superspread_multi_arg() {
    let m = mk_module();
    let apply = Expr::Call {
        callee: bx(id("f")),
        this: None,
        args: vec![id("a")],
        kind: CallKind::Apply,
    };
    assert_eq!(ex(&m, &apply), "f.apply(undefined, a)");
    let sup = Expr::Call {
        callee: bx(Expr::SuperMarker),
        this: None,
        args: vec![id("a"), id("b")],
        kind: CallKind::SuperSpread,
    };
    assert_eq!(ex(&m, &sup), "super(...a, b)");
}

// ── render_lit_js MethodRef/Array/Object arms (2164-2180) ────────

#[test]
fn render_lit_js_methodref_shapes() {
    let m = mk_module();
    assert_eq!(
        ex(&m, &Expr::Lit(Lit::MethodRef(FuncId::new(3)))),
        "undefined /*method fn#3*/"
    );
    let arr = Expr::Lit(Lit::Array(vec![
        Lit::MethodRef(FuncId::new(3)),
        Lit::Number(2.0f64.to_bits()),
    ]));
    assert_eq!(ex(&m, &arr), "[undefined /*method fn#3*/, 2.0]");
    let obj = Expr::Lit(Lit::Object(vec![
        (Lit::String("k".to_string()), Lit::MethodRef(FuncId::new(3))),
        (
            Lit::String("bad key".to_string()),
            Lit::Number(1.0f64.to_bits()),
        ),
    ]));
    assert_eq!(
        ex(&m, &obj),
        "{k: undefined /*method fn#3*/, \"bad key\": 1.0}"
    );
}

// ── ERR: private ops out of class (1412-1423, 1430-1439) ─────────

#[test]
fn private_ops_out_of_class_loud_fallbacks() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    let load = Expr::PrivateLoad {
        object: bx(id("o")),
        name: "x".to_string(),
    };
    em.expr(&load, 0, &mut out);
    assert_eq!(out, "o[\"x\"] /*private #x — out-of-class*/");
    assert_eq!(em.stats.fallback_comments["LoadPrivate(out-of-class)"], 1);
    assert!(em.current_fn_has_fallback);
    out.clear();
    let test = Expr::PrivateTest {
        object: bx(id("o")),
        name: "x".to_string(),
    };
    em.expr(&test, 0, &mut out);
    assert_eq!(out, "(\"x\" in o) /*private test — out-of-class*/");
    assert_eq!(em.stats.fallback_comments["TestPrivate(out-of-class)"], 1);
    // Contrast: inside a class body the true private syntax prints.
    let mut em2 = emitter(&m, &opts);
    em2.class_depth = 1;
    out.clear();
    em2.expr(&load, 0, &mut out);
    assert_eq!(out, "o.#x");
    out.clear();
    em2.expr(&test, 0, &mut out);
    assert_eq!(out, "#x in o");
}

// ── ERR: structurer-residue statements (1065-1086) ───────────────

#[test]
fn structurer_residue_statements() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_stmt(
        &Stmt::Branch {
            dest: BlockId::new(5),
        },
        0,
        &mut out,
    );
    em.emit_stmt(
        &Stmt::CondBranch {
            cond: id("c"),
            true_dest: BlockId::new(1),
            false_dest: BlockId::new(2),
        },
        0,
        &mut out,
    );
    em.emit_stmt(
        &Stmt::CatchBind {
            name: "e".to_string(),
        },
        0,
        &mut out,
    );
    assert_eq!(
        out,
        "/* branch B5 (structurer residue) */\n/* cond-branch B1/B2 (structurer residue) */\n/* catch-bind e (projection residue) */\n"
    );
}

// ── ERR: Stmt::Fallback loud comment (1094-1101) ─────────────────

#[test]
fn stmt_fallback_loud_comment() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_stmt(
        &Stmt::Fallback {
            op: "XOp",
            note: "no surface form",
            loc: Some(Loc {
                line: 9,
                column: Some(3),
            }),
        },
        0,
        &mut out,
    );
    em.emit_stmt(
        &Stmt::Fallback {
            op: "YOp",
            note: "plain",
            loc: None,
        },
        0,
        &mut out,
    );
    assert_eq!(
        out,
        "/* fallback XOp: no surface form @9:3 */\n/* fallback YOp: plain */\n"
    );
    assert_eq!(em.stats.fallback_comments["XOp"], 1);
    assert_eq!(em.stats.fallback_comments["YOp"], 1);
    assert!(em.current_fn_has_fallback);
}

// ── Leaf arms: Destructure rename (811), Decl without value (831) ─

#[test]
fn leaf_destructure_rename_and_bare_decl() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    em.emit_leaf(
        &Leaf::Destructure {
            obj: id("o"),
            keys: vec![
                ("a".to_string(), "a".to_string()),
                ("b".to_string(), "c".to_string()),
            ],
            rest: "r".to_string(),
        },
        0,
        &mut out,
    );
    assert_eq!(out, "const {a, b: c, ...r} = o;\n");
    out.clear();
    em.emit_leaf(
        &Leaf::Decl {
            name: "x".to_string(),
            mutable: true,
            value: None,
        },
        0,
        &mut out,
    );
    assert_eq!(out, "let x;\n");
}

// ── Line anchors (854-856, 1125-1132) ────────────────────────────

#[test]
fn line_anchor_option() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "f");
    let b = entry_of(&m, f);
    let v = emit_val(&mut m, b, Op::LoadGlobalObject);
    let ValueDef::Inst(iid) = m.values[v.index()].def else {
        panic!("inst-defined value")
    };
    m.inst_mut(iid).unwrap().loc = Some(Loc {
        line: 42,
        column: None,
    });
    // A param-defined value has no defining inst: no anchor.
    let p = add_param(&mut m, f);
    // An inst without a source location: no anchor.
    let v2 = emit_val(&mut m, b, Op::LoadGlobalObject);
    let opts = EmitOptions {
        line_anchors: true,
        ..EmitOptions::default()
    };
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    let decl = |name: &str, value_id: ValueId| Stmt::Declare {
        name: name.to_string(),
        mutable: false,
        value: Expr::GlobalThis,
        value_id,
    };
    em.emit_stmt(&decl("t", v), 0, &mut out);
    assert_eq!(out, "// line 42\nconst t = globalThis;\n");
    out.clear();
    em.emit_stmt(&decl("u", p), 0, &mut out);
    assert_eq!(out, "const u = globalThis;\n");
    out.clear();
    em.emit_stmt(&decl("w", v2), 0, &mut out);
    assert_eq!(out, "const w = globalThis;\n");
}

// ── Object-literal statement parens (924) ────────────────────────

#[test]
fn object_literal_statement_parens() {
    let m = mk_module();
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    let obj = Expr::ObjectLit {
        entries: vec![(Lit::String("a".to_string()), Lit::Number(1.0f64.to_bits()))],
    };
    em.emit_stmt(&Stmt::Expr(obj), 0, &mut out);
    assert_eq!(out, "({a: 1.0});\n");
}

// ── Quoted class method key (1353) + member-buffer walk ──────────

#[test]
fn class_method_quoted_key() {
    let mut m = mk_module();
    let ctor = add_ret_fn(&mut m, "C");
    let m_fn = add_ret_fn(&mut m, "meth");
    let key = m.sym.intern("1bad");
    let ckey = m.consts.intern(Const::String(key));
    let cmfn = m.consts.intern(Const::method_ref(m_fn));
    let members = m.consts.push_array(vec![ckey, cmfn]);
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);
    let mut out = String::new();
    let decl = Stmt::Declare {
        name: "C".to_string(),
        mutable: false,
        value: Expr::Class {
            ctor,
            name: "C".to_string(),
            heritage: None,
            member_buffer: members,
            members: vec![crate::expr::ClassMember {
                name: "1bad".to_string(),
                func: m_fn,
                attrs: None,
            }],
            sendable: false,
        },
        value_id: ValueId::new(0),
    };
    em.emit_stmt(&decl, 0, &mut out);
    assert_eq!(
        out,
        "class C {\n  constructor() {\n    return;\n  }\n  \"1bad\"() {\n    return;\n  }\n}\n"
    );
    assert_eq!(em.stats.classes, 1);
    assert_eq!(em.stats.class_methods, 1);
}

// ── module_facing_name sanitize arm (344) ────────────────────────

#[test]
fn module_facing_name_sanitize() {
    let mut m = mk_module();
    let x = m.sym.intern("x");
    let imp = m.sym.intern("has space");
    let req = m.sym.intern("m");
    m.imports.push(ImportDecl::Regular {
        local_name: x,
        import_name: imp,
        module_request: req,
    });
    let bad = m.sym.intern("bad name");
    m.exports.push(ExportDecl::Local {
        local_name: x,
        export_name: bad,
    });
    let out = decompile_module(&m, &EmitOptions::default());
    assert!(
        out.text
            .contains("import { \"has space\" as x } from \"m\";\n")
    );
    assert!(out.text.contains("export { x as \"bad name\" };\n"));
}

// ── collect_method_refs const shapes (383-385, 393-394, 410-413) ──

#[test]
fn consumed_functions_const_shapes() {
    let mut m = mk_module();
    let ctor_a = add_fn(&mut m, "CA");
    let m_a = add_fn(&mut m, "ma");
    let ctor_b = add_fn(&mut m, "CB");
    let m_b = add_fn(&mut m, "mb");
    let ctor_c = add_fn(&mut m, "CC");
    let m_c = add_fn(&mut m, "mc");
    let holder = add_fn(&mut m, "h");
    let hb = entry_of(&m, holder);
    let key = m.sym.intern("k");
    let ckey = m.consts.intern(Const::String(key));
    let cmb = m.consts.intern(Const::method_ref(m_b));
    let cmc = m.consts.intern(Const::method_ref(m_c));
    // Bare MethodRef members constant (383-385).
    let cid_a = m.consts.push(Const::method_ref(m_a));
    // Flat ObjectLiteral members (393-394 via the const walker).
    let cid_b = m.consts.push_object([erek_ir::ObjectEntry::new(ckey, cmb)]);
    // ObjectLiteral NESTED in an ArrayLiteral (410-413).
    let nested_obj = m.consts.push_object([erek_ir::ObjectEntry::new(ckey, cmc)]);
    let cid_c = m.consts.push_array(vec![nested_obj]);
    for (ctor, members) in [(ctor_a, cid_a), (ctor_b, cid_b), (ctor_c, cid_c)] {
        emit_val(
            &mut m,
            hb,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
    }
    let consumed = consumed_functions(&m);
    for f in [ctor_a, m_a, ctor_b, m_b, ctor_c, m_c] {
        assert!(consumed.contains(&f), "fn#{f:?} consumed");
    }
    assert!(!consumed.contains(&holder));
}

// ── ty_ts variants (2390-2427) ───────────────────────────────────

#[test]
fn ty_ts_variants() {
    let mut m = mk_module();
    // A descriptor class name unwraps to its simple TS name.
    m.classes[0].name = m.sym.intern("Lfoo/Bar;");
    assert_eq!(ty_ts(&m, &Ty::Any), "any");
    assert_eq!(ty_ts(&m, &Ty::Unknown), "unknown");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Undefined)), "undefined");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Null)), "null");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Bool)), "boolean");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Number)), "number");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::String)), "string");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Symbol)), "symbol");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::BigInt)), "bigint");
    assert_eq!(ty_ts(&m, &Ty::DynPrim(DynPrim::Object)), "object");
    assert_eq!(
        ty_ts(
            &m,
            &Ty::union(vec![
                Ty::DynPrim(DynPrim::Number),
                Ty::DynPrim(DynPrim::String),
            ]),
        ),
        "number | string"
    );
    assert_eq!(ty_ts(&m, &Ty::Static(StaticTy::Void)), "void");
    assert_eq!(
        ty_ts(&m, &Ty::Static(StaticTy::Reference(ClassId::new(0)))),
        "Bar"
    );
    // The ArkTS numeric statics all surface as `number`.
    assert_eq!(ty_ts(&m, &Ty::Static(StaticTy::F64)), "number");
    assert_eq!(ty_ts(&m, &Ty::Static(StaticTy::I8)), "number");
}

// ── params_ret signature edge cases (2448, 2463-2465, 2468) ──────

#[test]
fn params_ret_signature_edges() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "g");
    let opts = EmitOptions {
        ts: true,
        ..EmitOptions::default()
    };
    let rf = |kind: FunctionKind, params: &[&str]| RecoveredFunc {
        func: f,
        name: "g".to_string(),
        kind,
        params: params.iter().map(|s| s.to_string()).collect(),
        hidden_params: 0,
        blocks: Vec::new(),
        histogram: BTreeMap::new(),
    };
    // Misaligned declaration: annotate nothing (honest skip).
    m.func_mut(f).unwrap().sig = Some(Signature {
        return_ty: None,
        param_tys: vec![Ty::Any, Ty::Any],
    });
    let em = emitter(&m, &opts);
    assert_eq!(
        em.params_ret(&rf(FunctionKind::Function, &["x"])),
        EmittedParamsRet {
            params: "x".to_string(),
            ret_annotation: String::new(),
        }
    );
    // TS forbids a return annotation on constructors.
    m.func_mut(f).unwrap().sig = Some(Signature {
        return_ty: Some(Ty::Any),
        param_tys: Vec::new(),
    });
    let em = emitter(&m, &opts);
    assert_eq!(
        em.params_ret(&rf(FunctionKind::Constructor, &[])),
        EmittedParamsRet {
            params: String::new(),
            ret_annotation: String::new(),
        }
    );
    // No declared return type: bare.
    m.func_mut(f).unwrap().sig = Some(Signature {
        return_ty: None,
        param_tys: vec![Ty::Any],
    });
    let em = emitter(&m, &opts);
    assert_eq!(
        em.params_ret(&rf(FunctionKind::Function, &["x"])),
        EmittedParamsRet {
            params: "x: any".to_string(),
            ret_annotation: String::new(),
        }
    );
    // Aligned + annotated.
    m.func_mut(f).unwrap().sig = Some(Signature {
        return_ty: Some(Ty::DynPrim(DynPrim::Bool)),
        param_tys: vec![Ty::DynPrim(DynPrim::Number)],
    });
    let em = emitter(&m, &opts);
    assert_eq!(
        em.params_ret(&rf(FunctionKind::Function, &["x"])),
        EmittedParamsRet {
            params: "x: number".to_string(),
            ret_annotation: ": boolean".to_string(),
        }
    );
}

// ── method_prefix kinds (2309-2317) ──────────────────────────────

#[test]
fn method_prefix_kinds() {
    assert_eq!(method_prefix(FunctionKind::Constructor), "");
    assert_eq!(method_prefix(FunctionKind::Getter), "get ");
    assert_eq!(method_prefix(FunctionKind::Setter), "set ");
    assert_eq!(method_prefix(FunctionKind::Async), "async ");
    assert_eq!(method_prefix(FunctionKind::Generator), "*");
    assert_eq!(method_prefix(FunctionKind::AsyncGenerator), "async *");
    assert_eq!(method_prefix(FunctionKind::Function), "");
    assert_eq!(method_prefix(FunctionKind::Arrow), "");
    assert_eq!(method_prefix(FunctionKind::AsyncArrow), "");
}

// ── fn_uses_super: super-CALL detection (2240) ───────────────────

#[test]
fn fn_uses_super_detects_super_call() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "f");
    let b = entry_of(&m, f);
    let p = add_param(&mut m, f);
    emit_val(
        &mut m,
        b,
        Op::Call {
            callee: p,
            this: None,
            args: Vec::new(),
            kind: CallKind::Super,
        },
    );
    assert!(fn_uses_super(&m, f));
    let g = add_ret_fn(&mut m, "g");
    assert!(!fn_uses_super(&m, g));
}

// ── collect_private_names arms (2268, 2276-2283) ─────────────────

#[test]
fn collect_private_names_arms() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "f");
    let b = entry_of(&m, f);
    let p = add_param(&mut m, f);
    // DefinePrivate with no resolvable name: the p{level}_{slot}
    // fallback (2268).
    push_inst(
        &mut m,
        b,
        Op::DefinePrivate {
            level: 0,
            slot: 0,
            obj: p,
            value: p,
        },
    );
    // CreatePrivateNames with a string-array constant (2276-2283).
    let nx = m.sym.intern("x");
    let ny = m.sym.intern("y");
    let cnx = m.consts.intern(Const::String(nx));
    let cny = m.consts.intern(Const::String(ny));
    let names = m.consts.push_array(vec![cnx, cny]);
    push_inst(&mut m, b, Op::CreatePrivateNames { count: 2, names });
    let mut set = BTreeSet::new();
    collect_private_names(&m, f, &mut set);
    assert_eq!(
        set,
        BTreeSet::from(["p0_0".to_string(), "x".to_string(), "y".to_string()])
    );
}

// ── escaped_temps leaf catch-all (2633) ──────────────────────────

#[test]
fn escaped_temps_leaf_arms() {
    let nodes = vec![
        SNode::Stmts(vec![
            // Decl without a value: the leaf catch-all arm.
            Leaf::Decl {
                name: "x".to_string(),
                mutable: false,
                value: None,
            },
            // Decl with a value / Assign: the use-collecting arms.
            Leaf::Decl {
                name: "y".to_string(),
                mutable: true,
                value: Some(id("z")),
            },
            Leaf::Assign {
                target: "w".to_string(),
                value: id("q"),
            },
        ]),
        SNode::Honest("note".to_string()),
    ];
    assert!(escaped_temps(&nodes).is_empty());
}

// ── P3-DEC-1 (#103): shared diamond ConstId DAG & ESM pre-indexing ──

#[test]
fn p3_dec1_shared_diamond_const_dag_depth_48_method_refs_memoized_o_const_pool() {
    use erek_ir::consts::TypedArrayTag;
    use std::sync::Arc;

    let mut m = mk_module();
    let leaf_m0 = add_fn(&mut m, "leaf_m0");
    let leaf_m1 = add_fn(&mut m, "leaf_m1");

    let mut leaf_get_insts = Vec::new();
    for leaf in [leaf_m0, leaf_m1] {
        let _this = add_param(&mut m, leaf);
        let lb = entry_of(&m, leaf);
        let get_v = emit_val(
            &mut m,
            lb,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let ValueDef::Inst(get_iid) = m.values[get_v.index()].def else {
            panic!("inst-defined GetLexVar");
        };
        leaf_get_insts.push((leaf, get_iid));
        push_inst(&mut m, lb, Op::Return { value: Some(get_v) });
    }

    // Build a 48-level shared diamond ConstId DAG (`2^48` virtual paths) over
    // two `MethodRef` leaves, mixing `ObjectLiteral`, `ArrayLiteral`, and
    // `TypedArrayLiteral`.
    let k0_sym = m.sym.intern("m0");
    let k1_sym = m.sym.intern("m1");
    let k0 = m.consts.intern(Const::String(k0_sym));
    let k1 = m.consts.intern(Const::String(k1_sym));
    let mr0 = m.consts.intern(Const::method_ref(leaf_m0));
    let mr1 = m.consts.intern(Const::method_ref(leaf_m1));
    let mut cur = m.consts.push_object([
        erek_ir::ObjectEntry::new(k0, mr0),
        erek_ir::ObjectEntry::new(k1, mr1),
    ]);
    let base_dag = cur;

    for depth in 0..48 {
        cur = match depth % 4 {
            0 => m.consts.push_array(vec![cur, cur]),
            1 => m.consts.push(Const::TypedArrayLiteral {
                tag: TypedArrayTag::I32,
                items: vec![cur, cur],
            }),
            2 => m.consts.push_object([
                erek_ir::ObjectEntry::new(k0, cur),
                erek_ir::ObjectEntry::new(k1, cur),
            ]),
            _ => {
                let pair = m.consts.push_array(vec![cur, cur]);
                m.consts.push_object([erek_ir::ObjectEntry::new(k0, pair)])
            }
        };
    }

    // Reference `cur` across 128 sites (`AllocObject`, `DefineClass`, `AllocArray`)
    // inside a parent function that pushes a named lexical frame.
    let main = add_fn(&mut m, "func_main_0");
    m.classes[0].methods.push(main);
    let _this = add_param(&mut m, main);
    let mb = entry_of(&m, main);
    let cap_sym = m.sym.intern("capturedDagBinding");
    let cap_cid = m.consts.intern(Const::String(cap_sym));
    let scope_arr = m.consts.push_array(vec![cap_cid]);
    let _ = emit_val(
        &mut m,
        mb,
        Op::NewLexEnvWithName {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            scope_names: scope_arr,
        },
    );

    let mut ctors = Vec::new();
    for i in 0..64 {
        let _ = emit_val(&mut m, mb, Op::AllocObject { shape: cur });
        let _ = emit_val(&mut m, mb, Op::AllocArray { shape: Some(cur) });
        if i < 16 {
            let ctor = add_ret_fn(&mut m, &format!("DagClass{i}"));
            ctors.push(ctor);
            let _ = emit_val(
                &mut m,
                mb,
                Op::DefineClass(Box::new(erek_ir::DefineClassData {
                    ctor,
                    heritage: None,
                    members: cur,
                    member_attrs: Vec::new(),
                    count: 0,
                })),
            );
        }
    }
    push_inst(&mut m, mb, Op::Return { value: None });

    let start = std::time::Instant::now();
    let cache = ConstMethodRefCache::build(&m);
    assert_eq!(cache.get(cur), &[leaf_m0, leaf_m1]);
    assert!(
        Arc::ptr_eq(cache.arc_of(base_dag).unwrap(), cache.arc_of(cur).unwrap()),
        "diamond DAG levels must share the same Arc<[FuncId]>"
    );

    let index = DecompileIndex::build(&m);
    for (leaf, get_iid) in leaf_get_insts {
        let scopes = crate::names::NameScopes::build_with_index(&m, leaf, Some(&index));
        assert_eq!(scopes.name_of(get_iid), Some("capturedDagBinding"));
    }

    let consumed = consumed_functions(&m);
    assert!(consumed.contains(&leaf_m0));
    assert!(consumed.contains(&leaf_m1));
    for &ctor in &ctors {
        assert!(consumed.contains(&ctor));
    }
    assert!(!consumed.contains(&main));

    let out_a = decompile_module(&m, &EmitOptions::default());
    let out_b = decompile_module(&m, &EmitOptions::default());
    let split_out = crate::decompile_module_split(&m, &EmitOptions::default());
    let elapsed = start.elapsed();

    assert_eq!(out_a.text, out_b.text);
    assert_eq!(out_a.stats, out_b.stats);
    assert_eq!(split_out.files.len(), 1);
    assert!(
        elapsed.as_secs_f64() < 15.0,
        "O(|ConstPool|) memoized decompile on depth-48 diamond DAG took too long: {elapsed:?}"
    );
}

#[test]
fn p3_dec1_esm_preindexed_multi_import_multi_export_deterministic_parity() {
    use erek_ir::module::{EsModule, Modifiers, ModuleRequest};
    use erek_ir::op::ModuleVarKind;

    let mut m = Module::new();
    let cls_sym = m.sym.intern("L_GLOBAL;");
    let mut cls = ClassData::new(cls_sym, cls_sym);
    cls.source_file = Some(m.sym.intern("entry.js"));
    m.classes.push(cls);

    let req_a = m.sym.intern("./alpha");
    let req_side = m.sym.intern("./side-effect");
    let req_reexp = m.sym.intern("./reexport-only");
    let req_star = m.sym.intern("./star-mod");
    let req_orphan = m.sym.intern("./orphan-tail");

    // Include duplicate `req_a` in `module_requests` to verify dedup + exact order.
    m.module_requests = vec![
        ModuleRequest {
            specifier: req_side,
            lazy: false,
        },
        ModuleRequest {
            specifier: req_a,
            lazy: false,
        },
        ModuleRequest {
            specifier: req_a,
            lazy: false,
        },
        ModuleRequest {
            specifier: req_reexp,
            lazy: false,
        },
        ModuleRequest {
            specifier: req_star,
            lazy: false,
        },
    ];

    let s_default = m.sym.intern("default");
    let s_def_a = m.sym.intern("defA");
    let s_ns_a = m.sym.intern("nsA");
    let s_collide = m.sym.intern("hoistedFn");
    let s_kebab = m.sym.intern("kebab-imp");
    let s_kebab_loc = m.sym.intern("kebabImp");
    let s_orphan_imp = m.sym.intern("tailVal");

    m.imports = vec![
        ImportDecl::Regular {
            local_name: s_orphan_imp,
            import_name: s_orphan_imp,
            module_request: req_orphan,
        },
        ImportDecl::Regular {
            local_name: s_def_a,
            import_name: s_default,
            module_request: req_a,
        },
        ImportDecl::Namespace {
            local_name: s_ns_a,
            module_request: req_a,
        },
        ImportDecl::Regular {
            local_name: s_collide,
            import_name: s_collide,
            module_request: req_a,
        },
        ImportDecl::Regular {
            local_name: s_kebab_loc,
            import_name: s_kebab,
            module_request: req_a,
        },
    ];

    let def_impl = add_ret_fn(&mut m, "#*#MyDefaultFn");
    let hoisted_top = add_ret_fn(&mut m, "hoistedFn");
    m.func_mut(hoisted_top).unwrap().modifiers |= Modifiers::STATIC;
    m.classes[0].methods.push(def_impl);
    m.classes[0].methods.push(hoisted_top);

    let main = add_fn(&mut m, "func_main_0");
    m.func_mut(main).unwrap().modifiers |= Modifiers::STATIC;
    m.classes[0].methods.push(main);
    let mb = entry_of(&m, main);
    let _this = add_param(&mut m, main);

    // Bind slot 0 via named `DefineFunc` (`MyDefaultFn`) so `*default*` export resolves to it.
    let df = emit_val(
        &mut m,
        mb,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: def_impl,
            captures: Vec::new(),
            length: 0,
        },
    );
    let cl = emit_val(&mut m, mb, Op::AllocClosure { func: df });
    push_inst(
        &mut m,
        mb,
        Op::StoreModuleVar {
            index: 0,
            value: cl,
        },
    );

    // Read external slots and namespace slot, and store 64 local export slots.
    let _ext0 = emit_val(
        &mut m,
        mb,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
    );
    let _ns = emit_val(&mut m, mb, Op::GetModuleNamespace { index: 1 });

    let star_default_tag = m.sym.intern("*default*");
    m.exports.push(ExportDecl::Local {
        local_name: star_default_tag,
        export_name: s_default,
    });

    for idx in 1..=64u32 {
        let name_str = format!("expVal{idx}");
        let sym = m.sym.intern(&name_str);
        let cid = m.consts.push(Const::Int32(idx));
        let v = emit_val(&mut m, mb, Op::LoadConst(cid));
        push_inst(
            &mut m,
            mb,
            Op::StoreModuleVar {
                index: idx,
                value: v,
            },
        );
        let lv = emit_val(
            &mut m,
            mb,
            Op::LoadModuleVar {
                index: idx,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m,
            mb,
            Op::ThrowUndefinedIfHoleWithName {
                name: sym,
                value: lv,
            },
        );
        m.exports.push(ExportDecl::Local {
            local_name: sym,
            export_name: sym,
        });
        if idx == 1 {
            let alias = m.sym.intern("expVal1Alias");
            m.exports.push(ExportDecl::Local {
                local_name: sym,
                export_name: alias,
            });
            let quoted = m.sym.intern("exp-val-1");
            m.exports.push(ExportDecl::Local {
                local_name: sym,
                export_name: quoted,
            });
        }
    }

    // Untouched local export (no bytecode instructions touch its slot).
    let untouched = m.sym.intern("untouchedLocal");
    m.exports.push(ExportDecl::Local {
        local_name: untouched,
        export_name: untouched,
    });

    let re_in = m.sym.intern("orig");
    let re_out = m.sym.intern("reexported");
    m.exports.push(ExportDecl::Indirect {
        export_name: re_out,
        import_name: re_in,
        module_request: req_reexp,
    });
    m.exports.push(ExportDecl::Star {
        module_request: req_star,
    });
    push_inst(&mut m, mb, Op::Return { value: None });

    let _ = m.add_module_record(erek_ir::ModuleRecord {
        name: cls_sym,
        owner_class: Some(ClassId::new(0)),
        entry_func: Some(main),
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            imports: m.imports.clone(),
            exports: m.exports.clone(),
            module_requests: m.module_requests.clone(),
        }),
    });

    let mod_a = decompile_module(&m, &EmitOptions::default());
    let mod_b = decompile_module(&m, &EmitOptions::default());
    assert_eq!(mod_a.text, mod_b.text);

    // Verify exact `module_requests` import ordering + orphan trailing import,
    // and verify `req_reexp` / `req_star` do NOT emit spurious side-effect imports.
    let expected_imports = concat!(
        "import \"./side-effect\";\n",
        "import defA from \"./alpha\";\n",
        "import * as nsA from \"./alpha\";\n",
        "import { hoistedFn as hoistedFn$1 } from \"./alpha\";\n",
        "import { \"kebab-imp\" as kebabImp } from \"./alpha\";\n",
        "import { tailVal } from \"./orphan-tail\";\n",
    );
    assert!(
        mod_a.text.contains(expected_imports),
        "imports order mismatch:\n{}",
        mod_a.text
    );
    assert!(!mod_a.text.contains("import \"./reexport-only\";"));
    assert!(!mod_a.text.contains("import \"./star-mod\";"));
    assert!(!mod_a.text.contains("let _default_;"));

    // Verify `*default*` resolved to `MyDefaultFn`, plus duplicate/aliased/quoted/indirect/star exports.
    assert!(
        mod_a.text.contains(concat!(
            "export { MyDefaultFn as default };\n",
            "export { expVal1 };\n",
            "export { expVal1 as expVal1Alias };\n",
            "export { expVal1 as \"exp-val-1\" };\n",
        )),
        "exports mismatch:\n{}",
        mod_a.text
    );
    assert!(mod_a.text.contains("export { expVal64 };\n"));
    assert!(mod_a.text.contains("export { untouchedLocal };\n"));
    assert!(mod_a.text.contains(
        "export { orig as reexported } from \"./reexport-only\";\nexport * from \"./star-mod\";\n"
    ));

    // Verify `--split-modules` parity and untouched local export predeclaration.
    let split_a = crate::decompile_module_split(&m, &EmitOptions::default());
    let split_b = crate::decompile_module_split(&m, &EmitOptions::default());
    assert_eq!(split_a.files, split_b.files);
    assert_eq!(split_a.files.len(), 1);
    let sf = &split_a.files[0];
    assert!(
        sf.text.contains(expected_imports),
        "split imports:\n{}",
        sf.text
    );
    assert!(
        sf.text.contains("let untouchedLocal;\n"),
        "split untouched local:\n{}",
        sf.text
    );
    assert!(sf.text.contains("export { MyDefaultFn as default };\n"));
    assert!(sf.text.contains("export { expVal64 };\n"));
}

// ── Format-Neutral IR Contract (#107) Unit Tests: LTR Binary/Compare, FrameAbi/Roles, RequireModule, GetEnv, Switch ──

#[test]
fn adr26_binary_sub_and_compare_less_emit_left_to_right() {
    use erek_ir::function::{DebugData, Edge, EdgeKind};

    let mut m = mk_module();
    let f = add_fn(&mut m, "sub_and_less");
    m.classes[0].methods.push(f);
    m.func_mut(f).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;

    let _this = add_param(&mut m, f);
    let a = add_param(&mut m, f);
    let b = add_param(&mut m, f);
    let s_this = m.sym.intern("this");
    let s_a = m.sym.intern("a");
    let s_b = m.sym.intern("b");
    m.func_mut(f).unwrap().debug = Some(DebugData {
        param_names: vec![s_this, s_a, s_b],
        ..DebugData::default()
    });

    let b0 = entry_of(&m, f);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_then);
    let b_else = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_else);

    let lt = emit_val(
        &mut m,
        b0,
        Op::Compare {
            op: CmpOp::Less,
            lhs: a,
            rhs: b,
        },
    );
    push_inst(
        &mut m,
        b0,
        Op::CondBranch {
            cond: lt,
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    let diff = emit_val(
        &mut m,
        b_then,
        Op::BinaryOp {
            op: BinOp::Sub,
            lhs: a,
            rhs: b,
        },
    );
    push_inst(&mut m, b_then, Op::Return { value: Some(diff) });
    let c0 = m.consts.push(Const::number(0.0));
    let zero = emit_val(&mut m, b_else, Op::LoadConst(c0));
    push_inst(&mut m, b_else, Op::Return { value: Some(zero) });

    for to in [b_then, b_else] {
        m.block_mut(to).unwrap().preds.push(Edge {
            from: b0,
            kind: EdgeKind::Normal,
        });
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(
        out.text.contains("function sub_and_less(a, b) {")
            && out.text.contains("if (a < b) {")
            && out.text.contains("return a - b;"),
        "expected left-to-right `a < b` and `a - b`:\n{}",
        out.text
    );
    assert!(
        !out.text.contains("b < a") && !out.text.contains("b - a"),
        "reversed N36 operand order leaked:\n{}",
        out.text
    );
}

#[test]
fn adr26_hermes_frame_abi_and_class_func_roles() {
    use erek_ir::function::DebugData;

    let mut m = Module::new();
    let g_sym = m.sym.intern("LBundleGlobal;");
    let mut g_cls = ClassData::new(g_sym, g_sym);
    g_cls.role = erek_ir::ClassRole::Global;
    m.classes.push(g_cls);

    // Custom metadata-only class whose descriptor does NOT match legacy `"L_ES*"` names:
    // `ClassRole::Metadata` alone must cause `--split-modules` to skip it.
    let meta_sym = m.sym.intern("LCustomMetaCarrier;");
    let mut meta_cls = ClassData::new(meta_sym, meta_sym);
    meta_cls.role = erek_ir::ClassRole::Metadata;
    m.classes.push(meta_cls);

    // Top-level initializer marked via `FuncRole::ModuleInit` (not named `func_main_0`).
    let f_init = add_fn(&mut m, "bundle_entry");
    m.classes[0].methods.push(f_init);
    m.func_mut(f_init).unwrap().role = erek_ir::FuncRole::ModuleInit;
    m.func_mut(f_init).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let _this = add_param(&mut m, f_init);
        let b = entry_of(&m, f_init);
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let booted = m.sym.intern("booted");
        push_inst(
            &mut m,
            b,
            Op::StoreGlobal {
                name: booted,
                value: v1,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    // Hermes ABI (`params = [this, x, y]`) with debug parameter names.
    let f_named = add_fn(&mut m, "hermesNamed");
    m.classes[0].methods.push(f_named);
    m.func_mut(f_named).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let this_v = add_param(&mut m, f_named);
        let x = add_param(&mut m, f_named);
        let y = add_param(&mut m, f_named);
        let s_this = m.sym.intern("this");
        let s_x = m.sym.intern("x");
        let s_y = m.sym.intern("y");
        m.func_mut(f_named).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_x, s_y],
            ..DebugData::default()
        });
        let b = entry_of(&m, f_named);
        let base_sym = m.sym.intern("base");
        let base = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: base_sym,
            },
        );
        let diff = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Sub,
                lhs: x,
                rhs: y,
            },
        );
        let total = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: base,
                rhs: diff,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(total) });
    }

    // Hermes ABI (`params = [this, p1, p2]`) without debug parameter names.
    let f_anon = add_fn(&mut m, "hermesFallback");
    m.classes[0].methods.push(f_anon);
    m.func_mut(f_anon).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let this_v = add_param(&mut m, f_anon);
        let p1 = add_param(&mut m, f_anon);
        let p2 = add_param(&mut m, f_anon);
        let b = entry_of(&m, f_anon);
        let s1 = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: this_v,
                rhs: p1,
            },
        );
        let s2 = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: s1,
                rhs: p2,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(s2) });
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(
        &m,
        &EmitOptions {
            call_entry: true,
            ..EmitOptions::default()
        },
    );
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(
        out.text.contains("function hermesNamed(x, y) {")
            && out.text.contains("return this.base + (x - y);"),
        "Hermes named formals + `this` mismatch:\n{}",
        out.text
    );
    assert!(
        out.text.contains("function hermesFallback(p1, p2) {")
            && out.text.contains("return this + p1 + p2;"),
        "Hermes fallback formals + `this` mismatch:\n{}",
        out.text
    );
    assert!(
        out.text.contains("bundle_entry.call(this);"),
        "FuncRole::ModuleInit with HERMES_DEFAULT `this` slot must drive `bundle_entry.call(this);` tail:\n{}",
        out.text
    );

    let split = crate::decompile_module_split(&m, &EmitOptions::default());
    assert!(
        split
            .files
            .iter()
            .all(|sf| !sf.rel_path.contains("CustomMetaCarrier")),
        "ClassRole::Metadata carrier must not produce a split file: {:?}",
        split.files
    );
}

#[test]
fn adr26_require_module_emits_require_call_and_avoids_param_shadowing() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "cjs_loader");
    m.classes[0].methods.push(f);
    m.func_mut(f).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;

    let _this = add_param(&mut m, f);
    let dyn_spec = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let dep_sym = m.sym.intern("./dep");
    let dep_cid = m.consts.push(Const::String(dep_sym));
    let dep_val = emit_val(&mut m, b, Op::LoadConst(dep_cid));
    let mod_a = emit_val(&mut m, b, Op::RequireModule { specifier: dep_val });
    let mod_b = emit_val(
        &mut m,
        b,
        Op::RequireModule {
            specifier: dyn_spec,
        },
    );
    let combined = emit_val(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: mod_a,
            rhs: mod_b,
        },
    );
    push_inst(
        &mut m,
        b,
        Op::Return {
            value: Some(combined),
        },
    );

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(
        out.text.contains(r#"require("./dep")"#) && out.text.contains("require(p1)"),
        "RequireModule must emit clean require(...) calls:\n{}",
        out.text
    );
}

#[test]
fn adr26_getenv_and_env_base_value_cross_level_and_closure() {
    let mut m = mk_module();
    let f_outer = add_fn(&mut m, "outer_lex");
    let f_inner = add_fn(&mut m, "inner_closure");
    m.classes[0].methods.push(f_outer);
    m.classes[0].methods.push(f_inner);
    m.func_mut(f_outer).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    m.func_mut(f_inner).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;

    let _this_out = add_param(&mut m, f_outer);
    let _this_in = add_param(&mut m, f_inner);

    // Outer function:
    // 1) Push outer scope `["counter"]` -> `env0`, initialize `counter = 10` via `EnvBase::Value(env0)`.
    // 2) Push inner scope `["innerTmp"]` with `parent: EnvBase::Value(env0)`.
    // 3) Traverse `ge0 = GetEnv(Current, 0)` -> `ge1 = GetEnv(Value(ge0), 1)` to reach `env0`
    //    across the active inner scope, then mutate & read `counter` via `EnvBase::Value(ge1)`
    //    and capture `EnvBase::Value(ge1)` into `DefineFunc(f_inner)`.
    {
        let b = entry_of(&m, f_outer);
        let s_counter = m.sym.intern("counter");
        let c_counter = m.consts.intern(Const::String(s_counter));
        let outer_names = m.consts.push_array(vec![c_counter]);
        let env0 = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                scope_names: outer_names,
            },
        );
        let c10 = m.consts.push(Const::number(10.0));
        let v10 = emit_val(&mut m, b, Op::LoadConst(c10));
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env0),
                level: 0,
                slot: 0,
                value: v10,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );

        let s_inner = m.sym.intern("innerTmp");
        let c_inner = m.consts.intern(Const::String(s_inner));
        let inner_names = m.consts.push_array(vec![c_inner]);
        let env1 = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Value(env0),
                num_vars: 1,
                scope_names: inner_names,
            },
        );
        let c5 = m.consts.push(Const::number(5.0));
        let v5 = emit_val(&mut m, b, Op::LoadConst(c5));
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(env1),
                level: 0,
                slot: 0,
                value: v5,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );

        let ge0 = emit_val(
            &mut m,
            b,
            Op::GetEnv {
                env: erek_ir::EnvBase::Value(env1),
                level: 0,
            },
        );
        let ge1 = emit_val(
            &mut m,
            b,
            Op::GetEnv {
                env: erek_ir::EnvBase::Value(ge0),
                level: 1,
            },
        );
        let c20 = m.consts.push(Const::number(20.0));
        let v20 = emit_val(&mut m, b, Op::LoadConst(c20));
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(ge1),
                level: 0,
                slot: 0,
                value: v20,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let rd_counter = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Value(ge1),
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Value(ge1),
                body: f_inner,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        let out_v = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: rd_counter,
                rhs: cl,
            },
        );
        push_inst(&mut m, b, Op::PopLexEnv);
        push_inst(&mut m, b, Op::Return { value: Some(out_v) });
    }

    // Inner closure: accesses `GetEnv(Current, 0)` + `GetLexVar`/`PutLexVar(Value(ie), 0, 0)`
    // -> resolves to outer `counter` (without redeclaring `let counter;`).
    {
        let b = entry_of(&m, f_inner);
        let ie = emit_val(
            &mut m,
            b,
            Op::GetEnv {
                env: erek_ir::EnvBase::Current,
                level: 0,
            },
        );
        let cur = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Value(ie),
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let nxt = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: cur,
                rhs: v1,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Value(ie),
                level: 0,
                slot: 0,
                value: nxt,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(nxt) });
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    let body_text: String = out
        .text
        .lines()
        .filter(|l| !l.starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !body_text.contains("GetEnv")
            && !body_text.contains("fallback")
            && !out.text.contains("orphan lexenv"),
        "GetEnv / EnvBase::Value must not emit fallback comments, orphan slots, or spurious temps:\n{}",
        out.text
    );
    assert!(
        out.text.contains("counter = 20.0;") && out.text.contains("counter + 1.0"),
        "cross-level GetEnv + EnvBase::Value read/write must resolve `counter`:\n{}",
        out.text
    );
    assert_eq!(
        out.text.matches("let counter").count(),
        1,
        "captured `counter` must be declared once in outer_lex and mutated in inner_closure:\n{}",
        out.text
    );
}

#[test]
fn adr26_op_switch_multi_case_default_merge_and_labeled_loop_break() {
    use erek_ir::function::{DebugData, Edge, EdgeKind};

    let mut m = mk_module();

    // 1. `classify(x)`: shared multi-case target (`case 1.0:\n  case 2.0:`),
    //    terminal `case "fast": return 100.0;`, `default:` branch, and post-switch
    //    merge continuation (`Phi` -> `return res + x;`).
    let f_sw = add_fn(&mut m, "classify");
    m.classes[0].methods.push(f_sw);
    m.func_mut(f_sw).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let _this = add_param(&mut m, f_sw);
        let x = add_param(&mut m, f_sw);
        let s_this = m.sym.intern("this");
        let s_x = m.sym.intern("x");
        m.func_mut(f_sw).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_x],
            ..DebugData::default()
        });

        let mk_blk = |m: &mut Module| {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_sw).unwrap().blocks.push(bid);
            bid
        };
        let b_entry = entry_of(&m, f_sw);
        let b_shared = mk_blk(&mut m);
        let b_fast = mk_blk(&mut m);
        let b_def = mk_blk(&mut m);
        let b_merge = mk_blk(&mut m);

        let c_one = m.consts.push(Const::Int32(1));
        let c_two = m.consts.push(Const::Int32(2));
        let s_fast = m.sym.intern("fast");
        let c_fast = m.consts.push(Const::String(s_fast));
        push_inst(
            &mut m,
            b_entry,
            Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: x,
                cases: vec![
                    IrSwitchCase::new(c_one, b_shared),
                    IrSwitchCase::new(c_two, b_shared),
                    IrSwitchCase::new(c_fast, b_fast),
                ],
                default_dest: b_def,
            })),
        );

        let c10 = m.consts.push(Const::number(10.0));
        let v10 = emit_val(&mut m, b_shared, Op::LoadConst(c10));
        push_inst(&mut m, b_shared, Op::Branch { dest: b_merge });

        let c100 = m.consts.push(Const::number(100.0));
        let v100 = emit_val(&mut m, b_fast, Op::LoadConst(c100));
        push_inst(&mut m, b_fast, Op::Return { value: Some(v100) });

        let c99 = m.consts.push(Const::number(99.0));
        let v99 = emit_val(&mut m, b_def, Op::LoadConst(c99));
        push_inst(&mut m, b_def, Op::Branch { dest: b_merge });

        let phi = emit_val(
            &mut m,
            b_merge,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(b_shared, v10),
                    PhiInput::normal(b_def, v99),
                ],
            },
        );
        let out_sum = emit_val(
            &mut m,
            b_merge,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: phi,
                rhs: x,
            },
        );
        push_inst(
            &mut m,
            b_merge,
            Op::Return {
                value: Some(out_sum),
            },
        );

        for (from, to) in [
            (b_entry, b_shared),
            (b_entry, b_fast),
            (b_entry, b_def),
            (b_shared, b_merge),
            (b_def, b_merge),
        ] {
            m.block_mut(to).unwrap().preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }
    }

    // 2. `loop_switch(step, cb)`: `Op::Switch` nested inside a `while` loop where
    //    `case 0` exits the enclosing loop (`break L$...;`), `case 1` calls `cb()`
    //    and breaks out of the `switch` to `b_latch`, and `default_dest` targets
    //    `b_latch` directly (omitting an empty `default:` clause).
    let f_loop = add_fn(&mut m, "loop_switch");
    m.classes[0].methods.push(f_loop);
    m.func_mut(f_loop).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    let loop_hdr_label: String;
    {
        let _this = add_param(&mut m, f_loop);
        let step = add_param(&mut m, f_loop);
        let cb = add_param(&mut m, f_loop);
        let s_this = m.sym.intern("this");
        let s_step = m.sym.intern("step");
        let s_cb = m.sym.intern("cb");
        m.func_mut(f_loop).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_step, s_cb],
            ..DebugData::default()
        });

        let mk_blk = |m: &mut Module| {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_loop).unwrap().blocks.push(bid);
            bid
        };
        let b_entry = entry_of(&m, f_loop);
        let b_hdr = mk_blk(&mut m);
        loop_hdr_label = format!("L${}", b_hdr.index());
        let b_sw = mk_blk(&mut m);
        let b_quit = mk_blk(&mut m);
        let b_work = mk_blk(&mut m);
        let b_latch = mk_blk(&mut m);
        let b_exit = mk_blk(&mut m);

        push_inst(&mut m, b_entry, Op::Branch { dest: b_hdr });

        let c_zero_h = m.consts.push(Const::number(0.0));
        let zero_h = emit_val(&mut m, b_hdr, Op::LoadConst(c_zero_h));
        let gt = emit_val(
            &mut m,
            b_hdr,
            Op::Compare {
                op: CmpOp::Greater,
                lhs: step,
                rhs: zero_h,
            },
        );
        push_inst(
            &mut m,
            b_hdr,
            Op::CondBranch {
                cond: gt,
                true_dest: b_sw,
                false_dest: b_exit,
            },
        );

        let c_case0 = m.consts.push(Const::Int32(0));
        let c_case1 = m.consts.push(Const::Int32(1));
        push_inst(
            &mut m,
            b_sw,
            Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: step,
                cases: vec![
                    IrSwitchCase::new(c_case0, b_quit),
                    IrSwitchCase::new(c_case1, b_work),
                ],
                default_dest: b_latch,
            })),
        );

        let _ = emit_val(
            &mut m,
            b_quit,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, b_quit, Op::Branch { dest: b_exit });

        let _ = emit_val(
            &mut m,
            b_work,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![step],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, b_work, Op::Branch { dest: b_latch });

        push_inst(&mut m, b_latch, Op::Branch { dest: b_hdr });
        push_inst(&mut m, b_exit, Op::Return { value: Some(step) });

        for (from, to) in [
            (b_entry, b_hdr),
            (b_hdr, b_sw),
            (b_hdr, b_exit),
            (b_sw, b_quit),
            (b_sw, b_work),
            (b_sw, b_latch),
            (b_quit, b_exit),
            (b_work, b_latch),
            (b_latch, b_hdr),
        ] {
            m.block_mut(to).unwrap().preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert_eq!(out.stats.structure.switches, 2, "{}", out.text);
    assert!(
        out.text.contains("case 1.0:\n  case 2.0: {")
            && out
                .text
                .contains("case \"fast\": {\n      return 100.0;\n    }")
            && out.text.contains("default: {"),
        "classify switch cases/default mismatch:\n{}",
        out.text
    );
    assert!(
        out.text.contains(" + x;"),
        "post-switch merge continuation missing:\n{}",
        out.text
    );
    assert!(
        out.text.contains(&format!("{loop_hdr_label}: while ("))
            && out.text.contains(&format!("break {loop_hdr_label};")),
        "loop break inside switch must emit labeled `{loop_hdr_label}`:\n{}",
        out.text
    );
}

#[test]
fn adr26_op_switch_cascading_fallthrough_and_multi_entry_irreducible_soundness() {
    use erek_ir::function::{DebugData, Edge, EdgeKind};

    // 1. 4-level cascading switch fallthrough (`1 -> B1 -> B2 -> B3 -> B4 -> B5`,
    //    `2 -> B2`, `3 -> B3`, `4 -> B4`, `default -> B5`): must recover cleanly
    //    via nested labeled stages with ZERO `IRREDUCIBLE` escape hatches.
    let mut m_cascade = mk_module();
    let f_cas = add_fn(&mut m_cascade, "cascade4");
    m_cascade.classes[0].methods.push(f_cas);
    m_cascade.func_mut(f_cas).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    let (l_b2, l_b3, l_b4, l_b5);
    {
        let _this = add_param(&mut m_cascade, f_cas);
        let x = add_param(&mut m_cascade, f_cas);
        let cb = add_param(&mut m_cascade, f_cas);
        let s_this = m_cascade.sym.intern("this");
        let s_x = m_cascade.sym.intern("x");
        let s_cb = m_cascade.sym.intern("cb");
        m_cascade.func_mut(f_cas).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_x, s_cb],
            ..DebugData::default()
        });

        let mk_blk = |m: &mut Module| {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_cas).unwrap().blocks.push(bid);
            bid
        };
        let b0 = entry_of(&m_cascade, f_cas);
        let b1 = mk_blk(&mut m_cascade);
        let b2 = mk_blk(&mut m_cascade);
        let b3 = mk_blk(&mut m_cascade);
        let b4 = mk_blk(&mut m_cascade);
        let b5 = mk_blk(&mut m_cascade);
        l_b2 = format!("L${}", b2.index());
        l_b3 = format!("L${}", b3.index());
        l_b4 = format!("L${}", b4.index());
        l_b5 = format!("L${}", b5.index());

        let c1 = m_cascade.consts.push(Const::Int32(1));
        let c2 = m_cascade.consts.push(Const::Int32(2));
        let c3 = m_cascade.consts.push(Const::Int32(3));
        let c4 = m_cascade.consts.push(Const::Int32(4));
        push_inst(
            &mut m_cascade,
            b0,
            Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: x,
                cases: vec![
                    IrSwitchCase::new(c1, b1),
                    IrSwitchCase::new(c2, b2),
                    IrSwitchCase::new(c3, b3),
                    IrSwitchCase::new(c4, b4),
                ],
                default_dest: b5,
            })),
        );

        for (blk, tag, next) in [(b1, 1.0, b2), (b2, 2.0, b3), (b3, 3.0, b4), (b4, 4.0, b5)] {
            let c = m_cascade.consts.push(Const::number(tag));
            let v = emit_val(&mut m_cascade, blk, Op::LoadConst(c));
            let _ = emit_val(
                &mut m_cascade,
                blk,
                Op::Call {
                    callee: cb,
                    this: None,
                    args: vec![v],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m_cascade, blk, Op::Branch { dest: next });
        }
        push_inst(&mut m_cascade, b5, Op::Return { value: Some(x) });

        for (from, to) in [
            (b0, b1),
            (b0, b2),
            (b0, b3),
            (b0, b4),
            (b0, b5),
            (b1, b2),
            (b2, b3),
            (b3, b4),
            (b4, b5),
        ] {
            m_cascade.block_mut(to).unwrap().preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }
    }

    let rep_cas = erek_ir::verify_module(&m_cascade);
    assert!(rep_cas.errors.is_empty(), "{:?}", rep_cas.errors);
    let out_cas = decompile_module(&m_cascade, &EmitOptions::default());
    assert_eq!(
        out_cas.stats.structure.irreducible_fallbacks, 0,
        "4-level switch fallthrough must not escape to IRREDUCIBLE:\n{}",
        out_cas.text
    );
    let cas_norm: Vec<&str> = out_cas
        .text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .collect();
    let cas_joined = cas_norm.join("\n");
    assert!(
        cas_joined.contains(&format!("case 1.0: {{\ncb(1.0);\nbreak {l_b2};\n}}"))
            && cas_joined.contains(&format!("case 2.0: {{\nbreak {l_b2};\n}}"))
            && cas_joined.contains(&format!("case 3.0: {{\nbreak {l_b3};\n}}"))
            && cas_joined.contains(&format!("case 4.0: {{\nbreak {l_b4};\n}}"))
            && cas_joined.contains(&format!("default: {{\nbreak {l_b5};\n}}"))
            && cas_joined.contains(&format!("}}\ncb(2.0);\nbreak {l_b3};\n}}\ncb(3.0);\nbreak {l_b4};\n}}\ncb(4.0);\nbreak {l_b5};\n}}\nreturn x;")),
        "4-level switch fallthrough stages mismatch:\n{}",
        out_cas.text
    );

    // 2. Multi-entry `RegionNode::Irreducible` web entered from `Op::Switch`
    //    (`case 1 -> B_u`, `case 2 -> B_v`) while `default -> B_epilogue`
    //    bypasses the irreducible state machine completely:
    //    - `case 1` sets `s$0 = <B_u>` (`cb(10.0)`),
    //    - `case 2` sets `s$0 = <B_v>` (`cb(20.0)`),
    //    - `default` leaves `s$0 === undefined` and `if (s$0 !== undefined)`
    //      skips `D$0: while (true)` so `B_epilogue` (`return x;`) runs directly.
    let mut m_irr = mk_module();
    let f_irr = add_fn(&mut m_irr, "switch_irr_web");
    m_irr.classes[0].methods.push(f_irr);
    m_irr.func_mut(f_irr).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    let (u_idx, v_idx);
    {
        let _this = add_param(&mut m_irr, f_irr);
        let bypass = add_param(&mut m_irr, f_irr);
        let x = add_param(&mut m_irr, f_irr);
        let flag = add_param(&mut m_irr, f_irr);
        let cb = add_param(&mut m_irr, f_irr);
        let s_this = m_irr.sym.intern("this");
        let s_bypass = m_irr.sym.intern("bypass");
        let s_x = m_irr.sym.intern("x");
        let s_flag = m_irr.sym.intern("flag");
        let s_cb = m_irr.sym.intern("cb");
        m_irr.func_mut(f_irr).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_bypass, s_x, s_flag, s_cb],
            ..DebugData::default()
        });

        let mk_blk = |m: &mut Module| {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_irr).unwrap().blocks.push(bid);
            bid
        };
        let b_top = entry_of(&m_irr, f_irr);
        let b_sw = mk_blk(&mut m_irr);
        let b_pre = mk_blk(&mut m_irr);
        let b_u = mk_blk(&mut m_irr);
        let b_v = mk_blk(&mut m_irr);
        let b_x = mk_blk(&mut m_irr);
        let b_y = mk_blk(&mut m_irr);
        let b_epilogue = mk_blk(&mut m_irr);
        u_idx = b_u.index();
        v_idx = b_v.index();

        push_inst(
            &mut m_irr,
            b_top,
            Op::CondBranch {
                cond: bypass,
                true_dest: b_epilogue,
                false_dest: b_sw,
            },
        );

        let c0 = m_irr.consts.push(Const::Int32(0));
        let c1 = m_irr.consts.push(Const::Int32(1));
        let c2 = m_irr.consts.push(Const::Int32(2));
        push_inst(
            &mut m_irr,
            b_sw,
            Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: x,
                cases: vec![
                    IrSwitchCase::new(c0, b_pre),
                    IrSwitchCase::new(c1, b_u),
                    IrSwitchCase::new(c2, b_v),
                ],
                default_dest: b_epilogue,
            })),
        );

        push_inst(
            &mut m_irr,
            b_pre,
            Op::CondBranch {
                cond: flag,
                true_dest: b_u,
                false_dest: b_v,
            },
        );

        let c10 = m_irr.consts.push(Const::number(10.0));
        let v10 = emit_val(&mut m_irr, b_u, Op::LoadConst(c10));
        let _ = emit_val(
            &mut m_irr,
            b_u,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![v10],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_irr,
            b_u,
            Op::CondBranch {
                cond: flag,
                true_dest: b_x,
                false_dest: b_y,
            },
        );

        let c20 = m_irr.consts.push(Const::number(20.0));
        let v20 = emit_val(&mut m_irr, b_v, Op::LoadConst(c20));
        let _ = emit_val(
            &mut m_irr,
            b_v,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![v20],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_irr,
            b_v,
            Op::CondBranch {
                cond: flag,
                true_dest: b_y,
                false_dest: b_x,
            },
        );

        let c30 = m_irr.consts.push(Const::number(30.0));
        let v30 = emit_val(&mut m_irr, b_x, Op::LoadConst(c30));
        let _ = emit_val(
            &mut m_irr,
            b_x,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![v30],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_irr, b_x, Op::Branch { dest: b_epilogue });

        let c40 = m_irr.consts.push(Const::number(40.0));
        let v40 = emit_val(&mut m_irr, b_y, Op::LoadConst(c40));
        let _ = emit_val(
            &mut m_irr,
            b_y,
            Op::Call {
                callee: cb,
                this: None,
                args: vec![v40],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_irr, b_y, Op::Branch { dest: b_epilogue });

        push_inst(&mut m_irr, b_epilogue, Op::Return { value: Some(x) });

        for (from, to) in [
            (b_top, b_epilogue),
            (b_top, b_sw),
            (b_sw, b_pre),
            (b_sw, b_u),
            (b_sw, b_v),
            (b_sw, b_epilogue),
            (b_pre, b_u),
            (b_pre, b_v),
            (b_u, b_x),
            (b_u, b_y),
            (b_v, b_y),
            (b_v, b_x),
            (b_x, b_epilogue),
            (b_y, b_epilogue),
        ] {
            m_irr.block_mut(to).unwrap().preds.push(Edge {
                from,
                kind: EdgeKind::Normal,
            });
        }
    }

    let rep_irr = erek_ir::verify_module(&m_irr);
    assert!(rep_irr.errors.is_empty(), "{:?}", rep_irr.errors);
    let out_irr = decompile_module(&m_irr, &EmitOptions::default());
    assert_eq!(
        out_irr.stats.structure.irreducible_fallbacks, 1,
        "{}",
        out_irr.text
    );
    let irr_norm: Vec<&str> = out_irr
        .text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .collect();
    let irr_joined = irr_norm.join("\n");
    assert!(
        (irr_joined.contains("let s$0;") || irr_joined.contains("var s$0;"))
            && !irr_joined.contains(&format!("s$0 = {u_idx}.0;\nD$0:")),
        "s$0 must be hoisted initialized to undefined (not hardcoded to a single entry):\n{}",
        out_irr.text
    );
    assert!(
        irr_joined.contains(&format!("case 1.0: {{\ns$0 = {u_idx}.0;\nbreak;\n}}"))
            && irr_joined.contains(&format!("case 2.0: {{\ns$0 = {v_idx}.0;\nbreak;\n}}"))
            && irr_joined.contains("if (s$0 !== undefined) {")
            && irr_joined.contains("s$0 = undefined;"),
        "multi-entry irreducible switch must route each case to its exact entry, guard D$0 with `s$0 !== undefined`, and reset `s$0 = undefined` on exit:\n{}",
        out_irr.text
    );
}

#[test]
fn adr26_op_switch_strict_eq_signed_zero_and_nan_dedup() {
    use erek_ir::function::{DebugData, Edge, EdgeKind};

    let mut m = mk_module();
    let f = add_fn(&mut m, "zero_switch");
    m.classes[0].methods.push(f);
    m.func_mut(f).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let _this = add_param(&mut m, f);
        let x = add_param(&mut m, f);
        let s_this = m.sym.intern("this");
        let s_x = m.sym.intern("x");
        m.func_mut(f).unwrap().debug = Some(DebugData {
            param_names: vec![s_this, s_x],
            ..DebugData::default()
        });

        let mk_blk = |m: &mut Module| {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f).unwrap().blocks.push(bid);
            bid
        };
        let b_entry = entry_of(&m, f);
        let b_wrong = mk_blk(&mut m);
        let b_nan = mk_blk(&mut m);
        let b_one = mk_blk(&mut m);
        let b_def = mk_blk(&mut m);

        // `cases = [(+0.0 -> b_def), (-0.0 -> b_wrong), (NaN -> b_nan), (1.0 -> b_one)]`,
        // `default_dest = b_def`.
        // Under JS `===`, `+0.0 === -0.0`, so `-0.0 -> b_wrong` is shadowed by
        // `+0.0 -> b_def` and MUST NOT survive after `+0.0 -> b_def` folds into
        // `default_dest`, while `NaN !== NaN` never shadows `1.0 -> b_one`.
        let c_pos_zero = m.consts.push(Const::number(0.0));
        let c_neg_zero = m.consts.push(Const::Number((-0.0_f64).to_bits()));
        let c_nan = m.consts.push(Const::number(f64::NAN));
        let c_one = m.consts.push(Const::number(1.0));
        push_inst(
            &mut m,
            b_entry,
            Op::Switch(Box::new(erek_ir::SwitchData {
                discriminant: x,
                cases: vec![
                    IrSwitchCase::new(c_pos_zero, b_def),
                    IrSwitchCase::new(c_neg_zero, b_wrong),
                    IrSwitchCase::new(c_nan, b_nan),
                    IrSwitchCase::new(c_one, b_one),
                ],
                default_dest: b_def,
            })),
        );

        let c_bad = m.consts.push(Const::number(999.0));
        let v_bad = emit_val(&mut m, b_wrong, Op::LoadConst(c_bad));
        push_inst(&mut m, b_wrong, Op::Return { value: Some(v_bad) });

        let c_nan_ret = m.consts.push(Const::number(777.0));
        let v_nan_ret = emit_val(&mut m, b_nan, Op::LoadConst(c_nan_ret));
        push_inst(
            &mut m,
            b_nan,
            Op::Return {
                value: Some(v_nan_ret),
            },
        );

        let c_one_ret = m.consts.push(Const::number(111.0));
        let v_one_ret = emit_val(&mut m, b_one, Op::LoadConst(c_one_ret));
        push_inst(
            &mut m,
            b_one,
            Op::Return {
                value: Some(v_one_ret),
            },
        );

        let c_ok = m.consts.push(Const::number(42.0));
        let v_ok = emit_val(&mut m, b_def, Op::LoadConst(c_ok));
        push_inst(&mut m, b_def, Op::Return { value: Some(v_ok) });

        for to in [b_def, b_wrong, b_nan, b_one] {
            m.block_mut(to).unwrap().preds.push(Edge {
                from: b_entry,
                kind: EdgeKind::Normal,
            });
        }
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(
        !out.text.contains("case -0.0:")
            && !out.text.contains("case 0.0:")
            && !out.text.contains("999.0"),
        "shadowed `case -0.0:` must be eliminated so both +0.0 and -0.0 hit default (42.0):\n{}",
        out.text
    );
    assert!(
        out.text.contains("case NaN:")
            && out.text.contains("case 1.0:")
            && out.text.contains("return 42.0;"),
        "NaN case must not shadow subsequent `case 1.0:`, and default must return 42.0:\n{}",
        out.text
    );
}

#[test]
fn adr26_escaped_getenv_emits_honest_fallback() {
    let mut m = mk_module();
    let f = add_fn(&mut m, "escaped_env");
    m.classes[0].methods.push(f);
    m.func_mut(f).unwrap().frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
    {
        let _this = add_param(&mut m, f);
        let b = entry_of(&m, f);
        let ge = emit_val(
            &mut m,
            b,
            Op::GetEnv {
                env: erek_ir::EnvBase::Current,
                level: 0,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(ge) });
    }

    let report = erek_ir::verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let rf = crate::recover::recover_func(&m, f);
    let ge_stat = rf
        .histogram
        .get("GetEnv")
        .expect("GetEnv recorded in Stage-A histogram");
    assert_eq!(
        ge_stat.get(crate::recover::Outcome::Fallback),
        1,
        "{ge_stat:?}"
    );
    assert_eq!(
        ge_stat.get(crate::recover::Outcome::Plumbing),
        0,
        "{ge_stat:?}"
    );

    let out = decompile_module(&m, &EmitOptions::default());
    assert_eq!(
        out.stats.fallback_comments.get("GetEnv"),
        Some(&1),
        "{}",
        out.text
    );
    assert!(
        out.text
            .contains("undefined /*fallback GetEnv: escaped lexical environment handle has no JS source value*/"),
        "escaped GetEnv must emit explicit fallback comment:\n{}",
        out.text
    );
}

#[test]
fn swept_dead_block_definefunc_neither_drops_closure_nor_hoists_dead_globals() {
    let mut m = mk_module();
    let main_fn = add_ret_fn(&mut m, "func_main_0");
    let dead_fn = add_ret_fn(&mut m, "#*#");
    m.classes[0].methods.extend([main_fn, dead_fn]);

    // Allocate a block in `m.blocks` + `m.insts` WITHOUT registering it in
    // `func_main_0.blocks`, mirroring `erek_ir::ssa_build::sweep_dead_blocks` on
    // an empty-range `.catchall` handler (`safe_hole1..6`, `#113`).
    let swept_blk = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    let dead_clo = emit_val(
        &mut m,
        swept_blk,
        Op::DefineFunc {
            body: dead_fn,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let phantom_global = m.sym.intern("phantomSweptGlobal");
    push_inst(
        &mut m,
        swept_blk,
        Op::StoreGlobal {
            name: phantom_global,
            value: dead_clo,
        },
    );
    push_inst(
        &mut m,
        swept_blk,
        Op::StoreModuleVar {
            index: 99,
            value: dead_clo,
        },
    );
    push_inst(&mut m, swept_blk, Op::Return { value: None });

    let consumed = consumed_functions(&m);
    assert!(
        !consumed.contains(&dead_fn),
        "DefineFunc in swept dead block must not mark {dead_fn:?} consumed: {consumed:?}"
    );
    assert!(!consumed.contains(&main_fn));

    let out = decompile_module(&m, &EmitOptions::default());
    assert_eq!(
        out.stats.function_bodies,
        m.functions.len(),
        "every function in `m.functions` must emit:\n{}",
        out.text
    );
    assert!(
        !out.text.contains("phantomSweptGlobal") && !out.text.contains("m99"),
        "swept dead block must not hoist phantom globals or module slots:\n{}",
        out.text
    );
}

// ── Streaming, batching, orphan equivalence & 256 KiB stack tests (#33) ──

#[test]
fn emitter_class_funcs_indexed_and_unindexed_without_populated_methods() {
    let mut m = mk_module();
    let c1_sym = m.sym.intern("Lempty;");
    m.classes.push(ClassData::new(c1_sym, c1_sym));
    let c2_sym = m.sym.intern("Lsecond;");
    m.classes.push(ClassData::new(c2_sym, c2_sym));

    let add_for_cid = |m: &mut Module, cid: ClassId, name: &str| -> FuncId {
        let f = add_ret_fn(m, name);
        m.func_mut(f).unwrap().class_id = cid;
        f
    };

    let f0 = add_for_cid(&mut m, ClassId::new(2), "c2_first");
    let f1 = add_for_cid(&mut m, ClassId::new(0), "c0_first");
    let _f_oob = add_for_cid(&mut m, ClassId::new(77), "oob_class");
    let f3 = add_for_cid(&mut m, ClassId::new(2), "c2_second");
    let f4 = add_for_cid(&mut m, ClassId::new(0), "c0_second");

    // Verify `ClassData::methods` is completely unpopulated on every class.
    assert!(m.classes.iter().all(|c| c.methods.is_empty()));

    let opts = EmitOptions::default();
    let idx = DecompileIndex::build(&m);
    let idx_split = DecompileIndex::build_split(&m);
    let em_indexed = Emitter::new_internal(&m, Some(&idx), &opts, m.dialect);
    let em_split = Emitter::new_internal(&m, Some(&idx_split), &opts, m.dialect);
    let em_unindexed = Emitter::new_internal(&m, None, &opts, m.dialect);

    assert!(matches!(
        em_indexed.class_funcs(ClassId::new(0)),
        Cow::Borrowed(_)
    ));
    assert!(matches!(
        em_unindexed.class_funcs(ClassId::new(0)),
        Cow::Owned(_)
    ));

    let cases: &[(ClassId, &[FuncId])] = &[
        (ClassId::new(0), &[f1, f4]),
        (ClassId::new(1), &[]),
        (ClassId::new(2), &[f0, f3]),
        (ClassId::new(3), &[]),
        (ClassId::new(77), &[]),
        (ClassId::new(u32::MAX), &[]),
    ];
    for &(cid, expected) in cases {
        assert_eq!(idx.class_funcs(cid), expected);
        assert_eq!(idx_split.class_funcs(cid), expected);
        assert_eq!(em_indexed.class_funcs(cid).as_ref(), expected);
        assert_eq!(em_split.class_funcs(cid).as_ref(), expected);
        assert_eq!(em_unindexed.class_funcs(cid).as_ref(), expected);
    }
}

#[test]
fn emitter_ext_func_memo_adaptive_sparse_dense_and_oob_safety() {
    let mut m = mk_module();
    let f0 = add_ret_fn(&mut m, "f0");
    let f1 = add_ret_fn(&mut m, "f1");
    let f2 = add_ret_fn(&mut m, "f2");
    let opts = EmitOptions::default();
    let mut em = emitter(&m, &opts);

    // 1. Initially `Sparse` with zero heap allocation (`capacity == 0`), defaulting all reads to `0`.
    assert!(
        matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.is_empty() && map.capacity() == 0)
    );
    for fid in [
        f0,
        f1,
        f2,
        FuncId::new(3),
        FuncId::new(999),
        FuncId::new(u32::MAX),
    ] {
        assert_eq!(em.ext_func_memo(fid), 0);
    }

    // 2. Out-of-bounds writes and `tag == 0` writes on unrecorded slots must not allocate.
    em.set_ext_func_memo(FuncId::new(3), 9);
    em.set_ext_func_memo(FuncId::new(999), 42);
    em.set_ext_func_memo(FuncId::new(u32::MAX), 255);
    em.set_ext_func_memo(f0, 0);
    assert!(
        matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.is_empty() && map.capacity() == 0)
    );
    assert_eq!(em.ext_func_memo(FuncId::new(3)), 0);
    assert_eq!(em.ext_func_memo(FuncId::new(u32::MAX)), 0);

    // 3. Sparse reads, writes, overwrites, and `tag == 0` removal.
    em.set_ext_func_memo(f1, 17);
    assert!(matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 1));
    assert_eq!(em.ext_func_memo(f0), 0);
    assert_eq!(em.ext_func_memo(f1), 17);
    assert_eq!(em.ext_func_memo(f2), 0);

    em.set_ext_func_memo(f1, 99);
    assert!(matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 1));
    assert_eq!(em.ext_func_memo(f1), 99);

    em.set_ext_func_memo(f2, 255);
    assert!(matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 2));
    em.set_ext_func_memo(f1, 0);
    assert!(matches!(&em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 1));
    assert_eq!(em.ext_func_memo(f0), 0);
    assert_eq!(em.ext_func_memo(f1), 0);
    assert_eq!(em.ext_func_memo(f2), 255);
    assert_eq!(em.ext_func_memo(FuncId::new(3)), 0);

    // 4. Empty module (`0` functions) ignores every write safely without allocating.
    let empty_m = Module::new();
    let mut empty_em = emitter(&empty_m, &opts);
    empty_em.set_ext_func_memo(FuncId::new(0), 1);
    assert!(
        matches!(&empty_em.ext_func_memo, ExtFuncMemo::Sparse(map) if map.is_empty() && map.capacity() == 0)
    );
    assert_eq!(empty_em.ext_func_memo(FuncId::new(0)), 0);

    // 5. Sparse-to-dense upgrade at `min_len = 256` when `256 * 8 >= n_funcs` (`n_funcs == 1_000`),
    //    preserving all prior sparse entries.
    let mut m1000 = mk_module();
    for i in 0..1_000 {
        let _ = add_ret_fn(&mut m1000, &format!("fn_{i}"));
    }
    let mut em1000 = emitter(&m1000, &opts);
    let mut expected1000 = vec![0u8; 1_000];
    for k in 0..255usize {
        let idx = (k * 3) % 1_000;
        let tag = ((k % 254) + 1) as u8;
        expected1000[idx] = tag;
        em1000.set_ext_func_memo(FuncId::new(idx as u32), tag);
    }
    // The 256th distinct non-zero entry upgrades `Sparse` -> `Dense(1_000)`.
    let transient_idx = 255 * 3;
    let upgrade_idx = 256 * 3;
    assert_eq!(expected1000[transient_idx], 0);
    assert_eq!(expected1000[upgrade_idx], 0);
    em1000.set_ext_func_memo(FuncId::new(transient_idx as u32), 77);
    assert!(matches!(&em1000.ext_func_memo, ExtFuncMemo::Dense(v) if v.len() == 1_000));
    expected1000[transient_idx] = 77;
    for (i, &exp) in expected1000.iter().enumerate() {
        assert_eq!(em1000.ext_func_memo(FuncId::new(i as u32)), exp);
    }
    // Dense-mode updates, `tag = 0` clears, and OOB writes remain exact.
    em1000.set_ext_func_memo(FuncId::new(transient_idx as u32), 0);
    expected1000[transient_idx] = 0;
    em1000.set_ext_func_memo(FuncId::new(upgrade_idx as u32), 123);
    expected1000[upgrade_idx] = 123;
    em1000.set_ext_func_memo(FuncId::new(1_000), 88);
    assert_eq!(em1000.ext_func_memo(FuncId::new(1_000)), 0);
    for (i, &exp) in expected1000.iter().enumerate() {
        assert_eq!(em1000.ext_func_memo(FuncId::new(i as u32)), exp);
    }

    // Also verify clearing BEFORE reaching `256` keeps `ExtFuncMemo::Sparse`.
    let mut em1000_clear = emitter(&m1000, &opts);
    for i in 0..255u32 {
        em1000_clear.set_ext_func_memo(FuncId::new(i), 11);
    }
    em1000_clear.set_ext_func_memo(FuncId::new(0), 0);
    assert!(matches!(&em1000_clear.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 254));
    em1000_clear.set_ext_func_memo(FuncId::new(500), 22);
    assert!(matches!(&em1000_clear.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 255));
    em1000_clear.set_ext_func_memo(FuncId::new(501), 33);
    assert!(matches!(&em1000_clear.ext_func_memo, ExtFuncMemo::Dense(v) if v.len() == 1_000));
    assert_eq!(em1000_clear.ext_func_memo(FuncId::new(0)), 0);
    assert_eq!(em1000_clear.ext_func_memo(FuncId::new(1)), 11);
    assert_eq!(em1000_clear.ext_func_memo(FuncId::new(500)), 22);
    assert_eq!(em1000_clear.ext_func_memo(FuncId::new(501)), 33);

    // 6. On larger modules (`n_funcs == 4_096`), `map.len() >= 256` alone does NOT upgrade until
    //    `map.len() * 8 >= n_funcs` (`512` distinct non-zero entries).
    let mut m4096 = mk_module();
    for i in 0..4_096 {
        let _ = add_ret_fn(&mut m4096, &format!("big_{i}"));
    }
    let mut em4096 = emitter(&m4096, &opts);
    for i in 0..511usize {
        let tag = ((i % 253) + 1) as u8;
        em4096.set_ext_func_memo(FuncId::new(i as u32), tag);
    }
    assert!(
        matches!(&em4096.ext_func_memo, ExtFuncMemo::Sparse(map) if map.len() == 511),
        "must remain Sparse below 1/8 of n_funcs even past 256 entries"
    );
    em4096.set_ext_func_memo(FuncId::new(511), 254);
    assert!(matches!(&em4096.ext_func_memo, ExtFuncMemo::Dense(v) if v.len() == 4_096));
    for i in 0..511usize {
        let expected = ((i % 253) + 1) as u8;
        assert_eq!(em4096.ext_func_memo(FuncId::new(i as u32)), expected);
    }
    assert_eq!(em4096.ext_func_memo(FuncId::new(511)), 254);
    assert_eq!(em4096.ext_func_memo(FuncId::new(512)), 0);
    assert_eq!(em4096.ext_func_memo(FuncId::new(4_095)), 0);
}

#[test]
fn split_emission_reuses_sparse_ext_func_memo_across_records_in_batch() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use erek_ir::module::{Dialect, EsModule, FieldData, Modifiers};

    #[derive(Debug)]
    struct SplitMemoProbeExt {
        shared_fid: FuncId,
        shared_misses: Arc<AtomicUsize>,
        shared_hits: Arc<AtomicUsize>,
    }

    impl DecompileExtension for SplitMemoProbeExt {
        fn default_split_ext(&self) -> Option<&'static str> {
            Some("ets")
        }

        fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
            assert!(
                matches!(em.ext_func_memo, ExtFuncMemo::Sparse(_)),
                "per-batch split memo must remain Sparse on low-touch records"
            );
            let cached = em.ext_func_memo(self.shared_fid);
            if cached == 0 {
                self.shared_misses.fetch_add(1, Ordering::Relaxed);
                em.set_ext_func_memo(self.shared_fid, 0x5A);
            } else {
                assert_eq!(cached, 0x5A);
                self.shared_hits.fetch_add(1, Ordering::Relaxed);
            }
            if em.ext_func_memo(func) == 0 {
                let tag = ((func.index() % 200) + 1) as u8;
                em.set_ext_func_memo(func, tag);
            }
        }

        fn try_emit_top_level_func(
            &self,
            em: &mut Emitter<'_>,
            func: FuncId,
            out: &mut String,
        ) -> Option<TopLevelSugarEmit> {
            let fd = em.module().func(func)?;
            let raw_name = sym_str(em.module(), fd.name);
            if raw_name == "func_main_0" || fd.role.is_module_init() {
                return None;
            }
            let tag = em.ext_func_memo(func);
            assert_ne!(tag, 0, "precompute_components memo must survive to emit");
            assert_eq!(em.ext_func_memo(self.shared_fid), 0x5A);
            let (rf, body) = em.func_nodes(func, true);
            em.stats_mut().functions += 1;
            let emitted_name = em.fn_names_mut().mint(&rf.name);
            out.push_str(&format!("/* memo:{tag} */\nfunction {emitted_name}() {{\n"));
            em.emit_nodes(&body, 1, out);
            out.push_str("}\n");
            Some(TopLevelSugarEmit {
                emitted_name,
                raw_name,
            })
        }
    }

    let mut m = Module::with_dialect(Dialect::DynamicEcma);
    let add_split_cls = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        m.classes.push(ClassData::new(sym, sym));
        cid
    };
    let add_split_ret_fn = |m: &mut Module, cid: ClassId, name: &str| -> FuncId {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.modifiers |= Modifiers::STATIC;
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(fid).unwrap().blocks.push(bid);
        for _ in 0..3 {
            let _ = add_param(m, fid);
        }
        push_inst(m, bid, Op::Return { value: None });
        fid
    };
    let attach_esm = |m: &mut Module, cid: ClassId, export_ident: &str| {
        let name = m.classes[cid.index()].descriptor;
        let exp_sym = m.sym.intern(export_ident);
        let _ = m.add_module_record(erek_ir::ModuleRecord {
            name,
            owner_class: Some(cid),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(EsModule {
                module_requests: Vec::new(),
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: exp_sym,
                    export_name: exp_sym,
                }],
            }),
        });
    };

    let cid_shared = add_split_cls(&mut m, "Lapp/Shared;");
    let shared_fid = add_split_ret_fn(&mut m, cid_shared, "sharedHelper");
    let _ = add_split_ret_fn(&mut m, cid_shared, "func_main_0");
    attach_esm(&mut m, cid_shared, "sharedHelper");

    // Add an intervening JSON record between source records in the same batch.
    let cid_json = add_split_cls(&mut m, "Lapp/config;");
    {
        let jf_name = m.sym.intern("jsonFileContent");
        let jf_val = m.sym.intern("{\"ok\":true}");
        let jf_cid = m.consts.intern(Const::String(jf_val));
        m.classes[cid_json.index()].fields.push(FieldData {
            name: jf_name,
            ty: Ty::Any,
            modifiers: Modifiers::NONE,
            initial_value: Some(jf_cid),
            annotations: Vec::new(),
        });
    }

    let cid_a = add_split_cls(&mut m, "Lapp/PageA;");
    let fa = add_split_ret_fn(&mut m, cid_a, "renderA");
    let _ = add_split_ret_fn(&mut m, cid_a, "func_main_0");
    attach_esm(&mut m, cid_a, "renderA");

    let cid_b = add_split_cls(&mut m, "Lapp/PageB;");
    let fb = add_split_ret_fn(&mut m, cid_b, "renderB");
    let _ = add_split_ret_fn(&mut m, cid_b, "func_main_0");
    attach_esm(&mut m, cid_b, "renderB");

    // Pad with synthetic metadata methods so `m.functions.len() > 256` without
    // creating extra split files (`L_ESModuleRecord;` is skipped by split planning).
    let cid_meta = add_split_cls(&mut m, "L_ESModuleRecord;");
    for i in 0..600 {
        let _ = add_split_ret_fn(&mut m, cid_meta, &format!("meta_fn_{i}"));
    }

    let misses_single_batch = Arc::new(AtomicUsize::new(0));
    let hits_single_batch = Arc::new(AtomicUsize::new(0));
    let opts_single_batch = EmitOptions {
        extension: Some(Arc::new(SplitMemoProbeExt {
            shared_fid,
            shared_misses: Arc::clone(&misses_single_batch),
            shared_hits: Arc::clone(&hits_single_batch),
        })),
        ..EmitOptions::default()
    };
    let split_single_batch = crate::split::decompile_module_split(&m, &opts_single_batch);
    assert_eq!(split_single_batch.files.len(), 4);
    assert_eq!(
        misses_single_batch.load(Ordering::Relaxed),
        1,
        "shared function tag must be computed once and reused across all records in the batch (even across intervening JSON records)"
    );
    assert!(
        hits_single_batch.load(Ordering::Relaxed) >= 5,
        "subsequent functions and sibling records in the batch must hit the cached memo tag"
    );

    let tag_a = ((fa.index() % 200) + 1) as u8;
    let tag_b = ((fb.index() % 200) + 1) as u8;
    let file_a = split_single_batch
        .files
        .iter()
        .find(|f| f.rel_path == "app/PageA.ets")
        .unwrap();
    let file_b = split_single_batch
        .files
        .iter()
        .find(|f| f.rel_path == "app/PageB.ets")
        .unwrap();
    assert!(file_a.text.contains(&format!("/* memo:{tag_a} */")));
    assert!(file_b.text.contains(&format!("/* memo:{tag_b} */")));

    // Across 1-record batches (`BatchLimits { max_insts: 1, max_funcs: 1 }`), each source record
    // runs in its own batch (`misses == 3` across the 3 source records) while producing
    // byte-for-byte identical output.
    let misses_tiny_batch = Arc::new(AtomicUsize::new(0));
    let hits_tiny_batch = Arc::new(AtomicUsize::new(0));
    let opts_tiny_batch = EmitOptions {
        extension: Some(Arc::new(SplitMemoProbeExt {
            shared_fid,
            shared_misses: Arc::clone(&misses_tiny_batch),
            shared_hits: Arc::clone(&hits_tiny_batch),
        })),
        ..EmitOptions::default()
    };
    let split_tiny_batch = crate::split::split_with_limits(
        &m,
        &opts_tiny_batch,
        BatchLimits {
            max_insts: 1,
            max_funcs: 1,
        },
    );
    assert_eq!(misses_tiny_batch.load(Ordering::Relaxed), 3);
    assert_eq!(split_single_batch.files, split_tiny_batch.files);
    assert_eq!(split_single_batch.stats, split_tiny_batch.stats);
}

#[test]
fn desugar_hbc_v1_coroutines_duplicate_helpers_indexed_matches_unindexed() {
    use erek_ir::function::{Catch, Edge, TryRegion};
    use erek_ir::op::{EnvBase, LexEnvKind, OwnStoreKind};
    use erek_ir::{EdgeKind, FrameAbi, SwitchData, verify_module};

    fn link_normal(m: &mut Module, from: BlockId, to: BlockId) {
        let edge = Edge {
            from,
            kind: EdgeKind::Normal,
        };
        if !m.block(to).unwrap().preds.contains(&edge) {
            m.block_mut(to).unwrap().preds.push(edge);
        }
    }

    fn emit_throw_term(m: &mut Module, b: BlockId, value: ValueId) {
        push_inst(m, b, Op::Throw { value });
        push_inst(m, b, Op::Unreachable);
    }

    fn add_blk(m: &mut Module, f: FuncId) -> BlockId {
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f).unwrap().blocks.push(b);
        b
    }

    fn add_hermes_fn(m: &mut Module, name: &str, kind: FunctionKind) -> FuncId {
        let sym = m.sym.intern(name);
        let id = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(ClassId::new(0), sym, kind);
        fd.frame_abi = FrameAbi::HERMES_DEFAULT;
        m.functions.push(fd);
        m.classes[0].methods.push(id);
        let _ = add_blk(m, id);
        id
    }

    fn load_num(m: &mut Module, b: BlockId, x: f64) -> ValueId {
        let c = m.consts.intern(Const::Number(x.to_bits()));
        emit_val(m, b, Op::LoadConst(c))
    }

    fn emit_clo(m: &mut Module, b: BlockId, body: FuncId, env: EnvBase, length: u16) -> ValueId {
        let df = emit_val(
            m,
            b,
            Op::DefineFunc {
                body,
                env,
                captures: Vec::new(),
                length,
            },
        );
        emit_val(m, b, Op::AllocClosure { func: df })
    }

    fn emit_iter_res(m: &mut Module, b: BlockId, val: ValueId, done: bool) -> ValueId {
        let k_val = m.sym.intern("value");
        let k_done = m.sym.intern("done");
        let c_kv = m.consts.intern(Const::String(k_val));
        let c_kd = m.consts.intern(Const::String(k_done));
        let c_null = m.consts.intern(Const::Null);
        let c_done = m.consts.intern(Const::Bool(done));
        let shape = m.consts.push_object([
            erek_ir::consts::ObjectEntry::new(c_kv, c_null),
            erek_ir::consts::ObjectEntry::new(c_kd, c_done),
        ]);
        let obj = emit_val(m, b, Op::AllocObject { shape });
        push_inst(
            m,
            b,
            Op::StoreOwnPropName {
                object: obj,
                name: k_val,
                value: val,
                kind: OwnStoreKind::OwnProp,
            },
        );
        obj
    }

    fn emit_sw(
        m: &mut Module,
        b: BlockId,
        disc: ValueId,
        cases: Vec<(f64, BlockId)>,
        default_dest: BlockId,
    ) {
        let mut ir_cases = Vec::with_capacity(cases.len());
        for (n, target) in cases {
            let cid = m.consts.intern(Const::Number(n.to_bits()));
            link_normal(m, b, target);
            ir_cases.push(IrSwitchCase::new(cid, target));
        }
        link_normal(m, b, default_dest);
        push_inst(
            m,
            b,
            Op::Switch(Box::new(SwitchData {
                discriminant: disc,
                cases: ir_cases,
                default_dest,
            })),
        );
    }

    fn add_helper_pair(m: &mut Module) -> (FuncId, FuncId) {
        let cg = add_hermes_fn(m, "__erek_hbc_create_generator", FunctionKind::Function);
        let cg_b = entry_of(m, cg);
        let _ = add_param(m, cg);
        let step = add_param(m, cg);
        push_inst(m, cg_b, Op::Return { value: Some(step) });

        let sa = add_hermes_fn(m, "__erek_hbc_spawn_async", FunctionKind::Function);
        let sa_b = entry_of(m, sa);
        let _ = add_param(m, sa);
        let g = add_param(m, sa);
        let _ = add_param(m, sa);
        let _ = add_param(m, sa);
        push_inst(m, sa_b, Op::Return { value: Some(g) });
        (cg, sa)
    }

    fn build_one_yield_coro(m: &mut Module, cg_helper: FuncId, name: &str) -> (FuncId, FuncId) {
        let gen_fid = add_hermes_fn(m, name, FunctionKind::Function);
        let step_fid = add_hermes_fn(m, &format!("{name}_step"), FunctionKind::Function);

        let gb = entry_of(m, gen_fid);
        let g_this = add_param(m, gen_fid);
        let g_p1 = add_param(m, gen_fid);
        let g_e0 = emit_val(
            m,
            gb,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let g_env = emit_val(
            m,
            gb,
            Op::NewLexEnv {
                parent: EnvBase::Value(g_e0),
                num_vars: 7,
                kind: LexEnvKind::Plain,
            },
        );
        for (slot, val) in [(0u16, g_this), (1u16, g_p1)] {
            push_inst(
                m,
                gb,
                Op::PutLexVar {
                    env: EnvBase::Value(g_env),
                    level: 0,
                    slot,
                    value: val,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        for slot in [2u16, 3u16] {
            let z = load_num(m, gb, 0.0);
            push_inst(
                m,
                gb,
                Op::PutLexVar {
                    env: EnvBase::Value(g_env),
                    level: 0,
                    slot,
                    value: z,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        let cg_clo = emit_clo(m, gb, cg_helper, EnvBase::Current, 1);
        let step_clo = emit_clo(m, gb, step_fid, EnvBase::Value(g_env), 2);
        let res = emit_val(
            m,
            gb,
            Op::Call {
                callee: cg_clo,
                this: None,
                args: vec![step_clo],
                kind: CallKind::Direct,
            },
        );
        push_inst(m, gb, Op::Return { value: Some(res) });

        // Step closure with 1 suspension point (`state 0 -> yield p1 + 1 -> state 1 -> return recv`).
        let sb = entry_of(m, step_fid);
        let _ = add_param(m, step_fid);
        let act_v = add_param(m, step_fid);
        let val_v = add_param(m, step_fid);
        let s_env = emit_val(
            m,
            sb,
            Op::GetEnv {
                env: EnvBase::Current,
                level: 0,
            },
        );
        let exec_v = emit_val(
            m,
            sb,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );

        let b_exec2 = add_blk(m, step_fid);
        let b_exec3 = add_blk(m, step_fid);
        let b_try_head = add_blk(m, step_fid);
        let b_catch = add_blk(m, step_fid);
        emit_sw(
            m,
            sb,
            exec_v,
            vec![(2.0, b_exec2), (3.0, b_exec3)],
            b_try_head,
        );

        let c3_2 = load_num(m, b_exec2, 3.0);
        push_inst(
            m,
            b_exec2,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                value: c3_2,
                kind: LexEnvKind::Plain,
            },
        );
        let msg_sym = m.sym.intern("executing");
        let msg_cid = m.consts.intern(Const::String(msg_sym));
        let msg_v = emit_val(m, b_exec2, Op::LoadConst(msg_cid));
        emit_throw_term(m, b_exec2, msg_v);

        let b_e3_throw = add_blk(m, step_fid);
        let b_e3_ret = add_blk(m, step_fid);
        let b_e3_def = add_blk(m, step_fid);
        emit_sw(
            m,
            b_exec3,
            act_v,
            vec![(1.0, b_e3_throw), (2.0, b_e3_ret)],
            b_e3_def,
        );
        emit_throw_term(m, b_e3_throw, val_v);
        let r3 = emit_iter_res(m, b_e3_ret, val_v, true);
        push_inst(m, b_e3_ret, Op::Return { value: Some(r3) });
        let undef_cid = m.consts.intern(Const::Undefined);
        let u3 = emit_val(m, b_e3_def, Op::LoadConst(undef_cid));
        let r3d = emit_iter_res(m, b_e3_def, u3, true);
        push_inst(m, b_e3_def, Op::Return { value: Some(r3d) });

        let mut protected = vec![b_try_head];
        let c2 = load_num(m, b_try_head, 2.0);
        push_inst(
            m,
            b_try_head,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                value: c2,
                kind: LexEnvKind::Plain,
            },
        );
        let inner_v = emit_val(
            m,
            b_try_head,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let st0 = add_blk(m, step_fid);
        let st1 = add_blk(m, step_fid);
        emit_sw(m, b_try_head, inner_v, vec![(0.0, st0)], st1);

        for (k, st_bb) in [(0usize, st0), (1usize, st1)] {
            protected.push(st_bb);
            let b_throw = add_blk(m, step_fid);
            let b_def = add_blk(m, step_fid);
            let b_ret = add_blk(m, step_fid);
            let b_cont = add_blk(m, step_fid);
            protected.extend([b_throw, b_def, b_ret, b_cont]);

            emit_sw(m, st_bb, act_v, vec![(1.0, b_throw)], b_def);
            let c3_t = load_num(m, b_throw, 3.0);
            push_inst(
                m,
                b_throw,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 2,
                    value: c3_t,
                    kind: LexEnvKind::Plain,
                },
            );
            emit_throw_term(m, b_throw, val_v);

            push_inst(
                m,
                b_def,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 4,
                    value: val_v,
                    kind: LexEnvKind::Plain,
                },
            );
            let recv_tmp = emit_val(
                m,
                b_def,
                Op::GetLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 4,
                    kind: LexEnvKind::Plain,
                },
            );
            let two = load_num(m, b_def, 2.0);
            let is_ret = emit_val(
                m,
                b_def,
                Op::Compare {
                    op: CmpOp::StrictEq,
                    lhs: act_v,
                    rhs: two,
                },
            );
            push_inst(
                m,
                b_def,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 5,
                    value: is_ret,
                    kind: LexEnvKind::Plain,
                },
            );
            let is_ret_r = emit_val(
                m,
                b_def,
                Op::GetLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 5,
                    kind: LexEnvKind::Plain,
                },
            );
            link_normal(m, b_def, b_ret);
            link_normal(m, b_def, b_cont);
            push_inst(
                m,
                b_def,
                Op::CondBranch {
                    cond: is_ret_r,
                    true_dest: b_ret,
                    false_dest: b_cont,
                },
            );

            let c3_r = load_num(m, b_ret, 3.0);
            push_inst(
                m,
                b_ret,
                Op::PutLexVar {
                    env: EnvBase::Value(s_env),
                    level: 0,
                    slot: 2,
                    value: c3_r,
                    kind: LexEnvKind::Plain,
                },
            );
            let rr = emit_iter_res(m, b_ret, recv_tmp, true);
            push_inst(m, b_ret, Op::Return { value: Some(rr) });

            if k == 0 {
                let p1_v = emit_val(
                    m,
                    b_cont,
                    Op::GetLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 1,
                        kind: LexEnvKind::Plain,
                    },
                );
                let one = load_num(m, b_cont, 1.0);
                let yv = emit_val(
                    m,
                    b_cont,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: p1_v,
                        rhs: one,
                    },
                );
                let next_st = load_num(m, b_cont, 1.0);
                push_inst(
                    m,
                    b_cont,
                    Op::PutLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 3,
                        value: next_st,
                        kind: LexEnvKind::Plain,
                    },
                );
                let c1 = load_num(m, b_cont, 1.0);
                push_inst(
                    m,
                    b_cont,
                    Op::PutLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 2,
                        value: c1,
                        kind: LexEnvKind::Plain,
                    },
                );
                let yr = emit_iter_res(m, b_cont, yv, false);
                push_inst(m, b_cont, Op::Return { value: Some(yr) });
            } else {
                let c3_f = load_num(m, b_cont, 3.0);
                push_inst(
                    m,
                    b_cont,
                    Op::PutLexVar {
                        env: EnvBase::Value(s_env),
                        level: 0,
                        slot: 2,
                        value: c3_f,
                        kind: LexEnvKind::Plain,
                    },
                );
                let fr = emit_iter_res(m, b_cont, recv_tmp, true);
                push_inst(m, b_cont, Op::Return { value: Some(fr) });
            }
        }

        let exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: Ty::Any,
        });
        for &pb in &protected {
            m.block_mut(b_catch).unwrap().preds.push(Edge {
                from: pb,
                kind: EdgeKind::Exceptional,
            });
        }
        m.func_mut(step_fid).unwrap().try_regions.push(TryRegion {
            protected,
            catches: vec![Catch {
                handler: b_catch,
                exception: exc,
                type_class: None,
            }],
        });
        push_inst(
            m,
            b_catch,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 6,
                value: exc,
                kind: LexEnvKind::Plain,
            },
        );
        let c3_c = load_num(m, b_catch, 3.0);
        push_inst(
            m,
            b_catch,
            Op::PutLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 2,
                value: c3_c,
                kind: LexEnvKind::Plain,
            },
        );
        let err_r = emit_val(
            m,
            b_catch,
            Op::GetLexVar {
                env: EnvBase::Value(s_env),
                level: 0,
                slot: 6,
                kind: LexEnvKind::Plain,
            },
        );
        emit_throw_term(m, b_catch, err_r);

        (gen_fid, step_fid)
    }

    // 1. Helper-free module exercises `O(1)` `hbc_create_gen_helpers.is_empty()` early exit.
    let mut no_helper_m = mk_module();
    let plain_a = add_ret_fn(&mut no_helper_m, "plainA");
    let plain_b = add_ret_fn(&mut no_helper_m, "plainB");
    let no_helper_idx = DecompileIndex::build(&no_helper_m);
    assert!(no_helper_idx.hbc_create_gen_helpers.is_empty());
    let mut nh_some: BTreeMap<FuncId, PreparedFunc> = [plain_a, plain_b]
        .into_iter()
        .map(|f| {
            (
                f,
                prepare_func_only(&no_helper_m, Some(&no_helper_idx), f, true),
            )
        })
        .collect();
    let mut nh_none = nh_some.clone();
    folds::desugar_hbc_v1_coroutines(&no_helper_m, Some(&no_helper_idx), &mut nh_some);
    folds::desugar_hbc_v1_coroutines(&no_helper_m, None, &mut nh_none);
    assert_eq!(
        nh_some[&plain_a].body, nh_none[&plain_a].body,
        "helper-free early exit must match unindexed path"
    );

    // 2. Module with TWO duplicate `__erek_hbc_create_generator` and TWO duplicate
    //    `__erek_hbc_spawn_async` helpers, cross-paired across standalone generators
    //    and async wrappers.
    let mut m = mk_module();
    let main_fn = add_hermes_fn(&mut m, "global", FunctionKind::Function);
    let (cg_a, sa_a) = add_helper_pair(&mut m);
    let (cg_b, sa_b) = add_helper_pair(&mut m);

    let mb = entry_of(&m, main_fn);
    let _ = add_param(&mut m, main_fn);

    let (gen_a, _) = build_one_yield_coro(&mut m, cg_a, "genWithHelperA");
    let (gen_b, _) = build_one_yield_coro(&mut m, cg_b, "genWithHelperB");
    let (backing_for_async_a, _) = build_one_yield_coro(&mut m, cg_b, "_backing_cg_b");
    let (backing_for_arrow_b, _) = build_one_yield_coro(&mut m, cg_a, "_backing_cg_a");

    let async_fn_a = add_hermes_fn(&mut m, "asyncWithSpawnA", FunctionKind::Function);
    {
        let ab = entry_of(&m, async_fn_a);
        let a_this = add_param(&mut m, async_fn_a);
        let _ = add_param(&mut m, async_fn_a);
        let g_clo = emit_clo(&mut m, ab, backing_for_async_a, EnvBase::Current, 1);
        let sa_clo = emit_clo(&mut m, ab, sa_a, EnvBase::Current, 3);
        let args_v = emit_val(&mut m, ab, Op::GetUnmappedArgs);
        let prom = emit_val(
            &mut m,
            ab,
            Op::Call {
                callee: sa_clo,
                this: None,
                args: vec![g_clo, a_this, args_v],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, ab, Op::Return { value: Some(prom) });
    }

    let async_arrow_b = add_hermes_fn(&mut m, "", FunctionKind::Arrow);
    {
        let ab = entry_of(&m, async_arrow_b);
        let a_this = add_param(&mut m, async_arrow_b);
        let _ = add_param(&mut m, async_arrow_b);
        let g_clo = emit_clo(&mut m, ab, backing_for_arrow_b, EnvBase::Current, 1);
        let sa_clo = emit_clo(&mut m, ab, sa_b, EnvBase::Current, 3);
        let args_v = emit_val(&mut m, ab, Op::GetUnmappedArgs);
        let prom = emit_val(
            &mut m,
            ab,
            Op::Call {
                callee: sa_clo,
                this: None,
                args: vec![g_clo, a_this, args_v],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, ab, Op::Return { value: Some(prom) });
    }

    for (sym_name, fid) in [
        ("genA", gen_a),
        ("genB", gen_b),
        ("asyncA", async_fn_a),
        ("arrowB", async_arrow_b),
    ] {
        let clo = emit_clo(&mut m, mb, fid, EnvBase::Current, 1);
        let sym = m.sym.intern(sym_name);
        push_inst(
            &mut m,
            mb,
            Op::StoreGlobal {
                name: sym,
                value: clo,
            },
        );
    }
    push_inst(&mut m, mb, Op::Return { value: None });
    let vr = verify_module(&m);
    assert!(vr.is_ok(), "verify_module failed: {:?}", vr.errors);

    let idx = DecompileIndex::build(&m);
    let idx_split = DecompileIndex::build_split(&m);
    assert_eq!(idx.hbc_create_gen_helpers, BTreeSet::from([cg_a, cg_b]));
    assert_eq!(idx.hbc_spawn_async_helpers, BTreeSet::from([sa_a, sa_b]));

    let consumed = consumed_functions_cached(&m, &idx.const_method_refs);
    let base_batch: BTreeMap<FuncId, PreparedFunc> = (0..m.functions.len())
        .map(|fi| {
            let fid = FuncId::new(fi as u32);
            (
                fid,
                prepare_func_only(&m, Some(&idx), fid, !consumed.contains(&fid)),
            )
        })
        .collect();

    let mut batch_some = base_batch.clone();
    let mut batch_split = base_batch.clone();
    let mut batch_none = base_batch;
    folds::desugar_hbc_v1_coroutines(&m, Some(&idx), &mut batch_some);
    folds::desugar_hbc_v1_coroutines(&m, Some(&idx_split), &mut batch_split);
    folds::desugar_hbc_v1_coroutines(&m, None, &mut batch_none);

    assert_eq!(batch_some[&gen_a].rf.kind, FunctionKind::Generator);
    assert_eq!(batch_some[&gen_b].rf.kind, FunctionKind::Generator);
    assert_eq!(batch_some[&async_fn_a].rf.kind, FunctionKind::Async);
    assert_eq!(batch_some[&async_arrow_b].rf.kind, FunctionKind::AsyncArrow);
    assert_eq!(batch_some[&gen_a].fold_stats.gen_driver_sites, 1);
    assert_eq!(batch_some[&gen_b].fold_stats.gen_driver_sites, 1);
    assert_eq!(batch_some[&async_fn_a].fold_stats.async_machine_sites, 1);
    assert_eq!(batch_some[&async_arrow_b].fold_stats.async_machine_sites, 1);

    for (fid, p_some) in &batch_some {
        let p_split = &batch_split[fid];
        let p_none = &batch_none[fid];
        assert_eq!(p_some.rf.kind, p_none.rf.kind, "kind mismatch on {fid:?}");
        assert_eq!(
            p_some.rf.params, p_none.rf.params,
            "params mismatch on {fid:?}"
        );
        assert_eq!(
            p_some.rf.hidden_params, p_none.rf.hidden_params,
            "hidden_params mismatch on {fid:?}"
        );
        assert_eq!(
            p_some.fold_stats, p_none.fold_stats,
            "fold_stats mismatch on {fid:?}"
        );
        assert_eq!(p_some.body, p_none.body, "body mismatch on {fid:?}");
        assert_eq!(p_some.body, p_split.body, "split body mismatch on {fid:?}");
    }

    let decomp = decompile_module(&m, &EmitOptions::default());
    assert!(
        decomp.text.contains("function* genWithHelperA(")
            && decomp.text.contains("function* genWithHelperB(")
            && decomp.text.contains("async function asyncWithSpawnA(")
            && decomp.text.contains("arrowB = async ("),
        "all duplicate-helper V1 coroutines must emit idiomatic generator/async syntax:\n{}",
        decomp.text
    );
}

mod batch_and_stack;
mod desugaring;
mod hermes_strict_globals;
