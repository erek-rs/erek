//! Fold AST/Stmt/Leaf/SNode walker, flow, jump, and sweep unit tests.

use super::*;

// ── name/expr walkers: every statement & expression kind ───────

/// Statements carrying one temp `x`/42 in each expression position.
fn stmts_with_x() -> Vec<Stmt> {
    let x = || tm("x", 42);
    vec![
        Stmt::Declare {
            name: "d".to_string(),
            mutable: false,
            value: x(),
            value_id: ValueId::new(1),
        },
        Stmt::PhiAssign {
            target: "p".to_string(),
            value: x(),
            to: BlockId::new(3),
            exceptional: false,
        },
        Stmt::Expr(x()),
        Stmt::Throw(x()),
        Stmt::Return(Some(x())),
        Stmt::StoreProp {
            object: x(),
            name: "k".to_string(),
            dot_legal: true,
            value: ident("y"),
            own: false,
        },
        Stmt::StoreIndex {
            object: ident("y"),
            index: x(),
            value: ident("y"),
            own: false,
        },
        Stmt::StoreDyn {
            object: ident("y"),
            key: ident("y"),
            value: x(),
            own: false,
        },
        Stmt::DefineMethod {
            object: x(),
            name: "m".to_string(),
            func: ident("f"),
            length: 0,
        },
        Stmt::StorePrivate {
            object: ident("y"),
            name: "p".to_string(),
            value: x(),
            define: false,
        },
        Stmt::StoreSuper {
            name: None,
            key: Some(x()),
            value: ident("y"),
        },
        Stmt::StoreSuper {
            name: Some("k".to_string()),
            key: None,
            value: x(),
        },
        Stmt::LexStore {
            level: 0,
            slot: 0,
            own: true,
            name: "l".to_string(),
            value: x(),
        },
        Stmt::GlobalStore {
            name: "g".to_string(),
            value: x(),
            tolerant: false,
            lexical_record: false,
            is_const: false,
        },
        Stmt::ModuleStore {
            index: 0,
            name: "m0".to_string(),
            value: x(),
        },
        Stmt::CondBranch {
            cond: x(),
            true_dest: BlockId::new(1),
            false_dest: BlockId::new(2),
        },
    ]
}

#[test]
fn name_use_walkers_cover_every_statement_kind() {
    for s in stmts_with_x() {
        assert!(stmt_uses_name(&s, "x"), "{s:?}");
        assert!(!stmt_uses_name(&s, "absent"), "{s:?}");
    }
    // Binding-position name matches.
    assert!(stmt_uses_name(
        &Stmt::Declare {
            name: "x".to_string(),
            mutable: true,
            value: ident("y"),
            value_id: ValueId::new(1),
        },
        "x"
    ));
    assert!(stmt_uses_name(
        &Stmt::PhiDecl {
            name: "x".to_string(),
            value_id: ValueId::new(1),
        },
        "x"
    ));
    assert!(stmt_uses_name(
        &Stmt::PhiAssign {
            target: "x".to_string(),
            value: ident("y"),
            to: BlockId::new(3),
            exceptional: false,
        },
        "x"
    ));
    assert!(stmt_uses_name(
        &Stmt::LexStore {
            level: 0,
            slot: 0,
            own: true,
            name: "x".to_string(),
            value: ident("y"),
        },
        "x"
    ));
    // The catch-all arm: statements without expression positions.
    for s in [
        Stmt::Return(None),
        Stmt::ScopePop,
        Stmt::Unreachable,
        Stmt::Debugger,
        Stmt::Branch {
            dest: BlockId::new(0),
        },
        Stmt::CatchBind {
            name: "x".to_string(),
        },
    ] {
        assert!(!stmt_uses_name(&s, "x"), "{s:?}");
    }
    // Leaf-level dispatch arms.
    assert!(leaf_uses_name(
        &Leaf::Destructure {
            obj: tm("x", 42),
            keys: vec![("k".to_string(), "t".to_string())],
            rest: "r".to_string(),
        },
        "x"
    ));
    assert!(!leaf_uses_name(
        &Leaf::Destructure {
            obj: ident("y"),
            keys: vec![],
            rest: "x".to_string(),
        },
        "x"
    ));
    assert!(leaf_uses_name(
        &Leaf::Decl {
            name: "d".to_string(),
            mutable: true,
            value: Some(tm("x", 42)),
        },
        "x"
    ));
    assert!(!leaf_uses_name(
        &Leaf::Decl {
            name: "d".to_string(),
            mutable: true,
            value: None,
        },
        "x"
    ));
    assert!(leaf_uses_name(
        &Leaf::Assign {
            target: "x".to_string(),
            value: ident("y"),
        },
        "x"
    ));
    assert!(leaf_uses_name(
        &Leaf::Assign {
            target: "z".to_string(),
            value: tm("x", 42),
        },
        "x"
    ));
    assert!(leaves_use_name(
        &[Leaf::Assign {
            target: "z".to_string(),
            value: tm("x", 42),
        }],
        "x"
    ));
    // temp_name / temp_value / expr_uses_value primitives.
    assert_eq!(temp_name(&tm("x", 42)), Some("x"));
    assert_eq!(temp_name(&ident("x")), Some("x"));
    assert_eq!(temp_name(&num(1.0)), None);
    assert_eq!(temp_value(&tm("x", 42)), Some(ValueId::new(42)));
    assert_eq!(temp_value(&ident("x")), None);
    assert!(expr_uses_value(&call0(tm("x", 42)), ValueId::new(42)));
    assert!(!expr_uses_value(&call0(tm("x", 42)), ValueId::new(7)));
    assert!(expr_uses_name(&call0(ident("x")), "x"));
    assert!(!expr_uses_name(&num(1.0), "x"));
}

/// One specimen per `Expr` variant, with its direct-child count.
fn all_exprs() -> Vec<(Expr, usize)> {
    vec![
        (Expr::Lit(Lit::Null), 0),
        (ident("a"), 0),
        (tm("t", 1), 0),
        (prop(ident("o"), "n"), 1),
        (
            Expr::PropIndex {
                object: bx(ident("o")),
                index: bx(num(0.0)),
            },
            2,
        ),
        (
            Expr::PropDyn {
                object: bx(ident("o")),
                key: bx(ident("k")),
            },
            2,
        ),
        (
            Expr::PrivateLoad {
                object: bx(ident("o")),
                name: "p".to_string(),
            },
            1,
        ),
        (
            Expr::PrivateTest {
                object: bx(ident("o")),
                name: "p".to_string(),
            },
            1,
        ),
        (
            Expr::SuperProp {
                name: Some("n".to_string()),
                key: None,
            },
            0,
        ),
        (
            Expr::SuperProp {
                name: None,
                key: Some(bx(ident("k"))),
            },
            1,
        ),
        (
            Expr::Call {
                callee: bx(ident("f")),
                this: Some(bx(ident("t"))),
                args: vec![ident("a")],
                kind: CallKind::Direct,
            },
            3,
        ),
        (call0(ident("f")), 1),
        (Expr::SuperMarker, 0),
        (
            Expr::DynamicImport {
                specifier: bx(strlit("m")),
            },
            1,
        ),
        (
            Expr::Unary {
                op: UnOp::LogicalNot,
                operand: bx(ident("a")),
            },
            1,
        ),
        (
            Expr::Delete {
                target: bx(ident("a")),
            },
            1,
        ),
        (
            Expr::Binary {
                op: BinOp::Add,
                left: bx(ident("a")),
                right: bx(num(1.0)),
            },
            2,
        ),
        (cmp(CmpOp::Eq, ident("a"), ident("b")), 2),
        (
            Expr::RegExp {
                pattern: "x".to_string(),
                flags: "g".to_string(),
            },
            0,
        ),
        (Expr::ObjectLit { entries: vec![] }, 0),
        (Expr::ArrayLit { elements: vec![] }, 0),
        (
            Expr::Closure {
                body: FuncId::new(0),
                name: "f".to_string(),
                kind: FunctionKind::Function,
                captures: vec![("c".to_string(), ident("cap"))],
            },
            1,
        ),
        (
            Expr::Class {
                ctor: FuncId::new(0),
                name: "C".to_string(),
                heritage: Some(bx(ident("B"))),
                member_buffer: ConstId::new(0),
                members: vec![],
                sendable: false,
            },
            1,
        ),
        (
            Expr::Class {
                ctor: FuncId::new(0),
                name: "C".to_string(),
                heritage: None,
                member_buffer: ConstId::new(0),
                members: vec![],
                sendable: false,
            },
            0,
        ),
        (
            Expr::Yield {
                value: bx(ident("v")),
            },
            1,
        ),
        (
            Expr::YieldStar {
                value: bx(ident("v")),
            },
            1,
        ),
        (
            Expr::Await {
                value: bx(ident("v")),
                uncaught: false,
            },
            1,
        ),
        (Expr::NewTarget, 0),
        (Expr::GlobalThis, 0),
        (Expr::SelfFunction("f".to_string()), 0),
        (Expr::Arguments, 0),
        (Expr::RestArgs { start_index: 0 }, 0),
        (
            Expr::TemplateObject {
                raw: None,
                cooked: None,
            },
            0,
        ),
        (
            Expr::IterResultObj {
                value: bx(ident("v")),
                done: bx(boolean(false)),
            },
            2,
        ),
        (
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(ident("o")),
                status: NodeStatus::Plumbing,
            },
            1,
        ),
        (
            Expr::CreateGenerator {
                func: bx(ident("f")),
            },
            1,
        ),
        (
            Expr::GeneratorDriver {
                resume: true,
                genobj: bx(ident("g")),
            },
            1,
        ),
        (
            Expr::AsyncDriver {
                resolve: true,
                value: bx(ident("v")),
            },
            1,
        ),
        (
            Expr::CopyDataProps {
                dst: bx(ident("d")),
                src: bx(ident("s")),
            },
            2,
        ),
        (
            Expr::SetObjectWithProto {
                obj: bx(ident("o")),
                proto: bx(ident("p")),
            },
            2,
        ),
        (
            Expr::ArraySpread {
                dst: bx(ident("d")),
                index: bx(num(0.0)),
                src: bx(ident("s")),
            },
            3,
        ),
        (
            Expr::RestObject {
                obj: bx(ident("o")),
                excluded: vec![strlit("k")],
            },
            2,
        ),
        (
            Expr::DefineGetterSetter {
                obj: bx(ident("o")),
                key: bx(strlit("k")),
                getter: bx(ident("g")),
                setter: bx(ident("s")),
            },
            4,
        ),
        (Expr::ModuleNamespace { index: 0 }, 0),
        (
            Expr::ObjectBuild {
                entries: vec![
                    ObjEntry::KeyValue(Lit::String("a".to_string()), ident("v1")),
                    ObjEntry::Computed(ident("k"), ident("v2")),
                    ObjEntry::Spread(ident("s")),
                    ObjEntry::Proto(ident("p")),
                    ObjEntry::Method("m".to_string(), ident("f")),
                    ObjEntry::Getter(ObjKey::Computed(bx(ident("gk"))), ident("gf")),
                    ObjEntry::Setter(ObjKey::Name("sn".to_string()), ident("sf")),
                ],
            },
            9,
        ),
        (
            Expr::ArrayBuild {
                elements: vec![ArrayElem::Item(ident("i")), ArrayElem::Spread(ident("s"))],
            },
            2,
        ),
        (
            Expr::Fallback {
                op: "op",
                note: "n",
                operands: vec![ident("o")],
            },
            1,
        ),
    ]
}

#[test]
fn expr_children_tables_cover_every_expr_kind() {
    let specimens = all_exprs();
    let mut prealloc_fwd: Vec<&Expr> = Vec::with_capacity(16);
    let mut prealloc_rev: Vec<&Expr> = Vec::with_capacity(16);
    let fwd_cap = prealloc_fwd.capacity();
    let rev_cap = prealloc_rev.capacity();
    for (e, want) in &specimens {
        let expected = expr_children(e);
        assert_eq!(expected.len(), *want, "{e:?}");
        prealloc_fwd.clear();
        push_expr_children(e, &mut prealloc_fwd);
        assert_eq!(prealloc_fwd.capacity(), fwd_cap);
        assert_eq!(prealloc_fwd.len(), expected.len());
        for (a, b) in prealloc_fwd.iter().zip(expected.iter()) {
            assert!(std::ptr::eq(*a, *b));
        }

        prealloc_rev.clear();
        push_expr_children_rev(e, &mut prealloc_rev);
        assert_eq!(prealloc_rev.capacity(), rev_cap);
        assert_eq!(prealloc_rev.len(), expected.len());
        for (a, b) in prealloc_rev.iter().zip(expected.iter().rev()) {
            assert!(std::ptr::eq(*a, *b));
        }
    }
    for (mut e, want) in specimens {
        {
            let kids = expr_children_mut(&mut e);
            assert_eq!(kids.len(), want, "{e:?}");
            for k in kids {
                *k = Expr::Lit(Lit::Null);
            }
        }
        // Every enumerated child was mutable in place.
        assert_eq!(
            expr_children(&e)
                .iter()
                .filter(|c| matches!(c, Expr::Lit(Lit::Null)))
                .count(),
            want,
            "{e:?}"
        );
    }
}

/// One specimen per leaf/statement kind, with its expression count.
fn all_leaves() -> Vec<(Leaf, usize)> {
    vec![
        (decl("d", 1, ident("v")), 1),
        (phi_assign("p", ident("v")), 1),
        (expr_stmt(ident("e")), 1),
        (
            Leaf::Raw(Stmt::StoreProp {
                object: ident("o"),
                name: "n".to_string(),
                dot_legal: true,
                value: ident("v"),
                own: false,
            }),
            2,
        ),
        (
            Leaf::Raw(Stmt::StoreIndex {
                object: ident("o"),
                index: num(0.0),
                value: ident("v"),
                own: false,
            }),
            3,
        ),
        (
            Leaf::Raw(Stmt::StoreDyn {
                object: ident("o"),
                key: ident("k"),
                value: ident("v"),
                own: false,
            }),
            3,
        ),
        (
            Leaf::Raw(Stmt::DefineMethod {
                object: ident("o"),
                name: "m".to_string(),
                func: ident("f"),
                length: 0,
            }),
            2,
        ),
        (
            Leaf::Raw(Stmt::StorePrivate {
                object: ident("o"),
                name: "p".to_string(),
                value: ident("v"),
                define: false,
            }),
            2,
        ),
        (
            Leaf::Raw(Stmt::StoreSuper {
                name: None,
                key: Some(ident("k")),
                value: ident("v"),
            }),
            2,
        ),
        (
            Leaf::Raw(Stmt::StoreSuper {
                name: Some("n".to_string()),
                key: None,
                value: ident("v"),
            }),
            1,
        ),
        (
            Leaf::Raw(Stmt::LexStore {
                level: 0,
                slot: 0,
                own: true,
                name: "l".to_string(),
                value: ident("v"),
            }),
            1,
        ),
        (
            Leaf::Raw(Stmt::GlobalStore {
                name: "g".to_string(),
                value: ident("v"),
                tolerant: false,
                lexical_record: false,
                is_const: false,
            }),
            1,
        ),
        (
            Leaf::Raw(Stmt::ModuleStore {
                index: 0,
                name: "m".to_string(),
                value: ident("v"),
            }),
            1,
        ),
        (Leaf::Raw(Stmt::Throw(ident("e"))), 1),
        (Leaf::Raw(Stmt::Return(Some(ident("v")))), 1),
        (
            Leaf::Raw(Stmt::CondBranch {
                cond: ident("c"),
                true_dest: BlockId::new(1),
                false_dest: BlockId::new(2),
            }),
            1,
        ),
        (phi_decl("p", 1), 0),
        (Leaf::Raw(Stmt::Return(None)), 0),
        (Leaf::Raw(Stmt::ScopePop), 0),
        (
            Leaf::Destructure {
                obj: ident("o"),
                keys: vec![],
                rest: "r".to_string(),
            },
            1,
        ),
        (
            Leaf::Decl {
                name: "d".to_string(),
                mutable: true,
                value: Some(ident("v")),
            },
            1,
        ),
        (
            Leaf::Decl {
                name: "d".to_string(),
                mutable: true,
                value: None,
            },
            0,
        ),
        (
            Leaf::Assign {
                target: "a".to_string(),
                value: ident("v"),
            },
            1,
        ),
    ]
}

#[test]
fn leaf_expr_tables_cover_every_leaf_kind() {
    for (l, want) in all_leaves() {
        assert_eq!(leaf_exprs(&l).len(), want, "{l:?}");
        if let Leaf::Raw(s) = &l {
            assert_eq!(stmt_exprs_of(s).len(), want, "{s:?}");
        }
    }
}

#[test]
fn subst_temp_covers_every_leaf_and_node_kind() {
    let repl = ident("replacement");
    // Every leaf kind with an expression position routes through.
    for (l, _) in all_leaves() {
        let mut l = l;
        subst_temp_in_leaf(&mut l, ValueId::new(9), &repl);
        let _ = l;
    }
    // The substitution actually rewrites each position.
    let cases: Vec<Leaf> = stmts_with_x()
        .into_iter()
        .map(Leaf::Raw)
        .chain([
            Leaf::Destructure {
                obj: tm("x", 42),
                keys: vec![],
                rest: "r".to_string(),
            },
            Leaf::Decl {
                name: "d".to_string(),
                mutable: true,
                value: Some(tm("x", 42)),
            },
            Leaf::Assign {
                target: "a".to_string(),
                value: tm("x", 42),
            },
        ])
        .collect();
    for mut l in cases {
        subst_temp_in_leaf(&mut l, ValueId::new(42), &repl);
        assert!(
            !leaf_exprs(&l)
                .iter()
                .any(|e| expr_uses_value(e, ValueId::new(42))),
            "{l:?}"
        );
    }
    // No-op arms: binding-only leaves stay untouched.
    let untouched = [
        phi_decl("p", 42),
        Leaf::Raw(Stmt::CatchBind {
            name: "x".to_string(),
        }),
        Leaf::Raw(Stmt::Return(None)),
        Leaf::Raw(Stmt::ScopePop),
        Leaf::Decl {
            name: "d".to_string(),
            mutable: true,
            value: None,
        },
    ];
    for l in untouched {
        let mut m = l.clone();
        subst_temp_in_leaf(&mut m, ValueId::new(42), &repl);
        assert_eq!(m, l);
    }
    // Every node kind routes the substitution through.
    let tree = vec![
        run(vec![decl("d", 1, tm("v", 42))]),
        if_node(tm("v", 42), vec![], vec![]),
        SNode::While {
            label: None,
            cond: Some(tm("v", 42)),
            body: vec![],
        },
        SNode::DoWhile {
            label: None,
            body: vec![],
            cond: tm("v", 42),
        },
        SNode::Labeled {
            label: "l".to_string(),
            body: vec![run(vec![expr_stmt(tm("v", 42))])],
        },
        SNode::Try {
            body: vec![run(vec![expr_stmt(tm("v", 42))])],
            catches: vec![catch("e", vec![run(vec![expr_stmt(tm("v", 42))])])],
            note: None,
            finally: Some(vec![run(vec![expr_stmt(tm("v", 42))])]),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: tm("v", 42),
            body: vec![],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: tm("v", 42),
            body: vec![],
        },
        SNode::Switch {
            disc: tm("v", 42),
            cases: vec![SwitchCase {
                tests: vec![tm("v", 42)],
                body: vec![run(vec![expr_stmt(tm("v", 42))])],
            }],
        },
        SNode::Break { label: None },
        SNode::Continue { label: None },
        SNode::Honest("h".to_string()),
    ];
    let mut t = tree.clone();
    subst_temp_in_nodes(&mut t, ValueId::new(42), &repl);
    assert!(!nodes_use_temp(&t, ValueId::new(42)));
    // The control-transfer nodes are untouched.
    assert_eq!(t[9], tree[9]);
    assert_eq!(t[10], tree[10]);
    assert_eq!(t[11], tree[11]);
}

/// A tree carrying the temp `v`/77 in every node-kind position.
fn rich_tree() -> Vec<SNode> {
    vec![
        run(vec![decl("d", 1, tm("v", 77))]),
        if_node(
            tm("v", 77),
            vec![run(vec![expr_stmt(ident("a"))])],
            vec![run(vec![expr_stmt(tm("v", 77))])],
        ),
        SNode::While {
            label: None,
            cond: Some(tm("v", 77)),
            body: vec![run(vec![expr_stmt(ident("a"))])],
        },
        SNode::DoWhile {
            label: None,
            body: vec![run(vec![expr_stmt(ident("a"))])],
            cond: tm("v", 77),
        },
        SNode::Labeled {
            label: "l".to_string(),
            body: vec![run(vec![expr_stmt(tm("v", 77))])],
        },
        SNode::Try {
            body: vec![run(vec![expr_stmt(ident("b"))])],
            catches: vec![catch("e", vec![run(vec![expr_stmt(tm("v", 77))])])],
            note: None,
            finally: Some(vec![run(vec![expr_stmt(tm("v", 77))])]),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: tm("v", 77),
            body: vec![],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: tm("v", 77),
            body: vec![],
        },
        SNode::Switch {
            disc: tm("v", 77),
            cases: vec![SwitchCase {
                tests: vec![tm("v", 77)],
                body: vec![run(vec![expr_stmt(tm("v", 77))])],
            }],
        },
        SNode::Break { label: None },
        SNode::Continue { label: None },
        SNode::Honest("h".to_string()),
    ]
}

#[test]
fn node_use_walkers_cover_every_node_kind() {
    let names: Vec<String> = vec!["v".to_string()];
    let tree = rich_tree();
    // Every kind mentions the temp; a fresh tree does not.
    assert!(nodes_use_any(&tree, &names));
    assert!(nodes_use_temp(&tree, ValueId::new(77)));
    let clean = vec![
        run(vec![decl("d", 1, ident("d0"))]),
        if_node(ident("c"), vec![], vec![]),
        SNode::While {
            label: None,
            cond: Some(ident("c")),
            body: vec![],
        },
        SNode::DoWhile {
            label: None,
            body: vec![],
            cond: ident("c"),
        },
        SNode::Labeled {
            label: "l".to_string(),
            body: vec![],
        },
        SNode::Try {
            body: vec![],
            catches: vec![],
            note: None,
            finally: None,
        },
        SNode::ForOf {
            is_await: true,
            binding: "k".to_string(),
            iter: ident("i"),
            body: vec![],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("o"),
            body: vec![],
        },
        SNode::Switch {
            disc: ident("d"),
            cases: vec![],
        },
        SNode::Break { label: None },
        SNode::Continue { label: None },
        SNode::Honest("h".to_string()),
    ];
    assert!(!nodes_use_any(&clean, &names));
    assert!(!nodes_use_temp(&clean, ValueId::new(77)));
    // Node-level dispatch: each kind answers through node_uses_any.
    for n in &tree[..9] {
        assert!(node_uses_any(n, &names), "{n:?}");
    }
    for n in &clean {
        assert!(!node_uses_any(n, &names), "{n:?}");
    }
    // walk_leaves visits every leaf exactly once.
    let mut seen = 0usize;
    walk_leaves(&tree, &mut |_| seen += 1);
    assert_eq!(seen, 10);
    // nodes_declare_or_assign: binding sites by name.
    assert!(nodes_declare_or_assign(
        &[run(vec![phi_assign("q", ident("z"))])],
        "q"
    ));
    assert!(nodes_declare_or_assign(
        &[run(vec![Leaf::Decl {
            name: "q".to_string(),
            mutable: true,
            value: None,
        }])],
        "q"
    ));
    assert!(nodes_declare_or_assign(
        &[run(vec![Leaf::Assign {
            target: "q".to_string(),
            value: ident("z"),
        }])],
        "q"
    ));
    assert!(!nodes_declare_or_assign(
        &[run(vec![expr_stmt(tm("q", 5))])],
        "q"
    ));
    assert!(!nodes_declare_or_assign(
        &[SNode::Honest("h".to_string())],
        "q"
    ));
}

#[test]
fn flow_analysis_covers_every_node_kind() {
    let throw_run = || run(vec![Leaf::Raw(Stmt::Throw(ident("e")))]);
    let plain_run = || run(vec![expr_stmt(ident("a"))]);
    // Statement runs.
    assert!(node_flow(&throw_run()).diverges);
    assert!(node_flow(&run(vec![Leaf::Raw(Stmt::Return(None))])).diverges);
    assert!(node_flow(&run(vec![Leaf::Raw(Stmt::Unreachable)])).diverges);
    let f = node_flow(&plain_run());
    assert!(!f.diverges && !f.live_break);
    let f = node_flow(&run(vec![
        expr_stmt(ident("a")),
        Leaf::Raw(Stmt::Unreachable),
    ]));
    assert!(!f.diverges, "mixed run falls through");
    // Exits.
    let f = node_flow(&SNode::Break { label: None });
    assert!(f.live_break && f.diverges);
    let f = node_flow(&SNode::Continue { label: None });
    assert!(!f.live_break && f.diverges);
    let f = node_flow(&SNode::Honest("h".to_string()));
    assert!(!f.live_break && !f.diverges);
    // If: diverges only when both non-empty arms diverge.
    let f = node_flow(&if_node(ident("c"), vec![throw_run()], vec![throw_run()]));
    assert!(f.diverges && !f.live_break);
    let f = node_flow(&if_node(ident("c"), vec![throw_run()], vec![]));
    assert!(!f.diverges);
    let f = node_flow(&if_node(
        ident("c"),
        vec![SNode::Break { label: None }],
        vec![plain_run()],
    ));
    assert!(f.live_break && !f.diverges);
    // while (true) with no live break diverges; a live break completes it.
    let f = node_flow(&SNode::While {
        label: None,
        cond: None,
        body: vec![plain_run()],
    });
    assert!(f.diverges && !f.live_break);
    let f = node_flow(&SNode::While {
        label: None,
        cond: None,
        body: vec![SNode::Break { label: None }],
    });
    assert!(!f.diverges && !f.live_break);
    // Conditional loops / for-of / for-in / switch may complete.
    for n in [
        SNode::While {
            label: None,
            cond: Some(ident("c")),
            body: vec![SNode::Break { label: None }],
        },
        SNode::DoWhile {
            label: None,
            body: vec![SNode::Break { label: None }],
            cond: ident("c"),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("i"),
            body: vec![SNode::Break { label: None }],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("o"),
            body: vec![SNode::Break { label: None }],
        },
        SNode::Switch {
            disc: ident("d"),
            cases: vec![SwitchCase {
                tests: vec![],
                body: vec![SNode::Break { label: None }],
            }],
        },
    ] {
        let f = node_flow(&n);
        assert!(!f.live_break && !f.diverges, "{n:?}");
    }
    // A labeled block is transparent to its body's flow.
    let f = node_flow(&SNode::Labeled {
        label: "l".to_string(),
        body: vec![SNode::Break { label: None }],
    });
    assert!(f.live_break && f.diverges);
    // Try: breaks in body/catch/finally are live; never diverges.
    let f = node_flow(&SNode::Try {
        body: vec![SNode::Break { label: None }],
        catches: vec![],
        note: None,
        finally: None,
    });
    assert!(f.live_break && !f.diverges);
    let f = node_flow(&SNode::Try {
        body: vec![throw_run()],
        catches: vec![catch("e", vec![SNode::Break { label: None }])],
        note: None,
        finally: Some(vec![plain_run()]),
    });
    assert!(f.live_break && !f.diverges);
    // Sequence flow: nodes after a diverging node are dead.
    let f = seq_flow(&[throw_run(), SNode::Break { label: None }]);
    assert!(!f.live_break && f.diverges);
    let f = seq_flow(&[plain_run(), SNode::Break { label: None }]);
    assert!(f.live_break && f.diverges);
    let f = seq_flow(&[]);
    assert!(!f.live_break && !f.diverges);
}

#[test]
fn subtree_jump_scans_cover_every_node_kind() {
    // subtree_has_continue: any continue, except inside nested loops.
    assert!(subtree_has_continue(&[SNode::Continue { label: None }]));
    assert!(subtree_has_continue(&[if_node(
        ident("c"),
        vec![],
        vec![SNode::Continue { label: None }],
    )]));
    assert!(subtree_has_continue(&[SNode::Labeled {
        label: "l".to_string(),
        body: vec![SNode::Continue { label: None }],
    }]));
    assert!(subtree_has_continue(&[SNode::Try {
        body: vec![],
        catches: vec![catch("e", vec![SNode::Continue { label: None }])],
        note: None,
        finally: None,
    }]));
    assert!(subtree_has_continue(&[SNode::Try {
        body: vec![],
        catches: vec![],
        note: None,
        finally: Some(vec![SNode::Continue { label: None }]),
    }]));
    assert!(subtree_has_continue(&[SNode::Switch {
        disc: ident("d"),
        cases: vec![SwitchCase {
            tests: vec![],
            body: vec![SNode::Continue { label: None }],
        }],
    }]));
    for n in [
        SNode::While {
            label: None,
            cond: None,
            body: vec![SNode::Continue { label: None }],
        },
        SNode::DoWhile {
            label: None,
            body: vec![SNode::Continue { label: None }],
            cond: ident("c"),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("i"),
            body: vec![SNode::Continue { label: None }],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("o"),
            body: vec![SNode::Continue { label: None }],
        },
    ] {
        let msg = format!("{n:?}");
        assert!(!subtree_has_continue(&[n]), "{msg}");
    }
    assert!(!subtree_has_continue(&[
        run(vec![]),
        SNode::Break { label: None },
        SNode::Honest("h".to_string()),
    ]));
    // subtree_has_labeled_jump: labeled exits anywhere.
    assert!(subtree_has_labeled_jump(&[SNode::Break {
        label: Some("l".to_string()),
    }]));
    assert!(subtree_has_labeled_jump(&[SNode::Continue {
        label: Some("l".to_string()),
    }]));
    assert!(subtree_has_labeled_jump(&[if_node(
        ident("c"),
        vec![SNode::Break {
            label: Some("l".to_string()),
        }],
        vec![],
    )]));
    for n in [
        SNode::While {
            label: None,
            cond: None,
            body: vec![SNode::Break {
                label: Some("l".to_string()),
            }],
        },
        SNode::DoWhile {
            label: None,
            body: vec![SNode::Break {
                label: Some("l".to_string()),
            }],
            cond: ident("c"),
        },
        SNode::Labeled {
            label: "m".to_string(),
            body: vec![SNode::Break {
                label: Some("l".to_string()),
            }],
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("i"),
            body: vec![SNode::Break {
                label: Some("l".to_string()),
            }],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("o"),
            body: vec![SNode::Break {
                label: Some("l".to_string()),
            }],
        },
        SNode::Try {
            body: vec![],
            catches: vec![catch(
                "e",
                vec![SNode::Break {
                    label: Some("l".to_string()),
                }],
            )],
            note: None,
            finally: None,
        },
        SNode::Try {
            body: vec![],
            catches: vec![],
            note: None,
            finally: Some(vec![SNode::Break {
                label: Some("l".to_string()),
            }]),
        },
        SNode::Switch {
            disc: ident("d"),
            cases: vec![SwitchCase {
                tests: vec![],
                body: vec![SNode::Break {
                    label: Some("l".to_string()),
                }],
            }],
        },
    ] {
        let msg = format!("{n:?}");
        assert!(subtree_has_labeled_jump(&[n]), "{msg}");
    }
    assert!(!subtree_has_labeled_jump(&[
        run(vec![]),
        SNode::Break { label: None },
        SNode::Continue { label: None },
        SNode::Honest("h".to_string()),
    ]));
}

#[test]
fn cleanup_walker_and_alias_collection() {
    // A cleanup-shaped handler: the alias declares and the rethrow
    // are siblings at the handler's top level (walk_cleanup
    // re-collects aliases per workstack frame), with the `.return`
    // load + call and benign protocol control structures alongside.
    let good = vec![catch(
        "e",
        vec![
            run(vec![
                decl("a", 50, tm("e", 49)),   // alias of the binding
                phi_assign("b", tm("a", 50)), // transitive alias
                decl(
                    "r",
                    51,
                    Expr::PropDyn {
                        object: bx(tm("it", 52)),
                        key: bx(strlit("return")),
                    },
                ),
            ]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), undef()),
                    vec![run(vec![expr_stmt(Expr::Call {
                        callee: bx(tm("r", 51)),
                        this: Some(bx(tm("it", 52))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    })])],
                    vec![],
                )],
                vec![],
            ),
            SNode::Labeled {
                label: "l".to_string(),
                body: vec![run(vec![elided("IteratorCloseGuard")])],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("b", 53)))]),
        ],
    )];
    assert!(cleanup_handlers_ok(&good));
    // Loading `.return` WITHOUT calling it is NOT a valid IteratorClose handler (#147)!
    let load_only_no_call = vec![catch(
        "e",
        vec![run(vec![
            decl("r", 51, prop(tm("it", 52), "return")),
            Leaf::Raw(Stmt::Throw(tm("e", 49))),
        ])],
    )];
    assert!(!cleanup_handlers_ok(&load_only_no_call));
    // Arbitrary non-call user property access (getter side effect) is rejected (#147)!
    let with_user_getter = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Call {
                    callee: bx(tm("r", 51)),
                    this: Some(bx(tm("it", 52))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                })])],
                vec![],
            ),
            run(vec![
                expr_stmt(prop(ident("userObj"), "evilGetter")),
                Leaf::Raw(Stmt::Throw(tm("e", 49))),
            ]),
        ],
    )];
    assert!(!cleanup_handlers_ok(&with_user_getter));
    // expr_has_return_load forms.
    assert!(expr_has_return_load(&prop(ident("o"), "return")));
    assert!(expr_has_return_load(&Expr::PropIndex {
        object: bx(ident("o")),
        index: bx(strlit("return")),
    }));
    assert!(expr_has_return_load(&call1(
        ident("f"),
        prop(ident("o"), "return")
    )));
    assert!(!expr_has_return_load(&prop(ident("o"), "other")));
    assert!(!expr_has_return_load(&ident("return")));
    // A handler without the return load.
    assert!(!cleanup_handlers_ok(&[catch(
        "e",
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))])],
    )]));
    // A handler with a foreign throw / a side-effecting store is bad.
    assert!(!cleanup_handlers_ok(&[catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            run(vec![Leaf::Raw(Stmt::Throw(ident("other")))]),
        ],
    )]));
    assert!(!cleanup_handlers_ok(&[catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                Leaf::Raw(Stmt::StoreProp {
                    object: ident("o"),
                    name: "p".to_string(),
                    dot_legal: true,
                    value: ident("v"),
                    own: false,
                },)
            ]),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )]));
    // No catch at all.
    assert!(!cleanup_handlers_ok(&[]));
}

#[test]
fn absorb_expr_pairs_enumerate_every_variant() {
    let cases: Vec<(Absorb, usize)> = vec![
        (Absorb::ObjKV(Lit::String("k".to_string()), ident("v")), 1),
        (Absorb::ObjComputed(ident("k"), ident("v")), 2),
        (Absorb::ObjSpread(ident("s")), 1),
        (Absorb::ObjProto(ident("p")), 1),
        (Absorb::ObjMethod("m".to_string(), ident("f")), 1),
        (
            Absorb::ObjAccessors {
                key: ident("k"),
                getter: Some(ident("g")),
                setter: Some(ident("s")),
            },
            3,
        ),
        (
            Absorb::ObjAccessors {
                key: ident("k"),
                getter: None,
                setter: None,
            },
            1,
        ),
        (Absorb::ArrItem(ident("v")), 1),
        (Absorb::ArrSpread(ident("s")), 1),
    ];
    for (a, want) in cases {
        assert_eq!(absorb_exprs(&a).len(), want);
        let mut a = a;
        assert_eq!(absorb_exprs_mut(&mut a).len(), want);
    }
    // expr_count_value counts occurrences transitively.
    let e = call1(ident("f"), tm("x", 42));
    assert_eq!(expr_count_value(&e, ValueId::new(42)), 1);
    assert_eq!(expr_count_value(&tm("x", 42), ValueId::new(42)), 1);
    assert_eq!(expr_count_value(&call0(tm("x", 42)), ValueId::new(1)), 0);
}

#[test]
fn sweep_walkers_recurse_into_every_region() {
    // Drive the strip/sweep walkers over a fully nested tree.
    let nested = |leaf: Leaf| -> Vec<SNode> {
        vec![
            if_node(ident("c"), vec![run(vec![leaf.clone()])], vec![]),
            SNode::While {
                label: None,
                cond: None,
                body: vec![run(vec![leaf.clone()])],
            },
            SNode::DoWhile {
                label: None,
                body: vec![run(vec![leaf.clone()])],
                cond: ident("d"),
            },
            SNode::Labeled {
                label: "l".to_string(),
                body: vec![run(vec![leaf.clone()])],
            },
            SNode::Try {
                body: vec![run(vec![leaf.clone()])],
                catches: vec![catch("e", vec![run(vec![leaf.clone()])])],
                note: None,
                finally: Some(vec![run(vec![leaf.clone()])]),
            },
            SNode::Switch {
                disc: ident("s"),
                cases: vec![SwitchCase {
                    tests: vec![],
                    body: vec![run(vec![leaf.clone()])],
                }],
            },
            SNode::ForOf {
                is_await: false,
                binding: "k".to_string(),
                iter: ident("i"),
                body: vec![run(vec![leaf.clone()])],
            },
            SNode::ForIn {
                binding: "k".to_string(),
                obj: ident("o"),
                body: vec![run(vec![leaf.clone()])],
            },
            SNode::Break { label: None },
            SNode::Continue { label: None },
            SNode::Honest("h".to_string()),
        ]
    };
    // sweep_dead_decls: the dead declare disappears everywhere.
    let mut nodes = nested(decl("dead", 42, ident("v")));
    sweep_dead_decls(&mut nodes, &[ValueId::new(42)].into_iter().collect());
    assert!(!nodes_use_temp(&nodes, ValueId::new(42)));
    let mut found = false;
    walk_leaves(&nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::Declare { name, .. }) if name == "dead") {
            found = true;
        }
    });
    assert!(!found);
    // strip_genobj_phi_assigns: target-name + alias-value pairs go.
    let mut nodes = nested(phi_assign("victim", tm("g", 10)));
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    strip_genobj_phi_assigns(
        &mut nodes,
        &aliases,
        &["victim".to_string()].into_iter().collect(),
    );
    let mut found = false;
    walk_leaves(&nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::PhiAssign { target, .. }) if target == "victim") {
            found = true;
        }
    });
    assert!(!found);
    // strip_dead_phi_decls: only decls with no remaining assigns
    // and no reads.
    let mut nodes = nested(phi_decl("victim", 42));
    strip_dead_phi_decls(
        &mut nodes,
        &["victim".to_string()].into_iter().collect(),
        &BTreeSet::new(),
        &BTreeMap::new(),
    );
    let mut found = false;
    walk_leaves(&nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == "victim") {
            found = true;
        }
    });
    assert!(!found);
    // … but a decl with surviving assigns stays.
    let mut nodes = nested(phi_decl("victim", 42));
    strip_dead_phi_decls(
        &mut nodes,
        &["victim".to_string()].into_iter().collect(),
        &["victim".to_string()].into_iter().collect(),
        &BTreeMap::new(),
    );
    let mut found = false;
    walk_leaves(&nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == "victim") {
            found = true;
        }
    });
    assert!(found);
    // map_exprs_mut reaches every expression position incl. node
    // conditions, discriminants, and case tests.
    let mut nodes = vec![
        if_node(ident("a"), vec![], vec![]),
        SNode::While {
            label: None,
            cond: Some(ident("b")),
            body: vec![],
        },
        SNode::DoWhile {
            label: None,
            body: vec![],
            cond: ident("c"),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("d"),
            body: vec![],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("e"),
            body: vec![],
        },
        SNode::Switch {
            disc: ident("f"),
            cases: vec![SwitchCase {
                tests: vec![ident("g")],
                body: vec![run(vec![expr_stmt(ident("h"))])],
            }],
        },
        run(vec![decl("i", 1, ident("j"))]),
    ];
    map_exprs_mut(&mut nodes, &mut |e| {
        if let Expr::Ident(n) = e {
            *n = format!("{n}_mapped");
        }
    });
    let names = ["a", "b", "c", "d", "e", "f", "g", "h", "j"];
    for n in names {
        assert!(
            nodes_use_any(&nodes, &[format!("{n}_mapped")]),
            "{n} not mapped"
        );
    }
}

#[test]
fn residual_walker_and_sweep_pins() {
    // nodes_declare_or_assign: the Declare/PhiDecl arms and the
    // early exit.
    assert!(nodes_declare_or_assign(
        &[
            run(vec![decl("q", 1, ident("v"))]),
            run(vec![decl("q", 1, ident("v"))]),
        ],
        "q"
    ));
    assert!(nodes_declare_or_assign(&[run(vec![phi_decl("q", 1)])], "q"));
    // walk_cleanup: loops (`DoWhile`) and `Continue` inside cleanup are rejected (#147).
    let mut bad = false;
    let (mut rt, mut rl) = (false, false);
    walk_cleanup(
        &[
            SNode::DoWhile {
                label: None,
                body: vec![run(vec![decl("r", 51, prop(tm("it", 52), "return"))])],
                cond: tm("c", 1),
            },
            SNode::Break { label: None },
            SNode::Continue { label: None },
            SNode::Honest("h".to_string()),
            SNode::Switch {
                disc: tm("d", 2),
                cases: vec![],
            },
        ],
        "e",
        &mut rt,
        &mut rl,
        &mut bad,
    );
    assert!(!rt && bad);
    // collect_aliases: the do-while arm and the catch-all.
    let mut aliases = vec!["e".to_string()];
    let mut grew = true;
    while grew {
        grew = false;
        collect_aliases(
            &[
                SNode::DoWhile {
                    label: None,
                    body: vec![run(vec![decl("a", 50, tm("e", 49))])],
                    cond: ident("c"),
                },
                SNode::Break { label: None },
                SNode::Switch {
                    disc: ident("d"),
                    cases: vec![],
                },
            ],
            &mut aliases,
            &mut grew,
        );
    }
    assert!(aliases.contains(&"a".to_string()));
    // expr_has_return_load: a "return" load nested under a
    // non-matching PropDyn key.
    assert!(expr_has_return_load(&Expr::PropDyn {
        object: bx(prop(ident("o"), "return")),
        key: bx(strlit("other")),
    }));
    // residue_match: a non-run significant sibling bails.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![run(vec![decl(
                "a",
                50,
                Expr::Await {
                    value: bx(ident("p")),
                    uncaught: true,
                },
            )])],
        },
        SNode::Break { label: None },
    ];
    let mut nodes = nodes;
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // sweep_async_machinery: non-alias phi values pass through;
    // alias-valued assigns into LIVE phis count as real uses; a
    // surviving foreign assign keeps the decl census honest.
    let mut nodes = vec![run(vec![
        phi_decl("pa", 20),
        phi_decl("live", 21),
        phi_assign("foreign", ident("z")),
        phi_assign("pa", tm("g", 10)),
        phi_assign("live", tm("g", 10)),
        expr_stmt(tm("live", 21)),
    ])];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    // The foreign assign stays; the live phi's machinery assign
    // stays (it is a real use); the dead alias phi's decl stays
    // (its assign was stripped but the alias web is alive).
    assert!(
        got.iter()
            .any(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { target, .. }) if target == "foreign"))
    );
    assert!(
        got.iter()
            .any(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { target, .. }) if target == "live"))
    );
}

#[test]
fn map_exprs_mut_store_arms() {
    // The store-kind arms of the map walker (via rest_param_fold's
    // census walks).
    let mut nodes = vec![run(vec![
        Leaf::Raw(Stmt::StoreProp {
            object: ident("o"),
            name: "p".to_string(),
            dot_legal: true,
            value: ident("v"),
            own: false,
        }),
        Leaf::Raw(Stmt::StoreIndex {
            object: ident("o"),
            index: ident("i"),
            value: ident("v"),
            own: false,
        }),
        Leaf::Raw(Stmt::StoreDyn {
            object: ident("o"),
            key: ident("k"),
            value: ident("v"),
            own: false,
        }),
        Leaf::Raw(Stmt::DefineMethod {
            object: ident("o"),
            name: "m".to_string(),
            func: ident("f"),
            length: 0,
        }),
        Leaf::Raw(Stmt::StorePrivate {
            object: ident("o"),
            name: "q".to_string(),
            value: ident("v"),
            define: false,
        }),
        Leaf::Raw(Stmt::StoreSuper {
            name: None,
            key: Some(ident("k")),
            value: ident("v"),
        }),
        Leaf::Raw(Stmt::StoreSuper {
            name: Some("s".to_string()),
            key: None,
            value: ident("v"),
        }),
        Leaf::Raw(Stmt::CondBranch {
            cond: ident("c"),
            true_dest: BlockId::new(1),
            false_dest: BlockId::new(2),
        }),
        decl("args", 60, Expr::RestArgs { start_index: 0 }),
        expr_stmt(tm("temp", 61)),
    ])];
    let mut params = vec!["p2".to_string()];
    let mut stats = FoldStats::default();
    rest_param_fold(&mut nodes, &mut params, 0, &mut stats);
    assert_eq!(stats.rest_param, 1);
}

#[test]
fn strip_internal_phi_plumbing_recursion() {
    // Copy plumbing nested inside every region kind is stripped.
    let mut roots: BTreeMap<String, Expr> = BTreeMap::new();
    roots.insert("ip".to_string(), tm("ip", 60));
    let plumbing = || {
        vec![run(vec![
            phi_decl("cp", 40),
            phi_assign("cp", tm("ip", 60)),
            phi_assign("ip", tm("ip", 60)),
        ])]
    };
    let mut out = vec![
        if_node(ident("c"), plumbing(), plumbing()),
        SNode::While {
            label: None,
            cond: None,
            body: plumbing(),
        },
        SNode::DoWhile {
            label: None,
            body: plumbing(),
            cond: ident("d"),
        },
        SNode::Labeled {
            label: "l".to_string(),
            body: plumbing(),
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("i"),
            body: plumbing(),
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("o"),
            body: plumbing(),
        },
        SNode::Try {
            body: plumbing(),
            catches: vec![catch("e", plumbing())],
            note: None,
            finally: Some(plumbing()),
        },
        SNode::Switch {
            disc: ident("s"),
            cases: vec![SwitchCase {
                tests: vec![],
                body: plumbing(),
            }],
        },
        plumbing()[0].clone(),
        SNode::Honest("h".to_string()),
    ];
    elim_internal_copy_phis(&mut out, &roots);
    // Every copy phi and self-assign vanished, leaving empty
    // regions behind.
    let mut assigns = 0usize;
    walk_leaves(&out, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::PhiAssign { .. })) {
            assigns += 1;
        }
        if matches!(l, Leaf::Raw(Stmt::PhiDecl { .. })) {
            assigns += 1;
        }
    });
    assert_eq!(assigns, 0, "{out:?}");
}

#[test]
fn cleanup_handlers_strict_global_this_coercive_eq_cardinality_and_tino_guards() {
    let bound_r_call = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };

    // 1. `globalThis.audit` inside loop cleanup handler MUST be rejected (#147).
    let bad_global_this = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(bound_r_call())])],
                vec![],
            ),
            run(vec![
                expr_stmt(prop(Expr::GlobalThis, "audit")),
                Leaf::Raw(Stmt::Throw(tm("e", 49))),
            ]),
        ],
    )];
    assert!(!cleanup_handlers_ok(&bad_global_this));

    // 2. Coercive `r != 0` inside loop cleanup handler MUST be rejected (#147).
    let bad_coercive_eq = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), num(0.0)),
                vec![run(vec![expr_stmt(bound_r_call())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(!cleanup_handlers_ok(&bad_coercive_eq));

    // 3. Duplicate `r.call(it)` calls (`return_call_count == 2`) MUST be rejected (#147).
    let bad_dup_call = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    expr_stmt(bound_r_call()),
                    expr_stmt(bound_r_call()),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(!cleanup_handlers_ok(&bad_dup_call));

    // 4. `ThrowIfNotObject(wrongTemp)` MUST be rejected, while `ThrowIfNotObject(res)` passes!
    let bad_tino = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    decl("res", 53, bound_r_call()),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("wrong", 99),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(!cleanup_handlers_ok(&bad_tino));

    let good_tino = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    decl("res", 53, bound_r_call()),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("res", 53),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(cleanup_handlers_ok(&good_tino));

    // 5. Unguarded `const r = it.return; r.call(it); throw e;` MUST be rejected
    //    under unconditional `RetState::Undefined` / `RetState::Null` simulation (#147)!
    let bad_unguarded_call = vec![catch(
        "e",
        vec![run(vec![
            decl("r", 51, prop(tm("it", 52), "return")),
            expr_stmt(bound_r_call()),
            Leaf::Raw(Stmt::Throw(tm("e", 49))),
        ])],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_unguarded_call),
        "unguarded `r.call(it)` without nullish check throws TypeError when `.return` is undefined/null (#147)"
    );
}

#[test]
fn cleanup_handlers_reject_detached_return_mixed_rethrow_and_unrelated_await() {
    let call_ret_expr = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };

    // 1. Detached `const r = it.return; if (r != null) r(); throw e;` (`this: None`) MUST fail,
    //    while `it.return()` (`this: None` on property reference) and `r` with `this: Some(it)` succeed (#147)!
    let bad_detached_r = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call0(tm("r", 51)))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_detached_r),
        "detached `r()` (`this: None`) loses receiver `it` and must be rejected (#147)"
    );

    // 2. Mixed-write rethrow phi (`let p; if (c) p = e; else p = null; ... throw p;`),
    //    partial uninitialized rethrow phi (`let p; if (c) p = e; ... throw p;`),
    //    non-catch `Expr::Ident` temp copy (`const a = e; const b = ident(\"a\"); ... throw b;`),
    //    and `Expr::Ident` copy in `RetVarWrites` MUST all be rejected, whereas grounded
    //    all-writes `let p; if (c) p = e; else p = a; ... throw p;` MUST succeed (#147)!
    let bad_mixed_rethrow = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 70),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("p", tm("e", 49))])],
                vec![run(vec![phi_assign("p", Expr::Lit(Lit::Null))])],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 70)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_mixed_rethrow),
        "mixed-write rethrow phi `[e, null]` must be rejected (#147)"
    );

    let bad_partial_uninit_rethrow = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 70),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("p", tm("e", 49))])],
                vec![],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 70)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_partial_uninit_rethrow),
        "partially uninitialized rethrow phi `if (c) p = e; throw p;` must be rejected (#147)"
    );

    let bad_ident_copy_rethrow = vec![catch(
        "e",
        vec![
            run(vec![
                decl("a", 71, tm("e", 49)),
                decl("b", 72, ident("a")),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("b", 72)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_ident_copy_rethrow),
        "copying an SSA temp via `Expr::Ident(\"a\")` instead of `Expr::Temp` must be rejected (#147)"
    );

    let bad_ident_ret_fn_copy = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r0", 50, prop(tm("it", 52), "return")),
                decl("r", 51, ident("r0")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_ident_ret_fn_copy),
        "`RetVarWrites` must reject `Expr::Ident` copies (#147)"
    );

    let good_all_writes_rethrow = vec![catch(
        "e",
        vec![
            run(vec![
                decl("a", 71, tm("e", 49)),
                phi_decl("p", 70),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("p", tm("e", 49))])],
                vec![run(vec![phi_assign("p", tm("a", 71))])],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 70)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_all_writes_rethrow),
        "grounded all-writes rethrow phi `[e, a]` must succeed (#147)"
    );

    // 3. `Expr::Await` restrictions (#147):
    //    - `await r.call(it)` rejected in sync `cleanup_handlers_ok`, accepted in `cleanup_handlers_ok_async`
    //    - `await unrelated` rejected even in `cleanup_handlers_ok_async`
    //    - double `await` (`const res = await r.call(it); await res;`) rejected even in `cleanup_handlers_ok_async`
    let valid_async_await = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Await {
                    value: bx(call_ret_expr()),
                    uncaught: true,
                })])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&valid_async_await),
        "sync `cleanup_handlers_ok` must reject `await r.call(it)` (#147)"
    );
    assert!(
        crate::folds::loops::cleanup_handlers_ok_async(&valid_async_await),
        "`cleanup_handlers_ok_async` must accept `await r.call(it)` (#147)"
    );

    let bad_unrelated_await = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    expr_stmt(call_ret_expr()),
                    expr_stmt(Expr::Await {
                        value: bx(tm("unrelated_local", 950)),
                        uncaught: true,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_async(&bad_unrelated_await),
        "`await unrelated_local` inside AsyncIteratorClose must be rejected (#147)"
    );

    let bad_double_await_result = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    decl(
                        "res",
                        53,
                        Expr::Await {
                            value: bx(call_ret_expr()),
                            uncaught: true,
                        },
                    ),
                    expr_stmt(Expr::Await {
                        value: bx(tm("res", 53)),
                        uncaught: true,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_async(&bad_double_await_result),
        "double `await` on `.return()` result (`await_count == 2`) must be rejected (#147)"
    );

    // 4. Reverse-ordered multi-hop alias chains in `collect_pure_iter_aliases` and
    //    `nullish_temps` / `return_res_temps` worklists (#147):
    let rev_iter_nodes = vec![run(vec![
        decl("z3", 303, tm("z2", 302)),
        decl("z2", 302, tm("z1", 301)),
        decl("z1", 301, tm("it0", 300)),
    ])];
    let iter_aliases =
        crate::folds::loops::collect_pure_iter_aliases(&rev_iter_nodes, &["it0".to_string()]);
    assert_eq!(
        iter_aliases,
        std::collections::BTreeSet::from([
            "it0".to_string(),
            "z1".to_string(),
            "z2".to_string(),
            "z3".to_string(),
        ]),
        "reverse-ordered iterator alias chain must resolve cleanly via worklist (#147)"
    );

    let rev_nullish_and_res = vec![catch(
        "e",
        vec![
            run(vec![
                decl("u2", 402, tm("u1", 401)),
                decl("u1", 401, undef()),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), tm("u2", 402)),
                vec![run(vec![
                    decl("res2", 412, tm("res1", 411)),
                    decl("res1", 411, call_ret_expr()),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("res2", 412),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&rev_nullish_and_res),
        "reverse-ordered `nullish_temps` and `return_res_temps` chains must resolve via worklists (#147)"
    );
}

#[test]
fn cleanup_handlers_reject_loops_reversed_guard_polarity_and_unreachable_rethrow() {
    let call_ret = || {
        expr_stmt(Expr::Call {
            callee: bx(tm("r", 51)),
            this: Some(bx(tm("it", 52))),
            args: vec![],
            kind: CallKind::Dynamic,
        })
    };

    // 1. Loop inside cleanup (`while (true) { r.call(it); } throw e;`) MUST fail!
    let bad_while = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            SNode::While {
                label: None,
                cond: None,
                body: vec![run(vec![call_ret()])],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_while),
        "loop inside IteratorClose catch handler must be rejected (#147)"
    );

    // 2. Reversed `ret_m == null` guard polarity (`if (r == null) { r.call(it); } throw e;`) MUST fail!
    let bad_rev_null = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::Eq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_rev_null),
        "reversed `r == null` guard polarity must be rejected (#147)"
    );

    // 3. Reversed stored boolean comparison temp (`const eq = (r === undefined); if (eq) r.call(it);`) MUST fail!
    let bad_rev_bool_temp = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                decl("eq", 54, cmp(CmpOp::StrictEq, tm("r", 51), undef())),
            ]),
            if_node(tm("eq", 54), vec![run(vec![call_ret()])], vec![]),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_rev_bool_temp),
        "reversed stored boolean temp guard must be rejected (#147)"
    );

    // 4. Reversed `HasCaughtErr` guard (`if (undefined == p_err) throw p_err;`) MUST fail!
    let bad_rev_err_guard = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            try_node(
                vec![run(vec![
                    call_ret(),
                    phi_assign("p_err", Expr::Lit(Lit::Hole)),
                ])],
                vec![catch(
                    "e_in",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        phi_assign("p_err", tm("e_in", 60)),
                    ])],
                )],
            ),
            run(vec![phi_decl("p_err", 61)]),
            if_node(
                cmp(CmpOp::Eq, Expr::Lit(Lit::Hole), tm("p_err", 61)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("p_err", 61)))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_rev_err_guard),
        "reversed HasCaughtErr guard must be rejected (#147)"
    );

    // 5. Unreachable `.return()` call after early rethrow (`throw e; r.call(it);`) MUST fail!
    let bad_early_rethrow = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                Leaf::Raw(Stmt::Throw(tm("e", 49))),
            ]),
            run(vec![call_ret()]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_early_rethrow),
        "unreachable .return() call after early rethrow must be rejected (#147)"
    );

    // 6. Constant `if (false) { r.call(it); } throw e;` dead guard MUST fail,
    //    whereas es2abc's outer `iteratorDone` flag guard
    //    `L$47: { if (!done_flag) { if (r == undefined) break L$47; r.call(it); throw e; } } throw e;`
    //    MUST succeed!
    let bad_const_false = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(boolean(false), vec![run(vec![call_ret()])], vec![]),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_const_false),
        "constant-false dead .return() branch must be rejected (#147)"
    );

    let good_done_flag_guard = vec![catch(
        "e",
        vec![
            SNode::Labeled {
                label: "L$47".to_string(),
                body: vec![if_node(
                    isfalse(tm("done_flag", 88)),
                    vec![
                        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                        if_node(
                            cmp(CmpOp::Eq, tm("r", 51), undef()),
                            vec![SNode::Break {
                                label: Some("L$47".to_string()),
                            }],
                            vec![],
                        ),
                        run(vec![call_ret(), Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
                    ],
                    vec![],
                )],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&good_done_flag_guard),
        "unknown external flag without loop-internal false invariant must be rejected (#147)"
    );
    assert!(
        crate::folds::loops::cleanup_handlers_ok_with_known_false_flags(
            &good_done_flag_guard,
            &std::collections::BTreeSet::from(["done_flag".to_string()]),
        ),
        "es2abc loop-internal false-invariant iteratorDone flag guard in IteratorClose must pass (#147)"
    );

    // 6b. 3-state JS `IteratorClose` guard soundness (#147):
    //     - `if (r === true) r.call(it)` (callable function fails `=== true`) -> rejected
    //     - `if (r !== null) r.call(it)` (strict `!== null` alone fails on `undefined`) -> rejected
    //     - `if (r !== undefined) r.call(it)` (strict `!== undefined` alone fails on `null`) -> rejected
    //     - `if (!unknown_external_flag) r.call(it)` (creates a 0-call path when `r` is callable) -> rejected
    //     - `if (r != null) r.call(it)` and `if (r !== undefined && r !== null) r.call(it)` -> accepted!
    let mk_guarded_close = |guard: Expr| {
        vec![catch(
            "e",
            vec![
                run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                if_node(guard, vec![run(vec![call_ret()])], vec![]),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
            ],
        )]
    };
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(cmp(
            CmpOp::StrictEq,
            tm("r", 51),
            boolean(true),
        ))),
        "`if (r === true) r.call(it)` must be rejected under 3-state RetCallable evaluation (#147)"
    );
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(cmp(
            CmpOp::StrictNotEq,
            tm("r", 51),
            Expr::Lit(Lit::Null),
        ))),
        "strict `if (r !== null) r.call(it)` alone throws on `r === undefined` and must be rejected (#147)"
    );
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(cmp(
            CmpOp::StrictNotEq,
            tm("r", 51),
            undef(),
        ))),
        "strict `if (r !== undefined) r.call(it)` alone throws on `r === null` and must be rejected (#147)"
    );
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(isfalse(
            tm("unknown_external_flag", 999,)
        ))),
        "`if (!unknown_external_flag) r.call(it)` leaves a 0-call path when `r` is callable and must be rejected (#147)"
    );
    assert!(
        cleanup_handlers_ok(&mk_guarded_close(cmp(
            CmpOp::NotEq,
            tm("r", 51),
            Expr::Lit(Lit::Null),
        ))),
        "loose `if (r != null) r.call(it)` covers both undefined and null and must succeed (#147)"
    );
    assert!(
        cleanup_handlers_ok(&mk_guarded_close(Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(cmp(CmpOp::StrictNotEq, tm("r", 51), undef())),
            right: bx(cmp(CmpOp::StrictNotEq, tm("r", 51), Expr::Lit(Lit::Null))),
        })),
        "combined `if (r !== undefined && r !== null) r.call(it)` covers all 3 states and must succeed (#147)"
    );
    // JS value-preserving short-circuit & raw string strict-equality precision (#147):
    // - `r != null && (unknown || true) === true` (if `unknown` is `"x"`, `unknown || true` is `"x"`, `"x" === true` is `false`!) -> rejected
    // - `(unknown || r) === true` -> rejected
    // - `r != null && ("foo" === "bar")` -> rejected
    // - `PhiAssign { exceptional: true, value: it.return }` -> rejected!
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            right: bx(cmp(
                CmpOp::StrictEq,
                Expr::Logical {
                    op: crate::sugar::LogicalOp::Or,
                    left: bx(tm("unknown_v", 998)),
                    right: bx(boolean(true)),
                },
                boolean(true),
            )),
        })),
        "`r != null && (unknown || true) === true` can evaluate to false when `unknown` is truthy non-true (#147)"
    );
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(cmp(
            CmpOp::StrictEq,
            Expr::Logical {
                op: crate::sugar::LogicalOp::Or,
                left: bx(tm("unknown_v", 998)),
                right: bx(tm("r", 51)),
            },
            boolean(true),
        ))),
        "`(unknown || r) === true` must be rejected (#147)"
    );
    assert!(
        !cleanup_handlers_ok(&mk_guarded_close(Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            right: bx(cmp(CmpOp::StrictEq, strlit("foo"), strlit("bar"))),
        })),
        "`\"foo\" === \"bar\"` must evaluate to false (distinct string slices) and reject dead branch (#147)"
    );
    let bad_exc_return_load = vec![catch(
        "e",
        vec![
            run(vec![
                exc_assign("r_exc", prop(tm("it", 52), "return")),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_exc_return_load),
        "exceptional PhiAssign carrying `it.return` getter load inside IteratorClose must be rejected (#147)"
    );

    // 6c. Linear `O(|AST|)` simulation of 32-level nested nullish `Switch`es (#147):
    //     `case null:` empty falling through into `default: switch (r) { ... }` must be
    //     rejected in `< 50ms` rather than re-simulating `default` `2^32` times.
    let mut nested_switch = SNode::Switch {
        disc: tm("r", 51),
        cases: vec![
            crate::structure::SwitchCase {
                tests: vec![undef()],
                body: vec![SNode::Break { label: None }],
            },
            crate::structure::SwitchCase {
                tests: vec![Expr::Lit(Lit::Null)],
                body: vec![],
            },
            crate::structure::SwitchCase {
                tests: vec![],
                body: vec![run(vec![call_ret()])],
            },
        ],
    };
    for _ in 1..32 {
        nested_switch = SNode::Switch {
            disc: tm("r", 51),
            cases: vec![
                crate::structure::SwitchCase {
                    tests: vec![undef()],
                    body: vec![SNode::Break { label: None }],
                },
                crate::structure::SwitchCase {
                    tests: vec![Expr::Lit(Lit::Null)],
                    body: vec![],
                },
                crate::structure::SwitchCase {
                    tests: vec![],
                    body: vec![nested_switch],
                },
            ],
        };
    }
    let deep_switch_catches = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            nested_switch,
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    let t0 = std::time::Instant::now();
    assert!(
        !cleanup_handlers_ok(&deep_switch_catches),
        "32-level nested Switch with `case null:` falling through into calling `default:` must be rejected (#147)"
    );
    let elapsed = t0.elapsed();
    assert!(
        elapsed < std::time::Duration::from_millis(50),
        "32-level nested Switch simulation must run in linear O(|AST|) time (< 50ms), took {elapsed:?} (#147)"
    );

    let call_ret_expr = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };

    // 7. Short-circuit `false && r.call(it)` and `cond ? a : r.call(it)` MUST fail (#147)!
    let bad_logical_call = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Logical {
                    op: crate::sugar::LogicalOp::And,
                    left: bx(boolean(false)),
                    right: bx(call_ret_expr()),
                })])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_logical_call),
        "short-circuit `false && r.call(it)` in IteratorClose must be rejected (#147)"
    );

    let bad_conditional_call = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Conditional {
                    cond: bx(tm("flag_c", 90)),
                    then_expr: bx(undef()),
                    else_expr: bx(call_ret_expr()),
                })])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_conditional_call),
        "ternary `cond ? a : r.call(it)` in IteratorClose must be rejected (#147)"
    );

    // 8. `Switch` on `r` with `case null:` falling through into `default: r.call(it)` OR
    //    missing `case null:` (`case undefined: break; default: r.call(it)`) MUST fail (#147)!
    let bad_switch_null_fallthrough = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            SNode::Switch {
                disc: tm("r", 51),
                cases: vec![
                    crate::structure::SwitchCase {
                        tests: vec![undef()],
                        body: vec![SNode::Break { label: None }],
                    },
                    crate::structure::SwitchCase {
                        tests: vec![Expr::Lit(Lit::Null)],
                        body: vec![],
                    },
                    crate::structure::SwitchCase {
                        tests: vec![],
                        body: vec![run(vec![call_ret()])],
                    },
                ],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_switch_null_fallthrough),
        "Switch with `case null:` falling through into `default: r.call(it)` must be rejected (#147)"
    );

    let bad_switch_missing_null = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            SNode::Switch {
                disc: tm("r", 51),
                cases: vec![
                    crate::structure::SwitchCase {
                        tests: vec![undef()],
                        body: vec![SNode::Break { label: None }],
                    },
                    crate::structure::SwitchCase {
                        tests: vec![],
                        body: vec![run(vec![call_ret()])],
                    },
                ],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_switch_missing_null),
        "Switch missing `case null:` before calling `default: r.call(it)` must be rejected (#147)"
    );

    // 9. Direct `.return` load requirement (#147):
    //    `const r = it.return != null; if (r) r.call(it); throw e;` MUST fail because `r`
    //    holds a `Compare` Boolean rather than a direct `.return` method reference!
    let bad_cmp_wrapped_return_load = vec![catch(
        "e",
        vec![
            run(vec![decl(
                "r",
                51,
                cmp(
                    CmpOp::NotEq,
                    prop(tm("it", 52), "return"),
                    Expr::Lit(Lit::Null),
                ),
            )]),
            if_node(tm("r", 51), vec![run(vec![call_ret()])], vec![]),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_cmp_wrapped_return_load),
        "`const r = it.return != null; if (r) r.call(it);` must NOT register `r` in return_fn_temps (#147)"
    );

    // Partial non-return write (`r = it.return` on one branch, `r = other_fn` on another) MUST also fail!
    let bad_mixed_return_phi = vec![catch(
        "e",
        vec![
            run(vec![phi_decl("r", 51)]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("r", prop(tm("it", 52), "return"))])],
                vec![run(vec![phi_assign("r", tm("other_fn", 901))])],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_mixed_return_phi),
        "phi temp with mixed `[it.return, other_fn]` writes must NOT join return_fn_temps (#147)"
    );

    // 10. `FalsyUnknown` (`done = res.done`) vs exact `Bool(false)` flags + local overwrite disqualification (#147):
    let falsy_done_flags = crate::folds::LoopDoneFlags {
        exact_false: std::collections::BTreeSet::new(),
        falsy: std::collections::BTreeSet::from(["done".to_string()]),
    };
    let done_neg_guard = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                Expr::Logical {
                    op: crate::sugar::LogicalOp::And,
                    left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
                    right: bx(isfalse(tm("done", 88))),
                },
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        crate::folds::loops::cleanup_handlers_ok_with_done_flags(
            &done_neg_guard,
            &falsy_done_flags
        ),
        "`!done` on `FalsyUnknown` `done` must evaluate to `Bool(true)` (#147)"
    );
    let done_strict_false_guard = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                Expr::Logical {
                    op: crate::sugar::LogicalOp::And,
                    left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
                    right: bx(cmp(CmpOp::StrictEq, tm("done", 88), boolean(false))),
                },
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_with_done_flags(
            &done_strict_false_guard,
            &falsy_done_flags,
        ),
        "`done === false` on `FalsyUnknown` `done` must be rejected (#147)"
    );

    // Locally overwritten `known_false_flag` inside the catch handler loses its `Bool(false)` seed!
    let overwritten_false_flag = vec![catch(
        "e",
        vec![
            run(vec![
                phi_assign("done_flag", tm("unknown_flag", 910)),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                Expr::Logical {
                    op: crate::sugar::LogicalOp::And,
                    left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
                    right: bx(isfalse(tm("done_flag", 88))),
                },
                vec![run(vec![call_ret()])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_with_known_false_flags(
            &overwritten_false_flag,
            &std::collections::BTreeSet::from(["done_flag".to_string()]),
        ),
        "locally overwritten `done_flag` must lose its `Bool(false)` seed and be rejected (#147)"
    );

    // 11. Thrown JS error `e` (`CloseVal::ErrObj`) may be falsy or nullish (`throw 0`, `throw null`,
    //     `throw undefined`), so `if (e)`, `if (e !== undefined)`, and `if (e != null)` MUST be rejected,
    //     whereas VM `Lit::Hole` (`if (p_err !== Hole) throw p_err;`) remains valid (#147)!
    let bad_if_err_truthy = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                tm("e", 49),
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![call_ret()])],
                    vec![],
                )],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_if_err_truthy),
        "`if (e) {{ if (r != null) r.call(it); }} throw e;` must be rejected (`throw 0` / `throw null` is falsy; #147)"
    );
    let bad_if_err_not_undef = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::StrictNotEq, tm("e", 49), undef()),
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![call_ret()])],
                    vec![],
                )],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_if_err_not_undef),
        "`if (e !== undefined)` must be rejected (`throw undefined` is valid JS; #147)"
    );

    // In `OuterRethrow` (`cleanup_handlers_ok`), ECMA-262 §7.4.6 step 6 requires
    // suppressing any inner `.return()` exception in favor of rethrowing outer `e`:
    // rethrowing `p_err` (`e_in`) instead of outer `e` MUST be rejected, whereas
    // catching and suppressing `e_in` before `if (p_outer !== Hole) throw p_outer;`
    // (initialized from `e`) succeeds (#147)!
    let bad_outer_propagating_inner_hole_guard = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            try_node(
                vec![
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![call_ret()])],
                        vec![],
                    ),
                    run(vec![phi_assign("p_err", Expr::Lit(Lit::Hole))]),
                ],
                vec![catch(
                    "e_in",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        phi_assign("p_err", tm("e_in", 60)),
                    ])],
                )],
            ),
            run(vec![phi_decl("p_err", 61)]),
            if_node(
                cmp(CmpOp::StrictNotEq, tm("p_err", 61), Expr::Lit(Lit::Hole)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("p_err", 61)))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_outer_propagating_inner_hole_guard),
        "OuterRethrow handler propagating inner `.return()` exception `p_err` instead of outer `e` must be rejected (#147)"
    );

    let good_outer_suppress_inner_err = vec![catch(
        "e",
        vec![
            run(vec![
                decl("p_outer", 62, tm("e", 49)),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![call_ret()])],
                    vec![],
                )],
                vec![catch(
                    "e_in",
                    vec![run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    })])],
                )],
            ),
            if_node(
                cmp(CmpOp::StrictNotEq, tm("p_outer", 62), Expr::Lit(Lit::Hole)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("p_outer", 62)))])],
                vec![],
            ),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_outer_suppress_inner_err),
        "valid VM `Lit::Hole` outer-error guard `if (p_outer !== Hole) throw p_outer;` suppressing inner `.return()` exception must succeed (#147)"
    );
}

#[test]
fn cleanup_handlers_flow_sensitive_definite_assignment_pre_try_seeds_and_exc_phi_invalidation() {
    let call_ret_expr = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };

    // 1. Flow-sensitive definite-assignment env (#147):
    //    `catch (e_in) { let g, p; if (c) g = true; if (g) p = e_in; throw p; }`
    //    MUST evaluate `g` after `if (c) g = true;` to `join(Bool(true), Undefined) = Unknown`
    //    and reject the uninitialized `throw p` path!
    let bad_nested_partial_flag = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(call_ret_expr())])],
                    vec![],
                )],
                vec![catch(
                    "e_in",
                    vec![
                        run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e_in".to_string(),
                            }),
                            phi_decl("g", 80),
                            phi_decl("p", 81),
                        ]),
                        if_node(
                            tm("unknown_c", 900),
                            vec![run(vec![phi_assign("g", boolean(true))])],
                            vec![],
                        ),
                        if_node(
                            tm("g", 80),
                            vec![run(vec![phi_assign("p", ident("e_in"))])],
                            vec![],
                        ),
                        run(vec![Leaf::Raw(Stmt::Throw(tm("p", 81)))]),
                    ],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_nested_partial_flag),
        "partial write `if (c) g = true; if (g) p = e_in; throw p;` must be rejected (#147)"
    );

    // 2. Nested catch throwing an outer alias `p_outer` assigned AFTER the inner `try`
    //    (or inside `try.body`) MUST be rejected, while `p_outer` initialized BEFORE
    //    the inner `try` succeeds (#147)!
    let bad_post_try_outer_alias = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p_outer", 82),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(call_ret_expr())])],
                    vec![],
                )],
                vec![catch(
                    "e_in",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        Leaf::Raw(Stmt::Throw(tm("p_outer", 82))),
                    ])],
                )],
            ),
            run(vec![
                phi_assign("p_outer", tm("e", 49)),
                Leaf::Raw(Stmt::Throw(tm("p_outer", 82))),
            ]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_post_try_outer_alias),
        "nested catch throwing outer alias `p_outer` assigned after inner `try` must be rejected (#147)"
    );

    let bad_in_try_outer_alias = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p_outer", 82),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call_ret_expr())])],
                        vec![],
                    ),
                    run(vec![phi_assign("p_outer", tm("e", 49))]),
                ],
                vec![catch(
                    "e_in",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        Leaf::Raw(Stmt::Throw(tm("p_outer", 82))),
                    ])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p_outer", 82)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_in_try_outer_alias),
        "nested catch throwing outer alias `p_outer` assigned inside `try.body` after throwing call must be rejected (#147)"
    );

    let good_pre_try_outer_alias = vec![catch(
        "e",
        vec![
            run(vec![
                decl("p_outer", 82, tm("e", 49)),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(call_ret_expr())])],
                    vec![],
                )],
                vec![catch(
                    "e_in",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        Leaf::Raw(Stmt::Throw(tm("p_outer", 82))),
                    ])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p_outer", 82)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_pre_try_outer_alias),
        "nested catch throwing outer alias `p_outer` definitely initialized before inner `try` must succeed (#147)"
    );

    // 3. Exceptional `PhiAssign` overwriting `p` with `undefined` before `await p`
    //    MUST invalidate `res_assigned_mask` and be rejected (#147)!
    let bad_exc_overwrite_before_await = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 85),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    phi_assign("p", call_ret_expr()),
                    Leaf::Raw(Stmt::PhiAssign {
                        target: "p".to_string(),
                        value: undef(),
                        to: erek_ir::BlockId::new(9),
                        exceptional: true,
                    }),
                    expr_stmt(Expr::Await {
                        value: bx(tm("p", 85)),
                        uncaught: true,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_async(&bad_exc_overwrite_before_await),
        "exceptional `PhiAssign` overwriting `p` with `undefined` before `await p` must be rejected (#147)"
    );

    // 4. Path-sensitive `ThrowIfNotObject(p)` (#147):
    //    Unguarded `let p = undefined; if (r != null) p = r.call(it); ThrowIfNotObject(p);`
    //    MUST be rejected (throws on `RetState::Undefined`/`Null`), while guarded
    //    `if (r != null) { const p = r.call(it); ThrowIfNotObject(p); }` succeeds!
    let bad_unguarded_tino = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 86),
                phi_assign("p", undef()),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![phi_assign("p", call_ret_expr())])],
                vec![],
            ),
            run(vec![
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("p", 86),
                    loc: None,
                }),
                Leaf::Raw(Stmt::Throw(tm("e", 49))),
            ]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_unguarded_tino),
        "unguarded `ThrowIfNotObject(p)` after `if (r != null) p = r.call(it);` must be rejected (#147)"
    );

    let good_guarded_tino = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    decl("p", 87, call_ret_expr()),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("p", 87),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_guarded_tino),
        "guarded `if (r != null) {{ const p = r.call(it); ThrowIfNotObject(p); }}` must succeed (#147)"
    );

    // 5. 200-level deep catch nesting linear scaling check (`O(|AST|)`, #147)
    //    with non-empty protected `Try.body` declarations at every level AND
    //    live throw propagation across all 200 nested catch clauses:
    let mut inner_catch_body = vec![run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))])];
    for depth in (0..200u32).rev() {
        let cb_name = format!("e_nest_{depth}");
        let body_decl_name = format!("k_body_{depth}");
        inner_catch_body = vec![
            try_node(
                vec![run(vec![decl(
                    &body_decl_name,
                    1000 + depth,
                    boolean(false),
                )])],
                vec![catch(
                    &cb_name,
                    vec![
                        run(vec![Leaf::Raw(Stmt::CatchBind {
                            name: cb_name.clone(),
                        })]),
                        inner_catch_body.remove(0),
                    ],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ];
    }
    let deep_nested = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            inner_catch_body.remove(0),
            inner_catch_body.remove(0),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&deep_nested),
        "200-level nested catch cleanup handler with non-empty protected bodies must validate linearly (#147)"
    );
    let nested_visits = crate::folds::loops::last_verify_iterator_close_sim_node_visits();
    assert!(
        nested_visits > 0 && nested_visits <= 8_000,
        "200-level nested catch simulation must stay strictly O(|AST|) (<= 8_000 SimStep::Node visits across all RetState runs, got {nested_visits})"
    );

    let mut live_tower = vec![if_node(
        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
        vec![run(vec![expr_stmt(call_ret_expr())])],
        vec![],
    )];
    for depth in (0..200u32).rev() {
        let cb_name = format!("e_live_{depth}");
        let body_decl_name = format!("m_body_{depth}");
        live_tower = vec![try_node(
            vec![
                run(vec![decl(&body_decl_name, 2000 + depth, boolean(false))]),
                live_tower.remove(0),
            ],
            vec![catch(
                &cb_name,
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: cb_name.clone(),
                    }),
                    Leaf::Raw(Stmt::Throw(tm("e", 49))),
                ])],
            )],
        )];
    }
    let deep_live_tower = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            live_tower.remove(0),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&deep_live_tower),
        "200-level live throwing nested-try tower with non-empty protected bodies must validate linearly (#147)"
    );
    let live_visits = crate::folds::loops::last_verify_iterator_close_sim_node_visits();
    assert!(
        live_visits > 0 && live_visits <= 8_000,
        "200-level live throwing catch-tower simulation must stay strictly O(|AST|) (<= 8_000 SimStep::Node visits across all RetState runs, got {live_visits})"
    );
}

#[test]
fn cleanup_handlers_reject_exceptional_catch_fallthrough_uninit_alias_and_partial_ret_fn_alias() {
    let call_ret_expr = |fn_nm: &str, fn_vid: u32| -> Expr {
        Expr::Call {
            callee: bx(tm(fn_nm, fn_vid)),
            this: Some(bx(tm("it", 52))),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };

    // 1. Exceptional `Try.body -> Try.catches` fallthrough bypassing `p = e` (#147):
    //    `const r = it.return; var p; try { if (r != null) r.call(it); p = e; } catch (inner) {} throw p;`
    //    When `r.call(it)` throws, execution enters `catch (inner) {}` and falls through
    //    to `throw p;` with `p` STILL UNINITIALIZED -> MUST be rejected!
    let bad_exc_fallthrough_bypasses_p = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 90),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                        vec![],
                    ),
                    run(vec![phi_assign("p", tm("e", 49))]),
                ],
                vec![catch(
                    "inner",
                    vec![run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "inner".to_string(),
                    })])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 90)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_exc_fallthrough_bypasses_p),
        "`try {{ if (r != null) r.call(it); p = e; }} catch (inner) {{}} throw p;` must be rejected when exceptional fallthrough bypasses `p = e` (#147)"
    );

    // Same bypass when `.return` load itself is inside `try`:
    let bad_exc_load_fallthrough_bypasses_p = vec![catch(
        "e",
        vec![
            run(vec![phi_decl("p", 90)]),
            try_node(
                vec![
                    run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                        vec![],
                    ),
                    run(vec![phi_assign("p", tm("e", 49))]),
                ],
                vec![catch("inner", vec![])],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 90)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_exc_load_fallthrough_bypasses_p),
        "`try {{ const r = it.return; ... p = e; }} catch (inner) {{}} throw p;` must be rejected (#147)"
    );

    // Swallowing `throw e;` inside `try` without rethrowing after `catch (inner) {}` MUST fail!
    let bad_try_swallows_outer_rethrow = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            try_node(
                vec![
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
                ],
                vec![catch("inner", vec![])],
            ),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_try_swallows_outer_rethrow),
        "`try {{ ... throw e; }} catch (inner) {{}}` swallowing outer `e` without post-try rethrow must be rejected (#147)"
    );

    // Positive control: assigning `p = e` in BOTH `try.body` and `catch (inner)` succeeds!
    let good_exc_fallthrough_assigns_p = vec![catch(
        "e",
        vec![
            run(vec![
                phi_decl("p", 90),
                decl("r", 51, prop(tm("it", 52), "return")),
            ]),
            try_node(
                vec![
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                        vec![],
                    ),
                    run(vec![phi_assign("p", tm("e", 49))]),
                ],
                vec![catch(
                    "inner",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "inner".to_string(),
                        }),
                        phi_assign("p", tm("e", 49)),
                    ])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p", 90)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_exc_fallthrough_assigns_p),
        "assigning `p = e` on both normal `try` exit and `catch (inner)` fallthrough must succeed (#147)"
    );

    // 2. Path-sensitive `ret_fn_assigned_mask` for `.return` method alias invocations (#147):
    //    `const r = it.return; var q; if (c) q = r; if (r != null) q.call(it); throw e;`
    //    `q` is NOT definitely assigned on `!c` -> MUST be rejected (both `q.call(it)` and `q` with `this: it`)!
    let bad_partial_q_dot_call = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                phi_decl("q", 91),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("q", tm("r", 51))])],
                vec![],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Call {
                    callee: bx(prop(tm("q", 91), "call")),
                    this: Some(bx(tm("q", 91))),
                    args: vec![tm("it", 52)],
                    kind: CallKind::Dynamic,
                })])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_partial_q_dot_call),
        "`const r = it.return; let q; if (c) q = r; if (r != null) q.call(it); throw e;` must be rejected (#147)"
    );

    let bad_partial_q_direct_this_call = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                phi_decl("q", 91),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("q", tm("r", 51))])],
                vec![],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(Expr::Call {
                    callee: bx(tm("q", 91)),
                    this: Some(bx(tm("it", 52))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                })])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_partial_q_direct_this_call),
        "partially assigned `q` invoked via `Call {{ callee: q, this: Some(it) }}` must be rejected (#147)"
    );

    let bad_exc_phi_overwrites_q = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                phi_decl("q", 91),
                phi_assign("q", tm("r", 51)),
                exc_assign("q", tm("r", 51)),
            ]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr("q", 91))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_exc_phi_overwrites_q),
        "`PhiAssign {{ exceptional: true }}` must clear `ret_fn_assigned_mask` bit and reject subsequent `q.call(it)` (#147)"
    );

    let good_both_arms_q_call = vec![catch(
        "e",
        vec![
            run(vec![
                decl("r", 51, prop(tm("it", 52), "return")),
                phi_decl("q", 91),
            ]),
            if_node(
                tm("unknown_c", 900),
                vec![run(vec![phi_assign("q", tm("r", 51))])],
                vec![run(vec![phi_assign("q", tm("r", 51))])],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr("q", 91))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_both_arms_q_call),
        "`q = r` definitely assigned on both branches before `if (r != null) q.call(it);` must succeed (#147)"
    );

    // 3. Reject second observable `.return` getter lookup across nested catch (#147):
    //    `try { r = it.return; } catch (inner) { const s = it.return; if (s != null) s.call(it); throw e; }`
    let bad_retry_return_load_in_catch = vec![catch(
        "e",
        vec![
            run(vec![phi_decl("r", 51)]),
            try_node(
                vec![run(vec![phi_assign("r", prop(tm("it", 52), "return"))])],
                vec![catch(
                    "inner",
                    vec![
                        run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "inner".to_string(),
                            }),
                            decl("s", 55, prop(tm("it", 52), "return")),
                        ]),
                        if_node(
                            cmp(CmpOp::NotEq, tm("s", 55), Expr::Lit(Lit::Null)),
                            vec![run(vec![expr_stmt(call_ret_expr("s", 55))])],
                            vec![],
                        ),
                        run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
                    ],
                )],
            ),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_retry_return_load_in_catch),
        "second observable `it.return` lookup inside nested `catch` must be rejected (#147)"
    );

    // Shadowed catch parameter `catch (e) { throw e; }` inside outer `catch (e)` rethrows
    // inner exception rather than outer `e` and MUST be rejected (#147):
    let bad_shadowed_catch_param_rethrow = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            try_node(
                vec![if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(call_ret_expr("r", 51))])],
                    vec![],
                )],
                vec![catch(
                    "e",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e".to_string(),
                        }),
                        Leaf::Raw(Stmt::Throw(ident("e"))),
                    ])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_shadowed_catch_param_rethrow),
        "nested `catch (e) {{ throw e; }}` shadowing outer `e` must be rejected in OuterRethrow mode (#147)"
    );

    // Standard `AsyncIteratorClose` (`1` `it.return` load inside `try`, `0` loads in `catch (inner)`) succeeds:
    let good_async_close = vec![catch(
        "e",
        vec![try_node(
            vec![
                run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(Expr::Await {
                        value: bx(call_ret_expr("r", 51)),
                        uncaught: true,
                    })])],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
            ],
            vec![catch(
                "inner",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "inner".to_string(),
                    }),
                    Leaf::Raw(Stmt::Throw(tm("e", 49))),
                ])],
            )],
        )],
    )];
    assert!(
        crate::folds::loops::cleanup_handlers_ok_async(&good_async_close),
        "standard `AsyncIteratorClose` with single `it.return` load inside `try` must succeed (#147)"
    );
}

#[test]
fn collect_false_invariant_loop_seeds_scans_abrupt_catch_breaking_to_switch_or_label_in_loop() {
    use crate::folds::loops::collect_false_invariant_loop_seeds;
    use crate::structure::SwitchCase;

    // 1. `catch (e) { flag = true; break; }` inside `switch (x)` inside `loop_body`:
    //    `break;` only exits `switch (x)`, reaching subsequent loop iterations -> MUST NOT be false-invariant!
    let loop_with_switch_catch_break = vec![SNode::Switch {
        disc: ident("x"),
        cases: vec![SwitchCase {
            tests: vec![num(0.0)],
            body: vec![
                try_node(
                    vec![run(vec![expr_stmt(call0(ident("step")))])],
                    vec![catch(
                        "e",
                        vec![
                            run(vec![phi_assign("flag", boolean(true))]),
                            SNode::Break { label: None },
                        ],
                    )],
                ),
                SNode::Break { label: None },
            ],
        }],
    }];
    let seeds_switch =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &loop_with_switch_catch_break);
    assert!(
        seeds_switch.is_empty(),
        "catch breaking out of inner `switch` stays inside loop and must invalidate `flag` (#147)"
    );

    // 2. `catch (e) { flag = true; break L1; }` inside `L1: { ... }` inside `loop_body`:
    //    `break L1;` only exits `L1`, staying inside `loop_body` -> MUST NOT be false-invariant!
    let loop_with_labeled_catch_break = vec![SNode::Labeled {
        label: "L1".to_string(),
        body: vec![try_node(
            vec![run(vec![expr_stmt(call0(ident("step")))])],
            vec![catch(
                "e",
                vec![
                    run(vec![phi_assign("flag", boolean(true))]),
                    SNode::Break {
                        label: Some("L1".to_string()),
                    },
                ],
            )],
        )],
    }];
    let seeds_labeled =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &loop_with_labeled_catch_break);
    assert!(
        seeds_labeled.is_empty(),
        "catch breaking out of inner `Labeled` block stays inside loop and must invalidate `flag` (#147)"
    );

    // 3. Positive control: `catch (e) { flag = true; break; }` directly inside `loop_body`
    //    (exiting the outer loop itself!) cannot reach the next loop iteration -> `flag` remains false-invariant!
    let loop_with_outer_exit_catch_break = vec![try_node(
        vec![run(vec![expr_stmt(call0(ident("step")))])],
        vec![catch(
            "e",
            vec![
                run(vec![phi_assign("flag", boolean(true))]),
                SNode::Break { label: None },
            ],
        )],
    )];
    let seeds_outer_break = collect_false_invariant_loop_seeds(
        Some("flag"),
        &[],
        &[],
        &loop_with_outer_exit_catch_break,
    );
    assert_eq!(
        seeds_outer_break,
        vec!["flag".to_string()],
        "catch breaking out of the enclosing loop itself must keep `flag` false-invariant (#147)"
    );

    // 4. Deep 256-level catch-in-catch chain inside `loop_body` (`O(|AST|)` single-pass
    //    bottom-up escape summary):
    //    (a) When the innermost catch breaks to `L_in_loop` bound inside `loop_body`,
    //        execution stays in the loop -> `flag` MUST be rejected.
    //    (b) When all 256 nested catches exit `loop_body` abruptly (`throw` / outer `break`),
    //        `flag` MUST remain `false`-invariant.
    let build_deep_catch_chain = |innermost_escape: SNode| -> Vec<SNode> {
        let mut cur = vec![
            run(vec![phi_assign("flag", boolean(true))]),
            innermost_escape,
        ];
        for d in (0..256u32).rev() {
            let cb = format!("e_c_{d}");
            cur = vec![
                try_node(
                    vec![run(vec![expr_stmt(call0(ident("step")))])],
                    vec![catch(&cb, cur)],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(ident("outer_err")))]),
            ];
        }
        vec![SNode::Labeled {
            label: "L_in_loop".to_string(),
            body: cur,
        }]
    };
    let deep_staying = build_deep_catch_chain(SNode::Break {
        label: Some("L_in_loop".to_string()),
    });
    assert!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &deep_staying).is_empty(),
        "256-deep catch chain whose leaf breaks to an inner loop label must invalidate `flag` (#147)"
    );
    let deep_continuing = build_deep_catch_chain(SNode::Continue { label: None });
    assert!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &deep_continuing).is_empty(),
        "256-deep catch chain whose leaf continues the enclosing loop must invalidate `flag` (#147)"
    );
    let deep_exiting = build_deep_catch_chain(SNode::Break { label: None });
    assert_eq!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &deep_exiting),
        vec!["flag".to_string()],
        "256-deep catch chain whose catches all exit the enclosing loop must preserve `flag` (#147)"
    );
}

#[test]
fn iterator_close_rejects_typeof_function_guard_on_non_callable_return_method() {
    use crate::folds::control::cleanup_is_for_of_iterator_close;

    let call_ret_expr = || -> Expr {
        Expr::Call {
            callee: bx(tm("r", 51)),
            this: Some(bx(tm("it", 52))),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };
    let typeof_is_fn = || -> Expr {
        cmp(
            CmpOp::StrictEq,
            Expr::Unary {
                op: UnOp::TypeOf,
                operand: bx(tm("r", 51)),
            },
            strlit("function"),
        )
    };
    let iters: BTreeSet<String> = ["it".to_string()].into_iter().collect();

    // 1. `NormalFallthrough`: `const r = it.return; if (typeof r === "function") r.call(it);`
    //    For `it.return = 42` (`RetState::NonCallable`), this completes normally instead of
    //    throwing `TypeError` as required by ECMA-262 `GetMethod(it, "return")` -> REJECTED!
    let bad_norm_typeof = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            typeof_is_fn(),
            vec![run(vec![expr_stmt(call_ret_expr())])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_norm_typeof, &iters),
        "NormalFallthrough `if (typeof r === \"function\") r.call(it)` must be rejected under RetState::NonCallable (#147)"
    );

    // 2. `NormalFallthrough` wrapped in propagating inner `try/catch` (`Hole` error phi):
    //    On `RetState::NonCallable`, `typeof r === "function"` is `false`, so `Try.body`
    //    falls through with `p_err === Hole` and `calls == 0` -> REJECTED!
    let bad_norm_wrapped_typeof = vec![
        run(vec![
            phi_decl("p_err", 61),
            phi_assign("p_err", Expr::Lit(Lit::Hole)),
            decl("r", 51, prop(tm("it", 52), "return")),
        ]),
        try_node(
            vec![if_node(
                typeof_is_fn(),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            )],
            vec![catch(
                "e_in",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    }),
                    phi_assign("p_err", tm("e_in", 60)),
                ])],
            )],
        ),
        if_node(
            cmp(CmpOp::StrictNotEq, tm("p_err", 61), Expr::Lit(Lit::Hole)),
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("p_err", 61)))])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_norm_wrapped_typeof, &iters),
        "NormalFallthrough wrapped `try {{ if (typeof r === \"function\") r.call(it); }}` must be rejected (#147)"
    );

    // 3. `OuterRethrow`: `catch (e) { const r = it.return; if (typeof r === "function") r.call(it); throw e; }`
    let bad_outer_typeof = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                typeof_is_fn(),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_outer_typeof),
        "OuterRethrow `if (typeof r === \"function\") r.call(it); throw e;` must be rejected under RetState::NonCallable (#147)"
    );

    // 4. `OuterRethrow` wrapped in `try { const r = it.return; if (typeof r === "function") r.call(it); } catch (inner) {} throw e;`:
    //    On the non-throwing getter path (`!inner_err_caught`), `Try.body` falls through
    //    without calling `r` (`calls == 0 && !inner_err_caught`) -> REJECTED!
    let bad_outer_try_wrapped_typeof = vec![catch(
        "e",
        vec![
            try_node(
                vec![
                    run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                    if_node(
                        typeof_is_fn(),
                        vec![run(vec![expr_stmt(call_ret_expr())])],
                        vec![],
                    ),
                ],
                vec![catch(
                    "inner",
                    vec![run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "inner".to_string(),
                    })])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_outer_try_wrapped_typeof),
        "OuterRethrow `try {{ const r = it.return; if (typeof r === \"function\") r.call(it); }} catch (inner) {{}} throw e;` must be rejected (#147)"
    );

    // 5. Async `OuterRethrow` wrapped in `try { const r = it.return; if (typeof r === "function") await r.call(it); } catch (inner) {} throw e;` -> REJECTED!
    let bad_async_outer_typeof = vec![catch(
        "e",
        vec![
            try_node(
                vec![
                    run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                    if_node(
                        typeof_is_fn(),
                        vec![run(vec![expr_stmt(Expr::Await {
                            value: bx(call_ret_expr()),
                            uncaught: true,
                        })])],
                        vec![],
                    ),
                ],
                vec![catch(
                    "inner",
                    vec![run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "inner".to_string(),
                    })])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_async(&bad_async_outer_typeof),
        "Async OuterRethrow `if (typeof r === \"function\") await r.call(it)` must be rejected (#147)"
    );
}

#[test]
fn iterator_close_abstract_non_callable_rejects_falsy_and_typeof_concrete_witness_guards() {
    use crate::folds::control::cleanup_is_for_of_iterator_close;
    use crate::structure::SwitchCase;

    let call_ret_expr = || -> Expr {
        Expr::Call {
            callee: bx(tm("r", 51)),
            this: Some(bx(tm("it", 52))),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };
    let new_type_error = || -> Expr {
        Expr::Call {
            callee: bx(ident("TypeError")),
            this: None,
            args: vec![],
            kind: CallKind::New,
        }
    };
    let iters: BTreeSet<String> = ["it".to_string()].into_iter().collect();

    // 1. `const r = it.return; if (r) r.call(it);` fails on falsy non-nullish non-callable
    //    `it.return` (`0`, `false`, `""`) -> REJECTED in both `NormalFallthrough` and `OuterRethrow`!
    let bad_truthy_norm = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            tm("r", 51),
            vec![run(vec![expr_stmt(call_ret_expr())])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_truthy_norm, &iters),
        "NormalFallthrough `if (r) r.call(it)` must be rejected on falsy non-nullish non-callable `it.return` (#147)"
    );
    let bad_truthy_outer = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                tm("r", 51),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_truthy_outer),
        "OuterRethrow `if (r) r.call(it); throw e;` must be rejected on falsy non-nullish non-callable `it.return` (#147)"
    );

    // 2. `const r = it.return; r && r.call(it);` -> REJECTED in both modes!
    let bad_and_norm = vec![run(vec![
        decl("r", 51, prop(tm("it", 52), "return")),
        expr_stmt(Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(tm("r", 51)),
            right: bx(call_ret_expr()),
        }),
    ])];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_and_norm, &iters),
        "`const r = it.return; r && r.call(it);` must be rejected (#147)"
    );
    let bad_and_outer = vec![catch(
        "e",
        vec![run(vec![
            decl("r", 51, prop(tm("it", 52), "return")),
            expr_stmt(Expr::Logical {
                op: crate::sugar::LogicalOp::And,
                left: bx(tm("r", 51)),
                right: bx(call_ret_expr()),
            }),
            Leaf::Raw(Stmt::Throw(tm("e", 49))),
        ])],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_and_outer),
        "OuterRethrow `const r = it.return; r && r.call(it); throw e;` must be rejected (#147)"
    );

    // 3. `const r = it.return; if (r != null && r !== 0) r.call(it);` -> REJECTED!
    let non_null_and_non_zero = || -> Expr {
        Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            right: bx(cmp(CmpOp::StrictNotEq, tm("r", 51), num(0.0))),
        }
    };
    let bad_nonzero_norm = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            non_null_and_non_zero(),
            vec![run(vec![expr_stmt(call_ret_expr())])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_nonzero_norm, &iters),
        "`if (r != null && r !== 0) r.call(it)` must be rejected (#147)"
    );
    let bad_nonzero_outer = vec![catch(
        "e",
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                non_null_and_non_zero(),
                vec![run(vec![expr_stmt(call_ret_expr())])],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        !cleanup_handlers_ok(&bad_nonzero_outer),
        "OuterRethrow `if (r != null && r !== 0) r.call(it); throw e;` must be rejected (#147)"
    );

    // 4. `const r = it.return; if (r != null) { if (typeof r === "number") throw new TypeError(); }`
    //    (and with `if (typeof r === "function") r.call(it);` or `r.call(it);`) -> REJECTED!
    let typeof_r = || -> Expr {
        Expr::Unary {
            op: UnOp::TypeOf,
            operand: bx(tm("r", 51)),
        }
    };
    let bad_typeof_number_only = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![if_node(
                cmp(CmpOp::StrictEq, typeof_r(), strlit("number")),
                vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                vec![],
            )],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_typeof_number_only, &iters),
        "`if (r != null) {{ if (typeof r === \"number\") throw new TypeError(); }}` must be rejected (#147)"
    );
    let bad_typeof_number_and_fn = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                if_node(
                    cmp(CmpOp::StrictEq, typeof_r(), strlit("number")),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    vec![],
                ),
                if_node(
                    cmp(CmpOp::StrictEq, typeof_r(), strlit("function")),
                    vec![run(vec![expr_stmt(call_ret_expr())])],
                    vec![],
                ),
            ],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_typeof_number_and_fn, &iters),
        "`if (r != null) {{ if (typeof r === \"number\") throw new TypeError(); if (typeof r === \"function\") r.call(it); }}` must be rejected (#147)"
    );
    let bad_switch_case_zero = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        SNode::Switch {
            disc: tm("r", 51),
            cases: vec![
                SwitchCase {
                    tests: vec![Expr::Lit(Lit::Null), undef()],
                    body: vec![SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![num(0.0)],
                    body: vec![SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![run(vec![expr_stmt(call_ret_expr())])],
                },
            ],
        },
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_switch_case_zero, &iters),
        "`switch (r)` skipping `case 0:` before `default: r.call(it)` must be rejected (#147)"
    );
    let bad_switch_typeof = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![SNode::Switch {
                disc: typeof_r(),
                cases: vec![
                    SwitchCase {
                        tests: vec![strlit("function")],
                        body: vec![
                            run(vec![expr_stmt(call_ret_expr())]),
                            SNode::Break { label: None },
                        ],
                    },
                    SwitchCase {
                        tests: vec![strlit("number")],
                        body: vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    },
                ],
            }],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_switch_typeof, &iters),
        "`switch (typeof r)` with only `case \"number\"` (no `default`) must leave `can_skip_all` and be rejected (#147)"
    );

    // 5. Positive controls & ECMA-262 §7.4.6 step 6/8 + B1 `.call` property-lookup checks:
    let call_ret_with_tino = || {
        vec![
            decl("res", 53, call_ret_expr()),
            Leaf::Raw(Stmt::ThrowIfNotObject {
                value: tm("res", 53),
                loc: None,
            }),
        ]
    };
    let good_explicit_get_method = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                if_node(
                    cmp(CmpOp::StrictNotEq, typeof_r(), strlit("function")),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    vec![],
                ),
                run(call_ret_with_tino()),
            ],
            vec![],
        ),
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&good_explicit_get_method, &iters),
        "exact ECMA-262 GetMethod + receiver-bound call + ThrowIfNotObject must pass (#147)"
    );
    let good_outer_explicit_get_method = vec![catch(
        "e",
        vec![
            try_node(
                vec![
                    run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                        vec![
                            if_node(
                                cmp(CmpOp::StrictNotEq, typeof_r(), strlit("function")),
                                vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                                vec![],
                            ),
                            run(vec![expr_stmt(call_ret_expr())]),
                        ],
                        vec![],
                    ),
                ],
                vec![catch(
                    "e_in",
                    vec![run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    })])],
                )],
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
        ],
    )];
    assert!(
        cleanup_handlers_ok(&good_outer_explicit_get_method),
        "OuterRethrow `try {{ if (r != null) {{ if (typeof r !== \"function\") throw new TypeError(); r.call(it); }} }} catch (e_in) {{}} throw e;` must pass (#147)"
    );
    let good_simple_close = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(call_ret_with_tino())],
            vec![],
        ),
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&good_simple_close, &iters),
        "receiver-bound `const r = it.return; if (r != null) {{ const res = r(this=it); ThrowIfNotObject(res); }}` must pass (#147)"
    );

    // Intrinsic VM `IterOp::Return` validates result-is-object natively in NormalFallthrough:
    let good_vm_iter_return_norm = vec![run(vec![expr_stmt(Expr::Iter {
        op: IterOp::Return,
        obj: bx(tm("it", 52)),
        status: NodeStatus::Plumbing,
    })])];
    assert!(
        cleanup_is_for_of_iterator_close(&good_vm_iter_return_norm, &iters),
        "intrinsic `IterOp::Return` validates result-is-object in the VM and must pass NormalFallthrough"
    );

    // Explicit JS result-object check `if ((typeof res !== "object" && typeof res !== "function") || res === null) throw new TypeError()`
    // MUST pass NormalFallthrough (both sync and async post-await), whereas partial JS checks
    // (`typeof res !== "object"` missing `res === null`, or `typeof res !== "object" || res === null`
    // missing `typeof res !== "function"`) and missing result-object checks MUST be rejected!
    let typeof_res = || Expr::Unary {
        op: UnOp::TypeOf,
        operand: bx(tm("res", 53)),
    };
    let exact_js_non_obj_cond = || Expr::Logical {
        op: crate::sugar::LogicalOp::Or,
        left: bx(Expr::Logical {
            op: crate::sugar::LogicalOp::And,
            left: bx(cmp(CmpOp::StrictNotEq, typeof_res(), strlit("object"))),
            right: bx(cmp(CmpOp::StrictNotEq, typeof_res(), strlit("function"))),
        }),
        right: bx(cmp(CmpOp::StrictEq, tm("res", 53), Expr::Lit(Lit::Null))),
    };
    let good_explicit_js_res_guard = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                run(vec![decl("res", 53, call_ret_expr())]),
                if_node(
                    exact_js_non_obj_cond(),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    vec![],
                ),
            ],
            vec![],
        ),
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&good_explicit_js_res_guard, &iters),
        "exact JS `if ((typeof res !== \"object\" && typeof res !== \"function\") || res === null) throw new TypeError()` must pass"
    );

    let bad_missing_tino_norm = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![expr_stmt(call_ret_expr())])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_missing_tino_norm, &iters),
        "NormalFallthrough `if (r != null) r(this=it)` without result-object validation fails on `() => 0` / `() => null` and must be rejected"
    );

    let bad_tino_on_iter_instead_of_res = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl("res", 53, call_ret_expr()),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 52),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_tino_on_iter_instead_of_res, &iters),
        "NormalFallthrough `ThrowIfNotObject(it)` checks iterator rather than return result and must be rejected"
    );

    let bad_forgot_null_res_guard = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                run(vec![decl("res", 53, call_ret_expr())]),
                if_node(
                    Expr::Logical {
                        op: crate::sugar::LogicalOp::And,
                        left: bx(cmp(CmpOp::StrictNotEq, typeof_res(), strlit("object"))),
                        right: bx(cmp(CmpOp::StrictNotEq, typeof_res(), strlit("function"))),
                    },
                    vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    vec![],
                ),
            ],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_forgot_null_res_guard, &iters),
        "partial `typeof res !== \"object\" && typeof res !== \"function\"` forgetting `res === null` must be rejected under CallableNullResult"
    );

    let bad_forgot_fn_res_guard = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                run(vec![decl("res", 53, call_ret_expr())]),
                if_node(
                    Expr::Logical {
                        op: crate::sugar::LogicalOp::Or,
                        left: bx(cmp(CmpOp::StrictNotEq, typeof_res(), strlit("object"))),
                        right: bx(cmp(CmpOp::StrictEq, tm("res", 53), Expr::Lit(Lit::Null))),
                    },
                    vec![run(vec![Leaf::Raw(Stmt::Throw(new_type_error()))])],
                    vec![],
                ),
            ],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_forgot_fn_res_guard, &iters),
        "partial `typeof res !== \"object\" || res === null` rejecting callable Object `() => (() => {{}})` must be rejected"
    );

    let bad_skip_undef_res_guard = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![
                run(vec![decl("res", 53, call_ret_expr())]),
                if_node(
                    cmp(CmpOp::StrictNotEq, tm("res", 53), undef()),
                    vec![run(vec![Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("res", 53),
                        loc: None,
                    })])],
                    vec![],
                ),
            ],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_skip_undef_res_guard, &iters),
        "`if (res !== undefined) ThrowIfNotObject(res)` fails on `it.return = () => undefined` and must be rejected"
    );

    // Explicit `.call` property lookup (`PropName("call")` and `PropDyn("call")`) MUST be
    // rejected in BOTH NormalFallthrough and OuterRethrow (even behind `typeof r !== "function"`):
    let explicit_prop_name_call = || Expr::Call {
        callee: bx(prop(tm("r", 51), "call")),
        this: Some(bx(tm("r", 51))),
        args: vec![tm("it", 52)],
        kind: CallKind::Dynamic,
    };
    let explicit_prop_dyn_call = || Expr::Call {
        callee: bx(Expr::PropDyn {
            object: bx(tm("r", 51)),
            key: bx(strlit("call")),
        }),
        this: Some(bx(tm("r", 51))),
        args: vec![tm("it", 52)],
        kind: CallKind::Dynamic,
    };
    for bad_call in [explicit_prop_name_call(), explicit_prop_dyn_call()] {
        let bad_dot_call_norm = vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![
                    decl("res", 53, bad_call.clone()),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("res", 53),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
        ];
        assert!(
            !cleanup_is_for_of_iterator_close(&bad_dot_call_norm, &iters),
            "NormalFallthrough explicit `.call` property lookup must be rejected: {bad_call:?}"
        );
        let bad_dot_call_outer = vec![catch(
            "e",
            vec![
                run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(bad_call.clone())])],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
            ],
        )];
        assert!(
            !cleanup_handlers_ok(&bad_dot_call_outer),
            "OuterRethrow explicit `.call` property lookup must be rejected: {bad_call:?}"
        );
    }

    // Loose equality `r == false` invokes `ToPrimitive(r)` on callable `r` and MUST evaluate
    // to `Unknown` (not definite `false`) inside `verify_iterator_close_flow`:
    let loose_bool_eq_nodes = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            Expr::Logical {
                op: crate::sugar::LogicalOp::And,
                left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
                right: bx(cmp(
                    CmpOp::StrictEq,
                    cmp(CmpOp::Eq, tm("r", 51), boolean(false)),
                    boolean(false),
                )),
            },
            vec![run(call_ret_with_tino())],
            vec![],
        ),
    ];
    let ret_fns = BTreeSet::from(["r".to_string()]);
    let ret_res = BTreeSet::from(["res".to_string()]);
    let empty_set = BTreeSet::new();
    assert!(
        !crate::folds::loops::verify_iterator_close_flow(
            &loose_bool_eq_nodes,
            &crate::folds::loops::IteratorCloseFlowEnv {
                allowed_iters: &iters,
                return_fn_temps: &ret_fns,
                return_res_temps: &ret_res,
                nullish_temps: &empty_set,
                inner_err_phis: &empty_set,
                catch_param_names: &empty_set,
                done_flags: &crate::folds::LoopDoneFlags::default(),
                allow_await: false,
                classify_return_call: &|e| {
                    if matches!(e, Expr::Call { callee, this: Some(_), .. } if matches!(callee.as_ref(), Expr::Temp { name, .. } if name == "r"))
                    {
                        crate::folds::loops::CloseCallKind::ExplicitCall
                    } else {
                        crate::folds::loops::CloseCallKind::None
                    }
                },
                mode: crate::folds::loops::CloseCompletionMode::NormalFallthrough,
            },
        ),
        "loose `r == false` invokes `ToPrimitive(r)` on callable `r` and must return `Unknown` in `verify_iterator_close_flow`"
    );
}

#[test]
fn collect_false_invariant_loop_seeds_retains_writes_in_nested_caught_rethrows() {
    use crate::folds::loops::collect_false_invariant_loop_seeds;

    // 1. 2-level nested caught rethrow:
    //    `try { try { step(); } catch (e) { flag = true; throw e; } } catch (outer) { continue; }`
    //    and `catch (outer) {}` (fallthrough inside loop body) -> `flag` MUST NOT be false-invariant!
    let mk_two_level = |outer_catch_body: Vec<SNode>| -> Vec<SNode> {
        vec![try_node(
            vec![try_node(
                vec![run(vec![expr_stmt(call0(ident("step")))])],
                vec![catch(
                    "e",
                    vec![run(vec![
                        phi_assign("flag", boolean(true)),
                        Leaf::Raw(Stmt::Throw(ident("e"))),
                    ])],
                )],
            )],
            vec![catch("outer", outer_catch_body)],
        )]
    };
    assert!(
        collect_false_invariant_loop_seeds(
            Some("flag"),
            &[],
            &[],
            &mk_two_level(vec![SNode::Continue { label: None }]),
        )
        .is_empty(),
        "2-level rethrow caught by `catch (outer) {{ continue; }}` stays in loop and must invalidate `flag` (#147)"
    );
    assert!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &mk_two_level(vec![]))
            .is_empty(),
        "2-level rethrow caught by fallthrough `catch (outer) {{}}` stays in loop and must invalidate `flag` (#147)"
    );

    // 2. 3-level transitive nested caught rethrow:
    //    `Try_1` (`catch (outer) { continue; }` or `{}`) -> `Try_2` (`catch (mid) { throw mid; }`)
    //    -> `Try_3` (`catch (inner) { flag = true; throw inner; }`) -> `flag` MUST NOT be false-invariant!
    let mk_three_level = |outer_catch_body: Vec<SNode>| -> Vec<SNode> {
        vec![try_node(
            vec![try_node(
                vec![try_node(
                    vec![run(vec![expr_stmt(call0(ident("step")))])],
                    vec![catch(
                        "inner",
                        vec![run(vec![
                            phi_assign("flag", boolean(true)),
                            Leaf::Raw(Stmt::Throw(ident("inner"))),
                        ])],
                    )],
                )],
                vec![catch(
                    "mid",
                    vec![run(vec![Leaf::Raw(Stmt::Throw(ident("mid")))])],
                )],
            )],
            vec![catch("outer", outer_catch_body)],
        )]
    };
    assert!(
        collect_false_invariant_loop_seeds(
            Some("flag"),
            &[],
            &[],
            &mk_three_level(vec![SNode::Continue { label: None }]),
        )
        .is_empty(),
        "3-level transitive rethrow caught by `catch (outer) {{ continue; }}` must invalidate `flag` (#147)"
    );
    assert!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &mk_three_level(vec![]))
            .is_empty(),
        "3-level transitive rethrow caught by fallthrough `catch (outer) {{}}` must invalidate `flag` (#147)"
    );

    // 3. Overriding `finally { continue; }` on `try { step(); } catch (e) { flag = true; throw e; } finally { continue; }`
    //    also stays in the loop -> `flag` MUST NOT be false-invariant!
    let finally_override_loop = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step")))])],
        catches: vec![catch(
            "e",
            vec![run(vec![
                phi_assign("flag", boolean(true)),
                Leaf::Raw(Stmt::Throw(ident("e"))),
            ])],
        )],
        note: None,
        finally: Some(vec![SNode::Continue { label: None }]),
    }];
    assert!(
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &finally_override_loop)
            .is_empty(),
        "`finally {{ continue; }}` overriding `catch (e) {{ flag = true; throw e; }}` must invalidate `flag` (#147)"
    );

    // 4. Positive control: when BOTH inner and outer catches rethrow out of the loop
    //    (or inner catch breaks directly out of the outer loop without throwing), `flag` remains false-invariant!
    assert_eq!(
        collect_false_invariant_loop_seeds(
            Some("flag"),
            &[],
            &[],
            &mk_three_level(vec![run(vec![Leaf::Raw(Stmt::Throw(ident("outer")))])]),
        ),
        vec!["flag".to_string()],
        "3-level rethrow where outer catch also rethrows out of loop must keep `flag` false-invariant (#147)"
    );
}

#[test]
fn pending_async_return_res_is_indeterminate_prior_to_await() {
    use crate::folds::LoopDoneFlags;
    use crate::folds::control::cleanup_is_for_of_iterator_close_with_options;
    use crate::structure::SwitchCase;

    let iters = BTreeSet::from(["it".to_string()]);
    let no_flags = LoopDoneFlags::default();
    let call_ret = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };
    let tino_res = || {
        Leaf::Raw(Stmt::ThrowIfNotObject {
            value: tm("res", 54),
            loc: None,
        })
    };
    let mk_async_norm_cleanup = |post_await_nodes: Vec<SNode>| -> Vec<SNode> {
        let mut inner = vec![run(vec![
            decl("raw", 53, call_ret()),
            decl(
                "res",
                54,
                Expr::Await {
                    value: bx(tm("raw", 53)),
                    uncaught: true,
                },
            ),
        ])];
        inner.extend(post_await_nodes);
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                inner,
                vec![],
            ),
        ]
    };

    // Positive control: `const raw = it.return(); const res = await raw; ThrowIfNotObject(res);` passes!
    let good_unconditional_tino = mk_async_norm_cleanup(vec![run(vec![tino_res()])]);
    assert!(
        cleanup_is_for_of_iterator_close_with_options(
            &good_unconditional_tino,
            &iters,
            &no_flags,
            true,
        ),
        "standard async IteratorClose with unconditional post-await ThrowIfNotObject(res) must pass"
    );

    // 1. `if (raw) ThrowIfNotObject(res);` skips ThrowIfNotObject when `it.return = () => 0`!
    let bad_if_truthy_raw = mk_async_norm_cleanup(vec![if_node(
        tm("raw", 53),
        vec![run(vec![tino_res()])],
        vec![],
    )]);
    assert!(
        !cleanup_is_for_of_iterator_close_with_options(&bad_if_truthy_raw, &iters, &no_flags, true,),
        "`if (raw) ThrowIfNotObject(res)` must be rejected because `it.return()` may synchronously return `0`"
    );

    // 2. `if (raw != null) ThrowIfNotObject(res);` and `if (raw !== undefined) ThrowIfNotObject(res);`
    //    skip ThrowIfNotObject when `it.return = () => null` / `() => undefined`!
    for (label, eq_cond) in [
        (
            "raw != null",
            cmp(CmpOp::NotEq, tm("raw", 53), Expr::Lit(Lit::Null)),
        ),
        (
            "raw !== null",
            cmp(CmpOp::StrictNotEq, tm("raw", 53), Expr::Lit(Lit::Null)),
        ),
        (
            "raw !== undefined",
            cmp(CmpOp::StrictNotEq, tm("raw", 53), undef()),
        ),
    ] {
        let bad_eq_raw =
            mk_async_norm_cleanup(vec![if_node(eq_cond, vec![run(vec![tino_res()])], vec![])]);
        assert!(
            !cleanup_is_for_of_iterator_close_with_options(&bad_eq_raw, &iters, &no_flags, true),
            "`if ({label}) ThrowIfNotObject(res)` must be rejected because pre-await `raw` may be nullish"
        );
    }

    // 3. `if (typeof raw === "object") ThrowIfNotObject(res);` skips ThrowIfNotObject when
    //    `it.return = () => 0`!
    let bad_typeof_raw = mk_async_norm_cleanup(vec![if_node(
        cmp(
            CmpOp::StrictEq,
            Expr::Unary {
                op: UnOp::TypeOf,
                operand: bx(tm("raw", 53)),
            },
            strlit("object"),
        ),
        vec![run(vec![tino_res()])],
        vec![],
    )]);
    assert!(
        !cleanup_is_for_of_iterator_close_with_options(&bad_typeof_raw, &iters, &no_flags, true),
        "`if (typeof raw === \"object\") ThrowIfNotObject(res)` must be rejected"
    );

    // 4. `switch (raw)` without `default:` can skip all cases and miss `ThrowIfNotObject(res)`!
    let bad_switch_raw = mk_async_norm_cleanup(vec![SNode::Switch {
        disc: tm("raw", 53),
        cases: vec![SwitchCase {
            tests: vec![Expr::Lit(Lit::Null), undef()],
            body: vec![run(vec![tino_res()]), SNode::Break { label: None }],
        }],
    }]);
    assert!(
        !cleanup_is_for_of_iterator_close_with_options(&bad_switch_raw, &iters, &no_flags, true),
        "`switch (raw)` without default must remain indeterminate (`can_skip_all == true`) and be rejected"
    );

    // 5. Pre-await `ThrowIfNotObject(raw)` MUST be rejected (even if followed by `ThrowIfNotObject(res)`):
    for with_post_tino in [false, true] {
        let mut leaves = vec![
            decl("raw", 53, call_ret()),
            Leaf::Raw(Stmt::ThrowIfNotObject {
                value: tm("raw", 53),
                loc: None,
            }),
            decl(
                "res",
                54,
                Expr::Await {
                    value: bx(tm("raw", 53)),
                    uncaught: true,
                },
            ),
        ];
        if with_post_tino {
            leaves.push(tino_res());
        }
        let bad_pre_await_tino = vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(leaves)],
                vec![],
            ),
        ];
        assert!(
            !cleanup_is_for_of_iterator_close_with_options(
                &bad_pre_await_tino,
                &iters,
                &no_flags,
                true,
            ),
            "pre-await `ThrowIfNotObject(raw)` must be rejected (with_post_tino={with_post_tino})"
        );
    }

    // 6. OuterRethrow `const raw = r.call(it); if (raw != null) { await raw; } throw e;`
    //    skips mandatory `Await(raw)` when `raw` is synchronously nullish and MUST be rejected!
    let bad_guarded_await_outer = vec![catch(
        "e",
        vec![try_node(
            vec![
                run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                if_node(
                    cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                    vec![
                        run(vec![decl("raw", 53, call_ret())]),
                        if_node(
                            cmp(CmpOp::NotEq, tm("raw", 53), Expr::Lit(Lit::Null)),
                            vec![run(vec![expr_stmt(Expr::Await {
                                value: bx(tm("raw", 53)),
                                uncaught: true,
                            })])],
                            vec![],
                        ),
                    ],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 49)))]),
            ],
            vec![catch(
                "inner",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "inner".to_string(),
                    }),
                    Leaf::Raw(Stmt::Throw(tm("e", 49))),
                ])],
            )],
        )],
    )];
    assert!(
        !crate::folds::loops::cleanup_handlers_ok_async(&bad_guarded_await_outer),
        "`if (raw != null) await raw` skips mandatory `Await(innerResult)` on sync `null` and must be rejected"
    );
}
