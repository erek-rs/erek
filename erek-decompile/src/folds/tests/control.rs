//! `switch` cascade, `finally` canonicalization/idiom, and rethrow-try dissolution unit tests.

use super::*;

// ── the finally fold's canonicalization helpers ────────────────

fn canon_map() -> std::collections::HashMap<String, String> {
    [("a".to_string(), "#d0".to_string())].into_iter().collect()
}

#[test]
fn canon_stmt_covers_every_statement_kind() {
    let map = canon_map();
    // Declare: name renamed, value canon'd, provenance erased.
    let mut s = Stmt::Declare {
        name: "a".to_string(),
        mutable: false,
        value: tm("a", 5),
        value_id: ValueId::new(5),
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::Declare {
            name: "#d0".to_string(),
            mutable: false,
            value: tm("#d0", 0),
            value_id: ValueId::new(0),
        }
    );
    let mut s = Stmt::PhiDecl {
        name: "a".to_string(),
        value_id: ValueId::new(5),
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::PhiDecl {
            name: "#d0".to_string(),
            value_id: ValueId::new(0),
        }
    );
    let mut s = Stmt::PhiAssign {
        target: "a".to_string(),
        value: tm("a", 5),
        to: BlockId::new(9),
        exceptional: true,
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::PhiAssign {
            target: "#d0".to_string(),
            value: tm("#d0", 0),
            to: BlockId::new(0),
            exceptional: true,
        }
    );
    // Expression-carrying arms.
    let value_arms: Vec<fn(Expr) -> Stmt> = vec![
        Stmt::Expr,
        Stmt::Throw,
        |e| Stmt::Return(Some(e)),
        |e| Stmt::LexStore {
            level: 0,
            slot: 0,
            own: true,
            name: "l".to_string(),
            value: e,
        },
        |e| Stmt::GlobalStore {
            name: "g".to_string(),
            value: e,
            tolerant: false,
            lexical_record: false,
            is_const: false,
        },
        |e| Stmt::ModuleStore {
            index: 0,
            name: "m".to_string(),
            value: e,
        },
    ];
    for mk in value_arms {
        let mut s = mk(tm("a", 5));
        canon_stmt(&mut s, &map);
        let exprs = stmt_exprs_of(&s);
        assert_eq!(exprs, vec![&tm("#d0", 0)]);
    }
    // Store arms rewrite every expression field.
    let mut s = Stmt::StoreProp {
        object: tm("a", 5),
        name: "k".to_string(),
        dot_legal: true,
        value: tm("a", 6),
        own: false,
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::StoreProp {
            object: tm("#d0", 0),
            name: "k".to_string(),
            dot_legal: true,
            value: tm("#d0", 0),
            own: false,
        }
    );
    let mut s = Stmt::StoreIndex {
        object: tm("a", 5),
        index: tm("a", 6),
        value: ident("v"),
        own: false,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::StoreIndex { object, index, .. }
            if object == tm("#d0", 0) && index == tm("#d0", 0)
    ));
    let mut s = Stmt::StoreDyn {
        object: tm("a", 5),
        key: tm("a", 6),
        value: ident("v"),
        own: false,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::StoreDyn { object, key, .. }
            if object == tm("#d0", 0) && key == tm("#d0", 0)
    ));
    let mut s = Stmt::DefineMethod {
        object: tm("a", 5),
        name: "m".to_string(),
        func: tm("a", 6),
        length: 0,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::DefineMethod { object, func, .. }
            if object == tm("#d0", 0) && func == tm("#d0", 0)
    ));
    let mut s = Stmt::StorePrivate {
        object: tm("a", 5),
        name: "p".to_string(),
        value: tm("a", 6),
        define: true,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::StorePrivate { object, value, .. }
            if object == tm("#d0", 0) && value == tm("#d0", 0)
    ));
    let mut s = Stmt::StoreSuper {
        name: None,
        key: Some(tm("a", 5)),
        value: tm("a", 6),
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::StoreSuper {
            key: Some(k),
            value,
            ..
        } if k == tm("#d0", 0) && value == tm("#d0", 0)
    ));
    let mut s = Stmt::StoreSuper {
        name: Some("k".to_string()),
        key: None,
        value: tm("a", 6),
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(
        s,
        Stmt::StoreSuper { key: None, value, .. } if value == tm("#d0", 0)
    ));
    // CatchBind renames the binding.
    let mut s = Stmt::CatchBind {
        name: "a".to_string(),
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::CatchBind {
            name: "#d0".to_string()
        }
    );
    // Elided/Fallback lose their source locations.
    let loc = Some(erek_ir::function::Loc {
        line: 1,
        column: Some(2),
    });
    let mut s = Stmt::Elided {
        op: "op",
        reason: "r",
        loc,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(s, Stmt::Elided { loc: None, .. }));
    let mut s = Stmt::Fallback {
        op: "op",
        note: "n",
        loc,
    };
    canon_stmt(&mut s, &map);
    assert!(matches!(s, Stmt::Fallback { loc: None, .. }));
    // Switch canonicalizes discriminant and case expressions.
    let mut s = Stmt::Switch {
        disc: tm("a", 5),
        cases: vec![(tm("a", 6), BlockId::new(1))],
        default_dest: BlockId::new(2),
    };
    canon_stmt(&mut s, &map);
    assert_eq!(
        s,
        Stmt::Switch {
            disc: tm("#d0", 0),
            cases: vec![(tm("#d0", 0), BlockId::new(1))],
            default_dest: BlockId::new(2),
        }
    );
    // The catch-all arm leaves the statement alone.
    for s in [
        Stmt::Return(None),
        Stmt::ScopePop,
        Stmt::Unreachable,
        Stmt::Branch {
            dest: BlockId::new(0),
        },
        Stmt::CondBranch {
            cond: tm("a", 5),
            true_dest: BlockId::new(1),
            false_dest: BlockId::new(2),
        },
    ] {
        let mut m = s.clone();
        canon_stmt(&mut m, &map);
        assert_eq!(m, s);
    }
}

#[test]
fn canon_tok_and_def_names_cover_every_leaf_kind() {
    let map = canon_map();
    // A nested node token is opaque to canonicalization.
    let mut t = FTok::Node(SNode::Break { label: None });
    canon_tok(&mut t, &map);
    assert_eq!(t, FTok::Node(SNode::Break { label: None }));
    // Destructure: object canon'd, key targets + rest renamed.
    let mut t = FTok::Leaf(Leaf::Destructure {
        obj: tm("a", 5),
        keys: vec![("k".to_string(), "a".to_string())],
        rest: "a".to_string(),
    });
    canon_tok(&mut t, &map);
    assert_eq!(
        t,
        FTok::Leaf(Leaf::Destructure {
            obj: tm("#d0", 0),
            keys: vec![("k".to_string(), "#d0".to_string())],
            rest: "#d0".to_string(),
        })
    );
    // Synthetic decl / assign.
    let mut t = FTok::Leaf(Leaf::Decl {
        name: "a".to_string(),
        mutable: true,
        value: Some(tm("a", 5)),
    });
    canon_tok(&mut t, &map);
    assert_eq!(
        t,
        FTok::Leaf(Leaf::Decl {
            name: "#d0".to_string(),
            mutable: true,
            value: Some(tm("#d0", 0)),
        })
    );
    let mut t = FTok::Leaf(Leaf::Decl {
        name: "a".to_string(),
        mutable: true,
        value: None,
    });
    canon_tok(&mut t, &map);
    assert!(matches!(
        t,
        FTok::Leaf(Leaf::Decl { name, value: None, .. }) if name == "#d0"
    ));
    let mut t = FTok::Leaf(Leaf::Assign {
        target: "a".to_string(),
        value: tm("a", 5),
    });
    canon_tok(&mut t, &map);
    assert_eq!(
        t,
        FTok::Leaf(Leaf::Assign {
            target: "#d0".to_string(),
            value: tm("#d0", 0),
        })
    );
    // Definition-site census: first-occurrence order, nodes skipped.
    let toks = vec![
        FTok::Leaf(decl("a", 1, ident("v"))),
        FTok::Node(SNode::Honest("h".to_string())),
        FTok::Leaf(phi_decl("b", 2)),
        FTok::Leaf(Leaf::Raw(Stmt::CatchBind {
            name: "c".to_string(),
        })),
        FTok::Leaf(Leaf::Decl {
            name: "d".to_string(),
            mutable: true,
            value: None,
        }),
        FTok::Leaf(Leaf::Destructure {
            obj: ident("o"),
            keys: vec![("k".to_string(), "t1".to_string())],
            rest: "r".to_string(),
        }),
        FTok::Leaf(decl("a", 9, ident("w"))),
        FTok::Leaf(expr_stmt(ident("x"))),
    ];
    assert_eq!(ftok_def_names(&toks), vec!["a", "b", "c", "d", "t1", "r"]);
    // ft_canon placeholders follow that order.
    let out = ft_canon(&[
        FTok::Leaf(decl("a", 1, tm("a", 1))),
        FTok::Leaf(decl("b", 2, tm("a", 1))),
    ]);
    assert_eq!(
        out,
        vec![
            FTok::Leaf(decl("#d0", 0, tm("#d0", 0))),
            FTok::Leaf(decl("#d1", 0, tm("#d0", 0))),
        ]
    );
}

#[test]
fn ft_regroup_interleaves_nodes_and_runs() {
    let out = ft_regroup(vec![
        FTok::Node(SNode::Honest("h".to_string())),
        FTok::Leaf(expr_stmt(ident("a"))),
        FTok::Leaf(expr_stmt(ident("b"))),
        FTok::Node(SNode::Break { label: None }),
        FTok::Leaf(expr_stmt(ident("c"))),
    ]);
    assert_eq!(
        out,
        vec![
            SNode::Honest("h".to_string()),
            run(vec![expr_stmt(ident("a")), expr_stmt(ident("b"))]),
            SNode::Break { label: None },
            run(vec![expr_stmt(ident("c"))]),
        ]
    );
    assert!(ft_regroup(vec![]).is_empty());
    // ft_flatten is the inverse view.
    let flat = ft_flatten(&out);
    assert_eq!(flat.len(), 5);
    assert!(matches!(flat[0], FTok::Node(SNode::Honest(_))));
}

#[test]
fn ft_fallthrough_covers_every_node_kind() {
    let plain = || run(vec![expr_stmt(ident("a"))]);
    // Statement runs: control-transfer leaves end fall-through.
    assert!(ft_node_fallthrough(&plain()));
    for l in [
        Stmt::Return(None),
        Stmt::Throw(ident("e")),
        Stmt::Branch {
            dest: BlockId::new(0),
        },
        Stmt::CondBranch {
            cond: ident("c"),
            true_dest: BlockId::new(1),
            false_dest: BlockId::new(2),
        },
    ] {
        let msg = format!("{l:?}");
        assert!(!ft_node_fallthrough(&run(vec![Leaf::Raw(l)])), "{msg}");
    }
    // If: both arms must fall through.
    assert!(ft_node_fallthrough(&if_node(
        ident("c"),
        vec![plain()],
        vec![plain()]
    )));
    assert!(!ft_node_fallthrough(&if_node(
        ident("c"),
        vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        vec![plain()],
    )));
    // Try: body falls through, or a catch does (catches required).
    assert!(ft_node_fallthrough(&SNode::Try {
        body: vec![plain()],
        catches: vec![],
        note: None,
        finally: None,
    }));
    assert!(ft_node_fallthrough(&SNode::Try {
        body: vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        catches: vec![catch("e", vec![plain()])],
        note: None,
        finally: Some(vec![plain()]),
    }));
    assert!(!ft_node_fallthrough(&SNode::Try {
        body: vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        catches: vec![],
        note: None,
        finally: None,
    }));
    // Exits do not fall through; everything else may complete.
    assert!(!ft_node_fallthrough(&SNode::Break { label: None }));
    assert!(!ft_node_fallthrough(&SNode::Continue { label: None }));
    for n in [
        SNode::While {
            label: None,
            cond: None,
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
        SNode::Labeled {
            label: "l".to_string(),
            body: vec![],
        },
        SNode::Honest("h".to_string()),
    ] {
        assert!(ft_node_fallthrough(&n), "{n:?}");
    }
    assert!(ft_list_fallthrough(&[
        plain(),
        SNode::Honest("h".to_string())
    ]));
    assert!(!ft_list_fallthrough(&[
        plain(),
        SNode::Break { label: None }
    ]));
}

// ── fold 5: the switch re-detection ────────────────────────────

fn chain_3_no_else() -> SNode {
    if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![expr_stmt(call0(ident("a")))])],
        vec![if_node(
            cmp(CmpOp::StrictEq, tm("x", 1), num(2.0)),
            vec![run(vec![expr_stmt(call0(ident("b")))])],
            vec![if_node(
                cmp(CmpOp::StrictEq, tm("x", 1), num(3.0)),
                vec![run(vec![expr_stmt(call0(ident("c")))])],
                vec![],
            )],
        )],
    )
}

#[test]
fn switch_chain_extension_loop_and_default_arm() {
    // The no-else chain: the ONLY route through the extension loop.
    let mut nodes = vec![chain_3_no_else()];
    let mut stats = FoldStats::default();
    fold_switches(&mut nodes, &mut stats);
    assert_eq!(stats.switch, 1);
    let SNode::Switch { disc, cases } = &nodes[0] else {
        panic!("expected Switch: {nodes:?}")
    };
    assert_eq!(disc, &tm("x", 1));
    assert_eq!(cases.len(), 3);
    assert_eq!(cases[0].tests, vec![num(1.0)]);
    // Each folded case body gains a trailing break.
    assert_eq!(cases[0].body.last(), Some(&SNode::Break { label: None }));
    // A terminal case body keeps its own ending.
    let single = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(9.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        vec![],
    );
    let (disc, cases) = match_switch_chain(&single).expect("one case");
    assert_eq!(disc, tm("x", 1));
    assert_eq!(cases.len(), 1);
    assert!(!matches!(cases[0].body.last(), Some(SNode::Break { .. })));
    // … but a lone case never becomes a switch.
    let mut nodes = vec![single];
    let mut stats = FoldStats::default();
    fold_switches(&mut nodes, &mut stats);
    assert_eq!(stats.switch, 0);
    // A trailing else becomes the default case.
    let mut chain = chain_3_no_else();
    let SNode::If { otherwise, .. } = &mut chain else {
        unreachable!()
    };
    let SNode::If {
        otherwise: inner, ..
    } = &mut otherwise[0]
    else {
        unreachable!()
    };
    inner[0] = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(3.0)),
        vec![run(vec![expr_stmt(call0(ident("c")))])],
        vec![run(vec![expr_stmt(call0(ident("d")))])],
    );
    let mut nodes = vec![chain];
    let mut stats = FoldStats::default();
    fold_switches(&mut nodes, &mut stats);
    assert_eq!(stats.switch, 1);
    let SNode::Switch { cases, .. } = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(cases.len(), 4);
    assert!(cases[3].tests.is_empty(), "default arm: {cases:?}");
    // A nested switch on the same discriminant flattens (the inner
    // chain folds first when driving the full `fold` recursion).
    let nested = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![expr_stmt(call0(ident("a")))])],
        vec![if_node(
            cmp(CmpOp::StrictEq, tm("x", 1), num(2.0)),
            vec![run(vec![expr_stmt(call0(ident("b")))])],
            vec![if_node(
                cmp(CmpOp::StrictEq, tm("x", 1), num(3.0)),
                vec![run(vec![expr_stmt(call0(ident("c")))])],
                vec![],
            )],
        )],
    );
    let mut nodes = vec![nested];
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.switch, 2);
    let SNode::Switch { cases, .. } = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(cases.len(), 3, "flattened: {cases:?}");
    // A nested switch on a FOREIGN discriminant becomes the default
    // case (the flatten guard refuses it, the default arm takes it).
    let mixed = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![expr_stmt(call0(ident("a")))])],
        vec![SNode::Switch {
            disc: tm("y", 2),
            cases: vec![SwitchCase {
                tests: vec![num(1.0)],
                body: vec![],
            }],
        }],
    );
    let mut nodes = vec![mixed];
    let mut stats = FoldStats::default();
    fold_switches(&mut nodes, &mut stats);
    assert_eq!(stats.switch, 1);
    let SNode::Switch { cases, .. } = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(cases.len(), 2);
    assert!(
        cases[1].tests.is_empty(),
        "the foreign switch is the default"
    );
    assert!(matches!(cases[1].body[0], SNode::Switch { .. }));
}

#[test]
fn switch_chain_bail_pins() {
    // The case body must not hold an unlabeled (loop) break.
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![SNode::Break { label: None }],
        vec![],
    );
    assert!(match_switch_chain(&bad).is_none());
    // … even nested inside an if/labeled/try in the arm…
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![SNode::Labeled {
            label: "l".to_string(),
            body: vec![SNode::Break { label: None }],
        }],
        vec![],
    );
    assert!(match_switch_chain(&bad).is_none());
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![try_node(
            vec![],
            vec![catch("e", vec![SNode::Break { label: None }])],
        )],
        vec![],
    );
    assert!(match_switch_chain(&bad).is_none());
    // … while a nested loop intercepts its own breaks.
    let ok = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![SNode::While {
            label: None,
            cond: None,
            body: vec![SNode::Break { label: None }],
        }],
        vec![],
    );
    assert!(match_switch_chain(&ok).is_some());
    // A nested chain on a DIFFERENT discriminant kills the fold
    // (the extension loop refuses the mismatched if).
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![])],
        vec![if_node(
            cmp(CmpOp::StrictEq, tm("y", 2), num(2.0)),
            vec![run(vec![])],
            vec![],
        )],
    );
    assert!(match_switch_chain(&bad).is_none());
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![])],
        vec![if_node(
            cmp(CmpOp::StrictEq, tm("x", 1), num(2.0)),
            vec![SNode::Break { label: None }],
            vec![],
        )],
    );
    assert!(match_switch_chain(&bad).is_none());
    // Non-if / non-chain nodes are not chains.
    assert!(match_switch_chain(&SNode::Honest("h".to_string())).is_none());
    assert!(match_switch_chain(&if_node(ident("c"), vec![], vec![])).is_none());
    // switch_test: polarity and operand-order variants (strict `===` only;
    // loose `==` is rejected so coercing cascades never mis-fold into `switch`).
    let (d, l, pos) = switch_test(&cmp(CmpOp::StrictEq, tm("x", 1), num(1.0))).unwrap();
    assert!(pos && d == tm("x", 1) && l == num(1.0));
    let (d, l, pos) = switch_test(&cmp(CmpOp::StrictEq, num(1.0), tm("x", 1))).unwrap();
    assert!(pos && d == tm("x", 1) && l == num(1.0));
    let (.., pos) = switch_test(&isfalse(cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)))).unwrap();
    assert!(!pos);
    let (.., pos) = switch_test(&isfalse(isfalse(cmp(
        CmpOp::StrictEq,
        tm("x", 1),
        num(1.0),
    ))))
    .unwrap();
    assert!(pos);
    assert!(switch_test(&cmp(CmpOp::Eq, tm("x", 1), num(1.0))).is_none());
    assert!(switch_test(&cmp(CmpOp::NotEq, tm("x", 1), num(1.0))).is_none());
    assert!(switch_test(&cmp(CmpOp::StrictEq, num(1.0), num(2.0))).is_none());
    assert!(switch_test(&cmp(CmpOp::StrictEq, tm("x", 1), tm("y", 2))).is_none());
    assert!(switch_test(&ident("c")).is_none());
    // A negative-polarity head swaps the case/continuation arms.
    let swapped = if_node(
        isfalse(cmp(CmpOp::StrictEq, tm("x", 1), num(1.0))),
        vec![run(vec![expr_stmt(call0(ident("cont")))])],
        vec![run(vec![expr_stmt(call0(ident("case")))])],
    );
    let (.., cases) = match_switch_chain(&swapped).expect("polarity-swapped chain");
    assert_eq!(cases.len(), 2, "case + default: {cases:?}");
    // arm_has_loop_break: the remaining direct arms.
    assert!(arm_has_loop_break(&[SNode::Break { label: None }]));
    assert!(!arm_has_loop_break(&[SNode::Break {
        label: Some("l".to_string()),
    }]));
    assert!(arm_has_loop_break(&[if_node(
        ident("c"),
        vec![],
        vec![SNode::Break { label: None }],
    )]));
    assert!(!arm_has_loop_break(&[SNode::Switch {
        disc: ident("d"),
        cases: vec![SwitchCase {
            tests: vec![],
            body: vec![SNode::Break { label: None }],
        }],
    }]));
    assert!(!arm_has_loop_break(&[SNode::Continue { label: None }]));
    assert!(!arm_has_loop_break(&[SNode::Honest("h".to_string())]));
    assert!(!arm_has_loop_break(&[run(vec![])]));
}

// ── d-P8: the finally-idiom family ─────────────────────────────

/// The finally-body template shared by the dispatch's run arm and
/// every inlined copy. Rich enough to walk every canon arm.
fn finally_template() -> Vec<Leaf> {
    vec![
        decl("f1", 70, call0(ident("notify"))),
        phi_decl("f2", 71),
        phi_assign("f3", ident("w")),
        Leaf::Raw(Stmt::StoreProp {
            object: ident("o"),
            name: "p".to_string(),
            dot_legal: true,
            value: tm("f1", 70),
            own: false,
        }),
        Leaf::Raw(Stmt::StoreIndex {
            object: ident("o"),
            index: num(1.0),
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
            define: true,
        }),
        Leaf::Raw(Stmt::StoreSuper {
            name: None,
            key: Some(ident("k")),
            value: ident("v"),
        }),
        Leaf::Raw(Stmt::LexStore {
            level: 0,
            slot: 0,
            own: true,
            name: "lx".to_string(),
            value: ident("v"),
        }),
        Leaf::Raw(Stmt::GlobalStore {
            name: "g".to_string(),
            value: ident("v"),
            tolerant: false,
            lexical_record: false,
            is_const: false,
        }),
        Leaf::Raw(Stmt::ModuleStore {
            index: 0,
            name: "m0".to_string(),
            value: ident("v"),
        }),
        Leaf::Raw(Stmt::CatchBind {
            name: "cb".to_string(),
        }),
        elided("ThrowIfTypeError"),
        Leaf::Destructure {
            obj: ident("o"),
            keys: vec![("k".to_string(), "dt".to_string())],
            rest: "dr".to_string(),
        },
        Leaf::Decl {
            name: "ld".to_string(),
            mutable: true,
            value: Some(ident("v")),
        },
        Leaf::Assign {
            target: "la".to_string(),
            value: ident("v"),
        },
    ]
}

/// The dispatch-shaped catch body: bookkeeping, the phi-dispatch
/// switch (`case undefined:` runs the finally body; default is pure
/// bookkeeping), then the rethrow-unless-hole conditional.
fn dispatch_body() -> Vec<SNode> {
    vec![
        run(vec![phi_decl("pd", 60), phi_assign("x", tm("e", 61))]),
        SNode::Switch {
            disc: tm("d", 62),
            cases: vec![
                SwitchCase {
                    tests: vec![undef()],
                    body: vec![
                        run(finally_template()),
                        run(vec![phi_assign("pz", ident("w"))]),
                        SNode::Break { label: None },
                    ],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![
                        run(vec![phi_assign("pz2", ident("z"))]),
                        SNode::Break { label: None },
                    ],
                },
            ],
        },
        if_node(
            cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])],
            vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        ),
    ]
}

/// The protected construct: every region kind nesting an inlined
/// finally copy before its exits. All regions fall through after
/// stripping, so the fold also consumes the normal-completion copy
/// in the tail.
fn protected_body() -> Vec<SNode> {
    let copy = || run(finally_template());
    let ret = || run(vec![Leaf::Raw(Stmt::Return(Some(ident("retv"))))]);
    vec![
        SNode::While {
            label: Some("wl".to_string()),
            cond: Some(ident("wc")),
            body: vec![copy(), ret()],
        },
        SNode::Labeled {
            label: "lbl".to_string(),
            body: vec![
                copy(),
                SNode::Break {
                    label: Some("outer".to_string()),
                },
            ],
        },
        SNode::DoWhile {
            label: None,
            body: vec![
                run(vec![expr_stmt(ident("x"))]),
                SNode::Break { label: None },
            ],
            cond: ident("dc"),
        },
        SNode::Switch {
            disc: ident("sd"),
            cases: vec![SwitchCase {
                tests: vec![num(1.0)],
                body: vec![copy(), ret()],
            }],
        },
        SNode::ForOf {
            is_await: false,
            binding: "k".to_string(),
            iter: ident("it"),
            body: vec![copy(), ret()],
        },
        SNode::ForIn {
            binding: "k".to_string(),
            obj: ident("ob"),
            body: vec![copy(), ret()],
        },
        SNode::Try {
            body: vec![copy(), ret()],
            catches: vec![
                catch("e2", vec![copy(), ret()]),
                catch("e3", vec![run(vec![expr_stmt(ident("ok"))])]),
            ],
            note: None,
            finally: Some(vec![
                copy(),
                SNode::Break {
                    label: Some("outer".to_string()),
                },
            ]),
        },
    ]
}

/// The full idiom site: the handler-protecting outer try, the
/// normal-completion copy, and a post-copy tail mixing a leaf run
/// and a control-flow node.
fn finally_site() -> Vec<SNode> {
    vec![
        SNode::Try {
            body: protected_body(),
            catches: vec![catch("e", dispatch_body())],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(finally_template()),
        run(vec![expr_stmt(ident("mid"))]),
        if_node(
            ident("tailc"),
            vec![run(vec![expr_stmt(ident("tc"))])],
            vec![],
        ),
        run(vec![expr_stmt(ident("tailend"))]),
    ]
}

/// The dispatch's finally body as tokens (for expectations).
fn finally_template_tokens() -> Vec<FTok> {
    finally_template().into_iter().map(FTok::Leaf).collect()
}

#[test]
fn finally_fold_non_unwrap_construct_with_tail_consumption() {
    let mut nodes = finally_site();
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.finally_fold, 1);
    // [hoisted phi decls, honesty note, try{…}finally{F}, tail…]
    assert_eq!(nodes[0], run(vec![phi_decl("pd", 60)]));
    assert!(matches!(&nodes[1], SNode::Honest(_)));
    let SNode::Try {
        body,
        catches,
        finally: Some(fin),
        ..
    } = &nodes[2]
    else {
        panic!("expected the folded try/finally: {nodes:?}")
    };
    assert!(catches.is_empty());
    assert_eq!(fin, &ft_regroup(finally_template_tokens()));
    // The inlined copies are gone from every region.
    let SNode::While { body: wbody, .. } = &body[0] else {
        unreachable!()
    };
    assert_eq!(
        wbody.as_slice(),
        [run(vec![Leaf::Raw(Stmt::Return(Some(ident("retv"))))])]
    );
    // The tail survived past the consumed normal-completion copy.
    assert_eq!(nodes[3], run(vec![expr_stmt(ident("mid"))]));
    assert!(matches!(&nodes[4], SNode::If { .. }));
    assert_eq!(nodes[5], run(vec![expr_stmt(ident("tailend"))]));
    assert_eq!(nodes.len(), 6);
}

#[test]
fn ft_extract_dispatch_bail_pins() {
    let ok = dispatch_body();
    let idiom = ft_extract_dispatch(&ok, "e").expect("the corpus dispatch");
    assert_eq!(idiom.decls, vec![phi_decl("pd", 60)]);
    assert_eq!(idiom.canon, ft_canon(&idiom.body));
    // Only one dispatch switch may be present.
    let mut bad = ok.clone();
    bad.insert(2, ok[1].clone());
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // Only one rethrow conditional may be present.
    let mut bad = ok.clone();
    bad.push(ok[2].clone());
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // Real handler code (a non-bookkeeping leaf) bails.
    let mut bad = ok.clone();
    bad.insert(0, run(vec![expr_stmt(call0(ident("side_effect")))]));
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // A declare with an effectful initializer is not bookkeeping.
    let mut bad = ok.clone();
    bad.insert(0, run(vec![decl("eff", 65, call0(ident("f")))]));
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The rethrow must FOLLOW the dispatch.
    let mut bad = ok.clone();
    bad.swap(1, 2);
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The dispatch switch must have exactly two cases…
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases.push(SwitchCase {
        tests: vec![num(1.0)],
        body: vec![],
    });
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … one keyed `undefined` …
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[0].tests = vec![num(1.0)];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … and one default.
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[1].tests = vec![num(2.0)];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The default arm must be pure bookkeeping (+ a break).
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[1].body = vec![run(vec![expr_stmt(call0(ident("f")))])];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … while a labeled break there is not bookkeeping.
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[1].body = vec![SNode::Break {
        label: Some("l".to_string()),
    }];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The run arm must contain a non-bookkeeping finally body.
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[0].body = vec![
        run(vec![phi_assign("pz", ident("w"))]),
        SNode::Break { label: None },
    ];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The finally template forbids control transfers.
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[0].body = vec![
        run(vec![
            expr_stmt(ident("x")),
            Leaf::Raw(Stmt::Return(Some(ident("v")))),
        ]),
        SNode::Break { label: None },
    ];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … and nested control-flow nodes.
    let mut bad = ok.clone();
    let SNode::Switch { cases, .. } = &mut bad[1] else {
        unreachable!()
    };
    cases[0].body = vec![
        run(vec![expr_stmt(ident("x"))]),
        if_node(ident("c"), vec![], vec![]),
        SNode::Break { label: None },
    ];
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // The rethrow conditional must be a `hole != X` compare…
    let mut bad = ok.clone();
    bad[2] = if_node(ident("c"), vec![], vec![]);
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … with a hole operand…
    let mut bad = ok.clone();
    bad[2] = if_node(
        cmp(CmpOp::StrictNotEq, tm("x", 63), tm("y", 64)),
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])],
        vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
    );
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … and the guard and rethrow must agree on the temp…
    let mut bad = ok.clone();
    bad[2] = if_node(
        cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("other", 99)))])],
        vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
    );
    assert!(ft_extract_dispatch(&bad, "e").is_none());
    // … which must trace through the copy chain to the binding.
    let mut bad = ok.clone();
    let SNode::Stmts(bk) = &mut bad[0] else {
        unreachable!()
    };
    bk[1] = phi_assign("x", tm("note", 98));
    assert!(ft_extract_dispatch(&bad, "e").is_none());
}

#[test]
fn ft_rethrow_temp_polarities_and_bails() {
    let ret_arm = || vec![run(vec![Leaf::Raw(Stmt::Return(None))])];
    let throw_arm = || vec![run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])];
    // Un-negated: `hole != x` → then throws, else returns.
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &throw_arm(),
            &ret_arm(),
        ),
        Some("x".to_string())
    );
    // Hole on the right, NotEq, bookkeeping tolerated in the arms.
    let mut padded_ret = ret_arm();
    padded_ret.insert(0, run(vec![phi_assign("p", ident("q"))]));
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::NotEq, tm("x", 63), Expr::Lit(Lit::Hole)),
            &throw_arm(),
            &padded_ret,
        ),
        Some("x".to_string())
    );
    // Negated: `!(hole != x)` swaps the arms.
    assert_eq!(
        ft_rethrow_temp(
            &isfalse(cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63))),
            &ret_arm(),
            &throw_arm(),
        ),
        Some("x".to_string())
    );
    // The condition must be a != compare against the hole.
    assert_eq!(ft_rethrow_temp(&ident("c"), &throw_arm(), &ret_arm()), None);
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::Eq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &throw_arm(),
            &ret_arm(),
        ),
        None
    );
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Null), tm("x", 63)),
            &throw_arm(),
            &ret_arm(),
        ),
        None
    );
    // The return arm must contain a bare return…
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &throw_arm(),
            &[run(vec![Leaf::Raw(Stmt::Return(Some(ident("v"))))])],
        ),
        None
    );
    // … and no foreign leaves…
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &throw_arm(),
            &[run(vec![
                expr_stmt(call0(ident("f"))),
                Leaf::Raw(Stmt::Return(None)),
            ])],
        ),
        None
    );
    // … and the throw arm must throw a temp/ident…
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), ident("x")),
            &[run(vec![Leaf::Raw(Stmt::Throw(ident("x")))])],
            &ret_arm(),
        ),
        Some("x".to_string()),
        "idents rethrow fine"
    );
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &[run(vec![Leaf::Raw(Stmt::Throw(num(1.0)))])],
            &ret_arm(),
        ),
        None
    );
    // An arm without a terminal at all bails.
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &[run(vec![expr_stmt(ident("x"))])],
            &ret_arm(),
        ),
        None
    );
}

/// A minimal idiom for driving `ft_strip_exits` directly.
fn test_idiom() -> FinallyIdiom {
    let body = vec![
        FTok::Leaf(decl("f1", 70, ident("v"))),
        FTok::Leaf(phi_assign("f3", ident("w"))),
    ];
    FinallyIdiom {
        canon: ft_canon(&body),
        body,
        decls: vec![],
    }
}

fn strip(nodes: &mut Vec<SNode>, idiom: &FinallyIdiom) -> (Result<(), ()>, usize) {
    let mut labels = Vec::new();
    let mut strips = 0;
    let r = ft_strip_exits(
        nodes,
        idiom,
        FtCtx {
            loops: 0,
            breakables: 0,
        },
        &mut labels,
        &mut strips,
    );
    (r, strips)
}

#[test]
fn ft_strip_exits_exit_kinds_and_mismatch_bails() {
    let idiom = test_idiom();
    let copy = || {
        run(vec![
            decl("f1", 70, ident("v")),
            phi_assign("f3", ident("w")),
        ])
    };
    // An unlabeled break/continue at construct level needs a copy.
    let mut nodes = vec![copy(), SNode::Break { label: None }];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 1);
    assert_eq!(nodes.len(), 1);
    let mut nodes = vec![copy(), SNode::Continue { label: None }];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 1);
    // A copy-free construct is untouched.
    let mut nodes = vec![run(vec![expr_stmt(ident("a"))])];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 0);
    // If arms recurse.
    let mut nodes = vec![if_node(
        ident("c"),
        vec![copy(), run(vec![Leaf::Raw(Stmt::Return(None))])],
        vec![copy(), run(vec![Leaf::Raw(Stmt::Return(None))])],
    )];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 2);
    // An exit without room for its copy.
    let mut nodes = vec![run(vec![Leaf::Raw(Stmt::Return(None))])];
    let (r, _) = strip(&mut nodes, &idiom);
    assert!(r.is_err());
    // An exit whose copy differs.
    let mut nodes = vec![
        run(vec![decl("f1", 70, ident("v"))]),
        run(vec![Leaf::Raw(Stmt::Return(None))]),
    ];
    let (r, _) = strip(&mut nodes, &idiom);
    assert!(r.is_err());
    // The return-value guard: the copy rebinds a name the return
    // reads.
    let mut nodes = vec![
        run(vec![
            decl("f1", 70, ident("v")),
            phi_assign("f3", ident("w")),
        ]),
        run(vec![Leaf::Raw(Stmt::Return(Some(tm("f3", 71))))]),
    ];
    let (r, _) = strip(&mut nodes, &idiom);
    assert!(r.is_err());
    // … but a copy assigning names the value does not read is fine.
    let mut nodes = vec![
        copy(),
        run(vec![Leaf::Raw(Stmt::Return(Some(ident("safe"))))]),
    ];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 1);
    // Loop-intercepted exits need no copy.
    let mut nodes = vec![SNode::While {
        label: None,
        cond: None,
        body: vec![
            run(vec![expr_stmt(ident("x"))]),
            SNode::Break { label: None },
            SNode::Continue { label: None },
        ],
    }];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 0);
    // A labeled exit naming an enclosing (pushed) label needs none.
    let mut nodes = vec![SNode::While {
        label: Some("wl".to_string()),
        cond: None,
        body: vec![
            run(vec![expr_stmt(ident("x"))]),
            SNode::Continue {
                label: Some("wl".to_string()),
            },
        ],
    }];
    let (r, strips) = strip(&mut nodes, &idiom);
    assert!(r.is_ok() && strips == 0);
}

#[test]
fn ft_fold_at_bail_pins() {
    // A catch body that is not the dispatch shape.
    let nodes = vec![SNode::Try {
        body: vec![],
        catches: vec![catch("e", vec![run(vec![expr_stmt(ident("x"))])])],
        note: Some("protected body (finally idiom)".to_string()),
        finally: None,
    }];
    assert!(ft_fold_at(&nodes, 0).is_none());
    // An exit in the protected construct without its copy.
    let nodes = vec![SNode::Try {
        body: vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
        catches: vec![catch("e", dispatch_body())],
        note: Some("protected body (finally idiom)".to_string()),
        finally: None,
    }];
    assert!(ft_fold_at(&nodes, 0).is_none());
    // A fall-through construct whose tail lacks the copy.
    let mut nodes = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(ident("a"))])],
        catches: vec![catch("e", dispatch_body())],
        note: Some("protected body (finally idiom)".to_string()),
        finally: None,
    }];
    assert!(ft_fold_at(&nodes, 0).is_none());
    // … and with the right tail, the bare construct folds.
    nodes.push(run(finally_template()));
    let out = ft_fold_at(&nodes, 0).expect("tail copy consumed");
    assert!(matches!(&out[1], SNode::Honest(_)));
    let SNode::Try {
        finally: Some(fin), ..
    } = &out[2]
    else {
        unreachable!()
    };
    assert_eq!(fin.len(), 1, "the template regroups to one run");
    // A copy differing in the tail position bails.
    let mut nodes = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(ident("a"))])],
        catches: vec![catch("e", dispatch_body())],
        note: Some("protected body (finally idiom)".to_string()),
        finally: None,
    }];
    nodes.push(run(vec![decl("f1", 70, ident("DIFFERENT"))]));
    assert!(ft_fold_at(&nodes, 0).is_none());
    // The unwrap form (sole inner try/catch) also folds; the inner
    // catch falls through, so the tail copy is consumed too.
    let inner = try_node(
        vec![
            run(finally_template()),
            run(vec![Leaf::Raw(Stmt::Return(None))]),
        ],
        vec![catch("ie", vec![run(vec![expr_stmt(ident("h"))])])],
    );
    let nodes = vec![
        SNode::Try {
            body: vec![inner],
            catches: vec![catch("e", dispatch_body())],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(finally_template()),
    ];
    let out = ft_fold_at(&nodes, 0).expect("the unwrap construct");
    let SNode::Try {
        catches,
        finally: Some(_),
        ..
    } = &out[2]
    else {
        unreachable!()
    };
    assert_eq!(catches.len(), 1, "the inner catch survives the unwrap");
    // The idiom note is required (the driver pre-filter).
    let mut nodes = vec![SNode::Try {
        body: vec![],
        catches: vec![catch("e", dispatch_body())],
        note: Some("some other note".to_string()),
        finally: None,
    }];
    let mut stats = FoldStats::default();
    fold_finally(&mut nodes, &mut stats);
    assert_eq!(stats.finally_fold, 0);
    // … and a `finally: Some` try is never re-folded.
    let mut nodes = vec![SNode::Try {
        body: vec![],
        catches: vec![catch("e", dispatch_body())],
        note: Some("protected body (finally idiom)".to_string()),
        finally: Some(vec![]),
    }];
    let mut stats = FoldStats::default();
    fold_finally(&mut nodes, &mut stats);
    assert_eq!(stats.finally_fold, 0);

    // Block-scoped declaration in stripped normal copy referenced in retained
    // suffix after `try/finally` MUST bail (#147).
    let mut normal_copy_with_use = finally_template();
    normal_copy_with_use.push(Leaf::Raw(Stmt::Return(Some(tm("f1", 70)))));
    let leaking_nodes = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("work")))])],
            catches: vec![catch("e", dispatch_body())],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(normal_copy_with_use),
    ];
    assert!(
        ft_fold_at(&leaking_nodes, 0).is_none(),
        "ft_fold_at must bail when stripped normal copy's block-scoped declaration is referenced after try/finally (#147)"
    );
}

#[test]
fn dissolve_rethrow_trys_variants() {
    // The bare-rethrow wrapper dissolves loudly (Honest + body).
    let mut nodes = vec![try_node(
        vec![run(vec![expr_stmt(ident("protected"))])],
        vec![catch(
            "e",
            vec![run(vec![
                Leaf::Raw(Stmt::Throw(tm("e", 60))),
                Leaf::Raw(Stmt::Unreachable),
            ])],
        )],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    assert_eq!(
        nodes,
        vec![
            SNode::Honest("rethrow-only try/catch dissolved (semantic no-op)".to_string()),
            run(vec![expr_stmt(ident("protected"))]),
        ]
    );
    // An empty try body stays; so does a catch doing anything else.
    let mut nodes = vec![try_node(
        vec![],
        vec![catch(
            "e",
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("e", 60)))])],
        )],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    assert_eq!(nodes.len(), 1);
    let mut nodes = vec![try_node(
        vec![run(vec![expr_stmt(ident("protected"))])],
        vec![catch(
            "e",
            vec![run(vec![
                Leaf::Raw(Stmt::Throw(tm("e", 60))),
                expr_stmt(ident("extra")),
            ])],
        )],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    assert!(matches!(&nodes[0], SNode::Try { .. }));
    // A catch throwing a DIFFERENT temp is not a bare rethrow.
    let mut nodes = vec![try_node(
        vec![run(vec![expr_stmt(ident("protected"))])],
        vec![catch(
            "e",
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("other", 99)))])],
        )],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    assert!(matches!(&nodes[0], SNode::Try { .. }));
    // A non-run catch body stays.
    let mut nodes = vec![try_node(
        vec![run(vec![expr_stmt(ident("protected"))])],
        vec![catch("e", vec![SNode::Break { label: None }])],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    assert!(matches!(&nodes[0], SNode::Try { .. }));
    // A bare throw of the binding with NO body…
    let mut nodes = vec![try_node(
        vec![run(vec![expr_stmt(ident("protected"))])],
        vec![CatchClause {
            binding: None,
            type_classes: Vec::new(),
            body: vec![run(vec![Leaf::Raw(Stmt::Throw(ident("e")))])],
        }],
    )];
    dissolve_rethrow_trys(&mut nodes, None);
    // binding None → "" — the thrown ident "e" ≠ "" → kept.
    assert!(matches!(&nodes[0], SNode::Try { .. }));
}

#[test]
fn residual_ft_extract_and_strip_pins() {
    // Copy-chain edges through Declare leaves trace too (Assign
    // leaves are never bookkeeping, so that edge arm is filtered
    // out upstream).
    let mut body = dispatch_body();
    let SNode::Stmts(bk) = &mut body[0] else {
        unreachable!()
    };
    // y ← e via a Declare, x ← y via the phi assign: x traces.
    bk[1] = decl("y", 66, tm("e", 61));
    bk.push(phi_assign("x", tm("y", 66)));
    assert!(ft_extract_dispatch(&body, "e").is_some());
    // … but the guard/rethrow temp must still trace to the binding:
    // with the phi assign gone and no Declare edge, x dangles.
    let mut body = dispatch_body();
    let SNode::Stmts(bk) = &mut body[0] else {
        unreachable!()
    };
    bk.remove(1);
    assert!(ft_extract_dispatch(&body, "e").is_none());
    // A cyclic copy chain still terminates the BFS.
    let mut body = dispatch_body();
    let SNode::Stmts(bk) = &mut body[0] else {
        unreachable!()
    };
    bk[1] = phi_assign("x", tm("y", 97));
    bk.push(phi_assign("y", tm("x", 63)));
    assert!(ft_extract_dispatch(&body, "e").is_none());
    // ft_rethrow_temp: an arm of pure bookkeeping has no terminal.
    assert_eq!(
        ft_rethrow_temp(
            &cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
            &[run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])],
            &[run(vec![phi_assign("p", ident("q"))])],
        ),
        None
    );
    // ft_fold_at's own entry guards (the driver normally
    // pre-filters; the matcher is total on its own).
    let not_try = vec![SNode::Honest("h".to_string())];
    assert!(ft_fold_at(&not_try, 0).is_none());
    let no_note = vec![SNode::Try {
        body: vec![],
        catches: vec![catch("e", dispatch_body())],
        note: None,
        finally: None,
    }];
    assert!(ft_fold_at(&no_note, 0).is_none());
    let two_catches = vec![SNode::Try {
        body: vec![],
        catches: vec![catch("e", dispatch_body()), catch("e2", vec![])],
        note: Some("protected body (finally idiom)".to_string()),
        finally: None,
    }];
    assert!(ft_fold_at(&two_catches, 0).is_none());
    // ft_strip_exits: a DIFFERENT copy at a far-enough exit hits
    // the canon comparison (not the room check).
    let idiom = test_idiom();
    let mut nodes = vec![
        run(vec![
            decl("f1", 70, ident("DIFFERENT")),
            phi_assign("f3", ident("w")),
        ]),
        run(vec![Leaf::Raw(Stmt::Return(None))]),
    ];
    let (r, _) = strip(&mut nodes, &idiom);
    assert!(r.is_err());
}

#[test]
fn last_residual_pins() {
    // The driver pre-run walks stop at a non-run, non-comment
    // sibling.
    let mut nodes = driver_shape();
    nodes.insert(0, SNode::Break { label: None });
    // (the While now sits at index 2; match directly)
    assert!(match_for_await_driver(&nodes, 2).is_some());
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_await_of, 1);
    assert!(matches!(&nodes[0], SNode::Break { .. }), "{nodes:?}");
    // match_switch_chain: a loop break inside the trailing-else
    // (default) arm refuses the fold.
    let bad = if_node(
        cmp(CmpOp::StrictEq, tm("x", 1), num(1.0)),
        vec![run(vec![expr_stmt(call0(ident("a")))])],
        vec![SNode::Break { label: None }],
    );
    assert!(match_switch_chain(&bad).is_none());
}

#[test]
fn try_coalesce_dead_vs_live_entry_phi_decls_and_strict_preservation() {
    // (a) Different DEAD entry `PhiDecl`s (`var v1;` vs `var v2;`) coalesce AND
    //     preserve `var v2;` (plus function-top `var v134;` for orphaned `PhiAssign`)
    //     so strict mode never hits `ReferenceError`:
    let mut dead_entry_nodes = vec![
        SNode::Try {
            body: vec![run(vec![
                phi_assign("v1", ident("x")),
                expr_stmt(call0(ident("step1"))),
            ])],
            catches: vec![catch(
                "e1",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e1".to_string(),
                    }),
                    phi_decl("v1", 85),
                    decl("c1", 86, boolean(true)),
                    phi_assign("v134", tm("c1", 86)),
                    Leaf::Raw(Stmt::Throw(tm("e1", 84))),
                ])],
            )],
            note: None,
            finally: None,
        },
        SNode::Try {
            body: vec![run(vec![
                phi_assign("v2", ident("x")),
                expr_stmt(call0(ident("step2"))),
            ])],
            catches: vec![catch(
                "e2",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e2".to_string(),
                    }),
                    phi_decl("v2", 100),
                    decl("c2", 101, boolean(true)),
                    phi_assign("v134", tm("c2", 101)),
                    Leaf::Raw(Stmt::Throw(tm("e2", 99))),
                ])],
            )],
            note: None,
            finally: None,
        },
    ];
    let mut stats = FoldStats::default();
    fold(&mut dead_entry_nodes, &mut stats);
    let try_cnt = dead_entry_nodes
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .count();
    assert_eq!(
        try_cnt, 1,
        "dead entry PhiDecls must not block Try coalescing: {dead_entry_nodes:?}"
    );
    let mut declared_phis = BTreeSet::new();
    walk_leaves(&dead_entry_nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, .. }) = l {
            declared_phis.insert(name.clone());
        }
    });
    assert!(
        declared_phis.contains("v1") && declared_phis.contains("v2"),
        "discarded catch's PhiDecl(v2) must be preserved on Try coalescing: {declared_phis:?}"
    );
    ensure_all_phi_assign_targets_declared(&mut dead_entry_nodes, &[]);
    declared_phis.clear();
    walk_leaves(&dead_entry_nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, .. }) = l {
            declared_phis.insert(name.clone());
        }
    });
    assert!(
        declared_phis.contains("v1")
            && declared_phis.contains("v2")
            && declared_phis.contains("v134"),
        "function-wide strict guard must also synthesize PhiDecl for orphaned PhiAssign: {declared_phis:?}"
    );

    // (b) Different LIVE entry `PhiDecl`s (`var v1; if (v1) ...` vs `var v2; if (v2) ...`)
    //     are distinct external SSA inputs and MUST NOT coalesce (nor unwrap even under
    //     identical split-region wrapper tags):
    let mk_live_catch = |ename: &str, eid: u32, pname: &str, pid: u32| {
        catch(
            ename,
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: ename.to_string(),
                    }),
                    phi_decl(pname, pid),
                ]),
                if_node(
                    tm(pname, pid),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(tm(ename, eid)))])],
                    vec![run(vec![
                        expr_stmt(call0(ident("cleanup"))),
                        Leaf::Raw(Stmt::Throw(tm(ename, eid))),
                    ])],
                ),
            ],
        )
    };
    let mut live_entry_nodes = vec![
        SNode::Try {
            body: vec![
                run(vec![
                    phi_assign("v1", ident("x")),
                    expr_stmt(call0(ident("step1"))),
                ]),
                SNode::Try {
                    body: vec![run(vec![
                        phi_assign("v3", ident("y")),
                        expr_stmt(call0(ident("inner_step"))),
                    ])],
                    catches: vec![mk_live_catch("e3", 30, "v3", 31)],
                    note: Some("try region 6: wrapper #2".to_string()),
                    finally: None,
                },
            ],
            catches: vec![mk_live_catch("e1", 10, "v1", 11)],
            note: Some("try region 6: wrapper #1".to_string()),
            finally: None,
        },
        SNode::Try {
            body: vec![run(vec![
                phi_assign("v2", ident("x")),
                expr_stmt(call0(ident("step2"))),
            ])],
            catches: vec![mk_live_catch("e2", 20, "v2", 21)],
            note: Some("try region 6: wrapper #3".to_string()),
            finally: None,
        },
    ];
    let mut live_stats = FoldStats::default();
    fold(&mut live_entry_nodes, &mut live_stats);
    let top_trys: Vec<&SNode> = live_entry_nodes
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .collect();
    assert_eq!(
        top_trys.len(),
        2,
        "live entry PhiDecls reading distinct v1 vs v2 must refuse Try coalescing: {live_entry_nodes:?}"
    );
    let SNode::Try {
        body: first_body, ..
    } = top_trys[0]
    else {
        unreachable!()
    };
    assert!(
        first_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "same_split_reg must never bypass catch canonical equivalence: {first_body:?}"
    );
}

#[test]
fn nested_user_rethrowing_try_catch_is_preserved_not_collapsed() {
    // Part A (#147): `try { try { a(); } catch (e1) { log(e1); throw e1; } b(); }
    //                  catch (e2) { log(e2); throw e2; }`
    // Both catches rethrow (`Stmt::Throw`) and have no same-region split-wrapper tags,
    // so collapsing would execute `log` once instead of twice!
    let mk_rethrow_catch = |ename: &str, eid: u32| {
        catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                expr_stmt(call1(ident("log"), tm(ename, eid))),
                Leaf::Raw(Stmt::Throw(tm(ename, eid))),
            ])],
        )
    };
    let mut user_nested = vec![SNode::Try {
        body: vec![
            SNode::Try {
                body: vec![run(vec![expr_stmt(call0(ident("a")))])],
                catches: vec![mk_rethrow_catch("e1", 10)],
                note: None,
                finally: None,
            },
            run(vec![expr_stmt(call0(ident("b")))]),
        ],
        catches: vec![mk_rethrow_catch("e2", 20)],
        note: None,
        finally: None,
    }];
    let mut stats = FoldStats::default();
    fold(&mut user_nested, &mut stats);
    let SNode::Try {
        body: outer_body, ..
    } = &user_nested[0]
    else {
        panic!("expected outer Try: {user_nested:?}");
    };
    assert!(
        outer_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "nested user rethrowing try/catch MUST NOT collapse: {user_nested:?}"
    );

    // Contrast: when both `Try`s are Stage-B split wrappers of the SAME bytecode
    // `TryRegion`, unwrapping IS sound and succeeds.
    let mut split_wrappers = vec![SNode::Try {
        body: vec![
            SNode::Try {
                body: vec![run(vec![expr_stmt(call0(ident("a")))])],
                catches: vec![mk_rethrow_catch("e1", 10)],
                note: Some("try region 3: wrapper #2".to_string()),
                finally: None,
            },
            run(vec![expr_stmt(call0(ident("b")))]),
        ],
        catches: vec![mk_rethrow_catch("e2", 20)],
        note: Some("try region 3: wrapper #1".to_string()),
        finally: None,
    }];
    fold(&mut split_wrappers, &mut FoldStats::default());
    let SNode::Try {
        body: unwrapped_body,
        ..
    } = &split_wrappers[0]
    else {
        panic!("expected outer Try: {split_wrappers:?}");
    };
    assert!(
        !unwrapped_body
            .iter()
            .any(|n| matches!(n, SNode::Try { .. })),
        "same-region split wrappers with identical catch must unwrap: {split_wrappers:?}"
    );

    // Part B (#147): sub-Try inside an inner fallthrough-catch Try must NOT hoist
    // out to outer Try unless sub-Try is a tagged split wrapper of outer's TryRegion.
    let mut sub_inside_fallthrough = vec![SNode::Try {
        body: vec![SNode::Try {
            body: vec![
                run(vec![expr_stmt(call0(ident("pre")))]),
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("sub")))])],
                    catches: vec![mk_rethrow_catch("e_sub", 30)],
                    note: None,
                    finally: None,
                },
            ],
            catches: vec![catch(
                "e_mid",
                vec![run(vec![expr_stmt(call1(
                    ident("swallow"),
                    tm("e_mid", 25),
                ))])],
            )],
            note: None,
            finally: None,
        }],
        catches: vec![mk_rethrow_catch("e_out", 40)],
        note: None,
        finally: None,
    }];
    fold(&mut sub_inside_fallthrough, &mut FoldStats::default());
    let SNode::Try { body: out_b, .. } = &sub_inside_fallthrough[0] else {
        panic!("expected outer Try");
    };
    assert_eq!(
        out_b
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        1,
        "rethrowing sub_try must stay inside inner fallthrough-catch Try: {sub_inside_fallthrough:?}"
    );

    // Adjacent split-region `Try`s with side-effecting fallthrough catches (#147)
    // must NOT coalesce (non-abrupt merging is restricted to pure phi-join catches).
    let mk_fallthrough_log_catch = |ename: &str, eid: u32| {
        catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                expr_stmt(call1(ident("log"), tm(ename, eid))),
            ])],
        )
    };
    let mut side_effect_fallthrough = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("s1")))])],
            catches: vec![mk_fallthrough_log_catch("e1", 10)],
            note: Some("try region 4: wrapper #1".to_string()),
            finally: None,
        },
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("s2")))])],
            catches: vec![mk_fallthrough_log_catch("e2", 20)],
            note: Some("try region 4: wrapper #2".to_string()),
            finally: None,
        },
    ];
    fold(&mut side_effect_fallthrough, &mut FoldStats::default());
    assert_eq!(
        side_effect_fallthrough
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "side-effecting fallthrough catches must not merge even with same split region: {side_effect_fallthrough:?}"
    );
}

#[test]
fn reconcile_ys_return_cleanups_ordered_scopes_partial_sibling_and_orphan_floor() {
    let mk_iter_close = |it_name: &str, it_vid: u32| -> SNode {
        SNode::Block(vec![
            run(vec![decl("ret_m", 70, prop(tm(it_name, it_vid), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("ret_m", 70), undef()),
                vec![run(vec![
                    decl(
                        "ret_res",
                        71,
                        Expr::Call {
                            callee: bx(tm("ret_m", 70)),
                            this: Some(bx(tm(it_name, it_vid))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("ret_res", 71),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
        ])
    };
    let mk_ys_stmt = |del: &str| -> SNode {
        run(vec![expr_stmt(Expr::YieldStar {
            value: bx(ident(del)),
        })])
    };
    let fin_node = || run(vec![expr_stmt(call0(ident("fin_cleanup")))]);

    // Case 1 (#147): `try { for (const x of xs) { yield* inner; } } finally { fin_cleanup(); }`
    // absorbs `[IteratorClose(it_xs); fin_cleanup()]` strictly innermost-first with zero wrappers!
    let mut meta1 = CoroFoldMeta::default();
    let for_of_marker1 = meta1.register_for_of(None, ["it_xs".to_string()].into_iter().collect());
    let marker1 = meta1.register_ys_cleanup(vec![mk_iter_close("it_xs", 15), fin_node()]);
    let mut nodes1 = vec![SNode::Try {
        body: vec![SNode::ForOf {
            is_await: false,
            binding: "x".to_string(),
            iter: ident("xs"),
            body: vec![for_of_marker1, marker1, mk_ys_stmt("inner")],
        }],
        catches: Vec::new(),
        note: None,
        finally: Some(vec![fin_node()]),
    }];
    reconcile_ys_return_cleanups(&mut nodes1, &mut meta1);
    assert!(meta1.pending_ys_cleanups.is_empty());
    let mut saw_ret_flag_1 = false;
    let mut saw_honest_1 = false;
    walk_leaves(&nodes1, &mut |l| {
        if leaf_uses_name(l, "__ys_ret$0") || leaf_uses_name(l, "__ys_arm$0") {
            saw_ret_flag_1 = true;
        }
    });
    for n in &nodes1 {
        if matches!(n, SNode::Honest(_)) {
            saw_honest_1 = true;
        }
    }
    assert!(
        !saw_ret_flag_1 && !saw_honest_1,
        "full [IteratorClose(it_xs); fin_cleanup()] must be 100% absorbed by enclosing ForOf + finally: {nodes1:?}"
    );

    // Case 2 (partial absorption, #147): `for (const x of xs) { yield* inner; }` where
    // `<C>` is `[IteratorClose(it_xs); extra_outer()]` absorbs `IteratorClose(it_xs)` against
    // `ForOf` (`__ys_arm$0`) and defers `extra_outer()` to an outer `try/finally` around `ForOf` (`__ys_ret$0`).
    let mut meta2 = CoroFoldMeta::default();
    let for_of_marker2 = meta2.register_for_of(None, ["it_xs".to_string()].into_iter().collect());
    let marker2 = meta2.register_ys_cleanup(vec![
        mk_iter_close("it_xs", 15),
        run(vec![expr_stmt(call0(ident("extra_outer")))]),
    ]);
    let mut nodes2 = vec![SNode::ForOf {
        is_await: false,
        binding: "x".to_string(),
        iter: ident("xs"),
        body: vec![for_of_marker2, marker2, mk_ys_stmt("inner")],
    }];
    reconcile_ys_return_cleanups(&mut nodes2, &mut meta2);
    assert_eq!(
        nodes2.len(),
        2,
        "partial absorption must wrap ForOf in [let __ys_ret$0 = false; try {{ ForOf }} finally {{ if (__ys_ret$0) extra_outer() }}]: {nodes2:?}"
    );
    let SNode::Try {
        body: outer_try_body,
        finally: Some(outer_fin),
        ..
    } = &nodes2[1]
    else {
        panic!("expected deferred outer Try around ForOf: {nodes2:?}");
    };
    assert!(matches!(&outer_try_body[0], SNode::ForOf { .. }));
    let mut outer_fin_calls_extra = false;
    let mut outer_fin_calls_return = false;
    walk_leaves(outer_fin, &mut |l| {
        if leaf_uses_name(l, "extra_outer") {
            outer_fin_calls_extra = true;
        }
        if leaf_uses_name(l, "it_xs") {
            outer_fin_calls_return = true;
        }
    });
    assert!(
        outer_fin_calls_extra && !outer_fin_calls_return,
        "deferred outer finally must run ONLY unabsorbed extra_outer(), not duplicate IteratorClose: {outer_fin:?}"
    );

    // Case 3 (sibling leak regression, #147): `[<marker>; yield* inner; try { other(); } finally { fin_cleanup(); }]`
    // Later sibling's `finally` must NEVER strip `<C>` from an earlier sibling!
    let mut meta3 = CoroFoldMeta::default();
    let marker3 = meta3.register_ys_cleanup(vec![fin_node()]);
    let mut nodes3 = vec![
        marker3,
        mk_ys_stmt("inner"),
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("other")))])],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![fin_node()]),
        },
    ];
    reconcile_ys_return_cleanups(&mut nodes3, &mut meta3);
    let mut saw_ret_floor_3 = false;
    walk_leaves(&nodes3, &mut |l| {
        if leaf_uses_name(l, "__ys_ret$0") {
            saw_ret_floor_3 = true;
        }
    });
    assert!(
        saw_ret_floor_3,
        "later sibling Try/finally must not leak onto earlier sibling yield* cleanup: {nodes3:?}"
    );

    // Case 4 (unattached & orphaned markers, #147): emit accounted `Stmt::Fallback`!
    let mut meta4 = CoroFoldMeta::default();
    let unattached_marker = meta4.register_ys_cleanup(vec![fin_node()]);
    let _orphaned_marker = meta4.register_ys_cleanup(vec![fin_node()]);
    let mut nodes4 = vec![
        unattached_marker,
        run(vec![expr_stmt(call0(ident("not_ys")))]),
    ];
    reconcile_ys_return_cleanups(&mut nodes4, &mut meta4);
    let mut fallback_cnt = 0usize;
    walk_leaves(&nodes4, &mut |l| {
        if matches!(
            l,
            Leaf::Raw(Stmt::Fallback {
                op: "YieldStarReturnCleanup",
                ..
            })
        ) {
            fallback_cnt += 1;
        }
    });
    assert_eq!(
        fallback_cnt, 2,
        "both unattached and orphaned pending cleanups must emit accounted Stmt::Fallback floors: {nodes4:?}"
    );
    let mut saw_not_ys = false;
    walk_leaves(&nodes4, &mut |l| {
        if leaf_uses_name(l, "not_ys") {
            saw_not_ys = true;
        }
    });
    assert!(
        saw_not_ys,
        "unattached marker fallback must never drop adjacent user statements: {nodes4:?}"
    );
}

#[test]
fn intact_try_phi_join_tail_stays_protected_and_block_scoped_const_never_masks_phi_assign() {
    // An intact user `SNode::Try` (`note: None`) with `x = 1; var x; mayThrow(x);` (#147)
    // and `catch (e) { x = 3; }` MUST NOT hoist `mayThrow(x)` outside `Try.body`!
    let mk_phi_join_try = |note: Option<String>| {
        vec![SNode::Try {
            body: vec![run(vec![
                phi_assign("x", num(1.0)),
                phi_decl("x", 50),
                expr_stmt(call1(ident("mayThrow"), tm("x", 50))),
            ])],
            catches: vec![catch(
                "e",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e".to_string(),
                    }),
                    phi_assign("x", num(3.0)),
                ])],
            )],
            note,
            finally: None,
        }]
    };
    let mut intact = mk_phi_join_try(None);
    fold(&mut intact, &mut FoldStats::default());
    assert_eq!(
        intact.len(),
        1,
        "intact user Try must keep mayThrow(x) inside Try.body: {intact:?}"
    );
    let mut split_tagged = mk_phi_join_try(Some("try region 0: wrapper #1".to_string()));
    fold(&mut split_tagged, &mut FoldStats::default());
    assert!(
        split_tagged.len() >= 2,
        "Stage-B tagged split/cut Try must still hoist its post-join tail: {split_tagged:?}"
    );

    // A block-scoped `const v1 = 1` inside a nested `If` branch does NOT cover (#147)
    // a `PhiAssign { target: "v1" }` in an outer/sibling branch; function-top `var v1;`
    // (`Stmt::PhiDecl`) must still be synthesized!
    let mut block_const_vs_phi = vec![if_node(
        ident("c"),
        vec![run(vec![
            decl("v1", 10, num(1.0)),
            expr_stmt(call1(ident("use_inner"), tm("v1", 10))),
        ])],
        vec![run(vec![phi_assign("v1", num(2.0))])],
    )];
    ensure_all_phi_assign_targets_declared(&mut block_const_vs_phi, &[]);
    let has_root_phi_decl = matches!(
        block_const_vs_phi.first(),
        Some(SNode::Stmts(ls))
            if ls.iter().any(|l| matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == "v1"))
    );
    assert!(
        has_root_phi_decl,
        "nested block-scoped const must not suppress function-top PhiDecl synthesis: {block_const_vs_phi:?}"
    );

    // Root-level `SNode::Stmts` AFTER an `If` node IS in function root scope (#147)
    // and must NOT trigger a duplicate root `PhiDecl`!
    let mut root_decl_after_if = vec![
        if_node(
            ident("c"),
            vec![run(vec![phi_assign("v_after", num(1.0))])],
            vec![],
        ),
        run(vec![decl("v_after", 77, num(0.0))]),
    ];
    ensure_all_phi_assign_targets_declared(&mut root_decl_after_if, &[]);
    let phi_decl_cnt = root_decl_after_if
        .iter()
        .filter(|n| match n {
            SNode::Stmts(ls) => ls
                .iter()
                .any(|l| matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == "v_after")),
            _ => false,
        })
        .count();
    assert_eq!(
        phi_decl_cnt, 0,
        "root-level Declare after If already declares v_after at function scope: {root_decl_after_if:?}"
    );
}

#[test]
fn v2_try_continuation_boundary_and_nested_catch_implicit_throw_guards() {
    // 1. `try { try { a(); } catch (e) { return recover(e); } } catch (e) { return recover(e); }` (#147)
    // MUST NOT collapse when `recover(e)` can throw!
    let mk_recover_catch = |ename: &str, eid: u32| {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                Leaf::Raw(Stmt::Return(Some(call1(ident("recover"), tm(ename, eid))))),
            ])],
        )]
    };
    let mut throwing_return_catch = vec![SNode::Try {
        body: vec![SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("a")))])],
            catches: mk_recover_catch("e1", 10),
            note: None,
            finally: None,
        }],
        catches: mk_recover_catch("e2", 20),
        note: None,
        finally: None,
    }];
    fold(&mut throwing_return_catch, &mut FoldStats::default());
    let SNode::Try {
        body: outer_body_1, ..
    } = &throwing_return_catch[0]
    else {
        panic!("expected outer Try: {throwing_return_catch:?}");
    };
    assert!(
        outer_body_1.iter().any(|n| matches!(n, SNode::Try { .. })),
        "nested Try whose catch calls potentially-throwing recover(e) must NOT collapse: {throwing_return_catch:?}"
    );

    // Positive control: `try { try { a(); } catch (e) { return 1; } } catch (e) { return 1; }`
    // (`seq_cannot_throw == true`) DOES unwrap!
    let mk_lit_return_catch = |ename: &str| {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                Leaf::Raw(Stmt::Return(Some(num(1.0)))),
            ])],
        )]
    };
    let mut pure_return_catch = vec![SNode::Try {
        body: vec![SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("a")))])],
            catches: mk_lit_return_catch("e1"),
            note: None,
            finally: None,
        }],
        catches: mk_lit_return_catch("e2"),
        note: None,
        finally: None,
    }];
    fold(&mut pure_return_catch, &mut FoldStats::default());
    let SNode::Try {
        body: outer_body_pure,
        ..
    } = &pure_return_catch[0]
    else {
        panic!("expected outer Try: {pure_return_catch:?}");
    };
    assert!(
        !outer_body_pure
            .iter()
            .any(|n| matches!(n, SNode::Try { .. })),
        "provably non-throwing `return 1;` inner catch may unwrap cleanly: {pure_return_catch:?}"
    );

    // 2. `take_coalesce_child` MUST return `transmits = false` for ALL (#147)
    // `SNode::Try` slots:
    // (a) `try { try { a(); } catch (e) { log(); throw x; } try { b(); } catch (e) { log(); } } catch (e) { return 1; } throw x;`
    // MUST NOT borrow `throw x;` across the outer `catch`!
    let mut across_outer_catch = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("a")))])],
                    catches: vec![catch(
                        "e1",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e1".to_string(),
                            }),
                            expr_stmt(call0(ident("log"))),
                            Leaf::Raw(Stmt::Throw(ident("x"))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("b")))])],
                    catches: vec![catch(
                        "e2",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e2".to_string(),
                            }),
                            expr_stmt(call0(ident("log"))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
            ],
            catches: mk_lit_return_catch("e_outer"),
            note: None,
            finally: None,
        },
        run(vec![Leaf::Raw(Stmt::Throw(ident("x")))]),
    ];
    coalesce_split_trys_tree(&mut across_outer_catch);
    let SNode::Try {
        body: inner_seq_a, ..
    } = &across_outer_catch[0]
    else {
        panic!("expected outer Try: {across_outer_catch:?}");
    };
    let inner_trys_a = inner_seq_a
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .count();
    assert_eq!(
        inner_trys_a, 2,
        "can_merge_tail must NEVER borrow `throw x;` across an outer catch boundary: {across_outer_catch:?}"
    );

    // (b) `try { X(); } finally { try { p(); } catch (e) { q(); return 1; } try { r(); } catch (e) { q(); } } return 1;`
    // MUST NOT borrow `return 1;` into `finally`!
    let mut across_finally = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("X")))])],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("p")))])],
                    catches: vec![catch(
                        "e1",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e1".to_string(),
                            }),
                            expr_stmt(call0(ident("q"))),
                            Leaf::Raw(Stmt::Return(Some(num(1.0)))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("r")))])],
                    catches: vec![catch(
                        "e2",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e2".to_string(),
                            }),
                            expr_stmt(call0(ident("q"))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
            ]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(num(1.0))))]),
    ];
    coalesce_split_trys_tree(&mut across_finally);
    let SNode::Try {
        finally: Some(fin_seq_b),
        ..
    } = &across_finally[0]
    else {
        panic!("expected Try with finally: {across_finally:?}");
    };
    let fin_trys_b = fin_seq_b
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .count();
    assert_eq!(
        fin_trys_b, 2,
        "can_merge_tail must NEVER borrow `return 1;` across a finally boundary: {across_finally:?}"
    );

    // 3. Read-before-write phi alpha-renaming guards (#147):
    // (a) Read-before-write entry `PhiDecl` (`var v1; v1 = v1 + 1; throw e;` vs `var v2; v2 = v2 + 1; throw e;`)
    // MUST NOT be alpha-renamed as locally bound!
    let mk_rbw_catch = |ename: &str, eid: u32, pname: &str, pid: u32| {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                phi_decl(pname, pid),
                phi_assign(
                    pname,
                    Expr::Binary {
                        op: erek_ir::op::BinOp::Add,
                        left: bx(tm(pname, pid)),
                        right: bx(num(1.0)),
                    },
                ),
                Leaf::Raw(Stmt::Throw(tm(ename, eid))),
            ])],
        )]
    };
    assert_ne!(
        canon_catches_deep(&mk_rbw_catch("e1", 10, "v1", 81)),
        canon_catches_deep(&mk_rbw_catch("e2", 20, "v2", 82)),
        "read-before-write entry PhiDecls v1 vs v2 must remain free external inputs"
    );

    // (b) Live-out differing written `PhiDecl`s (`var v1; v1 = 1; throw e1;` vs `var v2; v2 = 1; throw e2;`)
    // followed by `use(v2)` outside the `Try`s MUST NOT coalesce and drop `v2 = 1`!
    let mk_write_catch = |ename: &str, eid: u32, pname: &str, pid: u32| {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                phi_decl(pname, pid),
                phi_assign(pname, num(1.0)),
                Leaf::Raw(Stmt::Throw(tm(ename, eid))),
            ])],
        )]
    };
    let mut live_out_diff_phis = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("step1")))])],
            catches: mk_write_catch("e1", 10, "v1", 81),
            note: None,
            finally: None,
        },
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("step2")))])],
            catches: mk_write_catch("e2", 20, "v2", 82),
            note: None,
            finally: None,
        },
        run(vec![expr_stmt(call1(ident("observe"), tm("v2", 82)))]),
    ];
    coalesce_split_trys_tree(&mut live_out_diff_phis);
    let surviving_trys = live_out_diff_phis
        .iter()
        .filter(|n| matches!(n, SNode::Try { .. }))
        .count();
    assert_eq!(
        surviving_trys, 2,
        "catches writing different live-out PhiDecls v1 vs v2 must not coalesce: {live_out_diff_phis:?}"
    );
}

#[test]
fn v2_return_yield_star_flag_clear_per_loop_for_of_and_outer_suffix_stripping() {
    let mk_iter_close = |it_name: &str, it_id: u32, m_name: &str, m_id: u32| -> SNode {
        SNode::Block(vec![
            run(vec![decl(m_name, m_id, prop(tm(it_name, it_id), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm(m_name, m_id), undef()),
                vec![run(vec![
                    decl(
                        "ret_res",
                        m_id + 100,
                        Expr::Call {
                            callee: bx(tm(m_name, m_id)),
                            this: Some(bx(tm(it_name, it_id))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("ret_res", m_id + 100),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
        ])
    };
    let fin_call = |name: &str| run(vec![expr_stmt(call0(ident(name)))]);

    // 1. `return yield* inner;` with unabsorbed `.return()` cleanup MUST assign (#147)
    // `__ys_val$0 = yield* inner;` and clear `__ys_ret$0 = false;` INSIDE `try`, then emit
    // `return __ys_val$0;` AFTER `try`!
    let mut meta_ret = CoroFoldMeta::default();
    let marker_ret = meta_ret.register_ys_cleanup(vec![fin_call("on_return_only")]);
    let mut nodes_ret = vec![
        marker_ret,
        run(vec![Leaf::Raw(Stmt::Return(Some(Expr::YieldStar {
            value: bx(ident("inner")),
        })))]),
    ];
    reconcile_ys_return_cleanups(&mut nodes_ret, &mut meta_ret);
    let try_idx = nodes_ret
        .iter()
        .position(|n| matches!(n, SNode::Try { .. }))
        .expect("expected return-cleanup Try wrapper");
    let SNode::Try {
        body: try_body_ret, ..
    } = &nodes_ret[try_idx]
    else {
        unreachable!()
    };
    let mut try_has_return = false;
    let mut try_clears_flag = false;
    walk_leaves(try_body_ret, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::Return(_))) {
            try_has_return = true;
        }
        if matches!(
            l,
            Leaf::Assign { target, value: Expr::Lit(Lit::Bool(false)) } if target == "__ys_ret$0"
        ) {
            try_clears_flag = true;
        }
    });
    assert!(
        !try_has_return && try_clears_flag,
        "Try.body must clear __ys_ret$0 = false before returning: {nodes_ret:?}"
    );
    let post_has_return = nodes_ret[try_idx + 1..].iter().any(|n| match n {
        SNode::Stmts(ls) => ls.iter().any(|l| {
            matches!(
                l,
                Leaf::Raw(Stmt::Return(Some(Expr::Ident(v)))) if v == "__ys_val$0"
            )
        }),
        _ => false,
    });
    assert!(
        post_has_return,
        "`return __ys_val$0;` must execute AFTER the return-cleanup Try/finally: {nodes_ret:?}"
    );

    // 2. Nested `for (const a of xs)` (`it_xs`) wrapping (#147)
    // `for (const b of ys)` (`it_ys`) wrapping `yield* inner` whose `<C>` closes `it_xs`
    // (WITHOUT closing `it_ys` first!): inner `ForOf` scope (`{"it_ys"}`) MUST NOT falsely
    // absorb `IteratorClose(it_xs)` via a function-wide union!
    let mut meta_nested = CoroFoldMeta::default();
    let xs_for_marker =
        meta_nested.register_for_of(None, ["it_xs".to_string()].into_iter().collect());
    let ys_for_marker =
        meta_nested.register_for_of(None, ["it_ys".to_string()].into_iter().collect());
    let ys_cleanup_marker =
        meta_nested.register_ys_cleanup(vec![mk_iter_close("it_xs", 10, "ret_xs", 11)]);
    let mut nodes_nested = vec![SNode::ForOf {
        binding: "a".to_string(),
        is_await: false,
        iter: ident("xs"),
        body: vec![
            xs_for_marker,
            SNode::ForOf {
                binding: "b".to_string(),
                is_await: false,
                iter: ident("ys"),
                body: vec![
                    ys_for_marker,
                    ys_cleanup_marker,
                    run(vec![expr_stmt(Expr::YieldStar {
                        value: bx(ident("inner")),
                    })]),
                ],
            },
        ],
    }];
    reconcile_ys_return_cleanups(&mut nodes_nested, &mut meta_nested);
    // Notice: front stripping stops at `ForOf({"it_ys"})` (`absorbed_scopes == 0`), AND
    // Outer-suffix stripping (#147) checks `rem_toks.len() > suffix_len` so when the
    // ENTIRE `<C>` skipped an intervening `ForOf({"it_ys"})`, it is NOT absorbed across
    // `it_ys` either — `__ys_ret$0` floor wraps it!
    let mut saw_floor_nested = false;
    walk_leaves(&nodes_nested, &mut |l| {
        if leaf_uses_name(l, "__ys_ret$0") {
            saw_floor_nested = true;
        }
    });
    assert!(
        saw_floor_nested,
        "inner ForOf(it_ys) must NOT absorb outer IteratorClose(it_xs): {nodes_nested:?}"
    );

    // 3. `try { yield* inner; } finally { outer_fin(); }` where `<C>` is (#147)
    // `[unmodeled_inner_close(); outer_fin();]`: suffix `outer_fin()` MUST be stripped
    // so `__ys_ret$0` runs ONLY `unmodeled_inner_close()` and `outer_fin()` runs ONCE!
    let mut meta_suffix = CoroFoldMeta::default();
    let suffix_marker = meta_suffix.register_ys_cleanup(vec![
        fin_call("unmodeled_inner_close"),
        fin_call("outer_fin"),
    ]);
    let mut nodes_suffix = vec![SNode::Try {
        body: vec![
            suffix_marker,
            run(vec![expr_stmt(Expr::YieldStar {
                value: bx(ident("inner")),
            })]),
        ],
        catches: Vec::new(),
        note: None,
        finally: Some(vec![fin_call("outer_fin")]),
    }];
    reconcile_ys_return_cleanups(&mut nodes_suffix, &mut meta_suffix);
    let mut outer_fin_count = 0usize;
    let mut unmodeled_count = 0usize;
    walk_leaves(&nodes_suffix, &mut |l| {
        if leaf_uses_name(l, "outer_fin") {
            outer_fin_count += 1;
        }
        if leaf_uses_name(l, "unmodeled_inner_close") {
            unmodeled_count += 1;
        }
    });
    assert_eq!(
        (unmodeled_count, outer_fin_count),
        (1, 1),
        "outer-suffix stripping must keep unmodeled_inner_close once and outer_fin once (zero double-execution; #147): {nodes_suffix:?}"
    );
}

#[test]
fn try_must_define_landingpad_and_post_try_join_vs_read_before_write_soundness() {
    // 1. Positive (`yield-star-from-try` IteratorClose shape):
    //    `exc_assign(lp_phi, v_init)` (`exceptional: true`) executes BEFORE the first
    //    potentially-throwing call in `Try.body`, and BOTH `Try.body` normal exit AND
    //    `catch` normal exit assign `(p_err, p_res, p_fn)` before the post-`Try` join
    //    `var p_err; var p_res; var p_fn; if (undefined != p_err) throw p_err;`.
    //    All 4 `PhiDecl`s are locally bound and MUST alpha-rename identically across copies!
    let mk_iter_close_copy = |lp: (&str, u32),
                              c_res: (&str, u32),
                              e: (&str, u32),
                              p_err: (&str, u32),
                              p_res: (&str, u32),
                              p_fn: (&str, u32)|
     -> Vec<SNode> {
        vec![
            SNode::Try {
                body: vec![run(vec![
                    exc_assign(lp.0, tm("v247", 247)),
                    decl(
                        c_res.0,
                        c_res.1,
                        Expr::Call {
                            callee: bx(prop(ident("ret_fn"), "call")),
                            this: None,
                            args: vec![ident("it_outer")],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    phi_assign(p_err.0, undef()),
                    phi_assign(p_res.0, tm(c_res.0, c_res.1)),
                    phi_assign(p_fn.0, ident("ret_fn")),
                ])],
                catches: vec![catch(
                    e.0,
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: e.0.to_string(),
                        }),
                        phi_decl(lp.0, lp.1),
                        phi_assign(p_err.0, tm(e.0, e.1)),
                        phi_assign(p_res.0, undef()),
                        phi_assign(p_fn.0, tm(lp.0, lp.1)),
                    ])],
                )],
                note: None,
                finally: None,
            },
            run(vec![
                phi_decl(p_err.0, p_err.1),
                phi_decl(p_res.0, p_res.1),
                phi_decl(p_fn.0, p_fn.1),
            ]),
            if_node(
                cmp(CmpOp::NotEq, undef(), tm(p_err.0, p_err.1)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm(p_err.0, p_err.1)))])],
                vec![run(vec![expr_stmt(call1(
                    ident("consume"),
                    tm(p_fn.0, p_fn.1),
                ))])],
            ),
        ]
    };

    let copy_a = mk_iter_close_copy(
        ("v403", 403),
        ("v304", 304),
        ("e$1", 301),
        ("v305", 305),
        ("v308", 308),
        ("v402", 402),
    );
    let copy_b = mk_iter_close_copy(
        ("v405", 405),
        ("v314", 314),
        ("e$2", 311),
        ("v315", 315),
        ("v318", 318),
        ("v412", 412),
    );
    assert_eq!(
        canon_nodes_deep(&copy_a),
        canon_nodes_deep(&copy_b),
        "landingpad exceptional PhiAssign + post-try/catch join PhiDecls must alpha-rename cleanly"
    );

    // 2. Negative (may-throw before phi write soundness, #147):
    //    `try { mightThrow(); x = 1; } catch (e) { var x; use(x); }` — `mightThrow()` can
    //    throw BEFORE `x = 1` runs, so `x` MUST remain in `read_before_write` (NOT alpha-renamed)!
    let mk_throw_before_write = |x: (&str, u32), e: (&str, u32)| -> Vec<SNode> {
        vec![SNode::Try {
            body: vec![run(vec![
                expr_stmt(call0(ident("mightThrow"))),
                exc_assign(x.0, num(1.0)),
                expr_stmt(call0(ident("mightThrowLater"))),
            ])],
            catches: vec![catch(
                e.0,
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: e.0.to_string(),
                    }),
                    phi_decl(x.0, x.1),
                    expr_stmt(call1(ident("use_x"), tm(x.0, x.1))),
                ])],
            )],
            note: None,
            finally: None,
        }]
    };
    let rbw_a = mk_throw_before_write(("x1", 501), ("e1", 601));
    let rbw_b = mk_throw_before_write(("x2", 502), ("e2", 602));
    assert_ne!(
        canon_nodes_deep(&rbw_a),
        canon_nodes_deep(&rbw_b),
        "PhiDecl read in catch when an earlier op in Try.body can throw before x=1 must NOT alpha-rename (#147)"
    );
}

#[test]
fn try_finally_pure_literal_return_tail_coalescing_and_negative_guards() {
    let mk_catch_prefix = |ename: &str, tail: Vec<Leaf>| -> Vec<CatchClause> {
        let mut ls = vec![
            Leaf::Raw(Stmt::CatchBind {
                name: ename.to_string(),
            }),
            Leaf::Assign {
                target: "errorCompletion".to_string(),
                value: boolean(true),
            },
        ];
        ls.extend(tail);
        vec![catch(ename, vec![run(ls)])]
    };

    // 1. Positive (`star-rhs-iter-rtrn-res-value-final` shape):
    //    `try { try { A() } catch (e1) { P; return undefined; } try { B() } catch (e2) { P } } finally { F() } return undefined;`
    //    coalesces `Try_a` + `Try_b` into 1 inner `Try`!
    let mut pos = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix("e1", vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![Leaf::Assign {
                target: "delegationComplete".to_string(),
                value: boolean(true),
            }])]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut pos, true, None);
    let SNode::Try {
        body: pos_outer_body,
        ..
    } = &pos[0]
    else {
        panic!("expected outer Try: {pos:?}");
    };
    assert_eq!(
        pos_outer_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        1,
        "pure `return undefined;` at end of try..finally body must coalesce: {pos:?}"
    );

    // 2. Negative A: `P; sideEffect(); return undefined;` vs `finally { F } sideEffect(); return undefined;`
    //    MUST NOT coalesce (would reorder `sideEffect()` from before `F` to after `F`)!
    let mut neg_side_effect = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix(
                        "e1",
                        vec![
                            expr_stmt(call0(ident("sideEffect"))),
                            Leaf::Raw(Stmt::Return(Some(undef()))),
                        ],
                    ),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident("F")))])]),
        },
        run(vec![
            expr_stmt(call0(ident("sideEffect"))),
            Leaf::Raw(Stmt::Return(Some(undef()))),
        ]),
    ];
    coalesce_split_trys_tree_with_opts(&mut neg_side_effect, true, None);
    let SNode::Try {
        body: neg_se_body, ..
    } = &neg_side_effect[0]
    else {
        unreachable!();
    };
    assert_eq!(
        neg_se_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "sideEffect() before return undefined must NOT cross finally: {neg_side_effect:?}"
    );

    // 3. Negative B: `P; throw err2;` vs `finally { F } throw err2;` MUST NOT coalesce!
    let mut neg_throw = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix("e1", vec![Leaf::Raw(Stmt::Throw(ident("err2")))]),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident("F")))])]),
        },
        run(vec![Leaf::Raw(Stmt::Throw(ident("err2")))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut neg_throw, true, None);
    let SNode::Try {
        body: neg_th_body, ..
    } = &neg_throw[0]
    else {
        unreachable!();
    };
    assert_eq!(
        neg_th_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "`throw err2;` must NOT cross finally: {neg_throw:?}"
    );

    // 4. Negative C: non-literal `return mutVar;` MUST NOT cross `finally { mutVar = 2; }`!
    let mut neg_var_ret = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix(
                        "e1",
                        vec![Leaf::Raw(Stmt::Return(Some(ident("mutVar"))))],
                    ),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![Leaf::Assign {
                target: "mutVar".to_string(),
                value: num(2.0),
            }])]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(ident("mutVar"))))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut neg_var_ret, true, None);
    let SNode::Try {
        body: neg_vr_body, ..
    } = &neg_var_ret[0]
    else {
        unreachable!();
    };
    assert_eq!(
        neg_vr_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "non-literal `return mutVar;` must NOT cross finally: {neg_var_ret:?}"
    );

    // 5. Negative D (#147): `Try`s inside `finally` slot MUST NOT borrow `return undefined;`!
    let mut neg_in_finally = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("X")))])],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix("e1", vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut neg_in_finally, true, None);
    let SNode::Try {
        finally: Some(fin_body),
        ..
    } = &neg_in_finally[0]
    else {
        unreachable!();
    };
    assert_eq!(
        fin_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "Trys inside finally slot must NEVER borrow post-Try return undefined (#147): {neg_in_finally:?}"
    );

    // 6. Negative E: allocating literals (`Lit::Object` / `Lit::Array`) MUST NOT cross `finally`!
    let mut neg_obj_lit = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: mk_catch_prefix(
                        "e1",
                        vec![Leaf::Raw(Stmt::Return(Some(Expr::Lit(Lit::Object(
                            Vec::new(),
                        )))))],
                    ),
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: mk_catch_prefix("e2", vec![]),
                    note: None,
                    finally: None,
                },
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident("F")))])]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(Expr::Lit(Lit::Object(
            Vec::new(),
        )))))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut neg_obj_lit, true, None);
    let SNode::Try {
        body: neg_obj_body, ..
    } = &neg_obj_lit[0]
    else {
        unreachable!();
    };
    assert_eq!(
        neg_obj_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "allocating `return {{}};` must NOT cross finally: {neg_obj_lit:?}"
    );
}

#[test]
fn try_unreachable_outer_catch_and_dowhile_global_getter_must_define_soundness() {
    // 1. Unreachable outer `catch` (`body_throw_dw == None` when inner `try/catch` has a
    //    catch-all handler with 0 throwing ops): outer `catch (e_outer)` MUST NOT intersect
    //    away `(p_err, p_res, p_fn)` written on all normal exits of inner `try/catch`,
    //    while free reads (`free_in_dead_catch`) inside `catch (e_outer)` are still flagged!
    let mk_nested_unreachable_catch = |lp: (&str, u32),
                                       c_res: (&str, u32),
                                       e_in: (&str, u32),
                                       e_out: (&str, u32),
                                       p_err: (&str, u32),
                                       p_res: (&str, u32),
                                       p_fn: (&str, u32)|
     -> Vec<SNode> {
        vec![
            SNode::Try {
                body: vec![SNode::Try {
                    body: vec![run(vec![
                        exc_assign(lp.0, tm("v247", 247)),
                        decl(
                            c_res.0,
                            c_res.1,
                            Expr::Call {
                                callee: bx(prop(tm("v247", 247), "call")),
                                this: None,
                                args: vec![tm("v244", 244)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        phi_assign(p_err.0, undef()),
                        phi_assign(p_res.0, tm(c_res.0, c_res.1)),
                        phi_assign(p_fn.0, tm("v247", 247)),
                    ])],
                    catches: vec![catch(
                        e_in.0,
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: e_in.0.to_string(),
                            }),
                            phi_decl(lp.0, lp.1),
                            phi_assign(p_err.0, tm(e_in.0, e_in.1)),
                            phi_assign(p_res.0, undef()),
                            phi_assign(p_fn.0, tm(lp.0, lp.1)),
                        ])],
                    )],
                    note: None,
                    finally: None,
                }],
                catches: vec![catch(
                    e_out.0,
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: e_out.0.to_string(),
                        }),
                        phi_assign("v_dead_target", undef()),
                    ])],
                )],
                note: None,
                finally: None,
            },
            run(vec![
                phi_decl(p_err.0, p_err.1),
                phi_decl(p_res.0, p_res.1),
                phi_decl(p_fn.0, p_fn.1),
            ]),
            if_node(
                cmp(CmpOp::NotEq, undef(), tm(p_err.0, p_err.1)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm(p_err.0, p_err.1)))])],
                vec![run(vec![expr_stmt(call1(
                    ident("consume"),
                    tm(p_fn.0, p_fn.1),
                ))])],
            ),
        ]
    };

    let nested_a = mk_nested_unreachable_catch(
        ("v403", 403),
        ("v304", 304),
        ("e$1", 301),
        ("e$3", 303),
        ("v305", 305),
        ("v308", 308),
        ("v402", 402),
    );
    let nested_b = mk_nested_unreachable_catch(
        ("v413", 413),
        ("v314", 314),
        ("e$2", 311),
        ("e$4", 313),
        ("v315", 315),
        ("v318", 318),
        ("v412", 412),
    );
    assert_eq!(
        canon_nodes_deep(&nested_a),
        canon_nodes_deep(&nested_b),
        "unreachable outer catch (body_throw_dw == None) must NOT intersect away inner try/catch normal writes"
    );

    // 2. `DoWhile` `break;` before write keeps `x` in `read_before_write` after loop & in `cond`:
    let mk_dowhile_break = |x: (&str, u32)| -> Vec<SNode> {
        vec![
            SNode::DoWhile {
                label: None,
                body: vec![
                    if_node(tm("flag", 1), vec![SNode::Break { label: None }], vec![]),
                    run(vec![phi_assign(x.0, num(1.0))]),
                ],
                cond: tm(x.0, x.1),
            },
            run(vec![
                phi_decl(x.0, x.1),
                expr_stmt(call1(ident("observe"), tm(x.0, x.1))),
            ]),
        ]
    };
    assert_ne!(
        canon_nodes_deep(&mk_dowhile_break(("dx1", 701))),
        canon_nodes_deep(&mk_dowhile_break(("dx2", 702))),
        "DoWhile body that can continue/break before writing dx must keep dx in read_before_write"
    );

    // 3. Assigning to `g` (`Leaf::Assign { target: "g", .. }`) puts `"g"` in `def_written`,
    //    yet reading `Expr::Ident("g")` inside `Try.body` CAN STILL THROW via a `globalThis`
    //    getter before `x = 1`!
    let mk_global_getter_throw = |x: (&str, u32), e: (&str, u32)| -> Vec<SNode> {
        vec![
            run(vec![Leaf::Assign {
                target: "g".to_string(),
                value: num(0.0),
            }]),
            SNode::Try {
                body: vec![run(vec![
                    expr_stmt(ident("g")),
                    exc_assign(x.0, num(1.0)),
                    expr_stmt(call0(ident("laterThrow"))),
                ])],
                catches: vec![catch(
                    e.0,
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: e.0.to_string(),
                        }),
                        phi_decl(x.0, x.1),
                        expr_stmt(call1(ident("use_x"), tm(x.0, x.1))),
                    ])],
                )],
                note: None,
                finally: None,
            },
        ]
    };
    assert_ne!(
        canon_nodes_deep(&mk_global_getter_throw(("gx1", 801), ("ge1", 901))),
        canon_nodes_deep(&mk_global_getter_throw(("gx2", 802), ("ge2", 902))),
        "reading Expr::Ident(\"g\") even after `g = 0` can throw via globalThis getter before gx = 1"
    );
}

#[test]
fn pure_lit_return_2_tok_ssa_and_yield_star_from_try_catch_ident_binding() {
    // 1. 2-token un-inlined SSA literal return (`const v233 = undefined; return v233;`)
    //    coalesces across `try { Try_a; Try_b } finally { F } const v234 = undefined; return v234;`.
    let try_a_2tok = SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step_a")))])],
        catches: vec![catch(
            "e1",
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e1".to_string(),
                }),
                Leaf::Assign {
                    target: "errorCompletion".to_string(),
                    value: boolean(true),
                },
                decl("u_in", 233, undef()),
                Leaf::Raw(Stmt::Return(Some(tm("u_in", 233)))),
            ])],
        )],
        note: None,
        finally: None,
    };
    let try_b_2tok = SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step_b")))])],
        catches: vec![catch(
            "e2",
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e2".to_string(),
                }),
                Leaf::Assign {
                    target: "errorCompletion".to_string(),
                    value: boolean(true),
                },
            ])],
        )],
        note: None,
        finally: None,
    };
    let mut seq_2tok = vec![
        SNode::Try {
            body: vec![try_a_2tok.clone(), try_b_2tok.clone()],
            catches: vec![],
            note: None,
            finally: Some(vec![run(vec![Leaf::Assign {
                target: "delegationComplete".to_string(),
                value: boolean(true),
            }])]),
        },
        run(vec![
            decl("u_out", 234, undef()),
            Leaf::Raw(Stmt::Return(Some(tm("u_out", 234)))),
        ]),
    ];
    coalesce_split_trys_tree_with_opts(&mut seq_2tok, true, None);
    let SNode::Try { body: b_2tok, .. } = &seq_2tok[0] else {
        panic!("expected outer Try");
    };
    assert_eq!(
        b_2tok
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        1,
        "2-token `[const u = undefined; return u;]` must coalesce across PureLiteralReturnAtEnd: {b_2tok:?}"
    );

    // Negative: mismatched temp (`const u = undefined; return other_t;`) must NOT coalesce.
    let mut seq_bad_2tok = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("step_a")))])],
                    catches: vec![catch(
                        "e1",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e1".to_string(),
                            }),
                            Leaf::Assign {
                                target: "errorCompletion".to_string(),
                                value: boolean(true),
                            },
                            decl("u_in", 233, undef()),
                            Leaf::Raw(Stmt::Return(Some(tm("other_t", 999)))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                try_b_2tok,
            ],
            catches: vec![],
            note: None,
            finally: Some(vec![run(vec![Leaf::Assign {
                target: "delegationComplete".to_string(),
                value: boolean(true),
            }])]),
        },
        run(vec![
            decl("u_out", 234, undef()),
            Leaf::Raw(Stmt::Return(Some(tm("other_t", 999)))),
        ]),
    ];
    coalesce_split_trys_tree_with_opts(&mut seq_bad_2tok, true, None);
    let SNode::Try {
        body: b_bad_2tok, ..
    } = &seq_bad_2tok[0]
    else {
        panic!("expected outer Try");
    };
    assert_eq!(
        b_bad_2tok
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "mismatched 2-token return temp must NOT coalesce across try..finally"
    );

    // 2. Exact `yield-star-from-try` nested IteratorClose shape:
    //    Stage-B emits `CatchClause.binding` reads as `Expr::Ident(e_in)`, NOT `Expr::Temp`.
    //    Reading `Expr::Ident(e_in)` inside `catch (e_in)` is a `DeclarativeEnvironmentRecord`
    //    lookup that CANNOT throw, so enclosing `catch (e_mid)` and `catch (e_out)` remain
    //    statically unreachable (`body_throw_dw == None`), preserving post-Try must-define
    //    join `PhiDecl`s (`p_err`, `p_res`, `p_fn`) and landingpad `PhiDecl` (`lp_out`).
    let mk_ys_from_try_cleanup = |lp_in: (&str, u32),
                                  lp_out: (&str, u32),
                                  c_res: (&str, u32),
                                  e_in: &str,
                                  e_mid: &str,
                                  e_out: &str,
                                  p_err: (&str, u32),
                                  p_res: (&str, u32),
                                  p_fn: (&str, u32)|
     -> Vec<SNode> {
        vec![
            SNode::Try {
                body: vec![SNode::Try {
                    body: vec![SNode::Try {
                        body: vec![run(vec![
                            exc_assign(lp_in.0, tm("v247", 247)),
                            exc_assign(lp_out.0, boolean(true)),
                            decl(
                                c_res.0,
                                c_res.1,
                                Expr::Call {
                                    callee: bx(prop(tm("v247", 247), "call")),
                                    this: None,
                                    args: vec![tm("v244", 244)],
                                    kind: CallKind::Dynamic,
                                },
                            ),
                            phi_assign(p_err.0, undef()),
                            phi_assign(p_res.0, tm(c_res.0, c_res.1)),
                            phi_assign(p_fn.0, tm("v247", 247)),
                        ])],
                        catches: vec![catch(
                            e_in,
                            vec![run(vec![
                                phi_decl(lp_in.0, lp_in.1),
                                phi_assign(p_err.0, ident(e_in)),
                                phi_assign(p_res.0, undef()),
                                phi_assign(p_fn.0, tm(lp_in.0, lp_in.1)),
                            ])],
                        )],
                        note: None,
                        finally: None,
                    }],
                    catches: vec![catch(e_mid, vec![run(vec![phi_assign("v371", undef())])])],
                    note: None,
                    finally: None,
                }],
                catches: vec![catch(
                    e_out,
                    vec![
                        run(vec![phi_decl(lp_out.0, lp_out.1)]),
                        if_node(
                            tm(lp_out.0, lp_out.1),
                            vec![run(vec![Leaf::Raw(Stmt::Throw(ident(e_out)))])],
                            vec![run(vec![Leaf::Raw(Stmt::Throw(ident(e_out)))])],
                        ),
                    ],
                )],
                note: None,
                finally: None,
            },
            run(vec![
                phi_decl(p_err.0, p_err.1),
                phi_decl(p_res.0, p_res.1),
                phi_decl(p_fn.0, p_fn.1),
            ]),
            if_node(
                cmp(CmpOp::NotEq, undef(), tm(p_err.0, p_err.1)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm(p_err.0, p_err.1)))])],
                vec![run(vec![expr_stmt(call1(
                    ident("consume"),
                    tm(p_fn.0, p_fn.1),
                ))])],
            ),
        ]
    };

    let ys_a1 = mk_ys_from_try_cleanup(
        ("v403", 403),
        ("v363_a", 363),
        ("v304", 304),
        "e$1",
        "e$3",
        "e$6",
        ("v305", 305),
        ("v308", 308),
        ("v402", 402),
    );
    let ys_a2 = mk_ys_from_try_cleanup(
        ("v405", 405),
        ("v363_b", 463),
        ("v344", 344),
        "e$2",
        "e$4",
        "e$7",
        ("v345", 345),
        ("v348", 348),
        ("v404", 404),
    );
    assert_eq!(
        canon_nodes_deep(&ys_a1),
        canon_nodes_deep(&ys_a2),
        "catch-bound Expr::Ident(e$1) cannot throw and must not pollute enclosing unreachable catches"
    );

    // 3. Lexical scope exit soundness: once `catch (g)` exits, `g` is no longer in
    //    `lexical_locals` and reverts to potentially-throwing global `g`.
    let mk_after_catch_shadow = |x: (&str, u32)| -> Vec<SNode> {
        vec![
            SNode::Try {
                body: vec![run(vec![expr_stmt(call0(ident("firstThrow")))])],
                catches: vec![catch(
                    "g",
                    vec![run(vec![expr_stmt(call1(ident("sink"), ident("g")))])],
                )],
                note: None,
                finally: None,
            },
            SNode::Try {
                body: vec![run(vec![
                    expr_stmt(ident("g")),
                    exc_assign(x.0, num(1.0)),
                    expr_stmt(call0(ident("secondThrow"))),
                ])],
                catches: vec![catch(
                    "e_after",
                    vec![run(vec![
                        phi_decl(x.0, x.1),
                        expr_stmt(call1(ident("use_x"), tm(x.0, x.1))),
                    ])],
                )],
                note: None,
                finally: None,
            },
        ]
    };
    assert_ne!(
        canon_nodes_deep(&mk_after_catch_shadow(("sx1", 911))),
        canon_nodes_deep(&mk_after_catch_shadow(("sx2", 912))),
        "after `catch (g)` exits, `Expr::Ident(\"g\")` must again be treated as potentially throwing"
    );
}

#[test]
fn loose_eq_to_primitive_soundness_in_try_unwrap_and_read_before_write() {
    let mk_nested_eq_catch = |op: CmpOp, lhs: Expr, rhs: Expr| -> Vec<SNode> {
        let mk_c = |ename: &str, eid: u32, l: Expr, r: Expr| {
            vec![catch(
                ename,
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: ename.to_string(),
                    }),
                    Leaf::Raw(Stmt::Return(Some(cmp(
                        op,
                        if matches!(l, Expr::Temp { .. }) {
                            tm(ename, eid)
                        } else {
                            l
                        },
                        r,
                    )))),
                ])],
            )]
        };
        vec![SNode::Try {
            body: vec![SNode::Try {
                body: vec![run(vec![expr_stmt(call0(ident("a")))])],
                catches: mk_c("e1", 101, lhs.clone(), rhs.clone()),
                note: None,
                finally: None,
            }],
            catches: mk_c("e2", 102, lhs, rhs),
            note: None,
            finally: None,
        }]
    };

    // Negative (#147): `e == 0`, `e == ""`, `e == false`, `e != 0` invoke
    // `ToPrimitive(e)` when `e` is an Object, which CAN throw into outer `catch (e2)`!
    for (op, rhs) in [
        (CmpOp::Eq, num(0.0)),
        (CmpOp::Eq, strlit("")),
        (CmpOp::Eq, boolean(false)),
        (CmpOp::NotEq, num(0.0)),
    ] {
        let mut nodes = mk_nested_eq_catch(op, tm("e", 1), rhs);
        normalize_trys_in_seq_with_opts(&mut nodes, true, None);
        let SNode::Try { body, .. } = &nodes[0] else {
            panic!("expected outer Try");
        };
        assert!(
            matches!(body.first(), Some(SNode::Try { .. })),
            "coercive loose equality `{op:?}` against non-nullish literal must NOT unwrap inner try/catch: {nodes:?}"
        );
    }

    // Positive: `e == null`, `e == undefined`, `e === 0`, and `1 == 0` cannot throw!
    for (op, lhs, rhs) in [
        (CmpOp::Eq, tm("e", 1), Expr::Lit(Lit::Null)),
        (CmpOp::Eq, tm("e", 1), undef()),
        (CmpOp::StrictEq, tm("e", 1), num(0.0)),
        (CmpOp::Eq, num(1.0), num(0.0)),
    ] {
        let mut nodes = mk_nested_eq_catch(op, lhs, rhs);
        normalize_trys_in_seq_with_opts(&mut nodes, true, None);
        let SNode::Try { body, .. } = &nodes[0] else {
            panic!("expected outer Try");
        };
        assert!(
            !matches!(body.first(), Some(SNode::Try { .. })),
            "non-throwing `{op:?}` comparison must unwrap redundant inner try/catch: {nodes:?}"
        );
    }

    // `collect_read_before_write_names`: `if (obj == 0)` inside `Try.body` CAN throw before `x = 1`!
    let mk_try_cond = |cond: Expr, x: (&str, u32)| -> Vec<SNode> {
        vec![SNode::Try {
            body: vec![
                if_node(cond, vec![], vec![]),
                run(vec![
                    exc_assign(x.0, num(1.0)),
                    expr_stmt(call0(ident("laterThrow"))),
                ]),
            ],
            catches: vec![catch(
                "e",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e".to_string(),
                    }),
                    phi_decl(x.0, x.1),
                    expr_stmt(call1(ident("observe"), tm(x.0, x.1))),
                ])],
            )],
            note: None,
            finally: None,
        }]
    };
    assert_ne!(
        canon_nodes_deep(&mk_try_cond(
            cmp(CmpOp::Eq, tm("obj", 10), num(0.0)),
            ("lx1", 801)
        )),
        canon_nodes_deep(&mk_try_cond(
            cmp(CmpOp::Eq, tm("obj", 10), num(0.0)),
            ("lx2", 802)
        )),
        "`obj == 0` can throw before `x = 1`, keeping `x` in read_before_write"
    );
    assert_eq!(
        canon_nodes_deep(&mk_try_cond(
            cmp(CmpOp::Eq, tm("obj", 10), Expr::Lit(Lit::Null)),
            ("nx1", 803)
        )),
        canon_nodes_deep(&mk_try_cond(
            cmp(CmpOp::Eq, tm("obj", 10), Expr::Lit(Lit::Null)),
            ("nx2", 804)
        )),
        "`obj == null` cannot throw before `x = 1`"
    );
}

#[test]
fn async_generator_forbids_try_finally_pure_literal_return_and_after_toks_guard() {
    let mk_lit_ret_across_finally = || -> Vec<SNode> {
        vec![
            SNode::Try {
                body: vec![
                    SNode::Try {
                        body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                        catches: vec![catch(
                            "e1",
                            vec![run(vec![
                                Leaf::Raw(Stmt::CatchBind {
                                    name: "e1".to_string(),
                                }),
                                expr_stmt(call0(ident("P"))),
                                Leaf::Raw(Stmt::Return(Some(num(1.0)))),
                            ])],
                        )],
                        note: None,
                        finally: None,
                    },
                    SNode::Try {
                        body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                        catches: vec![catch(
                            "e2",
                            vec![run(vec![
                                Leaf::Raw(Stmt::CatchBind {
                                    name: "e2".to_string(),
                                }),
                                expr_stmt(call0(ident("P"))),
                            ])],
                        )],
                        note: None,
                        finally: None,
                    },
                ],
                catches: Vec::new(),
                note: None,
                finally: Some(vec![run(vec![expr_stmt(call0(ident("F")))])]),
            },
            run(vec![Leaf::Raw(Stmt::Return(Some(num(1.0))))]),
        ]
    };

    // 1. Default `coalesce_split_trys_tree` (`allow_try_finally_lit_return == false`,
    //    `FunctionKind::AsyncGenerator`) MUST NOT coalesce `return 1;` across `finally`!
    let mut async_gen_seq = mk_lit_ret_across_finally();
    coalesce_split_trys_tree(&mut async_gen_seq);
    let SNode::Try { body: ag_body, .. } = &async_gen_seq[0] else {
        panic!("expected outer Try");
    };
    assert_eq!(
        ag_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "AsyncGenerator / default conservative mode must NOT coalesce `return 1;` across finally (#147): {async_gen_seq:?}"
    );

    // Also verify end-to-end via `fold_with_params_and_meta` with default `CoroFoldMeta` (`false`):
    let mut async_gen_pipeline = mk_lit_ret_across_finally();
    let mut fstats = FoldStats::default();
    let mut ag_meta = CoroFoldMeta::default();
    assert!(!ag_meta.allow_try_finally_lit_return);
    fold_with_params_and_meta(&mut async_gen_pipeline, &[], &mut fstats, &mut ag_meta);
    let SNode::Try { body: agp_body, .. } = &async_gen_pipeline[0] else {
        panic!("expected outer Try");
    };
    assert_eq!(
        agp_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "fold_with_params_and_meta with allow_try_finally_lit_return=false must keep 2 inner Trys"
    );

    // Positive control: sync/non-AsyncGenerator (`allow_try_finally_lit_return == true`) coalesces!
    let mut sync_seq = mk_lit_ret_across_finally();
    coalesce_split_trys_tree_with_opts(&mut sync_seq, true, None);
    let SNode::Try {
        body: sync_body, ..
    } = &sync_seq[0]
    else {
        panic!("expected outer Try");
    };
    assert_eq!(
        sync_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        1,
        "non-AsyncGenerator mode must coalesce `return 1;` across finally"
    );

    // 2. Negative (#147): non-empty `after_toks` inside `Try.body` (`const u = undefined;`
    //    sitting inside `Try.body` after `Try_b`, with `return u;` after `finally`) MUST NOT
    //    coalesce even when `allow_try_finally_lit_return == true`!
    let mut split_across_finally = vec![
        SNode::Try {
            body: vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("A")))])],
                    catches: vec![catch(
                        "e1",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e1".to_string(),
                            }),
                            expr_stmt(call0(ident("P"))),
                            decl("u_in", 233, undef()),
                            Leaf::Raw(Stmt::Return(Some(tm("u_in", 233)))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("B")))])],
                    catches: vec![catch(
                        "e2",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e2".to_string(),
                            }),
                            expr_stmt(call0(ident("P"))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                run(vec![decl("u_out", 234, undef())]),
            ],
            catches: Vec::new(),
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident("F")))])]),
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(tm("u_out", 234))))]),
    ];
    coalesce_split_trys_tree_with_opts(&mut split_across_finally, true, None);
    let SNode::Try {
        body: split_body, ..
    } = &split_across_finally[0]
    else {
        panic!("expected outer Try");
    };
    assert_eq!(
        split_body
            .iter()
            .filter(|n| matches!(n, SNode::Try { .. }))
            .count(),
        2,
        "non-empty after_toks inside Try.body must NOT coalesce across finally (#147): {split_across_finally:?}"
    );
}

#[test]
fn strict_iterator_close_validator_and_unmarked_for_of_fail_closed() {
    let iters: BTreeSet<String> = ["it_xs".to_string()].into_iter().collect();

    let valid_close = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl(
                    "res_c",
                    71,
                    Expr::Call {
                        callee: bx(tm("ret_m", 70)),
                        this: Some(bx(tm("it_xs", 15))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_c", 71),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&valid_close, &iters),
        "canonical IteratorClose with nullish check + ThrowIfNotObject(res_c) must pass"
    );

    // 1. `globalThis.audit` getter inside cleanup MUST be rejected!
    let mut bad_global_getter = valid_close.clone();
    bad_global_getter.push(run(vec![expr_stmt(prop(Expr::GlobalThis, "audit"))]));
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_global_getter, &iters),
        "globalThis.audit getter must be rejected by IteratorClose validator (#147)"
    );

    // 2. Coercive `ret_m == 0` inside cleanup MUST be rejected!
    let bad_coercive_eq = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("ret_m", 70), num(0.0)),
            vec![run(vec![
                decl(
                    "res_c",
                    71,
                    Expr::Call {
                        callee: bx(tm("ret_m", 70)),
                        this: Some(bx(tm("it_xs", 15))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_c", 71),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_coercive_eq, &iters),
        "coercive `!= 0` inside IteratorClose must be rejected (#147)"
    );

    // 3. Unbound user identifier `userVar` MUST be rejected!
    let mut bad_ident = valid_close.clone();
    bad_ident.push(run(vec![expr_stmt(ident("userVar"))]));
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_ident, &iters),
        "unbound user identifier inside IteratorClose must be rejected (#147)"
    );

    // 4. Duplicate `it_xs.return()` call (`return_call_count == 2`) MUST be rejected!
    let bad_dup_call = vec![run(vec![
        decl("ret_m", 70, prop(tm("it_xs", 15), "return")),
        expr_stmt(Expr::Call {
            callee: bx(tm("ret_m", 70)),
            this: Some(bx(tm("it_xs", 15))),
            args: vec![],
            kind: CallKind::Dynamic,
        }),
        expr_stmt(Expr::Call {
            callee: bx(tm("ret_m", 70)),
            this: Some(bx(tm("it_xs", 15))),
            args: vec![],
            kind: CallKind::Dynamic,
        }),
    ])];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_dup_call, &iters),
        "duplicate `.return()` calls must be rejected (#147)"
    );

    // 5. `ThrowIfNotObject(wrongTemp)` operand mismatch MUST be rejected!
    let bad_tino = vec![run(vec![
        decl("ret_m", 70, prop(tm("it_xs", 15), "return")),
        decl(
            "res_c",
            71,
            Expr::Call {
                callee: bx(tm("ret_m", 70)),
                this: Some(bx(tm("it_xs", 15))),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        ),
        Leaf::Raw(Stmt::ThrowIfNotObject {
            value: tm("wrong_t", 999),
            loc: None,
        }),
    ])];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_tino, &iters),
        "ThrowIfNotObject on non-result temp must be rejected (#147)"
    );

    // 6. An unmarked `SNode::ForOf` (missing `__erek_for_of_meta:*`) MUST fail closed (#147)
    //    and NOT absorb `IteratorClose(it_xs)`!
    let mut meta_unmarked = CoroFoldMeta::default();
    let _other_loop_marker =
        meta_unmarked.register_for_of(None, ["it_xs".to_string()].into_iter().collect());
    let ys_marker = meta_unmarked.register_ys_cleanup(valid_close);
    let mut unmarked_nodes = vec![SNode::ForOf {
        is_await: false,
        binding: "x".to_string(),
        iter: ident("xs"),
        body: vec![
            ys_marker,
            run(vec![expr_stmt(Expr::YieldStar {
                value: bx(ident("inner")),
            })]),
        ],
    }];
    reconcile_ys_return_cleanups(&mut unmarked_nodes, &mut meta_unmarked);
    let mut saw_deferred_ret_flag = false;
    walk_leaves(&unmarked_nodes, &mut |l| {
        if leaf_uses_name(l, "__ys_ret$0") {
            saw_deferred_ret_flag = true;
        }
    });
    assert!(
        saw_deferred_ret_flag,
        "unmarked ForOf must fail closed and emit deferred __ys_ret$0 wrapper rather than absorbing IteratorClose (#147): {unmarked_nodes:?}"
    );
}

#[test]
fn switch_unlabeled_break_must_define_and_small_bitset_heap_scaling() {
    // 1. `switch (k) { case 0: break; default: x = 1; } var x; observe(x);` (#147)
    //    `case 0: break;` jumps to normal post-switch continuation without writing `x`,
    //    so `x` MUST remain in `read_before_write`!
    let mk_switch_break_before_write = |x: (&str, u32)| -> Vec<SNode> {
        vec![
            SNode::Switch {
                disc: tm("k", 1),
                cases: vec![
                    SwitchCase {
                        tests: vec![num(0.0)],
                        body: vec![SNode::Break { label: None }],
                    },
                    SwitchCase {
                        tests: Vec::new(),
                        body: vec![run(vec![phi_assign(x.0, num(1.0))])],
                    },
                ],
            },
            run(vec![
                phi_decl(x.0, x.1),
                expr_stmt(call1(ident("observe"), tm(x.0, x.1))),
            ]),
        ]
    };
    assert_ne!(
        canon_nodes_deep(&mk_switch_break_before_write(("sw_x1", 601))),
        canon_nodes_deep(&mk_switch_break_before_write(("sw_x2", 602))),
        "`case 0: break;` bypasses `default: x = 1`, keeping `x` in read_before_write (#147)"
    );

    // 2. Positive control: unlabeled `break;` inside a nested `while` inside `case 0`
    //    breaks out of the `while` (NOT the outer `switch`!), after which `case 0` writes
    //    `x = 1; break;` and `default` writes `x = 2;`, so `x` IS definitely defined!
    let mk_switch_nested_while_break = |x: (&str, u32)| -> Vec<SNode> {
        vec![
            SNode::Switch {
                disc: tm("k", 1),
                cases: vec![
                    SwitchCase {
                        tests: vec![num(0.0)],
                        body: vec![
                            SNode::While {
                                label: None,
                                cond: Some(tm("c", 2)),
                                body: vec![SNode::Break { label: None }],
                            },
                            run(vec![phi_assign(x.0, num(1.0))]),
                            SNode::Break { label: None },
                        ],
                    },
                    SwitchCase {
                        tests: Vec::new(),
                        body: vec![run(vec![phi_assign(x.0, num(2.0))])],
                    },
                ],
            },
            run(vec![
                phi_decl(x.0, x.1),
                expr_stmt(call1(ident("observe"), tm(x.0, x.1))),
            ]),
        ]
    };
    assert_eq!(
        canon_nodes_deep(&mk_switch_nested_while_break(("sw_ok1", 611))),
        canon_nodes_deep(&mk_switch_nested_while_break(("sw_ok2", 612))),
        "nested loop `break;` must not pollute enclosing Switch must-define intersection"
    );

    // 3. `SmallBitSet::Heap` (`P = 80 > 64` `PhiDecl`s + linear wide `Try` coalescing; #147):
    //    All 80 phis except index 73 (in the second `u64` word) are written in all switch arms;
    //    phi 73 is skipped on `case 0: break;`.
    let mk_heap_bitset_switch = |tag: &str, missing_on_case0: bool| -> Vec<SNode> {
        let mut case0_leaves = Vec::new();
        let mut default_leaves = Vec::new();
        let mut post_leaves = Vec::new();
        for idx in 0..80u32 {
            let nm = if idx == 73 {
                format!("p73_{tag}")
            } else {
                format!("p{idx}_{tag}")
            };
            if !(missing_on_case0 && idx == 73) {
                case0_leaves.push(phi_assign(&nm, num(1.0)));
            }
            default_leaves.push(phi_assign(&nm, num(2.0)));
            post_leaves.push(phi_decl(&nm, 1000 + idx));
            post_leaves.push(expr_stmt(call1(ident("obs"), tm(&nm, 1000 + idx))));
        }
        vec![
            SNode::Switch {
                disc: tm("k", 1),
                cases: vec![
                    SwitchCase {
                        tests: vec![num(0.0)],
                        body: vec![run(case0_leaves), SNode::Break { label: None }],
                    },
                    SwitchCase {
                        tests: Vec::new(),
                        body: vec![run(default_leaves)],
                    },
                ],
            },
            run(post_leaves),
        ]
    };
    assert_eq!(
        canon_nodes_deep(&mk_heap_bitset_switch("a", false)),
        canon_nodes_deep(&mk_heap_bitset_switch("b", false)),
        "all 80 Heap-bitset phis written in all switch arms must alpha-canonicalize identically"
    );
    assert_ne!(
        canon_nodes_deep(&mk_heap_bitset_switch("a", true)),
        canon_nodes_deep(&mk_heap_bitset_switch("b", true)),
        "word-1 bit 73 skipped on `case 0: break;` must remain in read_before_write under SmallBitSet::Heap"
    );

    // Wide adjacent `Try` coalescing (`120` adjacent split `Try`s -> `1` merged `Try`):
    let mut wide_trys: Vec<SNode> = (0..120u32)
        .map(|k| SNode::Try {
            body: vec![run(vec![expr_stmt(call1(ident("step"), num(k as f64)))])],
            catches: vec![catch(
                &format!("e_{k}"),
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: format!("e_{k}"),
                    }),
                    expr_stmt(call1(ident("onErr"), tm(&format!("e_{k}"), 2000 + k))),
                    Leaf::Raw(Stmt::Return(None)),
                ])],
            )],
            note: Some(format!("try region 1: wrapper #{k}")),
            finally: None,
        })
        .collect();
    coalesce_split_trys_tree_with_opts(&mut wide_trys, true, None);
    assert_eq!(
        wide_trys.len(),
        1,
        "120 adjacent identical-handler Trys must coalesce into 1 Try in linear time"
    );
}

#[test]
fn async_generator_nested_catch_return_promise_soundness() {
    let mk_nested_return_catch = |ret_inner: Expr, ret_outer: Expr| -> Vec<SNode> {
        vec![SNode::Try {
            body: vec![SNode::Try {
                body: vec![run(vec![Leaf::Raw(Stmt::Throw(ident("p")))])],
                catches: vec![catch(
                    "e1",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e1".to_string(),
                        }),
                        Leaf::Raw(Stmt::Return(Some(ret_inner))),
                    ])],
                )],
                note: None,
                finally: None,
            }],
            catches: vec![catch(
                "e2",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e2".to_string(),
                    }),
                    Leaf::Raw(Stmt::Return(Some(ret_outer))),
                ])],
            )],
            note: None,
            finally: None,
        }]
    };

    // 1. In `AsyncGenerator` mode (`allow_try_finally_lit_return == false`),
    //    `try { try { throw p; } catch (e) { return e; } } catch (e) { return e; }`
    //    MUST NOT collapse because `return e` implicitly awaits `e` and rejects into outer `catch`!
    let mut ag_temp_ret = mk_nested_return_catch(tm("e1", 101), tm("e2", 102));
    normalize_trys_in_seq(&mut ag_temp_ret);
    let SNode::Try { body: ag_b1, .. } = &ag_temp_ret[0] else {
        panic!("expected outer Try");
    };
    assert!(
        matches!(ag_b1.first(), Some(SNode::Try { .. })),
        "AsyncGenerator mode must preserve inner try/catch when catch returns a non-literal temp: {ag_temp_ret:?}"
    );

    let mut ag_full = mk_nested_return_catch(tm("e1", 101), tm("e2", 102));
    let mut ag_meta = CoroFoldMeta::default();
    assert!(!ag_meta.allow_try_finally_lit_return);
    fold_with_params_and_meta(&mut ag_full, &[], &mut FoldStats::default(), &mut ag_meta);
    let SNode::Try { body: ag_b2, .. } = &ag_full[0] else {
        panic!("expected outer Try");
    };
    assert!(
        matches!(ag_b2.first(), Some(SNode::Try { .. })),
        "fold_with_params_and_meta in AsyncGenerator mode must NOT collapse `return e` inner catch: {ag_full:?}"
    );

    // 2. Primitive literal `return 1` cannot hold a Promise or reject even in `AsyncGenerator` mode -> collapses!
    let mut ag_lit_ret = mk_nested_return_catch(num(1.0), num(1.0));
    let mut ag_lit_meta = CoroFoldMeta::default();
    fold_with_params_and_meta(
        &mut ag_lit_ret,
        &[],
        &mut FoldStats::default(),
        &mut ag_lit_meta,
    );
    let SNode::Try {
        body: ag_lit_body, ..
    } = &ag_lit_ret[0]
    else {
        panic!("expected outer Try");
    };
    assert!(
        !ag_lit_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "primitive literal `return 1` cannot reject and must collapse in AsyncGenerator mode: {ag_lit_ret:?}"
    );

    // 3. Non-`AsyncGenerator` mode (`allow_try_finally_lit_return == true`) collapses `return e`!
    let mut sync_temp_ret = mk_nested_return_catch(tm("e1", 101), tm("e2", 102));
    let mut sync_meta = CoroFoldMeta {
        allow_try_finally_lit_return: true,
        ..CoroFoldMeta::default()
    };
    fold_with_params_and_meta(
        &mut sync_temp_ret,
        &[],
        &mut FoldStats::default(),
        &mut sync_meta,
    );
    let SNode::Try {
        body: sync_body, ..
    } = &sync_temp_ret[0]
    else {
        panic!("expected outer Try");
    };
    assert!(
        !sync_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "non-AsyncGenerator mode must collapse redundant `return e` inner catch: {sync_temp_ret:?}"
    );
}

#[test]
fn iterator_close_loop_ban_guard_polarity_and_reachable_fallthrough() {
    let iters: BTreeSet<String> = ["it_xs".to_string()].into_iter().collect();
    let ret_call_expr = || Expr::Call {
        callee: bx(tm("ret_m", 70)),
        this: Some(bx(tm("it_xs", 15))),
        args: vec![],
        kind: CallKind::Dynamic,
    };
    let ret_call_leaves = || {
        vec![
            decl("res_c", 73, ret_call_expr()),
            Leaf::Raw(Stmt::ThrowIfNotObject {
                value: tm("res_c", 73),
                loc: None,
            }),
        ]
    };

    // 1. Loops inside `IteratorClose` (`while (true) { ret_m.call(it_xs); }`) MUST be rejected!
    let bad_while = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        SNode::While {
            label: None,
            cond: None,
            body: vec![run(ret_call_leaves())],
        },
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_while, &iters),
        "loop inside IteratorClose must be rejected (#147)"
    );

    // 2. Reversed `If` guard polarity (`if (ret_m == null) { ret_m.call(it_xs); }`) MUST be rejected!
    let bad_rev_null = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        if_node(
            cmp(CmpOp::Eq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
            vec![run(ret_call_leaves())],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_rev_null, &iters),
        "reversed `ret_m == null` guard polarity must be rejected (#147)"
    );

    // 3. Reversed stored boolean comparison temp (`const eq = (ret_m == undefined); if (eq) ret_m.call(it_xs);`) MUST be rejected!
    let bad_rev_bool_temp = vec![
        run(vec![
            decl("ret_m", 70, prop(tm("it_xs", 15), "return")),
            decl("eq_u", 72, cmp(CmpOp::Eq, tm("ret_m", 70), undef())),
        ]),
        if_node(tm("eq_u", 72), vec![run(ret_call_leaves())], vec![]),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_rev_bool_temp, &iters),
        "reversed boolean temp polarity must be rejected (#147)"
    );

    // 4. Reversed labeled-break guard (`L: { if (ret_m != null) break L; ret_m.call(it_xs); }`) MUST be rejected,
    //    while valid labeled-break guard (`L: { if (ret_m == null) break L; ret_m.call(it_xs); }`) passes!
    let bad_rev_labeled = vec![SNode::Labeled {
        label: "L_close".to_string(),
        body: vec![
            run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
                vec![SNode::Break {
                    label: Some("L_close".to_string()),
                }],
                vec![],
            ),
            run(ret_call_leaves()),
        ],
    }];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_rev_labeled, &iters),
        "reversed labeled-break guard must be rejected (#147)"
    );

    let good_labeled = vec![SNode::Labeled {
        label: "L_close".to_string(),
        body: vec![
            run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
            if_node(
                cmp(CmpOp::Eq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
                vec![SNode::Break {
                    label: Some("L_close".to_string()),
                }],
                vec![],
            ),
            run(ret_call_leaves()),
        ],
    }];
    assert!(
        cleanup_is_for_of_iterator_close(&good_labeled, &iters),
        "valid labeled-break IteratorClose must pass (#147)"
    );

    // 5. Reversed `Switch` (`case undefined: ret_m.call(it_xs)`) MUST be rejected,
    //    while valid `Switch` (`case undefined: case null: break; default: ret_m.call(it_xs)`) passes!
    let bad_rev_switch = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        SNode::Switch {
            disc: tm("ret_m", 70),
            cases: vec![
                SwitchCase {
                    tests: vec![undef(), Expr::Lit(Lit::Null)],
                    body: vec![run(ret_call_leaves()), SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![SNode::Break { label: None }],
                },
            ],
        },
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_rev_switch, &iters),
        "reversed Switch on ret_m must be rejected (#147)"
    );

    let good_switch = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        SNode::Switch {
            disc: tm("ret_m", 70),
            cases: vec![
                SwitchCase {
                    tests: vec![undef(), Expr::Lit(Lit::Null)],
                    body: vec![SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![run(ret_call_leaves()), SNode::Break { label: None }],
                },
            ],
        },
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&good_switch, &iters),
        "valid Switch on ret_m must pass (#147)"
    );

    // 6. Unconditional `Throw` preventing normal fallthrough out of `cleanup` MUST be rejected!
    let bad_uncond_throw = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        try_node(
            vec![if_node(
                cmp(CmpOp::NotEq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
                vec![run(ret_call_leaves())],
                vec![],
            )],
            vec![catch(
                "e_in",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    }),
                    phi_assign("p_err", tm("e_in", 81)),
                ])],
            )],
        ),
        run(vec![
            phi_decl("p_err", 82),
            Leaf::Raw(Stmt::Throw(tm("p_err", 82))),
        ]),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_uncond_throw, &iters),
        "cleanup ending in unconditional Throw must be rejected (#147)"
    );

    // 7. Short-circuit `false && ret_m.call(it_xs)` and `cond ? a : ret_m.call(it_xs)` MUST be rejected,
    //    and `Switch` with `case null:` fallthrough or missing `case null:` MUST be rejected (#147)!
    let bad_logical = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
            vec![run(vec![expr_stmt(Expr::Logical {
                op: crate::sugar::LogicalOp::And,
                left: bx(boolean(false)),
                right: bx(ret_call_expr()),
            })])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_logical, &iters),
        "short-circuit `false && ret_m.call(it_xs)` must be rejected (#147)"
    );

    let bad_conditional = vec![
        run(vec![
            decl("ret_m", 70, prop(tm("it_xs", 15), "return")),
            decl("cond_local", 71, boolean(false)),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("ret_m", 70), Expr::Lit(Lit::Null)),
            vec![run(vec![expr_stmt(Expr::Conditional {
                cond: bx(tm("cond_local", 71)),
                then_expr: bx(undef()),
                else_expr: bx(ret_call_expr()),
            })])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_conditional, &iters),
        "ternary `cond ? a : ret_m.call(it_xs)` must be rejected (#147)"
    );

    let bad_switch_null_fallthrough = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        SNode::Switch {
            disc: tm("ret_m", 70),
            cases: vec![
                SwitchCase {
                    tests: vec![undef()],
                    body: vec![SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![Expr::Lit(Lit::Null)],
                    body: vec![],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![run(ret_call_leaves())],
                },
            ],
        },
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_switch_null_fallthrough, &iters),
        "Switch with `case null:` falling through into `default: ret_m.call(it_xs)` must be rejected (#147)"
    );

    let bad_switch_missing_null = vec![
        run(vec![decl("ret_m", 70, prop(tm("it_xs", 15), "return"))]),
        SNode::Switch {
            disc: tm("ret_m", 70),
            cases: vec![
                SwitchCase {
                    tests: vec![undef()],
                    body: vec![SNode::Break { label: None }],
                },
                SwitchCase {
                    tests: vec![],
                    body: vec![run(ret_call_leaves())],
                },
            ],
        },
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_switch_missing_null, &iters),
        "Switch missing `case null:` must be rejected (#147)"
    );
}

#[test]
fn non_abrupt_phi_plumbing_150_fragment_coalescing_and_non_sole_infinite_while_abruptness() {
    // 1. 150-fragment non-abrupt `same_split_region` phi-plumbing `Try` coalescing (`O(N)` cached plumbing):
    let mut frags: Vec<SNode> = (0..150u32)
        .map(|k| SNode::Try {
            body: vec![run(vec![
                phi_decl(&format!("p_{k}"), 1000 + k),
                phi_assign(&format!("p_{k}"), num(k as f64)),
            ])],
            catches: vec![catch(
                &format!("e_{k}"),
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: format!("e_{k}"),
                    }),
                    expr_stmt(call1(ident("sideLog"), tm(&format!("e_{k}"), 3000 + k))),
                ])],
            )],
            note: Some(format!("try region 9: wrapper #{k}")),
            finally: None,
        })
        .collect();
    coalesce_split_trys_tree_with_opts(&mut frags, true, None);
    assert_eq!(
        frags.len(),
        1,
        "150 non-abrupt same_split_region phi-plumbing Try fragments must coalesce into 1 Try"
    );

    // 2. Per-node infinite-loop abruptness when `While { cond: None }` is NOT the sole node
    //    in its parent sequence (`[pre(), while (true) { throw err; }, var x; observe(x)]`):
    //    `var x; observe(x)` after the non-breaking `while (true)` is unreachable, so `x`
    //    is NOT read-before-write on any reachable path and alpha-canonicalizes identically!
    let mk_non_sole_inf_while = |x: (&str, u32)| -> Vec<SNode> {
        vec![
            run(vec![expr_stmt(call0(ident("pre")))]),
            SNode::While {
                label: None,
                cond: None,
                body: vec![run(vec![Leaf::Raw(Stmt::Throw(ident("err")))])],
            },
            run(vec![
                phi_decl(x.0, x.1),
                phi_assign(x.0, num(1.0)),
                expr_stmt(call1(ident("observe"), tm(x.0, x.1))),
            ]),
        ]
    };
    assert_eq!(
        canon_nodes_deep(&mk_non_sole_inf_while(("inf_x1", 701))),
        canon_nodes_deep(&mk_non_sole_inf_while(("inf_x2", 702))),
        "non-sole infinite While without break must be recognized as abrupt (#147)"
    );
}

#[test]
fn pending_cleanup_shares_coro_fold_meta_for_of_registry_without_id_collision() {
    let mk_custom_for_of_site = |tag: &str, base_vid: u32, src_name: &str| -> Vec<SNode> {
        let it = format!("it_{tag}");
        let next = format!("next_{tag}");
        let np = format!("np_{tag}");
        let ip = format!("ip_{tag}");
        let res = format!("res_{tag}");
        let done = format!("done_{tag}");
        let v = format!("v_{tag}");
        vec![
            run(vec![
                decl(
                    &it,
                    base_vid,
                    Expr::Iter {
                        op: IterOp::GetIterator,
                        obj: bx(ident(src_name)),
                        status: NodeStatus::Plumbing,
                    },
                ),
                decl(&next, base_vid + 1, prop(tm(&it, base_vid), "next")),
                phi_assign(&np, tm(&next, base_vid + 1)),
                phi_assign(&ip, tm(&it, base_vid)),
            ]),
            SNode::While {
                label: None,
                cond: Some(isfalse(tm(&done, base_vid + 5))),
                body: vec![
                    run(vec![
                        phi_decl(&np, base_vid + 2),
                        phi_decl(&ip, base_vid + 3),
                        decl(&res, base_vid + 4, call0(tm(&np, base_vid + 2))),
                        decl(&done, base_vid + 5, prop(tm(&res, base_vid + 4), "done")),
                    ]),
                    run(vec![
                        decl(&v, base_vid + 6, prop(tm(&res, base_vid + 4), "value")),
                        expr_stmt(call1(ident("visit"), tm(&v, base_vid + 6))),
                    ]),
                    run(vec![
                        phi_assign(&np, tm(&np, base_vid + 2)),
                        phi_assign(&ip, tm(&ip, base_vid + 3)),
                    ]),
                ],
            },
        ]
    };

    let mut meta = CoroFoldMeta::default();
    let cleanup_for_of = mk_custom_for_of_site("clean", 500, "cleanupItems");
    let ys_clean_marker = meta.register_ys_cleanup(cleanup_for_of);

    let mut nodes = mk_custom_for_of_site("main", 100, "mainItems");
    nodes.push(ys_clean_marker);
    nodes.push(run(vec![expr_stmt(Expr::YieldStar {
        value: bx(ident("delegateGen")),
    })]));

    let mut stats = FoldStats::default();
    fold_with_params_and_meta(&mut nodes, &[], &mut stats, &mut meta);

    assert_eq!(
        meta.for_of_by_id.len(),
        2,
        "main-body ForOf (ID 0) and surviving pending-cleanup ForOf (ID 1) must not collide in CoroFoldMeta: {:?}",
        meta.for_of_by_id
    );
    assert_eq!(
        meta.for_of_by_id.get(&0).and_then(|i| i.iter_val),
        Some(ValueId::new(100))
    );
    assert_eq!(
        meta.for_of_by_id.get(&1).and_then(|i| i.iter_val),
        Some(ValueId::new(500))
    );
    let queued_iters: Vec<Option<ValueId>> = meta.for_of_iter_vals.iter().copied().collect();
    assert_eq!(
        queued_iters,
        vec![Some(ValueId::new(100)), Some(ValueId::new(500))],
        "Stage-C emission-order ForOf provenance queue must resolve distinct ValueIds for both loops"
    );
}

#[test]
fn for_of_iterator_close_three_state_guard_and_known_false_flag_soundness() {
    use crate::folds::control::{
        cleanup_is_for_of_iterator_close, cleanup_is_for_of_iterator_close_with_flags,
    };
    use std::collections::BTreeSet;

    let iters = BTreeSet::from(["it".to_string()]);
    let ret_call_val = || Expr::Call {
        callee: bx(tm("r", 51)),
        this: Some(bx(tm("it", 52))),
        args: vec![],
        kind: CallKind::Dynamic,
    };
    let call_ret = || expr_stmt(ret_call_val());
    let call_ret_with_tino = || {
        vec![
            decl("res_c", 53, ret_call_val()),
            Leaf::Raw(Stmt::ThrowIfNotObject {
                value: tm("res_c", 53),
                loc: None,
            }),
        ]
    };
    let mk_cleanup = |guard: Expr| -> Vec<SNode> {
        vec![
            run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
            if_node(guard, vec![run(call_ret_with_tino())], vec![]),
        ]
    };

    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(cmp(CmpOp::StrictEq, tm("r", 51), boolean(true))),
            &iters,
        ),
        "`if (r === true) r.call(it)` must be rejected by cleanup_is_for_of_iterator_close (#147)"
    );
    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(cmp(CmpOp::StrictNotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            &iters,
        ),
        "strict `if (r !== null) r.call(it)` alone must be rejected (#147)"
    );
    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(cmp(CmpOp::StrictNotEq, tm("r", 51), undef())),
            &iters,
        ),
        "strict `if (r !== undefined) r.call(it)` alone must be rejected (#147)"
    );
    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(isfalse(tm("unknown_external_flag", 888))),
            &iters,
        ),
        "`if (!unknown_external_flag) r.call(it)` must be rejected without known_false_flags (#147)"
    );
    assert!(
        cleanup_is_for_of_iterator_close(
            &mk_cleanup(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            &iters,
        ),
        "loose `if (r != null) r.call(it)` must succeed (#147)"
    );
    assert!(
        cleanup_is_for_of_iterator_close(
            &mk_cleanup(Expr::Logical {
                op: crate::sugar::LogicalOp::And,
                left: bx(cmp(CmpOp::StrictNotEq, tm("r", 51), undef())),
                right: bx(cmp(CmpOp::StrictNotEq, tm("r", 51), Expr::Lit(Lit::Null))),
            }),
            &iters,
        ),
        "combined `if (r !== undefined && r !== null) r.call(it)` must succeed (#147)"
    );

    let done_guarded_cleanup = vec![SNode::Labeled {
        label: "L$close".to_string(),
        body: vec![if_node(
            isfalse(tm("done_flag", 88)),
            vec![
                run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
                if_node(
                    cmp(CmpOp::Eq, tm("r", 51), undef()),
                    vec![SNode::Break {
                        label: Some("L$close".to_string()),
                    }],
                    vec![],
                ),
                run(call_ret_with_tino()),
            ],
            vec![],
        )],
    }];
    assert!(
        !cleanup_is_for_of_iterator_close(&done_guarded_cleanup, &iters),
        "unseeded done_flag must be rejected by cleanup_is_for_of_iterator_close (#147)"
    );
    assert!(
        cleanup_is_for_of_iterator_close_with_flags(
            &done_guarded_cleanup,
            &iters,
            &BTreeSet::from(["done_flag".to_string()]),
        ),
        "loop-internal false-invariant done_flag must succeed via cleanup_is_for_of_iterator_close_with_flags (#147)"
    );

    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(Expr::Logical {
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
            }),
            &iters,
        ),
        "`r != null && (unknown || true) === true` must be rejected (#147)"
    );
    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(cmp(
                CmpOp::StrictEq,
                Expr::Logical {
                    op: crate::sugar::LogicalOp::Or,
                    left: bx(tm("unknown_v", 998)),
                    right: bx(tm("r", 51)),
                },
                boolean(true),
            )),
            &iters,
        ),
        "`(unknown || r) === true` must be rejected (#147)"
    );
    assert!(
        !cleanup_is_for_of_iterator_close(
            &mk_cleanup(Expr::Logical {
                op: crate::sugar::LogicalOp::And,
                left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
                right: bx(cmp(CmpOp::StrictEq, strlit("foo"), strlit("bar"))),
            }),
            &iters,
        ),
        "`\"foo\" === \"bar\"` dead branch must be rejected (#147)"
    );
    let bad_unguarded = vec![run(vec![
        decl("r", 51, prop(tm("it", 52), "return")),
        call_ret(),
    ])];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_unguarded, &iters),
        "unguarded `const r = it.return; r.call(it);` must be rejected (#147)"
    );
    let bad_exc_ret = vec![
        run(vec![
            exc_assign("r_exc", prop(tm("it", 52), "return")),
            decl("r", 51, prop(tm("it", 52), "return")),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![call_ret()])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_exc_ret, &iters),
        "exceptional PhiAssign carrying `it.return` inside cleanup must be rejected (#147)"
    );

    // Direct `.return` load requirement, `FalsyUnknown` `done` vs exact `Bool(false)` flags,
    // locally overwritten `done_flag`, and `ErrObj` unknown truthiness in `control.rs` (#147):
    let bad_cmp_ret_decl = vec![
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
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_cmp_ret_decl, &iters),
        "`const r = it.return != null; if (r) r.call(it);` must be rejected by cleanup_is_for_of_iterator_close (#147)"
    );

    let falsy_flags = crate::folds::LoopDoneFlags {
        exact_false: BTreeSet::new(),
        falsy: BTreeSet::from(["done".to_string()]),
    };
    let falsy_neg_cleanup = mk_cleanup(Expr::Logical {
        op: crate::sugar::LogicalOp::And,
        left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
        right: bx(isfalse(tm("done", 88))),
    });
    assert!(
        crate::folds::control::cleanup_is_for_of_iterator_close_with_done_flags(
            &falsy_neg_cleanup,
            &iters,
            &falsy_flags,
        ),
        "`!done` on `FalsyUnknown` `done` must pass cleanup_is_for_of_iterator_close_with_done_flags (#147)"
    );
    let falsy_strict_eq_cleanup = mk_cleanup(Expr::Logical {
        op: crate::sugar::LogicalOp::And,
        left: bx(cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null))),
        right: bx(cmp(CmpOp::StrictEq, tm("done", 88), boolean(false))),
    });
    assert!(
        !crate::folds::control::cleanup_is_for_of_iterator_close_with_done_flags(
            &falsy_strict_eq_cleanup,
            &iters,
            &falsy_flags,
        ),
        "`done === false` on `FalsyUnknown` `done` must be rejected (#147)"
    );

    let overwritten_flag_cleanup = vec![
        run(vec![
            phi_assign("done_flag", tm("unknown_v", 997)),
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
    ];
    assert!(
        !cleanup_is_for_of_iterator_close_with_flags(
            &overwritten_flag_cleanup,
            &iters,
            &BTreeSet::from(["done_flag".to_string()]),
        ),
        "locally overwritten `done_flag` must lose its `Bool(false)` seed (#147)"
    );

    // Async `await` gating, step-8 post-`await` result-object validation, & nested-catch
    // mixed-write rethrow rejection in `control.rs` (#147):
    let valid_async_close = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl(
                    "res_aw",
                    53,
                    Expr::Await {
                        value: bx(ret_call_val()),
                        uncaught: true,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_aw", 53),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&valid_async_close, &iters),
        "sync `cleanup_is_for_of_iterator_close` must reject `await r.call(it)` (#147)"
    );
    assert!(
        crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &valid_async_close,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "async `cleanup_is_for_of_iterator_close_with_options(..., true)` must accept `const res = await r.call(it); ThrowIfNotObject(res);` (#147)"
    );

    let valid_two_step_async_close = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl("raw_aw", 53, ret_call_val()),
                decl(
                    "res_aw",
                    54,
                    Expr::Await {
                        value: bx(tm("raw_aw", 53)),
                        uncaught: true,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_aw", 54),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &valid_two_step_async_close,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "async `const raw = r.call(it); const res = await raw; ThrowIfNotObject(res);` must succeed"
    );

    let bad_async_missing_tino = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![expr_stmt(Expr::Await {
                value: bx(ret_call_val()),
                uncaught: true,
            })])],
            vec![],
        ),
    ];
    assert!(
        !crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &bad_async_missing_tino,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "async NormalFallthrough `await r.call(it)` without result-object validation must be rejected"
    );

    let bad_async_tino_before_await = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl("raw_aw", 53, ret_call_val()),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("raw_aw", 53),
                    loc: None,
                }),
                expr_stmt(Expr::Await {
                    value: bx(tm("raw_aw", 53)),
                    uncaught: true,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &bad_async_tino_before_await,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "async `ThrowIfNotObject(raw)` BEFORE `await raw` fails to validate resolved value and must be rejected"
    );

    let bad_async_unrelated_await = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                call_ret(),
                expr_stmt(Expr::Await {
                    value: bx(tm("other_p", 951)),
                    uncaught: true,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &bad_async_unrelated_await,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "`await other_p` inside async IteratorClose cleanup must be rejected (#147)"
    );

    let bad_nested_mixed_throw = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        try_node(
            vec![if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![call_ret()])],
                vec![],
            )],
            vec![catch(
                "e_in",
                vec![
                    run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_in".to_string(),
                        }),
                        phi_decl("p_mix", 80),
                    ]),
                    if_node(
                        tm("unknown_c", 900),
                        vec![run(vec![phi_assign("p_mix", ident("e_in"))])],
                        vec![run(vec![phi_assign("p_mix", Expr::Lit(Lit::Null))])],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("p_mix", 80)))]),
                ],
            )],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_nested_mixed_throw, &iters),
        "nested catch throwing mixed `[e_in, null]` phi must be rejected (#147)"
    );

    // Partial write `catch (e_in) { let g, p; if (c) g = true; if (g) p = e_in; throw p; }`
    // MUST be rejected by flow-sensitive definite-assignment tracking (#147)!
    let bad_nested_partial_flag = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        try_node(
            vec![if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(vec![call_ret()])],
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
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_nested_partial_flag, &iters),
        "nested catch partial flag `if (c) g = true; if (g) p = e_in; throw p;` must be rejected (#147)"
    );

    // Exceptional `PhiAssign` overwriting `p` with `undefined` before `await p`,
    // plain `Expr::Ident("it")` in `ThrowIfNotObject`, and unguarded `ThrowIfNotObject(p)`
    // outside `if (r != null)` MUST all be rejected, while guarded `ThrowIfNotObject(p)` passes (#147)!
    let bad_exc_phi_await = vec![
        run(vec![
            phi_decl("p", 85),
            decl("r", 51, prop(tm("it", 52), "return")),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                phi_assign("p", ret_call_val()),
                exc_assign("p", undef()),
                decl(
                    "res_aw",
                    86,
                    Expr::Await {
                        value: bx(tm("p", 85)),
                        uncaught: true,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_aw", 86),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !crate::folds::control::cleanup_is_for_of_iterator_close_with_options(
            &bad_exc_phi_await,
            &iters,
            &crate::folds::LoopDoneFlags::default(),
            true,
        ),
        "exceptional `PhiAssign` overwriting `p` before `await p` must be rejected (#147)"
    );

    let bad_ident_tino = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                call_ret(),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: ident("it"),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_ident_tino, &iters),
        "plain `Expr::Ident(\"it\")` in `ThrowIfNotObject` must be rejected (#147)"
    );

    let bad_unguarded_tino = vec![
        run(vec![
            phi_decl("p", 86),
            phi_assign("p", undef()),
            decl("r", 51, prop(tm("it", 52), "return")),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![phi_assign("p", ret_call_val())])],
            vec![],
        ),
        run(vec![Leaf::Raw(Stmt::ThrowIfNotObject {
            value: tm("p", 86),
            loc: None,
        })]),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_unguarded_tino, &iters),
        "unguarded `ThrowIfNotObject(p)` after `if (r != null) p = r.call(it);` must be rejected (#147)"
    );

    let good_guarded_tino = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl("p", 87, ret_call_val()),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("p", 87),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        cleanup_is_for_of_iterator_close(&good_guarded_tino, &iters),
        "guarded `if (r != null) {{ const p = r.call(it); ThrowIfNotObject(p); }}` must succeed (#147)"
    );

    // `NormalFallthrough` exceptional `Try -> catches` continuation & `ret_fn_assigned_mask` (#147):
    // - Swallowing `catch (inner) {}` on normal exit violates ECMA-262 §7.4.6 step 7 -> rejected!
    // - Propagating `p_err = Hole; try { if (r != null) r.call(it); } catch (e_in) { p_err = e_in; } if (p_err !== Hole) throw p_err;` -> accepted!
    // - Partial `const r = it.return; var q; if (c) q = r; if (r != null) q.call(it);` -> rejected!
    let bad_swallow_inner_err_norm = vec![
        run(vec![decl("r", 51, prop(tm("it", 52), "return"))]),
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
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_swallow_inner_err_norm, &iters),
        "NormalFallthrough `try {{ if (r != null) r.call(it); }} catch (e_in) {{}}` swallowing `.return()` exception must be rejected (#147)"
    );

    let bad_propagate_inner_err_missing_tino_norm = vec![
        run(vec![
            phi_decl("p_err", 61),
            phi_assign("p_err", Expr::Lit(Lit::Hole)),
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
        !cleanup_is_for_of_iterator_close(&bad_propagate_inner_err_missing_tino_norm, &iters),
        "NormalFallthrough `try {{ if (r != null) r.call(it); }}` without ThrowIfNotObject must be rejected"
    );

    let good_propagate_inner_err_hole_norm = vec![
        run(vec![
            phi_decl("p_err", 61),
            phi_assign("p_err", Expr::Lit(Lit::Hole)),
            decl("r", 51, prop(tm("it", 52), "return")),
        ]),
        try_node(
            vec![if_node(
                cmp(CmpOp::NotEq, tm("r", 51), Expr::Lit(Lit::Null)),
                vec![run(call_ret_with_tino())],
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
        cleanup_is_for_of_iterator_close(&good_propagate_inner_err_hole_norm, &iters),
        "NormalFallthrough `let p_err = Hole; try {{ ... ThrowIfNotObject(res); }} catch (e_in) {{ p_err = e_in; }} if (p_err !== Hole) throw p_err;` must succeed (#147)"
    );

    let bad_partial_q_norm = vec![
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
            vec![run(vec![
                decl(
                    "res_q",
                    92,
                    Expr::Call {
                        callee: bx(tm("q", 91)),
                        this: Some(bx(tm("it", 52))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("res_q", 92),
                    loc: None,
                }),
            ])],
            vec![],
        ),
    ];
    assert!(
        !cleanup_is_for_of_iterator_close(&bad_partial_q_norm, &iters),
        "partially assigned `q` in NormalFallthrough `q.call(it)` must be rejected (#147)"
    );
}

#[test]
fn fold_finally_bails_when_stripped_copy_alpha_renamed_phi_decl_or_global_this_survives() {
    let finally_copy_with_phi = |phi_nm: &str, phi_vid: u32| -> Vec<Leaf> {
        vec![
            phi_decl(phi_nm, phi_vid),
            phi_assign(phi_nm, num(1.0)),
            expr_stmt(call1(ident("side"), tm(phi_nm, phi_vid))),
        ]
    };
    let dispatch_with_phi = |phi_nm: &str, phi_vid: u32| -> Vec<SNode> {
        vec![
            run(vec![phi_decl("pd", 60), phi_assign("x", tm("e", 61))]),
            SNode::Switch {
                disc: tm("d", 62),
                cases: vec![
                    SwitchCase {
                        tests: vec![undef()],
                        body: vec![
                            run(finally_copy_with_phi(phi_nm, phi_vid)),
                            SNode::Break { label: None },
                        ],
                    },
                    SwitchCase {
                        tests: vec![],
                        body: vec![SNode::Break { label: None }],
                    },
                ],
            },
            if_node(
                cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])],
                vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
            ),
        ]
    };

    // 1. `ft_fold_at` / `fold_finally` (#147):
    //    Dispatch template declares `PhiDecl("p_dispatch")`, stripped normal copy declares
    //    `PhiDecl("p_norm")` (alpha-matching `p_dispatch`!), and retained continuation
    //    executes `return p_norm;` -> MUST bail so `p_norm` is never left undeclared/unassigned!
    let mut leaking_phi_nodes = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("work")))])],
            catches: vec![catch("e", dispatch_with_phi("p_dispatch", 71))],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(finally_copy_with_phi("p_norm", 72)),
        run(vec![Leaf::Raw(Stmt::Return(Some(tm("p_norm", 72))))]),
    ];
    assert!(
        ft_fold_at(&leaking_phi_nodes, 0).is_none(),
        "ft_fold_at must bail when stripped normal copy's PhiDecl `p_norm` is referenced by `return p_norm;` (#147)"
    );
    let mut stats_leak = FoldStats::default();
    fold_finally(&mut leaking_phi_nodes, &mut stats_leak);
    assert_eq!(
        stats_leak.finally_fold, 0,
        "fold_finally must bail when stripped normal copy's PhiDecl `p_norm` survives in continuation (#147)"
    );

    // Positive control: when `p_norm` is NOT referenced outside the stripped copy, `fold_finally` succeeds!
    let mut clean_phi_nodes = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("work")))])],
            catches: vec![catch("e", dispatch_with_phi("p_dispatch", 71))],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(finally_copy_with_phi("p_norm", 72)),
        run(vec![Leaf::Raw(Stmt::Return(Some(num(0.0))))]),
    ];
    let mut stats_clean = FoldStats::default();
    fold_finally(&mut clean_phi_nodes, &mut stats_clean);
    assert_eq!(
        stats_clean.finally_fold, 1,
        "fold_finally must fold when stripped normal copy's PhiDecl `p_norm` has zero surviving references (#147)"
    );

    // 2. `post_try_fold_at_with_escaped` / `fold_finally` (#147):
    //    Early-exit copy inside `try` declares `PhiDecl("p_early")` after a branch join,
    //    post-try `f_nodes` declares `PhiDecl("p_norm")` after a branch join (alpha-matching
    //    `p_early`!), and retained `after_nodes` has `return p_norm;` -> MUST bail!
    let joined_finally_copy = |phi_nm: &str, phi_vid: u32| -> Vec<SNode> {
        vec![
            if_node(
                tm("join_c", 11),
                vec![run(vec![phi_assign(phi_nm, num(1.0))])],
                vec![run(vec![phi_assign(phi_nm, num(2.0))])],
            ),
            run(vec![
                phi_decl(phi_nm, phi_vid),
                expr_stmt(call1(ident("side"), tm(phi_nm, phi_vid))),
            ]),
        ]
    };
    let mk_post_try_phi_nodes = |ret_expr: Expr| -> Vec<SNode> {
        let mut early_arm = joined_finally_copy("p_early", 81);
        early_arm.push(run(vec![Leaf::Raw(Stmt::Return(Some(num(9.0))))]));
        let mut out = vec![
            SNode::Try {
                body: vec![
                    if_node(tm("early_c", 10), early_arm, vec![]),
                    run(vec![
                        expr_stmt(call0(ident("work"))),
                        phi_assign("err_p", Expr::Lit(Lit::Hole)),
                    ]),
                ],
                catches: vec![catch(
                    "e_raw",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_raw".to_string(),
                        }),
                        phi_assign("err_p", tm("e_raw", 82)),
                    ])],
                )],
                note: None,
                finally: None,
            },
            run(vec![phi_decl("err_p", 83)]),
        ];
        out.extend(joined_finally_copy("p_norm", 84));
        out.push(if_node(
            cmp(CmpOp::StrictNotEq, tm("err_p", 83), Expr::Lit(Lit::Hole)),
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err_p", 83)))])],
            vec![run(vec![Leaf::Raw(Stmt::Return(Some(ret_expr)))])],
        ));
        out
    };

    let mut post_try_leak = mk_post_try_phi_nodes(tm("p_norm", 84));
    let mut post_leak_stats = FoldStats::default();
    fold_finally(&mut post_try_leak, &mut post_leak_stats);
    assert_eq!(
        post_leak_stats.finally_fold, 0,
        "post-try finally fold must bail when `f_nodes` PhiDecl `p_norm` is referenced in `after_nodes` (#147)"
    );

    let mut post_try_clean = mk_post_try_phi_nodes(num(0.0));
    let mut post_clean_stats = FoldStats::default();
    fold_finally(&mut post_try_clean, &mut post_clean_stats);
    assert_eq!(
        post_clean_stats.finally_fold, 1,
        "post-try finally fold must succeed when local PhiDecls have zero references outside finally (#147)"
    );

    // 3. `Expr::GlobalThis` in `nodes_reference_any_in_set` (#147):
    //    Stripped copy shadowing `"globalThis"` while retained continuation evaluates
    //    `Expr::GlobalThis` MUST bail!
    let mut global_this_shadow_nodes = vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(call0(ident("work")))])],
            catches: vec![catch("e", dispatch_with_phi("p_dispatch", 71))],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        run(finally_copy_with_phi("globalThis", 75)),
        run(vec![Leaf::Raw(Stmt::Return(Some(Expr::GlobalThis)))]),
    ];
    let mut gt_stats = FoldStats::default();
    fold_finally(&mut global_this_shadow_nodes, &mut gt_stats);
    assert_eq!(
        gt_stats.finally_fold, 0,
        "fold_finally must bail when stripped declaration named `globalThis` collides with `Expr::GlobalThis` (#147)"
    );

    // 4. Function-wide escape accounting across nested `SNode::If` scopes for stripped
    //    `Stmt::PhiDecl("p_norm")` in BOTH `ft_fold_at_with_ctx` and `post_try_fold_at_with_ctx` (#147):
    let mut nested_ft_phi_leak = vec![
        if_node(
            tm("outer_c", 95),
            vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("work")))])],
                    catches: vec![catch("e", dispatch_with_phi("p_dispatch", 71))],
                    note: Some("protected body (finally idiom)".to_string()),
                    finally: None,
                },
                run(finally_copy_with_phi("p_norm", 72)),
            ],
            vec![],
        ),
        run(vec![Leaf::Raw(Stmt::Return(Some(tm("p_norm", 72))))]),
    ];
    let mut nested_ft_leak_stats = FoldStats::default();
    fold(&mut nested_ft_phi_leak, &mut nested_ft_leak_stats);
    assert_eq!(
        nested_ft_leak_stats.finally_fold, 0,
        "nested `ft_fold_at` inside `if (cond)` must bail when `return p_norm;` sits after `if (cond)` (#147)"
    );

    let mut nested_ft_phi_clean = vec![
        if_node(
            tm("outer_c", 95),
            vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("work")))])],
                    catches: vec![catch("e", dispatch_with_phi("p_dispatch", 71))],
                    note: Some("protected body (finally idiom)".to_string()),
                    finally: None,
                },
                run(finally_copy_with_phi("p_norm", 72)),
            ],
            vec![],
        ),
        run(vec![Leaf::Raw(Stmt::Return(Some(num(0.0))))]),
    ];
    let mut nested_ft_clean_stats = FoldStats::default();
    fold(&mut nested_ft_phi_clean, &mut nested_ft_clean_stats);
    assert_eq!(
        nested_ft_clean_stats.finally_fold, 1,
        "nested `ft_fold_at` inside `if (cond)` must fold when `p_norm` has zero references outside `if (cond)` (#147)"
    );

    let mk_nested_post_try_phi = |outer_ret: Expr| -> Vec<SNode> {
        let mut early_arm = joined_finally_copy("p_early", 81);
        early_arm.push(run(vec![Leaf::Raw(Stmt::Return(Some(num(9.0))))]));
        let mut inner_then = vec![
            SNode::Try {
                body: vec![
                    if_node(tm("early_c", 10), early_arm, vec![]),
                    run(vec![
                        expr_stmt(call0(ident("work"))),
                        phi_assign("err_p", Expr::Lit(Lit::Hole)),
                    ]),
                ],
                catches: vec![catch(
                    "e_raw",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_raw".to_string(),
                        }),
                        phi_assign("err_p", tm("e_raw", 82)),
                    ])],
                )],
                note: None,
                finally: None,
            },
            run(vec![phi_decl("err_p", 83)]),
        ];
        inner_then.extend(joined_finally_copy("p_norm", 84));
        inner_then.push(if_node(
            cmp(CmpOp::StrictNotEq, tm("err_p", 83), Expr::Lit(Lit::Hole)),
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err_p", 83)))])],
            vec![],
        ));
        vec![
            if_node(tm("outer_c", 96), inner_then, vec![]),
            run(vec![Leaf::Raw(Stmt::Return(Some(outer_ret)))]),
        ]
    };

    let mut nested_post_try_leak = mk_nested_post_try_phi(tm("p_norm", 84));
    let mut nested_post_leak_stats = FoldStats::default();
    fold(&mut nested_post_try_leak, &mut nested_post_leak_stats);
    assert_eq!(
        nested_post_leak_stats.finally_fold, 0,
        "nested `post_try_fold_at` inside `if (cond)` must bail when `return p_norm;` sits after `if (cond)` (#147)"
    );

    let mut nested_post_try_clean = mk_nested_post_try_phi(num(0.0));
    let mut nested_post_clean_stats = FoldStats::default();
    fold(&mut nested_post_try_clean, &mut nested_post_clean_stats);
    assert_eq!(
        nested_post_clean_stats.finally_fold, 1,
        "nested `post_try_fold_at` inside `if (cond)` must fold when `p_norm` has zero references outside `if (cond)` (#147)"
    );
}

#[test]
fn yield_star_interior_non_removable_pending_cleanup_blocks_finally_synthesis() {
    let fin_call = |name: &str| run(vec![expr_stmt(call0(ident(name)))]);
    let mk_switch_dispatch = |fin_body: Vec<SNode>| -> Vec<SNode> {
        let mut case_undef = fin_body;
        case_undef.push(SNode::Break { label: None });
        vec![
            run(vec![phi_decl("pd", 60), phi_assign("x", tm("e", 61))]),
            SNode::Switch {
                disc: tm("d", 62),
                cases: vec![
                    SwitchCase {
                        tests: vec![undef()],
                        body: case_undef,
                    },
                    SwitchCase {
                        tests: vec![],
                        body: vec![SNode::Break { label: None }],
                    },
                ],
            },
            if_node(
                cmp(CmpOp::StrictNotEq, Expr::Lit(Lit::Hole), tm("x", 63)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("x", 63)))])],
                vec![run(vec![Leaf::Raw(Stmt::Return(None))])],
            ),
        ]
    };

    // 1. `"finally idiom"` outer `try` (`ft_fold_at`) with pending `yield*` cleanup:
    //    - Positive control: `[cleanup(), after()]` (removable prefix) -> `finally_fold == 1`!
    //    - Negative case: `[before(), cleanup(), after()]` (interior non-removable) -> `finally_fold == 0`!
    let mk_ft_candidate = |cleanup_seq: Vec<SNode>| -> (Vec<SNode>, FoldStats) {
        let mut meta = CoroFoldMeta::default();
        let ys_marker = meta.register_ys_cleanup(cleanup_seq);
        let mut nodes = vec![
            SNode::Try {
                body: vec![
                    ys_marker,
                    run(vec![expr_stmt(Expr::YieldStar {
                        value: bx(ident("inner")),
                    })]),
                ],
                catches: vec![catch("e", mk_switch_dispatch(vec![fin_call("cleanup")]))],
                note: Some("protected body (finally idiom)".to_string()),
                finally: None,
            },
            fin_call("cleanup"),
        ];
        let mut stats = FoldStats::default();
        fold_with_params_and_meta(&mut nodes, &[], &mut stats, &mut meta);
        (nodes, stats)
    };
    let (_, stats_ft_pos) = mk_ft_candidate(vec![fin_call("cleanup"), fin_call("after")]);
    assert_eq!(
        stats_ft_pos.finally_fold, 1,
        "positive control: removable prefix `[cleanup(), after()]` must synthesize `ft_fold_at` finally (#147)"
    );
    let (nodes_ft, stats_ft) = mk_ft_candidate(vec![
        fin_call("before"),
        fin_call("cleanup"),
        fin_call("after"),
    ]);
    assert_eq!(
        stats_ft.finally_fold, 0,
        "interior non-removable `yield*` cleanup `[before(), cleanup(), after()]` must decline `ft_fold_at` finally synthesis (#147): {nodes_ft:?}"
    );

    // 2. Post-try de-absorbed `finally` (`post_try_fold_at`):
    //    - Positive control: `[before(), cleanup()]` (removable suffix) -> `finally_fold == 1`!
    //    - Negative case: `[before(), cleanup(), after()]` (interior non-removable) -> `finally_fold == 0`!
    let mk_post_candidate = |cleanup_seq: Vec<SNode>| -> (Vec<SNode>, FoldStats) {
        let mut meta = CoroFoldMeta::default();
        let ys_marker = meta.register_ys_cleanup(cleanup_seq);
        let mut nodes = vec![
            SNode::Try {
                body: vec![
                    ys_marker,
                    run(vec![
                        expr_stmt(Expr::YieldStar {
                            value: bx(ident("inner")),
                        }),
                        phi_assign("err_p", Expr::Lit(Lit::Hole)),
                    ]),
                ],
                catches: vec![catch(
                    "e_raw",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e_raw".to_string(),
                        }),
                        phi_assign("err_p", tm("e_raw", 91)),
                    ])],
                )],
                note: None,
                finally: None,
            },
            run(vec![phi_decl("err_p", 92)]),
            fin_call("cleanup"),
            if_node(
                cmp(CmpOp::StrictNotEq, tm("err_p", 92), Expr::Lit(Lit::Hole)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err_p", 92)))])],
                vec![],
            ),
        ];
        let mut stats = FoldStats::default();
        fold_with_params_and_meta(&mut nodes, &[], &mut stats, &mut meta);
        (nodes, stats)
    };
    let (_, stats_post_pos) = mk_post_candidate(vec![fin_call("cleanup"), fin_call("after")]);
    assert_eq!(
        stats_post_pos.finally_fold, 1,
        "positive control: removable prefix `[cleanup(), after()]` must synthesize `post_try_fold_at` finally (#147)"
    );
    let (nodes_post_suf, stats_post_suf) =
        mk_post_candidate(vec![fin_call("before"), fin_call("cleanup")]);
    assert_eq!(
        stats_post_suf.finally_fold, 0,
        "suffix-only `[before(), cleanup()]` with unabsorbed `before()` must decline `post_try_fold_at` finally synthesis (#147): {nodes_post_suf:?}"
    );
    // Nested unmarked `ForOf` wrapping `[before(), cleanup()]` MUST also decline `finally`
    // synthesis so `cleanup()` never executes twice across synthesized `finally` + `__ys_ret$0`!
    {
        let mut meta_unmarked_outer = CoroFoldMeta::default();
        let ys_marker_unmarked =
            meta_unmarked_outer.register_ys_cleanup(vec![fin_call("before"), fin_call("cleanup")]);
        let mut unmarked_outer_nodes = vec![SNode::ForOf {
            is_await: false,
            binding: "x".to_string(),
            iter: ident("outer_unmarked"),
            body: vec![
                SNode::Try {
                    body: vec![
                        ys_marker_unmarked,
                        run(vec![
                            expr_stmt(Expr::YieldStar {
                                value: bx(ident("inner")),
                            }),
                            phi_assign("err_p", Expr::Lit(Lit::Hole)),
                        ]),
                    ],
                    catches: vec![catch(
                        "e_raw",
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: "e_raw".to_string(),
                            }),
                            phi_assign("err_p", tm("e_raw", 91)),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                run(vec![phi_decl("err_p", 92)]),
                fin_call("cleanup"),
                if_node(
                    cmp(CmpOp::StrictNotEq, tm("err_p", 92), Expr::Lit(Lit::Hole)),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err_p", 92)))])],
                    vec![],
                ),
            ],
        }];
        let mut stats_unmarked_outer = FoldStats::default();
        fold_with_params_and_meta(
            &mut unmarked_outer_nodes,
            &[],
            &mut stats_unmarked_outer,
            &mut meta_unmarked_outer,
        );
        assert_eq!(
            stats_unmarked_outer.finally_fold, 0,
            "nested unmarked ForOf + `[before(), cleanup()]` must decline finally synthesis to prevent double `cleanup()` execution (#147): {unmarked_outer_nodes:?}"
        );
    }
    let (nodes_post, stats_post) = mk_post_candidate(vec![
        fin_call("before"),
        fin_call("cleanup"),
        fin_call("after"),
    ]);
    assert_eq!(
        stats_post.finally_fold, 0,
        "interior non-removable `yield*` cleanup `[before(), cleanup(), after()]` must decline `post_try_fold_at` finally synthesis (#147): {nodes_post:?}"
    );

    // 3. Hermes `catch (e) { cleanup(); throw e; } cleanup();` (`hbc_legacy_gen`):
    //    - Positive control: `[cleanup(), after()]` -> `finally_fold == 1`!
    //    - Negative case: `[before(), cleanup(), after()]` -> `finally_fold == 0`!
    let mk_hbc_candidate = |cleanup_seq: Vec<SNode>| -> FoldStats {
        let mut meta = CoroFoldMeta::default();
        let ys_marker = meta.register_ys_cleanup(cleanup_seq);
        let mut body = vec![
            run(vec![decl(
                "g",
                10,
                Expr::CreateGenerator { func: bx(undef()) },
            )]),
            if_node(
                cmp(
                    CmpOp::StrictEq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    num(0.0),
                ),
                vec![run(vec![Leaf::Raw(Stmt::Return(Some(undef())))])],
                vec![
                    SNode::Try {
                        body: vec![
                            ys_marker,
                            run(vec![expr_stmt(Expr::YieldStar {
                                value: bx(ident("inner")),
                            })]),
                        ],
                        catches: vec![catch(
                            "e",
                            vec![
                                fin_call("cleanup"),
                                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 11)))]),
                            ],
                        )],
                        note: None,
                        finally: None,
                    },
                    fin_call("cleanup"),
                    run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
                ],
            ),
        ];
        let mut stats = FoldStats::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut body,
            erek_ir::module::FunctionKind::Generator,
            &mut stats,
            &mut meta,
        );
        stats
    };
    assert_eq!(
        mk_hbc_candidate(vec![fin_call("cleanup"), fin_call("after")]).finally_fold,
        1,
        "positive control: Hermes `catch (e) {{ cleanup(); throw e; }} cleanup();` must fold when `[cleanup(), after()]` is removable"
    );
    assert_eq!(
        mk_hbc_candidate(vec![
            fin_call("before"),
            fin_call("cleanup"),
            fin_call("after"),
        ])
        .finally_fold,
        0,
        "Hermes `catch (e) {{ cleanup(); throw e; }} cleanup();` must decline finally synthesis on interior `[before(), cleanup(), after()]` (#147)"
    );

    // 4. Prefix with def-use dependency into suffix (including named `Expr::SelfFunction` /
    //    `Expr::GlobalThis` reference accounting, M1) MUST also decline synthesis when
    //    reconciliation cannot strip the prefix:
    let fin_with_decl = |vid: u32| {
        run(vec![
            decl("genSelf", vid, num(1.0)),
            expr_stmt(call1(ident("cleanup"), tm("genSelf", vid))),
        ])
    };
    let mut meta_dep = CoroFoldMeta::default();
    let ys_marker_dep = meta_dep.register_ys_cleanup(vec![
        fin_with_decl(301),
        run(vec![expr_stmt(Expr::Call {
            callee: bx(ident("after")),
            this: None,
            args: vec![Expr::SelfFunction("genSelf".to_string()), Expr::GlobalThis],
            kind: CallKind::Dynamic,
        })]),
    ]);
    let mut nodes_dep = vec![
        SNode::Try {
            body: vec![
                ys_marker_dep,
                run(vec![expr_stmt(Expr::YieldStar {
                    value: bx(ident("inner")),
                })]),
            ],
            catches: vec![catch("e", mk_switch_dispatch(vec![fin_with_decl(302)]))],
            note: Some("protected body (finally idiom)".to_string()),
            finally: None,
        },
        fin_with_decl(303),
    ];
    let mut stats_dep = FoldStats::default();
    fold_with_params_and_meta(&mut nodes_dep, &[], &mut stats_dep, &mut meta_dep);
    assert_eq!(
        stats_dep.finally_fold, 0,
        "prefix declaring `genSelf` referenced via `Expr::SelfFunction(\"genSelf\")` in suffix is non-removable and must decline finally synthesis (#147)"
    );
}

#[test]
fn reconcile_ys_return_cleanups_mints_collision_free_flag_names() {
    // 1. Unabsorbed pending cleanup already references `__ys_ret$0` (and `__ys_err$0`):
    //    reconciliation MUST mint `__ys_ret$1` and `__ys_err$1` without capturing `__ys_ret$0`.
    let mut meta = CoroFoldMeta::default();
    let marker = meta.register_ys_cleanup(vec![run(vec![expr_stmt(Expr::Call {
        callee: bx(ident("observe")),
        this: None,
        args: vec![ident("__ys_ret$0"), ident("__ys_err$0")],
        kind: CallKind::Dynamic,
    })])]);
    let mut nodes = vec![
        marker,
        run(vec![expr_stmt(Expr::YieldStar {
            value: bx(ident("inner")),
        })]),
    ];
    reconcile_ys_return_cleanups(&mut nodes, &mut meta);

    let mut decl_names = BTreeSet::new();
    let mut catch_bindings = BTreeSet::new();
    let mut saw_preserved_cleanup_ref = false;
    let mut stack: Vec<&[SNode]> = vec![&nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        if let Leaf::Decl { name, .. } = l {
                            decl_names.insert(name.clone());
                        }
                        if matches!(
                            l,
                            Leaf::Raw(Stmt::Expr(Expr::Call { args, .. }))
                                if args.first() == Some(&ident("__ys_ret$0"))
                                    && args.get(1) == Some(&ident("__ys_err$0"))
                        ) {
                            saw_preserved_cleanup_ref = true;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        if let Some(b) = &c.binding {
                            catch_bindings.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                _ => {}
            }
        }
    }
    assert!(
        !decl_names.contains("__ys_ret$0") && decl_names.contains("__ys_ret$1"),
        "expected collision-free `__ys_ret$1` declaration without shadowing `__ys_ret$0`: decls={decl_names:?}, nodes={nodes:?}"
    );
    assert!(
        !catch_bindings.contains("__ys_err$0") && catch_bindings.contains("__ys_err$1"),
        "expected collision-free `__ys_err$1` catch binding: catches={catch_bindings:?}"
    );
    assert!(
        saw_preserved_cleanup_ref,
        "cleanup call `observe(__ys_ret$0, __ys_err$0)` must remain intact: {nodes:?}"
    );

    // 2. Partial absorption where `__ys_ret$0` is in pending cleanup AND `__ys_ret$1`
    //    is a formal parameter in `meta.param_names`: both the inner arming site and the
    //    outer deferred `try/finally` wrapper MUST share the exact minted `__ys_ret$2`!
    let mut meta_partial = CoroFoldMeta {
        param_names: ["__ys_ret$1".to_string(), "__ys_arm$0".to_string()]
            .into_iter()
            .collect(),
        ..CoroFoldMeta::default()
    };
    let fin_step = run(vec![expr_stmt(call0(ident("inner_fin")))]);
    let marker_partial = meta_partial.register_ys_cleanup(vec![
        fin_step.clone(),
        run(vec![expr_stmt(call1(
            ident("outer_only"),
            ident("__ys_ret$0"),
        ))]),
    ]);
    let mut nodes_partial = vec![SNode::Try {
        body: vec![
            marker_partial,
            run(vec![expr_stmt(Expr::YieldStar {
                value: bx(ident("inner")),
            })]),
        ],
        catches: Vec::new(),
        note: None,
        finally: Some(vec![fin_step]),
    }];
    reconcile_ys_return_cleanups(&mut nodes_partial, &mut meta_partial);

    let mut partial_decls = BTreeSet::new();
    let mut partial_assign_targets = BTreeSet::new();
    walk_leaves(&nodes_partial, &mut |l| match l {
        Leaf::Decl { name, .. } => {
            partial_decls.insert(name.clone());
        }
        Leaf::Assign { target, .. } => {
            partial_assign_targets.insert(target.clone());
        }
        _ => {}
    });
    assert!(
        !partial_decls.contains("__ys_ret$0")
            && !partial_decls.contains("__ys_ret$1")
            && partial_decls.contains("__ys_ret$2"),
        "expected deferred wrapper to mint `__ys_ret$2` skipping cleanup ref `__ys_ret$0` and param `__ys_ret$1`: {partial_decls:?}"
    );
    assert!(
        !partial_decls.contains("__ys_arm$0") && partial_decls.contains("__ys_arm$1"),
        "expected arming wrapper to skip param `__ys_arm$0` and mint `__ys_arm$1`: {partial_decls:?}"
    );
    assert!(
        partial_assign_targets.contains("__ys_ret$2"),
        "inner arming site must assign the exact shared `__ys_ret$2` flag: {partial_assign_targets:?}"
    );
}

#[test]
fn euler_name_spans_seq_id_parity_and_boundary_containment() {
    use crate::folds::control::compute_name_euler_spans;
    use crate::folds::fold_snode_vecs_postorder_with_seq_id;

    // Build an AST covering `If`, `Try` (`body` + `CatchClause.binding` + `finally`),
    // `ForOf`, and `Switch` to verify 1-for-1 `seq_id` correspondence and exact
    // inside/outside boundary timestamps.
    let mut tree = vec![
        if_node(
            ident("if_cond_only"),
            vec![run(vec![decl("then_local", 1, Expr::GlobalThis)])],
            vec![SNode::Try {
                body: vec![run(vec![expr_stmt(call1(
                    ident("try_fn"),
                    Expr::SelfFunction("self_in_try".to_string()),
                ))])],
                catches: vec![catch(
                    "catch_bound",
                    vec![run(vec![expr_stmt(call1(
                        ident("use_catch"),
                        ident("catch_bound"),
                    ))])],
                )],
                note: None,
                finally: Some(vec![SNode::ForOf {
                    is_await: false,
                    binding: "loop_item".to_string(),
                    iter: ident("loop_iter"),
                    body: vec![run(vec![expr_stmt(call1(
                        ident("body_fn"),
                        ident("body_local"),
                    ))])],
                }]),
            }],
        ),
        SNode::Switch {
            disc: ident("sw_disc"),
            cases: vec![SwitchCase {
                tests: vec![ident("case_test")],
                body: vec![run(vec![decl("case_local", 2, num(7.0))])],
            }],
        },
    ];

    let spans = compute_name_euler_spans(&tree);
    let mut seen_ids = Vec::new();
    let total = fold_snode_vecs_postorder_with_seq_id(&mut tree, |_seq, seq_id| {
        seen_ids.push(seq_id);
    });
    assert_eq!(total as usize, spans.seq_count());
    let mut sorted_ids = seen_ids.clone();
    sorted_ids.sort_unstable();
    assert_eq!(
        sorted_ids,
        (0..total).collect::<Vec<u32>>(),
        "every preorder seq_id 0..total must be visited exactly once"
    );

    // Preorder seq_ids:
    // 0: root
    // 1: If.then
    // 2: If.otherwise
    // 3: Try.body
    // 4: Try.catches[0].body
    // 5: Try.finally
    // 6: ForOf.body
    // 7: Switch.cases[0].body
    assert_eq!(total, 8);
    assert!(!spans.has_reference_outside_seq("then_local", 1));
    assert!(spans.has_reference_outside_seq("then_local", 2));
    assert!(spans.has_reference_outside_seq("if_cond_only", 1));
    assert!(!spans.has_reference_outside_seq("if_cond_only", 0));

    // `CatchClause.binding` ("catch_bound") is inside `catches[0].body` (seq 4)
    // and inside `If.otherwise` (seq 2), and outside `Try.body` (seq 3).
    assert!(!spans.has_reference_outside_seq("catch_bound", 4));
    assert!(!spans.has_reference_outside_seq("catch_bound", 2));
    assert!(spans.has_reference_outside_seq("catch_bound", 3));

    // `ForOf.binding` ("loop_item") and `ForOf.iter` ("loop_iter") sit on the `ForOf`
    // header in `Try.finally` (seq 5), strictly outside `ForOf.body` (seq 6)!
    assert!(spans.has_reference_outside_seq("loop_item", 6));
    assert!(spans.has_reference_outside_seq("loop_iter", 6));
    assert!(!spans.has_reference_outside_seq("loop_item", 5));
    assert!(!spans.has_reference_outside_seq("body_local", 6));

    // `Switch.disc` and `case.tests` sit outside `cases[0].body` (seq 7).
    assert!(spans.has_reference_outside_seq("sw_disc", 7));
    assert!(spans.has_reference_outside_seq("case_test", 7));
    assert!(!spans.has_reference_outside_seq("case_local", 7));

    // `Expr::GlobalThis` ("globalThis") in seq 1 and `Expr::SelfFunction("self_in_try")` in seq 3:
    assert!(!spans.has_reference_outside_seq("globalThis", 1));
    assert!(spans.has_reference_outside_seq("globalThis", 3));
    assert!(!spans.has_reference_outside_seq("self_in_try", 3));
    assert!(spans.has_reference_outside_seq("self_in_try", 1));

    // Also verify 5,000-deep nested `SNode::Block` chain directly on a 256 KiB thread stack:
    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("euler-5000-blocks-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let mut cur = vec![
                    SNode::Try {
                        body: vec![run(vec![
                            expr_stmt(call0(ident("work"))),
                            phi_assign("err_p", Expr::Lit(Lit::Hole)),
                        ])],
                        catches: vec![catch(
                            "e_raw",
                            vec![run(vec![
                                Leaf::Raw(Stmt::CatchBind {
                                    name: "e_raw".to_string(),
                                }),
                                phi_assign("err_p", tm("e_raw", 90_000)),
                            ])],
                        )],
                        note: None,
                        finally: None,
                    },
                    run(vec![
                        phi_decl("err_p", 90_001),
                        decl("inner_fin_only", 90_002, num(1.0)),
                        expr_stmt(call1(ident("sink"), tm("inner_fin_only", 90_002))),
                    ]),
                    if_node(
                        cmp(
                            CmpOp::StrictNotEq,
                            tm("err_p", 90_001),
                            Expr::Lit(Lit::Hole),
                        ),
                        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err_p", 90_001)))])],
                        vec![],
                    ),
                ];
                for level in (0..5_000u32).rev() {
                    let nm = format!("lvl_tmp_{level}");
                    cur = vec![SNode::Block(vec![
                        run(vec![decl(&nm, level + 1, num(f64::from(level)))]),
                        SNode::Block(cur),
                    ])];
                }
                let mut stats = FoldStats::default();
                fold(&mut cur, &mut stats);
                assert_eq!(stats.finally_fold, 1);
            })
            .expect("spawn 256 KiB thread");
        handle
            .join()
            .expect("5,000-deep SNode::Block Euler fold must succeed on 256 KiB stack");
    });
}
