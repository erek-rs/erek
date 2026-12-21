//! Generator (`function*`), `async` driver/machine (`await`), and async-generator (`async function*`) unit tests.

use super::*;

/// The mode dispatch on `m`: `if (m == 0) return r; if (m == 1)
/// throw r; <continuation>`.
fn gen_dispatch(m: &str, mv: u32, r: &str, rv: u32, cont: Vec<SNode>) -> SNode {
    if_node(
        cmp(CmpOp::Eq, tm(m, mv), num(0.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm(r, rv))))])],
        vec![if_node(
            cmp(CmpOp::Eq, tm(m, mv), num(1.0)),
            vec![run(vec![
                Leaf::Raw(Stmt::Throw(tm(r, rv))),
                Leaf::Raw(Stmt::Unreachable),
            ])],
            cont,
        )],
    )
}

/// A generator body: the entry site, one yield point whose resume
/// value is used (`const r1 = yield v`), and one whose is not.
/// Each site is ONE run: `[yield-stmt, r = ResumeGenerator(g),
/// m = GetResumeMode(g)]` followed by the mode dispatch sibling.
fn generator_body() -> Vec<SNode> {
    let site = |pre: Leaf, r: &str, rv: u32, m: &str, mv: u32| {
        run(vec![
            pre,
            decl(
                r,
                rv,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 50)),
                },
            ),
            decl(
                m,
                mv,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 50)),
                },
            ),
        ])
    };
    let yield_stmt = |v: &str| {
        expr_stmt(Expr::Yield {
            value: bx(Expr::IterResultObj {
                value: bx(ident(v)),
                done: bx(boolean(false)),
            }),
        })
    };
    vec![
        run(vec![
            decl(
                "g",
                50,
                Expr::CreateGenerator {
                    func: bx(closure("f")),
                },
            ),
            expr_stmt(Expr::Yield { value: bx(undef()) }),
            decl(
                "r0",
                51,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 50)),
                },
            ),
            decl(
                "m0",
                52,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 50)),
                },
            ),
        ]),
        gen_dispatch("m0", 52, "r0", 51, vec![]),
        site(yield_stmt("v"), "r1", 53, "m1", 54),
        gen_dispatch("m1", 54, "r1", 53, vec![run(vec![expr_stmt(tm("r1", 53))])]),
        site(yield_stmt("w"), "r2", 55, "m2", 56),
        gen_dispatch(
            "m2",
            56,
            "r2",
            55,
            vec![run(vec![expr_stmt(ident("cont"))])],
        ),
    ]
}

#[test]
fn generator_machine_fold_positive() {
    let mut nodes = generator_body();
    let mut stats = FoldStats::default();
    generator_machine_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.gen_driver_entry, 1);
    assert_eq!(stats.gen_driver_sites, 3);
    assert_eq!(stats.gen_driver_bound, 1);
    // The funcObj temp is swept once nothing references it.
    assert!(!nodes_use_temp(&nodes, ValueId::new(50)));
    // The bound yield keeps its resume temp as a declare.
    let bound = nodes.iter().any(|n| {
        matches!(
            n,
            SNode::Stmts(run) if run.iter().any(|l| matches!(
                l,
                Leaf::Raw(Stmt::Declare {
                    name,
                    value: Expr::Yield { .. },
                    ..
                }) if name == "r1"
            ))
        )
    });
    assert!(bound, "{nodes:?}");
    // The unbound yield is a bare expression statement.
    let bare = nodes.iter().any(|n| {
        matches!(
            n,
            SNode::Stmts(run) if run.iter().any(|l| matches!(
                l,
                Leaf::Raw(Stmt::Expr(Expr::Yield { value }))
                    if value.as_ref() == &ident("w")
            ))
        )
    });
    assert!(bare, "{nodes:?}");
    // Non-generator kinds are a no-op.
    let mut nodes = generator_body();
    let before = nodes.clone();
    let mut stats = FoldStats::default();
    generator_machine_fold(&mut nodes, FunctionKind::Function, &mut stats);
    assert_eq!(nodes, before);
    assert_eq!(stats.gen_driver_sites, 0);
    // Two CreateGenerator temps are not the vendor shape.
    let mut nodes = generator_body();
    let SNode::Stmts(entry) = &mut nodes[0] else {
        unreachable!()
    };
    entry.push(decl(
        "g2",
        90,
        Expr::CreateGenerator {
            func: bx(closure("h")),
        },
    ));
    let mut stats = FoldStats::default();
    generator_machine_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.gen_driver_sites, 0);
    // The entry gate: the dispatch must follow the pair.
    let mut nodes = generator_body();
    nodes[1] = run(vec![expr_stmt(ident("not_a_dispatch"))]);
    let mut stats = FoldStats::default();
    generator_machine_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.gen_driver_entry, 0);
}

#[test]
fn generator_entry_nested_in_regions() {
    // entry_site_matches recurses through if/loop/try regions.
    for wrap in [
        |site: Vec<SNode>| vec![if_node(ident("c"), site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::While {
                label: None,
                cond: Some(ident("c")),
                body: site,
            }]
        },
        |site: Vec<SNode>| {
            vec![SNode::Labeled {
                label: "l".to_string(),
                body: site,
            }]
        },
        |site: Vec<SNode>| vec![try_node(site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::Try {
                body: vec![],
                catches: vec![catch("e", site)],
                note: None,
                finally: Some(vec![]),
            }]
        },
    ] {
        let mut nodes = wrap(generator_body());
        let mut stats = FoldStats::default();
        generator_machine_fold(&mut nodes, FunctionKind::Generator, &mut stats);
        assert_eq!(stats.gen_driver_entry, 1, "nested entry gate");
    }
}

#[test]
fn generator_driver_site_bail_pins() {
    let body = generator_body();
    let mut cx = GenDriverCx {
        genobj: ValueId::new(50),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
    };
    assert!(match_driver_site(&body, 0, &mut cx).is_some());
    assert!(match_driver_site(&body, 2, &mut cx).is_some());
    // The site must be a statement run…
    assert!(match_driver_site(&[SNode::Honest("h".to_string())], 0, &mut cx).is_none());
    // … ending in the ResumeGenerator/GetResumeMode pair.
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site.pop();
    assert!(match_driver_site(&bad, 0, &mut cx).is_none());
    // … on the SAME genobj temp.
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site[3] = decl(
        "m0",
        52,
        Expr::GeneratorDriver {
            resume: false,
            genobj: bx(tm("other", 99)),
        },
    );
    assert!(match_driver_site(&bad, 0, &mut cx).is_none());
    // The pre leaf must be a yield…
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site[1] = expr_stmt(ident("x"));
    assert!(match_driver_site(&bad, 0, &mut cx).is_none());
    // … wrapping a `done: false` iter-result at a real yield point…
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[2] else {
        unreachable!()
    };
    site[0] = expr_stmt(Expr::Yield {
        value: bx(Expr::IterResultObj {
            value: bx(ident("v")),
            done: bx(boolean(true)),
        }),
    });
    assert!(match_driver_site(&bad, 2, &mut cx).is_none());
    // … or the entry undefined, and the entry's run must declare the
    // genobj it suspends.
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site.remove(0);
    assert!(!entry_site_matches(&bad, &mut cx));
}

#[test]
fn generator_dispatch_bail_pins() {
    let mut consumed = BTreeSet::new();
    let env = BTreeMap::new();
    let ok = gen_dispatch("m", 52, "r", 51, vec![run(vec![expr_stmt(ident("cont"))])]);
    let cont = match_dispatch(&ok, ValueId::new(52), ValueId::new(51), &env, &mut consumed);
    assert_eq!(cont, Some(vec![run(vec![expr_stmt(ident("cont"))])]));
    // The dispatch node must be an if.
    assert!(
        match_dispatch(
            &SNode::Honest("h".to_string()),
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed,
        )
        .is_none()
    );
    // … on a `mode == number` test…
    let bad = if_node(ident("c"), vec![], vec![]);
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // … of the matched mode temp…
    let bad = if_node(
        cmp(CmpOp::Eq, tm("other", 99), num(0.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // … with a resolvable immediate (a literal or known const temp).
    let bad = if_node(
        cmp(CmpOp::Eq, tm("m", 52), tm("c", 98)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    let bad = if_node(
        cmp(CmpOp::Eq, tm("m", 52), call0(ident("f"))),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // Only RETURN(0)/THROW(1) cases…
    let bad = if_node(
        cmp(CmpOp::Eq, tm("m", 52), num(5.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // … each once: a second RETURN test mid-chain bails.
    let bad = if_node(
        cmp(CmpOp::Eq, tm("m", 52), num(0.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![if_node(
            cmp(CmpOp::Eq, tm("m", 52), num(0.0)),
            vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
            vec![],
        )],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // The chain descends through a pure-const run (the optimized
    // profile) but nothing else.
    let env: BTreeMap<ValueId, u64> = [(ValueId::new(98), 1.0f64.to_bits())].into_iter().collect();
    let good = if_node(
        cmp(CmpOp::Eq, tm("m", 52), num(0.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![
            run(vec![decl("c1", 98, num(1.0))]),
            if_node(
                cmp(CmpOp::Eq, tm("m", 52), tm("c1", 98)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 51)))])],
                vec![run(vec![expr_stmt(ident("cont"))])],
            ),
        ],
    );
    let cont = match_dispatch(
        &good,
        ValueId::new(52),
        ValueId::new(51),
        &env,
        &mut consumed,
    );
    assert_eq!(cont, Some(vec![run(vec![expr_stmt(ident("cont"))])]));
    assert!(consumed.contains(&ValueId::new(98)));
    let bad = if_node(
        cmp(CmpOp::Eq, tm("m", 52), num(0.0)),
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
        vec![run(vec![decl("c1", 98, ident("not_a_const"))])],
    );
    assert!(
        match_dispatch(
            &bad,
            ValueId::new(52),
            ValueId::new(51),
            &env,
            &mut consumed
        )
        .is_none()
    );
    // mode_test: polarity wraps and operand order.
    let (bits, pos) = mode_test(
        &isfalse(cmp(CmpOp::Eq, num(1.0), tm("m", 52))),
        ValueId::new(52),
        &env,
        &mut consumed,
    )
    .expect("wrapped reversed");
    assert_eq!(f64::from_bits(bits), 1.0);
    assert!(!pos);
    let (.., pos) = mode_test(
        &istrue(cmp(CmpOp::Eq, tm("m", 52), num(0.0))),
        ValueId::new(52),
        &env,
        &mut consumed,
    )
    .unwrap();
    assert!(pos);
    assert!(mode_test(&ident("c"), ValueId::new(52), &env, &mut consumed).is_none());
    // check_return_arm / check_throw_arm shapes.
    let resume = ValueId::new(51);
    assert!(
        check_return_arm(
            &[run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))])],
            resume
        )
        .is_some()
    );
    // … with dead loop-bookkeeping breaks after the return.
    assert!(
        check_return_arm(
            &[
                run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))]),
                SNode::Break { label: None },
            ],
            resume,
        )
        .is_some()
    );
    assert!(check_return_arm(&[SNode::Honest("h".to_string())], resume).is_none());
    assert!(
        check_return_arm(
            &[
                run(vec![Leaf::Raw(Stmt::Return(Some(tm("r", 51))))]),
                run(vec![expr_stmt(ident("x"))]),
            ],
            resume,
        )
        .is_none()
    );
    assert!(
        check_return_arm(
            &[run(vec![Leaf::Raw(Stmt::Return(Some(tm("x", 99))))])],
            resume
        )
        .is_none()
    );
    assert!(check_return_arm(&[run(vec![expr_stmt(ident("x"))])], resume).is_none());
    assert!(check_throw_arm(&[run(vec![Leaf::Raw(Stmt::Throw(tm("r", 51)))])], resume).is_some());
    assert!(
        check_throw_arm(
            &[run(vec![
                Leaf::Raw(Stmt::Throw(tm("r", 51))),
                Leaf::Raw(Stmt::Unreachable),
            ])],
            resume,
        )
        .is_some()
    );
    assert!(check_throw_arm(&[SNode::Honest("h".to_string())], resume).is_none());
    assert!(check_throw_arm(&[run(vec![Leaf::Raw(Stmt::Throw(tm("x", 99)))])], resume).is_none());
    assert!(check_throw_arm(&[run(vec![expr_stmt(ident("x"))])], resume).is_none());
    // resolve_num directly.
    assert_eq!(
        resolve_num(&num(2.0), &env, &mut consumed),
        Some(2.0f64.to_bits())
    );
    assert_eq!(
        resolve_num(&tm("c1", 98), &env, &mut consumed),
        Some(1.0f64.to_bits())
    );
    assert_eq!(resolve_num(&tm("unknown", 97), &env, &mut consumed), None);
    assert_eq!(resolve_num(&ident("x"), &env, &mut consumed), None);
}

// ── N68/G6: the async-completion fold ──────────────────────────

#[test]
fn async_driver_fold_direct_and_temp_forms() {
    // The inlined form: `return asyncDriver(v)` directly.
    for (resolve, is_throw) in [(true, false), (false, true)] {
        let mut nodes = vec![run(vec![Leaf::Raw(Stmt::Return(Some(
            Expr::AsyncDriver {
                resolve,
                value: bx(ident("v")),
            },
        )))])];
        let mut stats = FoldStats::default();
        async_driver_fold(&mut nodes, FunctionKind::Async, &mut stats);
        assert_eq!(stats.async_driver, 1);
        let SNode::Stmts(run) = &nodes[0] else {
            unreachable!()
        };
        if is_throw {
            assert!(matches!(&run[0], Leaf::Raw(Stmt::Throw(e)) if *e == ident("v")));
        } else {
            assert!(matches!(&run[0], Leaf::Raw(Stmt::Return(Some(e))) if *e == ident("v")));
        }
    }
    // The temp form: `const t = asyncDriver(v); return t;`.
    let mut nodes = vec![run(vec![
        decl(
            "t",
            60,
            Expr::AsyncDriver {
                resolve: true,
                value: bx(ident("v")),
            },
        ),
        Leaf::Raw(Stmt::Return(Some(tm("t", 60)))),
    ])];
    let mut stats = FoldStats::default();
    async_driver_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_driver, 1);
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert!(matches!(&got[0], Leaf::Raw(Stmt::Return(Some(e))) if *e == ident("v")));
    assert_eq!(got.len(), 1);
    // … and `reject` + `throw t`.
    let mut nodes = vec![run(vec![
        decl(
            "t",
            60,
            Expr::AsyncDriver {
                resolve: false,
                value: bx(ident("e")),
            },
        ),
        Leaf::Raw(Stmt::Return(Some(tm("t", 60)))),
    ])];
    let mut stats = FoldStats::default();
    async_driver_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.async_driver, 1);
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert!(matches!(&got[0], Leaf::Raw(Stmt::Throw(e)) if *e == ident("e")));
    // The temp form requires the adjacent return…
    let mut nodes = vec![run(vec![
        decl(
            "t",
            60,
            Expr::AsyncDriver {
                resolve: true,
                value: bx(ident("v")),
            },
        ),
        expr_stmt(ident("gap")),
        Leaf::Raw(Stmt::Return(Some(tm("t", 60)))),
    ])];
    let mut stats = FoldStats::default();
    async_driver_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_driver, 0);
    // … and no other uses of the temp.
    let mut nodes = vec![run(vec![
        decl(
            "t",
            60,
            Expr::AsyncDriver {
                resolve: true,
                value: bx(ident("v")),
            },
        ),
        Leaf::Raw(Stmt::Return(Some(tm("t", 60)))),
        expr_stmt(tm("t", 60)),
    ])];
    let mut stats = FoldStats::default();
    async_driver_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_driver, 0);
    // Non-async kinds are a no-op.
    let mut nodes = vec![run(vec![Leaf::Raw(Stmt::Return(Some(
        Expr::AsyncDriver {
            resolve: true,
            value: bx(ident("v")),
        },
    )))])];
    let mut stats = FoldStats::default();
    async_driver_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.async_driver, 0);
}

// ── N68: the async suspend/resume machine fold ─────────────────

#[test]
fn async_machine_fold_positive_with_const_env() {
    let mut nodes = async_body();
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 1);
    // The machinery, the entry temp, AND the consumed mode const
    // are all swept; the folded await + the continuation remain.
    assert_eq!(
        nodes,
        vec![
            run(vec![expr_stmt(Expr::Await {
                value: bx(ident("p")),
                uncaught: true,
            })]),
            run(vec![expr_stmt(ident("cont"))]),
        ],
        "{nodes:?}"
    );
    // A used resume temp binds at the await site (`const r = await p`).
    let mut nodes = async_body();
    let SNode::If { otherwise, .. } = &mut nodes[1] else {
        unreachable!()
    };
    otherwise[0] = run(vec![expr_stmt(tm("r", 13))]);
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 1);
    assert_eq!(stats.async_machine_bound, 1);
    assert!(matches!(
        &nodes[0],
        SNode::Stmts(run)
            if matches!(&run[0], Leaf::Raw(Stmt::Declare { name, value: Expr::Await { .. }, .. }) if name == "r")
    ));
    // The inlined form: the suspend carries the await directly.
    let mut nodes = async_body();
    let SNode::Stmts(site) = &mut nodes[0] else {
        unreachable!()
    };
    site.remove(2); // the await decl
    site[2] = expr_stmt(Expr::Yield {
        value: bx(Expr::Await {
            value: bx(ident("p")),
            uncaught: true,
        }),
    });
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 1);
    // The inlined mode test: no mode decl, GetResumeMode inline in
    // the condition; the throw arm throws an inlined ResumeGenerator.
    let mut nodes = async_body();
    let SNode::Stmts(site) = &mut nodes[0] else {
        unreachable!()
    };
    site.pop(); // the mode decl
    site.remove(4); // and the resume decl (the throw is inlined too)
    let SNode::If { cond, then, .. } = &mut nodes[1] else {
        unreachable!()
    };
    *cond = cmp(
        CmpOp::Eq,
        Expr::GeneratorDriver {
            resume: false,
            genobj: bx(tm("g", 10)),
        },
        tm("cn", 11),
    );
    then[0] = run(vec![Leaf::Raw(Stmt::Throw(Expr::GeneratorDriver {
        resume: true,
        genobj: bx(tm("g", 10)),
    }))]);
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 1);
    // Kind gate + entry gate.
    let mut nodes = async_body();
    let before = nodes.clone();
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Function, &mut stats);
    assert_eq!(nodes, before);
    let mut nodes = async_body();
    let SNode::Stmts(site) = &mut nodes[0] else {
        unreachable!()
    };
    site.remove(0); // no AsyncFunctionEnter temp
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 0);
    // Two entry temps are not the vendor shape.
    let mut nodes = async_body();
    let SNode::Stmts(site) = &mut nodes[0] else {
        unreachable!()
    };
    site.insert(
        1,
        decl(
            "g2",
            19,
            Expr::Fallback {
                op: "AsyncFunctionEnter",
                note: "entry protocol",
                operands: vec![],
            },
        ),
    );
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 0);
    // A funcObj use outside the machinery keeps everything loud.
    let mut nodes = async_body();
    nodes.push(run(vec![expr_stmt(call1(ident("f"), tm("g", 10)))]));
    let mut stats = FoldStats::default();
    async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 0);
}

#[test]
fn async_machine_await_site_and_dispatch_bails() {
    let mk_cx = |nodes: &Vec<SNode>| {
        let mut uses = BTreeMap::new();
        count_temp_uses(nodes, &mut uses);
        let mut const_env = BTreeMap::new();
        walk_leaves(nodes, &mut |l| {
            if let Leaf::Raw(Stmt::Declare {
                value: Expr::Lit(Lit::Number(bits)),
                value_id,
                ..
            }) = l
            {
                const_env.insert(*value_id, *bits);
            }
        });
        AsyncMachineCx {
            genobj: ValueId::new(10),
            aliases: [ValueId::new(10)].into_iter().collect(),
            exit_throws: BTreeSet::new(),
            const_env,
            consumed_consts: BTreeSet::new(),
            uses,
            decls: BTreeMap::new(),
            suspend_uses: BTreeMap::new(),
            folded_resumes: BTreeSet::new(),
        }
    };
    let body = async_body();
    let mut cx = mk_cx(&body);
    assert!(match_await_site(&body, 0, &mut cx).is_some());
    // The site must be a statement run.
    assert!(match_await_site(&[SNode::Honest("h".to_string())], 0, &mut cx).is_none());
    // … with a suspend before the pair…
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site.remove(3);
    let mut cx = mk_cx(&bad);
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // … whose declared await temp is used only by the suspend.
    let mut bad = body.clone();
    bad.push(run(vec![expr_stmt(tm("a", 12))]));
    let mut cx = mk_cx(&bad);
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // … and the await declare must precede it.
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site[2] = decl("a", 12, ident("p"));
    let mut cx = mk_cx(&bad);
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // The dispatch must follow (past phi-partition runs).
    let mut bad = body.clone();
    bad[1] = run(vec![expr_stmt(ident("not_a_dispatch"))]);
    let mut cx = mk_cx(&bad);
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // A phi-partition run between the site and the dispatch is
    // skipped by the offset walk.
    let mut good = body.clone();
    good.insert(1, run(vec![phi_assign("pb", tm("a", 12))]));
    // (the phi-assign use of `a` breaks the single-use rule, so
    // drop the check by using an unrelated value)
    let SNode::Stmts(part) = &mut good[1] else {
        unreachable!()
    };
    part[0] = phi_assign("pb", tm("z", 900));
    let mut cx = mk_cx(&good);
    let site = match_await_site(&good, 0, &mut cx).expect("dispatch past a phi partition");
    assert_eq!(site.dispatch_off, 2);

    // match_async_dispatch, directly.
    let mut cx = mk_cx(&body);
    let dispatch = if_node(
        cmp(CmpOp::Eq, tm("m", 14), num(1.0)),
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
        vec![run(vec![expr_stmt(ident("cont"))])],
    );
    assert!(
        match_async_dispatch(
            &dispatch,
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx
        )
        .is_some()
    );
    // The negative-polarity form puts the throw in the else arm.
    let dispatch_neg = if_node(
        isfalse(cmp(CmpOp::Eq, tm("m", 14), num(1.0))),
        vec![run(vec![expr_stmt(ident("cont"))])],
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
    );
    assert!(
        match_async_dispatch(
            &dispatch_neg,
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx
        )
        .is_some()
    );
    // Not an if / not a compare / not the mode operand / not THROW.
    assert!(
        match_async_dispatch(
            &SNode::Honest("h".to_string()),
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_none()
    );
    assert!(
        match_async_dispatch(
            &if_node(ident("c"), vec![], vec![]),
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_none()
    );
    assert!(
        match_async_dispatch(
            &if_node(cmp(CmpOp::Eq, tm("x", 99), num(1.0)), vec![], vec![]),
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_none()
    );
    assert!(
        match_async_dispatch(
            &if_node(
                cmp(CmpOp::Eq, tm("m", 14), num(0.0)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
                vec![],
            ),
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_none()
    );
    // A THROW arm matching neither check refuses the site.
    assert!(
        match_async_dispatch(
            &if_node(
                cmp(CmpOp::Eq, tm("m", 14), num(1.0)),
                vec![run(vec![expr_stmt(ident("x"))])],
                vec![],
            ),
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_none()
    );
}

#[test]
fn async_machine_throw_and_break_arms() {
    let genobj: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    // check_async_throw_arm shapes.
    assert!(
        check_async_throw_arm(
            &[run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_some()
    );
    // … with the dead marker, pure phi partitions, and dead breaks.
    assert!(
        check_async_throw_arm(
            &[
                run(vec![phi_assign("p", tm("z", 900))]),
                run(vec![
                    Leaf::Raw(Stmt::Throw(tm("r", 13))),
                    Leaf::Raw(Stmt::Unreachable),
                ]),
                SNode::Break { label: None },
            ],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_some()
    );
    // Impure `PhiAssign` RHS (including `exceptional: true`) inside throw arm MUST bail (#147).
    assert!(
        check_async_throw_arm(
            &[run(vec![
                exc_assign("p_exc", call0(ident("evilCall"))),
                Leaf::Raw(Stmt::Throw(tm("r", 13))),
            ])],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_none()
    );
    // … or the inlined ResumeGenerator when nothing was declared.
    assert!(
        check_async_throw_arm(
            &[run(vec![Leaf::Raw(Stmt::Throw(Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 10)),
            }))])],
            None,
            &genobj,
        )
        .is_some()
    );
    // Two significant runs / a wrong temp / no throw at all bail.
    assert!(
        check_async_throw_arm(
            &[
                run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))]),
                run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))]),
            ],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_none()
    );
    assert!(
        check_async_throw_arm(
            &[run(vec![Leaf::Raw(Stmt::Throw(tm("x", 99)))])],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_none()
    );
    assert!(check_async_throw_arm(&[], Some(ValueId::new(13)), &genobj).is_none());
    assert!(
        check_async_throw_arm(
            &[if_node(ident("c"), vec![], vec![])],
            Some(ValueId::new(13)),
            &genobj,
        )
        .is_none()
    );
    // check_async_break_arm: the loop-exit routing needs the
    // pre-verified continuation throw.
    let cx = AsyncMachineCx {
        genobj: ValueId::new(10),
        aliases: genobj.clone(),
        exit_throws: [ValueId::new(13)].into_iter().collect(),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        uses: BTreeMap::new(),
        decls: BTreeMap::new(),
        suspend_uses: BTreeMap::new(),
        folded_resumes: BTreeSet::new(),
    };
    assert!(
        check_async_break_arm(
            &[
                run(vec![phi_assign("p", tm("z", 900))]),
                SNode::Break { label: None }
            ],
            Some(ValueId::new(13)),
            &cx,
        )
        .is_some()
    );
    assert!(check_async_break_arm(&[], Some(ValueId::new(13)), &cx).is_none());
    assert!(
        check_async_break_arm(
            &[SNode::Break {
                label: Some("l".to_string()),
            }],
            Some(ValueId::new(13)),
            &cx,
        )
        .is_none()
    );
    assert!(
        check_async_break_arm(
            &[run(vec![expr_stmt(ident("x"))])],
            Some(ValueId::new(13)),
            &cx,
        )
        .is_none()
    );
    let cx_missing = AsyncMachineCx {
        exit_throws: BTreeSet::new(),
        ..cx
    };
    assert!(
        check_async_break_arm(
            &[SNode::Break { label: None }],
            Some(ValueId::new(13)),
            &cx_missing,
        )
        .is_none()
    );
    assert!(check_async_break_arm(&[SNode::Break { label: None }], None, &cx_missing).is_none());
}

#[test]
fn async_machine_alias_and_sweep_machinery() {
    // funcobj_aliases: the phi-alias closure of the funcObj.
    let nodes = vec![run(vec![
        phi_decl("p1", 20),
        phi_decl("p2", 21),
        phi_decl("p3", 22),
        phi_decl("dead", 23),
        phi_assign("p1", tm("g", 10)),  // real source
        phi_assign("p2", tm("p1", 20)), // chained alias
        phi_assign("p2", tm("p2", 21)), // self-assign: neutral
        phi_assign("p3", ident("x")),   // foreign source: not an alias
    ])];
    let aliases = funcobj_aliases(&nodes, ValueId::new(10));
    assert!(aliases.contains(&ValueId::new(20)));
    assert!(aliases.contains(&ValueId::new(21)));
    assert!(!aliases.contains(&ValueId::new(22)));
    assert!(!aliases.contains(&ValueId::new(23)));
    // funcobj_uses_are_machinery: genobj-slot operands and phi
    // routing are machinery; anything richer is not.
    let ok = vec![
        run(vec![decl(
            "r",
            30,
            Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 10)),
            },
        )]),
        run(vec![phi_assign("p1", tm("g", 10))]),
    ];
    assert!(funcobj_uses_are_machinery(&ok, &aliases));
    let bad = vec![run(vec![expr_stmt(call1(ident("f"), tm("g", 10)))])];
    assert!(!funcobj_uses_are_machinery(&bad, &aliases));
    let bad = vec![run(vec![phi_assign("p1", call1(ident("f"), tm("g", 10)))])];
    assert!(!funcobj_uses_are_machinery(&bad, &aliases));
    let bad = vec![run(vec![decl(
        "r",
        30,
        Expr::GeneratorDriver {
            resume: true,
            genobj: bx(call1(ident("f"), tm("g", 10))),
        },
    )])];
    assert!(!funcobj_uses_are_machinery(&bad, &aliases));
    // sweep_async_machinery: the dead bookkeeping web goes away.
    let mut nodes = vec![run(vec![
        phi_decl("pa", 20),
        phi_assign("pa", tm("g", 10)),
        decl("c0", 24, num(1.0)),
    ])];
    let consumed: BTreeSet<ValueId> = [ValueId::new(24)].into_iter().collect();
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &consumed);
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert!(got.is_empty(), "the whole web stripped: {got:?}");
    // A live alias (a phi read elsewhere) keeps the web.
    let mut nodes = vec![run(vec![
        phi_decl("pa", 20),
        phi_assign("pa", tm("g", 10)),
        expr_stmt(tm("pa", 20)),
    ])];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10), ValueId::new(20)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(got.len(), 3, "live alias keeps everything: {got:?}");
    // A chain feeding a live alias stays alive transitively.
    let mut nodes = vec![run(vec![
        phi_decl("pa", 20),
        phi_decl("pb", 21),
        phi_assign("pa", tm("g", 10)),
        phi_assign("pb", tm("pa", 20)),
        expr_stmt(tm("pb", 21)),
    ])];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10), ValueId::new(20), ValueId::new(21)]
        .into_iter()
        .collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(got.len(), 5, "transitively alive: {got:?}");
    // An alias-valued assign into a dead non-alias phi loses just
    // the assign.
    let mut nodes = vec![
        run(vec![phi_decl("pa", 20), phi_assign("pa", tm("g", 10))]),
        run(vec![phi_decl("pb", 21), phi_assign("pb", tm("g", 10))]),
    ];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert!(got.is_empty(), "dead alias phi stripped: {got:?}");
    // The non-alias phi run kept its assign-less decl… wait: `pb`
    // has no PhiDecl — only the assign, which is stripped.
    let SNode::Stmts(got) = &nodes[1] else {
        unreachable!()
    };
    assert!(got.is_empty(), "{got:?}");
    // A richer phi-assign value reading an alias is a real use.
    let mut nodes = vec![run(vec![phi_assign("pa", call1(ident("f"), tm("g", 10)))])];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(got.len(), 1, "a real use keeps the assign");
}

#[test]
fn loop_exit_throw_collection() {
    // The continuation-throw collector descends past phi partitions
    // and try wrappers, and recurses into every region kind.
    let t = || tm("rt", 40);
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        SNode::Honest("h".to_string()),
        run(vec![phi_assign("p", tm("z", 900))]),
        run(vec![Leaf::Raw(Stmt::Throw(t()))]),
    ];
    let out = collect_loop_exit_throws(&nodes);
    assert!(out.contains(&ValueId::new(40)), "{out:?}");
    // A loop inside a region whose OWN continuation has nothing:
    // the search ascends the stack.
    let nodes = vec![
        SNode::Try {
            body: vec![
                SNode::If {
                    cond: ident("c"),
                    then: vec![SNode::While {
                        label: None,
                        cond: None,
                        body: vec![],
                    }],
                    otherwise: vec![],
                },
                SNode::DoWhile {
                    label: None,
                    body: vec![],
                    cond: ident("d"),
                },
                SNode::Labeled {
                    label: "l".to_string(),
                    body: vec![SNode::While {
                        label: None,
                        cond: None,
                        body: vec![],
                    }],
                },
            ],
            catches: vec![catch(
                "e",
                vec![SNode::While {
                    label: None,
                    cond: None,
                    body: vec![],
                }],
            )],
            note: None,
            finally: Some(vec![SNode::While {
                label: None,
                cond: None,
                body: vec![],
            }]),
        },
        run(vec![Leaf::Raw(Stmt::Throw(t()))]),
    ];
    let out = collect_loop_exit_throws(&nodes);
    // The nested loops' continuation (the try's catch-less tail)
    // is not a throw; only the sibling-after-try reading differs.
    let _ = out;
    // first_significant_stmt shapes, via the collector's result:
    // a loop followed by a non-throw significant statement yields
    // nothing.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        run(vec![expr_stmt(ident("x"))]),
    ];
    assert!(collect_loop_exit_throws(&nodes).is_empty());
    // A synthetic leaf is not a throw.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        run(vec![Leaf::Decl {
            name: "d".to_string(),
            mutable: true,
            value: None,
        }]),
    ];
    assert!(collect_loop_exit_throws(&nodes).is_empty());
    // An if/switch after the loop: no unique first statement.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        if_node(ident("c"), vec![], vec![]),
    ];
    assert!(collect_loop_exit_throws(&nodes).is_empty());
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        SNode::Switch {
            disc: ident("d"),
            cases: vec![],
        },
    ];
    assert!(collect_loop_exit_throws(&nodes).is_empty());
    // An empty try wrapper falls through to the next sibling.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        try_node(vec![], vec![]),
        run(vec![Leaf::Raw(Stmt::Throw(t()))]),
    ];
    let out = collect_loop_exit_throws(&nodes);
    assert!(out.contains(&ValueId::new(40)));
    // A try whose body's first significant statement is a throw.
    let nodes = vec![
        SNode::While {
            label: None,
            cond: None,
            body: vec![],
        },
        try_node(vec![run(vec![Leaf::Raw(Stmt::Throw(t()))])], vec![]),
    ];
    let out = collect_loop_exit_throws(&nodes);
    assert!(out.contains(&ValueId::new(40)));
}

// ── d-P14: the async-generator machine fold ────────────────────

#[test]
fn async_generator_fold_entry_yield_and_completion() {
    let mut nodes = agen_body();
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 1);
    assert_eq!(stats.agen_yields, 1);
    assert_eq!(stats.agen_returns, 1);
    // The yield point folded to a bare `yield v`; the completion
    // resolve to `return undefinedv`.
    let yield_stmt = nodes.iter().any(|n| {
        matches!(
            n,
            SNode::Stmts(run) if run.iter().any(|l| matches!(
                l,
                Leaf::Raw(Stmt::Expr(Expr::Yield { value }))
                    if value.as_ref() == &ident("v")
            ))
        )
    });
    assert!(yield_stmt, "{nodes:?}");
    let ret = nodes.iter().any(|n| {
        matches!(
            n,
            SNode::Stmts(run) if run.iter().any(|l| matches!(
                l,
                Leaf::Raw(Stmt::Return(Some(e))) if *e == ident("undefinedv")
            ))
        )
    });
    assert!(ret, "{nodes:?}");
    // The genobj temp is swept.
    assert!(!nodes_use_temp(&nodes, ValueId::new(20)));
    // The kind gate: only async generators.
    let mut nodes = agen_body();
    let before = nodes.clone();
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(nodes, before);
    // Two genobj temps are not the vendor shape.
    let mut nodes = agen_body();
    let SNode::Stmts(entry) = &mut nodes[0] else {
        unreachable!()
    };
    entry.push(decl(
        "g2",
        90,
        Expr::CreateGenerator {
            func: bx(closure("h")),
        },
    ));
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 0);
    // A non-machinery genobj use keeps everything loud.
    let mut nodes = agen_body();
    nodes.push(run(vec![expr_stmt(call1(ident("f"), tm("g", 20)))]));
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 0);
}

#[test]
fn agen_entry_elision_variants_and_bails() {
    // The entry site elides inside if/loop/catch regions too.
    for wrap in [
        |site: Vec<SNode>| vec![if_node(ident("c"), site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::While {
                label: None,
                cond: Some(ident("c")),
                body: site,
            }]
        },
        |site: Vec<SNode>| {
            vec![SNode::Labeled {
                label: "l".to_string(),
                body: site,
            }]
        },
        |site: Vec<SNode>| vec![try_node(site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::Try {
                body: vec![run(vec![expr_stmt(ident("x"))])],
                catches: vec![catch("e", site)],
                note: None,
                finally: None,
            }]
        },
    ] {
        let mut nodes = wrap(vec![run(vec![
            decl(
                "g",
                20,
                Expr::CreateGenerator {
                    func: bx(closure("f")),
                },
            ),
            expr_stmt(Expr::Yield { value: bx(undef()) }),
        ])]);
        let mut stats = FoldStats::default();
        async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
        assert_eq!(stats.agen_entry, 1, "nested entry elision");
    }
    // The entry suspend must follow the decl (past const decls).
    let mut nodes = vec![run(vec![
        decl(
            "g",
            20,
            Expr::CreateGenerator {
                func: bx(closure("f")),
            },
        ),
        expr_stmt(ident("not_a_suspend")),
    ])];
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 0);
    // No CreateGenerator decl at all.
    let mut nodes = vec![run(vec![expr_stmt(ident("x"))])];
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 0);
    // agen_uses_are_machinery directly: slot positions only.
    assert!(agen_uses_are_machinery(&agen_body(), ValueId::new(20)));
    let bad = vec![run(vec![expr_stmt(call1(ident("f"), tm("g", 20)))])];
    assert!(!agen_uses_are_machinery(&bad, ValueId::new(20)));
    // … the IterResultObj done slot is not a legal position…
    let bad = vec![run(vec![Leaf::Raw(Stmt::Return(Some(
        Expr::IterResultObj {
            value: bx(ident("x")),
            done: bx(tm("g", 20)),
        },
    )))])];
    assert!(!agen_uses_are_machinery(&bad, ValueId::new(20)));
    // … and a rich phi-assign value reading the genobj is not
    // machinery (a plain `phi = g` self-route is).
    let ok = vec![run(vec![phi_assign("p", tm("g", 20))])];
    assert!(agen_uses_are_machinery(&ok, ValueId::new(20)));
    let bad = vec![run(vec![phi_assign("p", call1(ident("f"), tm("g", 20)))])];
    assert!(!agen_uses_are_machinery(&bad, ValueId::new(20)));
}

#[test]
fn agen_fold_run_explicit_return_and_bails() {
    // The explicit-return site: `[decl a = await v, suspend(a),
    // decl r = ResumeGenerator(g), return r]` → `return v`.
    let site_run = || {
        vec![
            decl(
                "a",
                40,
                Expr::Await {
                    value: bx(ident("v")),
                    uncaught: true,
                },
            ),
            expr_stmt(Expr::Yield {
                value: bx(tm("a", 40)),
            }),
            decl(
                "r",
                41,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 20)),
                },
            ),
            Leaf::Raw(Stmt::Return(Some(tm("r", 41)))),
        ]
    };
    let mut leaves = site_run();
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 1);
    assert_eq!(
        leaves,
        vec![Leaf::Raw(Stmt::Return(Some(ident("v"))))],
        "{leaves:?}"
    );
    // Phi assigns interleave freely.
    let mut leaves = site_run();
    leaves.insert(2, phi_assign("p", tm("z", 900)));
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 1);
    // Bails: no return-of-temp …
    let mut leaves = vec![expr_stmt(ident("x"))];
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // … the resume decl must precede the return…
    let mut leaves = site_run();
    leaves.remove(2);
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // … on the same genobj…
    let mut leaves = site_run();
    leaves[2] = decl(
        "r",
        41,
        Expr::GeneratorDriver {
            resume: true,
            genobj: bx(tm("other", 99)),
        },
    );
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // … and return ITS temp.
    let mut leaves = site_run();
    leaves[3] = Leaf::Raw(Stmt::Return(Some(tm("other", 99))));
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // The suspend must be a yield of the await temp…
    let mut leaves = site_run();
    leaves[1] = expr_stmt(ident("x"));
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    let mut leaves = site_run();
    leaves[1] = expr_stmt(Expr::Yield {
        value: bx(ident("not_a_temp")),
    });
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // … and the await declare must be THAT temp's.
    let mut leaves = site_run();
    leaves.remove(0);
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    let mut leaves = site_run();
    leaves[0] = decl(
        "a",
        99,
        Expr::Await {
            value: bx(ident("v")),
            uncaught: true,
        },
    );
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // A caught (non-uncaught) await is not this shape.
    let mut leaves = site_run();
    leaves[0] = decl(
        "a",
        40,
        Expr::Await {
            value: bx(ident("v")),
            uncaught: false,
        },
    );
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
}

#[test]
fn agen_yield_site_and_three_way_bails() {
    let body = agen_body();
    let mut cx = agen_cx(&body);
    assert!(match_ag_yield(&body, 1, &mut cx).is_some());
    // The pre-yield resume value's only use may be the throw arm.
    let mut bad = body.clone();
    let SNode::Stmts(site) = &mut bad[1] else {
        unreachable!()
    };
    site.push(expr_stmt(tm("r1", 31)));
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());
    // The continuation must open with the resumption pair run.
    let mut bad = body.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    otherwise[0] = SNode::Honest("h".to_string());
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());
    let mut bad = body.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    otherwise[1] = run(vec![phi_assign("pp", tm("z", 900))]);
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());
    // The yield-point resume decl must read the genobj…
    let mut bad = body.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    let SNode::Stmts(pair) = &mut otherwise[1] else {
        unreachable!()
    };
    pair[0] = decl(
        "ry",
        33,
        Expr::GeneratorDriver {
            resume: true,
            genobj: bx(tm("other", 99)),
        },
    );
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());
    // … and a non-pair trailing leaf bails.
    let mut bad = body.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    let SNode::Stmts(pair) = &mut otherwise[1] else {
        unreachable!()
    };
    pair.push(expr_stmt(ident("extra")));
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());
    // The three-way dispatch ends the continuation.
    let mut bad = body.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    otherwise.push(run(vec![expr_stmt(ident("extra"))]));
    let mut cx = agen_cx(&bad);
    assert!(match_ag_yield(&bad, 1, &mut cx).is_none());

    // match_ag_three_way directly.
    let three_way = |ret: SNode, throw: SNode, next: SNode| {
        if_node(
            cmp(CmpOp::Eq, tm("my", 34), num(0.0)),
            vec![ret],
            vec![if_node(
                cmp(CmpOp::Eq, tm("my", 34), num(1.0)),
                vec![throw],
                vec![next],
            )],
        )
    };
    let ret_arm = || {
        run(vec![decl(
            "a2",
            35,
            Expr::Await {
                value: bx(tm("ry", 33)),
                uncaught: true,
            },
        )])
    };
    let ret_done = || run(vec![Leaf::Raw(Stmt::Return(Some(tm("a2", 35))))]);
    let throw_arm = || run(vec![Leaf::Raw(Stmt::Throw(tm("ry", 33)))]);
    let next = || run(vec![expr_stmt(ident("next_cont"))]);
    // The RETURN arm carries the folded await+return pair.
    let good = if_node(
        cmp(CmpOp::Eq, tm("my", 34), num(0.0)),
        vec![ret_arm(), ret_done()],
        vec![if_node(
            cmp(CmpOp::Eq, tm("my", 34), num(1.0)),
            vec![throw_arm()],
            vec![next()],
        )],
    );
    let mut cx = agen_cx(&body);
    assert!(match_ag_three_way(&good, Some(ValueId::new(34)), ValueId::new(33), &mut cx).is_some());
    // Must be an if; the tests must be mode tests; RETURN before
    // THROW, each once.
    assert!(
        match_ag_three_way(
            &SNode::Honest("h".to_string()),
            Some(ValueId::new(34)),
            ValueId::new(33),
            &mut cx,
        )
        .is_none()
    );
    let bad = three_way(if_node(ident("c"), vec![], vec![]), throw_arm(), next());
    assert!(match_ag_three_way(&bad, Some(ValueId::new(34)), ValueId::new(33), &mut cx).is_none());
    // A NEXT(2) test is not part of the dispatch chain.
    let bad = if_node(
        cmp(CmpOp::Eq, tm("my", 34), num(2.0)),
        vec![ret_arm()],
        vec![next()],
    );
    assert!(match_ag_three_way(&bad, Some(ValueId::new(34)), ValueId::new(33), &mut cx).is_none());
    // check_ag_return_arm shapes: phi partitions and dead breaks
    // ride along; a wrong await or return temp bails.
    let mut cx = agen_cx(&body);
    assert!(
        check_ag_return_arm(
            &[
                run(vec![phi_assign("p", tm("z", 900))]),
                ret_arm(),
                SNode::Break { label: None },
                ret_done(),
            ],
            ValueId::new(33),
        )
        .is_some()
    );
    assert!(check_ag_return_arm(&[ret_arm()], ValueId::new(33)).is_none());
    assert!(
        check_ag_return_arm(
            &[
                run(vec![decl(
                    "a2",
                    35,
                    Expr::Await {
                        value: bx(tm("other", 99)),
                        uncaught: true,
                    },
                )]),
                ret_done()
            ],
            ValueId::new(33),
        )
        .is_none()
    );
    assert!(
        check_ag_return_arm(
            &[
                ret_arm(),
                run(vec![Leaf::Raw(Stmt::Return(Some(tm("x", 99))))])
            ],
            ValueId::new(33),
        )
        .is_none()
    );
    assert!(check_ag_return_arm(&[SNode::Continue { label: None }], ValueId::new(33)).is_none());
    let _ = &mut cx;
    // ag_mode_test: wrappers, operand order, the inlined form.
    let (bits, pos) = ag_mode_test(
        &cmp(CmpOp::Eq, tm("my", 34), num(2.0)),
        Some(ValueId::new(34)),
        &mut agen_cx(&body),
    )
    .unwrap();
    assert_eq!(f64::from_bits(bits), 2.0);
    assert!(pos);
    let (.., pos) = ag_mode_test(
        &isfalse(cmp(CmpOp::Eq, num(1.0), tm("my", 34))),
        Some(ValueId::new(34)),
        &mut agen_cx(&body),
    )
    .unwrap();
    assert!(!pos);
    let (bits, ..) = ag_mode_test(
        &cmp(
            CmpOp::Eq,
            Expr::GeneratorDriver {
                resume: false,
                genobj: bx(tm("g", 20)),
            },
            num(1.0),
        ),
        None,
        &mut agen_cx(&body),
    )
    .expect("inlined GetResumeMode");
    assert_eq!(f64::from_bits(bits), 1.0);
    assert!(ag_mode_test(&ident("c"), Some(ValueId::new(34)), &mut agen_cx(&body)).is_none());
    assert!(
        ag_mode_test(
            &cmp(CmpOp::Eq, tm("other", 99), num(1.0)),
            Some(ValueId::new(34)),
            &mut agen_cx(&body),
        )
        .is_none()
    );
    // The yield-point guard: a source-level await whose
    // continuation opens with the resumption pair on the same
    // genobj is yield machinery, not an await site.
    let guard_body = vec![
        run(vec![
            decl(
                "a",
                30,
                Expr::Await {
                    value: bx(ident("v")),
                    uncaught: true,
                },
            ),
            expr_stmt(Expr::Yield {
                value: bx(tm("a", 30)),
            }),
        ]),
        if_node(
            cmp(
                CmpOp::Eq,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 20)),
                },
                num(1.0),
            ),
            vec![run(vec![Leaf::Raw(Stmt::Throw(Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 20)),
            }))])],
            vec![run(vec![decl(
                "ry",
                33,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 20)),
                },
            )])],
        ),
    ];
    let mut cx = agen_cx(&guard_body);
    assert!(match_await_site(&guard_body, 0, &mut cx).is_some());
    assert!(match_ag_await(&guard_body, 0, &mut cx).is_none());
}

// ── d-P15: the YieldStar driver fold ───────────────────────────
//
// The full vendor shapes, probe-verified against the matchers:
// header phis {rt, rv, it, g, flag} + the exitReturn decl, the
// NEXT/THROW mode dispatch, the RETURN arm (method lookup +
// undefined test + exit-phi wiring), the THROW arm (method lookup
// + close machinery with the elided ThrowNotExists), then the
// per-kind tail.

#[test]
fn machine_folds_recurse_into_regions() {
    // async_machine_fold: an await site nested in an if arm and in
    // a catch body.
    for wrap in [
        |site: Vec<SNode>| vec![if_node(ident("c"), site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::DoWhile {
                label: None,
                body: site,
                cond: ident("d"),
            }]
        },
        |site: Vec<SNode>| {
            vec![SNode::Labeled {
                label: "l".to_string(),
                body: site,
            }]
        },
        |site: Vec<SNode>| vec![try_node(site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::Try {
                body: vec![run(vec![expr_stmt(ident("x"))])],
                catches: vec![catch("e", site)],
                note: None,
                finally: None,
            }]
        },
    ] {
        let mut nodes = wrap(async_body());
        let mut stats = FoldStats::default();
        async_machine_fold(&mut nodes, FunctionKind::Async, &mut stats);
        assert_eq!(stats.async_machine_sites, 1, "nested await site");
    }
    // async_driver_fold through nested regions.
    for wrap in [
        |site: Vec<SNode>| vec![if_node(ident("c"), site, vec![])],
        |site: Vec<SNode>| {
            vec![SNode::DoWhile {
                label: None,
                body: site,
                cond: ident("d"),
            }]
        },
        |site: Vec<SNode>| vec![try_node(site, vec![])],
    ] {
        let mut nodes = wrap(vec![run(vec![Leaf::Raw(Stmt::Return(Some(
            Expr::AsyncDriver {
                resolve: true,
                value: bx(ident("v")),
            },
        )))])]);
        let mut stats = FoldStats::default();
        async_driver_fold(&mut nodes, FunctionKind::AsyncArrow, &mut stats);
        assert_eq!(stats.async_driver, 1, "nested async driver site");
    }
    // yield_star_fold through an if arm.
    let mut nodes = vec![if_node(ident("c"), ys_sync_shape(), vec![])];
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1, "nested yield* site");
    // async_generator_machine_fold through a try body.
    let mut nodes = vec![try_node(agen_body(), vec![])];
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_yields, 1, "nested yield site");
}

#[test]
fn agen_plain_await_site() {
    // A source-level await inside an async generator (d-P13's site
    // — no resumption pair in its continuation).
    let mut nodes = vec![
        run(vec![
            decl(
                "g",
                20,
                Expr::CreateGenerator {
                    func: bx(closure("f")),
                },
            ),
            expr_stmt(Expr::Yield { value: bx(undef()) }),
        ]),
        run(vec![
            decl(
                "a",
                30,
                Expr::Await {
                    value: bx(ident("x")),
                    uncaught: true,
                },
            ),
            expr_stmt(Expr::Yield {
                value: bx(tm("a", 30)),
            }),
        ]),
        if_node(
            cmp(
                CmpOp::Eq,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 20)),
                },
                num(1.0),
            ),
            vec![run(vec![Leaf::Raw(Stmt::Throw(Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 20)),
            }))])],
            vec![run(vec![expr_stmt(ident("cont"))])],
        ),
    ];
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 1);
    assert_eq!(stats.agen_awaits, 1);
    assert_eq!(stats.agen_yields, 0);
    // The folded `await x` sits in the site run.
    let SNode::Stmts(site) = &nodes[1] else {
        unreachable!()
    };
    assert!(
        matches!(&site[0], Leaf::Raw(Stmt::Expr(Expr::Await { value, .. })) if value.as_ref() == &ident("x")),
        "{site:?}"
    );
}

#[test]
fn residual_match_arm_pins() {
    // match_for_in: the header's last leaf must be the NextPropName
    // declare…
    let site = for_in_site();
    let (pre, wcond, body) = {
        let SNode::While { cond, body, .. } = &site[1] else {
            unreachable!()
        };
        let pre = match &site[0] {
            SNode::Stmts(l) => l.clone(),
            _ => unreachable!(),
        };
        (pre, cond.clone().unwrap(), body.clone())
    };
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr[2] = decl("k", 31, ident("not_nextpropname"));
    assert!(match_for_in(&pre, &wcond, &bbody).is_none());
    // … and the wiring scan stops at the first non-assign leaf.
    let mut pre2 = vec![decl("prelude", 5, ident("x"))];
    pre2.extend(pre.clone());
    assert!(match_for_in(&pre2, &wcond, &body).is_some());
    // A for-in whose internals are still read after elimination
    // vetoes the fold.
    let mut nodes = for_in_site();
    let SNode::While { body, .. } = &mut nodes[1] else {
        unreachable!()
    };
    let SNode::Stmts(use_run) = &mut body[1] else {
        unreachable!()
    };
    use_run.push(expr_stmt(tm("ip", 20)));
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_in, 0);
    // match_await_site: the await declare must be THE suspended
    // temp's…
    let mut bad = async_body();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site[2] = decl(
        "a",
        99,
        Expr::Await {
            value: bx(ident("p")),
            uncaught: true,
        },
    );
    let mut uses = BTreeMap::new();
    count_temp_uses(&bad, &mut uses);
    let mut cx = AsyncMachineCx {
        genobj: ValueId::new(10),
        aliases: [ValueId::new(10)].into_iter().collect(),
        exit_throws: BTreeSet::new(),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        uses,
        decls: BTreeMap::new(),
        suspend_uses: BTreeMap::new(),
        folded_resumes: BTreeSet::new(),
    };
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // … and the suspend value is a temp or an inlined await.
    let mut bad = async_body();
    let SNode::Stmts(site) = &mut bad[0] else {
        unreachable!()
    };
    site[3] = expr_stmt(Expr::Yield {
        value: bx(ident("neither")),
    });
    let mut uses = BTreeMap::new();
    count_temp_uses(&bad, &mut uses);
    let mut cx = AsyncMachineCx {
        genobj: ValueId::new(10),
        aliases: [ValueId::new(10)].into_iter().collect(),
        exit_throws: BTreeSet::new(),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        uses,
        decls: BTreeMap::new(),
        suspend_uses: BTreeMap::new(),
        folded_resumes: BTreeSet::new(),
    };
    assert!(match_await_site(&bad, 0, &mut cx).is_none());
    // match_async_dispatch: the istrue wrapper keeps polarity.
    let mut cx = AsyncMachineCx {
        genobj: ValueId::new(10),
        aliases: [ValueId::new(10)].into_iter().collect(),
        exit_throws: BTreeSet::new(),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        uses: BTreeMap::new(),
        decls: BTreeMap::new(),
        suspend_uses: BTreeMap::new(),
        folded_resumes: BTreeSet::new(),
    };
    let dispatch = if_node(
        istrue(cmp(CmpOp::Eq, tm("m", 14), num(1.0))),
        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
        vec![run(vec![expr_stmt(ident("cont"))])],
    );
    assert!(
        match_async_dispatch(
            &dispatch,
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_some()
    );
    // The break-routed throw arm: the dispatch falls back to the
    // break check when the inline-throw check refuses.
    let mut cx = AsyncMachineCx {
        genobj: ValueId::new(10),
        aliases: [ValueId::new(10)].into_iter().collect(),
        exit_throws: [ValueId::new(13)].into_iter().collect(),
        const_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        uses: BTreeMap::new(),
        decls: BTreeMap::new(),
        suspend_uses: BTreeMap::new(),
        folded_resumes: BTreeSet::new(),
    };
    let dispatch = if_node(
        cmp(CmpOp::Eq, tm("m", 14), num(1.0)),
        vec![SNode::Break { label: None }],
        vec![run(vec![expr_stmt(ident("cont"))])],
    );
    assert!(
        match_async_dispatch(
            &dispatch,
            Some(ValueId::new(14)),
            Some(ValueId::new(13)),
            &mut cx,
        )
        .is_some()
    );
}

#[test]
fn agen_residual_pins() {
    // The phi-partition skip between the pair run and the dispatch.
    let mut nodes = agen_body();
    let SNode::If { otherwise, .. } = &mut nodes[2] else {
        unreachable!()
    };
    otherwise.insert(2, run(vec![phi_assign("pp3", tm("z", 900))]));
    let mut cx = agen_cx(&nodes);
    assert!(match_ag_yield(&nodes, 1, &mut cx).is_some());
    // agen_entry_elide: the if arm's otherwise side recurses too.
    for wrap in [
        |site: Vec<SNode>| vec![if_node(ident("c"), vec![], site)],
        |site: Vec<SNode>| {
            vec![SNode::DoWhile {
                label: None,
                body: site,
                cond: ident("d"),
            }]
        },
    ] {
        let mut nodes = wrap(vec![run(vec![
            decl(
                "g",
                20,
                Expr::CreateGenerator {
                    func: bx(closure("f")),
                },
            ),
            expr_stmt(Expr::Yield { value: bx(undef()) }),
        ])]);
        let mut stats = FoldStats::default();
        async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
        assert_eq!(stats.agen_entry, 1);
    }
}

#[test]
fn machine_fold_seq_region_wraps() {
    // The *_seq recursion arms for While/DoWhile/Labeled (the
    // If/Try wraps live in machine_folds_recurse_into_regions).
    for wrap in [
        |site: Vec<SNode>| {
            vec![SNode::While {
                label: None,
                cond: Some(ident("c")),
                body: site,
            }]
        },
        |site: Vec<SNode>| {
            vec![SNode::DoWhile {
                label: None,
                body: site,
                cond: ident("d"),
            }]
        },
        |site: Vec<SNode>| {
            vec![SNode::Labeled {
                label: "l".to_string(),
                body: site,
            }]
        },
    ] {
        let mut nodes = wrap(ys_sync_shape());
        let mut stats = FoldStats::default();
        yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
        assert_eq!(stats.yield_star_sites, 1, "wrapped yield* site");
        let mut nodes = wrap(agen_body());
        let mut stats = FoldStats::default();
        async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
        assert_eq!(stats.agen_yields, 1, "wrapped agen yield site");
    }
    // A stray Honest sibling exercises the scan's no-op arm.
    let mut nodes = vec![
        SNode::Honest("stray".to_string()),
        try_node(
            vec![run(vec![
                decl(
                    "g",
                    20,
                    Expr::CreateGenerator {
                        func: bx(closure("f")),
                    },
                ),
                expr_stmt(Expr::Yield { value: bx(undef()) }),
            ])],
            vec![],
        ),
    ];
    let mut stats = FoldStats::default();
    async_generator_machine_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.agen_entry, 1);
}

#[test]
fn final_residual_pins() {
    // ys_match_loop: the NEXT arm must hold at least one
    // significant node.
    let mut nodes = ys_sync_shape();
    {
        let SNode::While { body, .. } = ys_while(&mut nodes) else {
            unreachable!()
        };
        let SNode::If { otherwise, .. } = &mut body[1] else {
            unreachable!()
        };
        otherwise.clear();
    }
    assert!(ys_match_loop(&nodes[2], false).is_none());
    // … and its first significant node must be the assign run.
    let mut nodes = ys_sync_shape();
    {
        let SNode::While { body, .. } = ys_while(&mut nodes) else {
            unreachable!()
        };
        let SNode::If { otherwise, .. } = &mut body[1] else {
            unreachable!()
        };
        otherwise[0] = run(vec![exc_assign("vx", tm("z", 900))]);
    }
    assert!(ys_match_loop(&nodes[2], false).is_none());
    // The sync/async call's `this` must be a TEMP (not just
    // present).
    for async_ in [false, true] {
        let mut nodes = if async_ {
            ys_async_shape()
        } else {
            ys_sync_shape()
        };
        {
            let SNode::While { body, .. } = ys_while(&mut nodes) else {
                unreachable!()
            };
            let SNode::Stmts(pre) = &mut body[2] else {
                unreachable!()
            };
            pre[2] = decl(
                "vres",
                112,
                Expr::Call {
                    callee: bx(tm("vm", 111)),
                    this: Some(bx(ident("not_a_temp"))),
                    args: vec![tm("vrv", 101)],
                    kind: CallKind::Dynamic,
                },
            );
        }
        assert!(ys_match_loop(&nodes[2], async_).is_none());
    }
    // ys_apply_bare (async): a setup prefix is re-homed above the
    // yield* statement.
    let mut nodes = ys_async_shape();
    {
        let SNode::Stmts(setup) = &mut nodes[0] else {
            unreachable!()
        };
        setup.insert(0, expr_stmt(call0(ident("warmup"))));
    }
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(nodes[0], run(vec![expr_stmt(call0(ident("warmup")))]));
    // ag_mode_test: the istrue wrapper keeps polarity.
    let body = agen_body();
    let (.., pos) = ag_mode_test(
        &istrue(cmp(CmpOp::Eq, tm("my", 34), num(2.0))),
        Some(ValueId::new(34)),
        &mut agen_cx(&body),
    )
    .unwrap();
    assert!(pos);
    // match_ag_three_way: a foreign run before the next test bails
    // the descent.
    let bad = if_node(
        cmp(CmpOp::Eq, tm("my", 34), num(0.0)),
        vec![
            run(vec![decl(
                "a2",
                35,
                Expr::Await {
                    value: bx(tm("ry", 33)),
                    uncaught: true,
                },
            )]),
            run(vec![Leaf::Raw(Stmt::Return(Some(tm("a2", 35))))]),
        ],
        vec![
            run(vec![expr_stmt(ident("junk"))]),
            if_node(
                cmp(CmpOp::Eq, tm("my", 34), num(1.0)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("ry", 33)))])],
                vec![run(vec![expr_stmt(ident("next_cont"))])],
            ),
        ],
    );
    assert!(
        match_ag_three_way(
            &bad,
            Some(ValueId::new(34)),
            ValueId::new(33),
            &mut agen_cx(&body)
        )
        .is_none()
    );
    // … and a pure-const run before it is skipped.
    let good = if_node(
        cmp(CmpOp::Eq, tm("my", 34), num(0.0)),
        vec![
            run(vec![decl(
                "a2",
                35,
                Expr::Await {
                    value: bx(tm("ry", 33)),
                    uncaught: true,
                },
            )]),
            run(vec![Leaf::Raw(Stmt::Return(Some(tm("a2", 35))))]),
        ],
        vec![
            run(vec![decl("c1", 90, num(1.0))]),
            if_node(
                cmp(CmpOp::Eq, tm("my", 34), tm("c1", 90)),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("ry", 33)))])],
                vec![run(vec![expr_stmt(ident("next_cont"))])],
            ),
        ],
    );
    let mut cx = agen_cx(&body);
    cx.const_env.insert(ValueId::new(90), 1.0f64.to_bits());
    assert!(match_ag_three_way(&good, Some(ValueId::new(34)), ValueId::new(33), &mut cx).is_some());
    // sweep_async_machinery: a non-alias temp value passes the walk;
    // a foreign assign survives the strip and keeps the decl census.
    let mut nodes = vec![run(vec![
        phi_decl("pa", 20),
        phi_assign("pa", tm("g", 10)),
        phi_assign("other", tm("q", 77)),
    ])];
    let aliases: BTreeSet<ValueId> = [ValueId::new(10)].into_iter().collect();
    sweep_async_machinery(&mut nodes, ValueId::new(10), &aliases, &BTreeSet::new());
    let SNode::Stmts(got) = &nodes[0] else {
        unreachable!()
    };
    assert!(
        got.iter()
            .any(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { target, .. }) if target == "other")),
        "the foreign assign survives: {got:?}"
    );
    assert!(
        !got.iter()
            .any(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { target, .. }) if target == "pa"))
    );
    // match_ag_await: phi-partition runs at the continuation head
    // are skipped by the yield-point guard.
    let guard_body = vec![
        run(vec![
            decl(
                "a",
                30,
                Expr::Await {
                    value: bx(ident("v")),
                    uncaught: true,
                },
            ),
            expr_stmt(Expr::Yield {
                value: bx(tm("a", 30)),
            }),
        ]),
        if_node(
            cmp(
                CmpOp::Eq,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 20)),
                },
                num(1.0),
            ),
            vec![run(vec![Leaf::Raw(Stmt::Throw(Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 20)),
            }))])],
            vec![
                run(vec![phi_assign("pp", tm("z", 900))]),
                run(vec![expr_stmt(ident("cont"))]),
            ],
        ),
    ];
    let mut cx = agen_cx(&guard_body);
    assert!(match_ag_await(&guard_body, 0, &mut cx).is_some());
    // agen_fold_run: nothing before the resume decl.
    let mut leaves = vec![
        decl(
            "r",
            41,
            Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("g", 20)),
            },
        ),
        Leaf::Raw(Stmt::Return(Some(tm("r", 41)))),
    ];
    let mut stats = FoldStats::default();
    agen_fold_run(&mut leaves, ValueId::new(20), &mut stats);
    assert_eq!(stats.agen_returns, 0);
    // absorb_one: a non-own index store on the object is no entry.
    assert!(
        absorb_one(
            &Leaf::Raw(Stmt::StoreIndex {
                object: tm("o", 10),
                index: num(0.0),
                value: ident("v"),
                own: false,
            }),
            ValueId::new(10),
            false,
            &[],
            0,
        )
        .is_none()
    );
    // key_load_target: a PropIndex with a non-literal index is no
    // key load.
    assert_eq!(
        key_load_target(
            &Expr::PropIndex {
                object: bx(ident("o")),
                index: bx(ident("k")),
            },
            &ident("o"),
        ),
        None
    );
}

#[test]
fn async_machine_tail_duplicated_sites_neq_and_sibling_throw() {
    let entry_leaf = decl(
        "g",
        10,
        Expr::Fallback {
            op: "AsyncFunctionEnter",
            note: "entry protocol",
            operands: vec![],
        },
    );
    let mk_dup_arm = |use_resume: bool| -> Vec<SNode> {
        let mut cont = Vec::new();
        if use_resume {
            cont.push(Leaf::Raw(Stmt::Return(Some(tm("r", 13)))));
        } else {
            cont.push(Leaf::Raw(Stmt::Return(Some(num(42.0)))));
        }
        vec![
            run(vec![
                decl(
                    "a",
                    12,
                    Expr::Await {
                        value: bx(ident("p")),
                        uncaught: true,
                    },
                ),
                expr_stmt(Expr::Yield {
                    value: bx(tm("a", 12)),
                }),
                decl(
                    "r",
                    13,
                    Expr::GeneratorDriver {
                        resume: true,
                        genobj: bx(tm("g", 10)),
                    },
                ),
                decl(
                    "cmp",
                    14,
                    cmp(
                        CmpOp::NotEq,
                        Expr::GeneratorDriver {
                            resume: false,
                            genobj: bx(tm("g", 10)),
                        },
                        num(1.0),
                    ),
                ),
            ]),
            // Abrupt `then` (`return ...`) with sibling `throw r; /* unreachable */`:
            if_node(tm("cmp", 14), vec![run(cont)], vec![]),
            run(vec![
                Leaf::Raw(Stmt::Throw(tm("r", 13))),
                Leaf::Raw(Stmt::Unreachable),
            ]),
        ]
    };

    // Case 1: 0 non-throw uses of `r` across 2 tail-duplicated copies -> downgraded to bare `await p;`.
    let mut body_unbound = vec![
        run(vec![entry_leaf.clone()]),
        if_node(ident("flag"), mk_dup_arm(false), mk_dup_arm(false)),
    ];
    let mut stats = FoldStats::default();
    async_machine_fold(&mut body_unbound, FunctionKind::Async, &mut stats);
    assert_eq!(stats.async_machine_sites, 2);
    assert_eq!(stats.async_machine_bound, 0);
    let mut saw_bare_await = 0usize;
    walk_leaves(&body_unbound, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::Expr(Expr::Await { .. }))) {
            saw_bare_await += 1;
        }
        assert!(
            !matches!(l, Leaf::Raw(Stmt::Throw(_))),
            "sibling throw tails must be consumed: {l:?}"
        );
    });
    assert_eq!(saw_bare_await, 2);

    // Case 2: `r` IS read in both arms -> stays `const r = await p;` (`async_machine_bound == 2`).
    let mut body_bound = vec![
        run(vec![entry_leaf]),
        if_node(ident("flag"), mk_dup_arm(true), mk_dup_arm(true)),
    ];
    let mut stats_b = FoldStats::default();
    async_machine_fold(&mut body_bound, FunctionKind::Async, &mut stats_b);
    assert_eq!(stats_b.async_machine_sites, 2);
    assert_eq!(stats_b.async_machine_bound, 2);
}

#[test]
fn post_try_deabsorbed_finally_unused_for_of_and_ys_cleanup_floor() {
    // 1. Post-try de-absorbed `finally` + post-`finally` generator site re-fold:
    //    `try { yield x; if (mode == 0) { fin(); return r; } err = Hole; } catch (e) { err = e; }
    //     var err; if (guard == undefined) { fin(); } if (Hole != err) throw err; return 9;`
    let hole = Expr::Lit(Lit::Hole);
    let mut gen_body = vec![
        run(vec![
            decl(
                "g",
                10,
                Expr::CreateGenerator {
                    func: bx(ident("this")),
                },
            ),
            expr_stmt(Expr::Yield { value: bx(undef()) }),
            decl(
                "r0",
                12,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 10)),
                },
            ),
            decl(
                "m0",
                13,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: bx(tm("g", 10)),
                },
            ),
        ]),
        if_node(
            cmp(CmpOp::Eq, tm("m0", 13), num(1.0)),
            vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r0", 12)))])],
            vec![if_node(
                cmp(CmpOp::Eq, tm("m0", 13), num(0.0)),
                vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("r0", 12))))])],
                vec![
                    run(vec![decl("guard", 11, undef())]),
                    SNode::Try {
                        body: vec![
                            run(vec![
                                expr_stmt(Expr::Yield {
                                    value: bx(Expr::IterResultObj {
                                        value: bx(ident("x")),
                                        done: bx(boolean(false)),
                                    }),
                                }),
                                decl(
                                    "r1",
                                    14,
                                    Expr::GeneratorDriver {
                                        resume: true,
                                        genobj: bx(tm("g", 10)),
                                    },
                                ),
                                decl(
                                    "m1",
                                    15,
                                    Expr::GeneratorDriver {
                                        resume: false,
                                        genobj: bx(tm("g", 10)),
                                    },
                                ),
                            ]),
                            if_node(
                                cmp(CmpOp::Eq, tm("m1", 15), num(1.0)),
                                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r1", 14)))])],
                                vec![if_node(
                                    cmp(CmpOp::Eq, tm("m1", 15), num(0.0)),
                                    vec![run(vec![
                                        expr_stmt(call0(ident("fin"))),
                                        Leaf::Raw(Stmt::Return(Some(tm("r1", 14)))),
                                    ])],
                                    vec![run(vec![phi_assign("err", hole.clone())])],
                                )],
                            ),
                        ],
                        catches: vec![catch("e", vec![run(vec![phi_assign("err", tm("e", 17))])])],
                        note: None,
                        finally: None,
                    },
                    run(vec![phi_decl("err", 16)]),
                    if_node(
                        cmp(CmpOp::Eq, tm("guard", 11), undef()),
                        vec![run(vec![expr_stmt(call0(ident("fin")))])],
                        vec![],
                    ),
                    if_node(
                        cmp(CmpOp::NotEq, hole, tm("err", 16)),
                        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err", 16)))])],
                        vec![run(vec![Leaf::Raw(Stmt::Return(Some(num(9.0))))])],
                    ),
                ],
            )],
        ),
    ];
    let mut gstats = FoldStats::default();
    let mut gmeta = CoroFoldMeta::default();
    generator_machine_fold(&mut gen_body, FunctionKind::Generator, &mut gstats);
    assert_eq!(gstats.gen_driver_entry, 1);
    assert_eq!(gstats.gen_driver_sites, 1);
    fold_with_params_and_meta(&mut gen_body, &[], &mut gstats, &mut gmeta);
    assert_eq!(gstats.finally_fold, 1);
    assert!(generator_remaining_sites_fold(
        &mut gen_body,
        FunctionKind::Generator,
        &mut gstats
    ));
    assert_eq!(gstats.gen_driver_sites, 2);

    // 2. Unabsorbed `yield*` `.return()` cleanup `<C>` emits the `__ys_ret$0` soundness floor,
    //    whereas `<C>` matching an enclosing `finally` is absorbed cleanly:
    let mut meta_floor = CoroFoldMeta::default();
    let marker_floor =
        meta_floor.register_ys_cleanup(vec![run(vec![expr_stmt(call0(ident("c")))])]);
    let mut floor_nodes = vec![
        marker_floor,
        run(vec![expr_stmt(Expr::YieldStar {
            value: bx(ident("del")),
        })]),
    ];
    reconcile_ys_return_cleanups(&mut floor_nodes, &mut meta_floor);
    let mut saw_ret_flag = false;
    walk_leaves(&floor_nodes, &mut |l| {
        if matches!(l, Leaf::Decl { name, .. } if name == "__ys_ret$0") {
            saw_ret_flag = true;
        }
    });
    assert!(saw_ret_flag, "expected __ys_ret$0 floor in {floor_nodes:?}");

    let mut meta_abs = CoroFoldMeta::default();
    let marker_abs = meta_abs.register_ys_cleanup(vec![run(vec![expr_stmt(call0(ident("c")))])]);
    let mut abs_nodes = vec![SNode::Try {
        body: vec![
            marker_abs,
            run(vec![expr_stmt(Expr::YieldStar {
                value: bx(ident("del")),
            })]),
        ],
        catches: vec![],
        note: None,
        finally: Some(vec![run(vec![expr_stmt(call0(ident("c")))])]),
    }];
    reconcile_ys_return_cleanups(&mut abs_nodes, &mut meta_abs);
    let mut saw_abs_flag = false;
    walk_leaves(&abs_nodes, &mut |l| {
        if matches!(l, Leaf::Decl { name, .. } if name.starts_with("__ys_ret$")) {
            saw_abs_flag = true;
        }
    });
    assert!(
        !saw_abs_flag,
        "enclosing finally must absorb <C>: {abs_nodes:?}"
    );
}

#[test]
fn stack_256k_550_deep_nested_folds_and_cleanup_reconciliation() {
    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("folds-550-deep-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let mut meta = CoroFoldMeta::default();
                let marker =
                    meta.register_ys_cleanup(vec![run(vec![expr_stmt(call0(ident("fin_c")))])]);
                let hole = Expr::Lit(Lit::Hole);

                // Innermost payload: post-try de-absorbed `finally` around `yield*` cleanup
                // plus a Hermes-style `yield` `.return()` guard (`550` levels deep!).
                let mut cur = vec![
                    SNode::Try {
                        body: vec![
                            marker,
                            run(vec![
                                expr_stmt(Expr::YieldStar {
                                    value: bx(ident("del")),
                                }),
                                phi_assign("err", hole.clone()),
                            ]),
                        ],
                        catches: vec![catch("e", vec![run(vec![phi_assign("err", tm("e", 91))])])],
                        note: None,
                        finally: None,
                    },
                    run(vec![phi_decl("err", 90), expr_stmt(call0(ident("fin_c")))]),
                    if_node(
                        cmp(CmpOp::NotEq, hole, tm("err", 90)),
                        vec![run(vec![Leaf::Raw(Stmt::Throw(tm("err", 90)))])],
                        vec![
                            run(vec![decl(
                                "yv",
                                92,
                                Expr::Yield {
                                    value: bx(num(7.0)),
                                },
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
                                vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("yv", 92))))])],
                                vec![run(vec![Leaf::Raw(Stmt::Return(Some(num(1.0))))])],
                            ),
                        ],
                    ),
                ];

                for level in 0..550usize {
                    cur = vec![if_node(
                        ident(&format!("c{level}")),
                        cur,
                        vec![run(vec![Leaf::Raw(Stmt::Return(Some(num(0.0))))])],
                    )];
                }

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
                        cur,
                    ),
                ];

                let mut stats = FoldStats::default();
                crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
                    &mut body,
                    FunctionKind::Generator,
                    &mut stats,
                    &mut meta,
                );
                assert_eq!(stats.gen_driver_entry, 1);
                assert_eq!(stats.gen_driver_sites, 2);
                fold_with_params_and_meta(&mut body, &[], &mut stats, &mut meta);
                assert_eq!(stats.finally_fold, 1);
                reconcile_ys_return_cleanups(&mut body, &mut meta);

                // Verify enclosing recovered `finally` absorbed `fin_c` 550 levels down!
                let mut leaked_floor = false;
                walk_leaves(&body, &mut |l| {
                    if matches!(l, Leaf::Decl { name, .. } if name.starts_with("__ys_ret$")) {
                        leaked_floor = true;
                    }
                });
                assert!(!leaked_floor);
            })
            .expect("spawn 256 KiB thread");
        handle.join().expect("550-deep 256 KiB fold must succeed");
    });
}

#[test]
fn async_machine_fold_rejects_lopsided_tail_duplicated_await_or_cmp_temps() {
    let mk_dup_copy = |use_cmp_in_cond: bool| -> Vec<SNode> {
        let mut site_leaves = vec![
            decl(
                "a",
                12,
                Expr::Await {
                    value: bx(ident("p")),
                    uncaught: true,
                },
            ),
            expr_stmt(Expr::Yield {
                value: bx(tm("a", 12)),
            }),
            decl(
                "r",
                13,
                Expr::GeneratorDriver {
                    resume: true,
                    genobj: bx(tm("g", 10)),
                },
            ),
            decl(
                "cid",
                15,
                cmp(
                    CmpOp::Eq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    num(1.0),
                ),
            ),
        ];
        if !use_cmp_in_cond {
            // Mutate Copy 2 so it is NOT a foldable await site, while still declaring
            // `cid` (15) and `a` (12) and consuming `cid` once so global `uses == decls == 2`!
            site_leaves.push(expr_stmt(call1(ident("leak"), tm("cid", 15))));
            return vec![run(site_leaves)];
        }
        vec![
            run(site_leaves),
            if_node(
                tm("cid", 15),
                vec![run(vec![Leaf::Raw(Stmt::Throw(tm("r", 13)))])],
                vec![run(vec![expr_stmt(call0(ident("done_arm")))])],
            ),
        ]
    };

    // Symmetric tail duplication (`decls[a] == 2 == uses[a]`, `decls[cid] == 2 == uses[cid]`,
    // both copies matched): folds BOTH copies cleanly (`async_machine_sites == 2`).
    let mut symmetric = vec![
        run(vec![decl(
            "g",
            10,
            Expr::Fallback {
                op: "AsyncFunctionEnter",
                note: "entry protocol",
                operands: vec![],
            },
        )]),
        if_node(ident("branch"), mk_dup_copy(true), mk_dup_copy(true)),
    ];
    let mut sym_stats = FoldStats::default();
    async_machine_fold(&mut symmetric, FunctionKind::Async, &mut sym_stats);
    assert_eq!(sym_stats.async_machine_sites, 2);

    // Lopsided distribution (#147): `decls[cid] == 2` and `uses[cid] == 2`, where Copy 1
    // matches `match_await_site` (consuming 1 `cid`), Copy 2 does NOT fold and leaks `cid`!
    // Multi-decl parity + all-or-nothing funcObj sweep must reject folding Copy 1.
    let mut lopsided = vec![
        run(vec![decl(
            "g",
            10,
            Expr::Fallback {
                op: "AsyncFunctionEnter",
                note: "entry protocol",
                operands: vec![],
            },
        )]),
        if_node(ident("branch"), mk_dup_copy(true), mk_dup_copy(false)),
    ];
    let mut lop_stats = FoldStats::default();
    async_machine_fold(&mut lopsided, FunctionKind::Async, &mut lop_stats);
    assert_eq!(
        lop_stats.async_machine_sites, 0,
        "lopsided tail-duplicated temp distribution must not fold partial copies: {lopsided:?}"
    );
}

#[test]
fn hbc_legacy_gen_folds_yield_star_with_hoisted_string_and_undefined_temps() {
    // Models `hermesc -O` hoisting pure string & undefined literals to the top of
    // the generator entry block (`const v58 = "throw"; const v59 = undefined;
    // const v60 = "return"; const v61 = "next"; const v62 = "done"; const v63 = "value";`),
    // using `Expr::PropDyn` (`it[v58]`, `it[v60]`, `it[v61]`, `res[v62]`, `out_phi[v63]`)
    // and strict equality against hoisted `v59` (`=== v59`).
    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };
    let prop_dyn = |obj: Expr, key: Expr| Expr::PropDyn {
        object: bx(obj),
        key: bx(key),
    };
    let mk_hoisted_ys_body = |mutate_v58: bool| -> Vec<SNode> {
        let mut preamble = vec![
            decl("g", 10, Expr::CreateGenerator { func: bx(undef()) }),
            decl("v58", 58, strlit("throw")),
            decl("v59", 59, undef()),
            decl("v60", 60, strlit("return")),
            decl("v61", 61, strlit("next")),
            decl("v62", 62, strlit("done")),
            decl("v63", 63, strlit("value")),
            decl("v_zero", 64, num(0.0)),
            phi_decl("rv_phi", 70),
            phi_decl("inner_phi", 71),
            phi_decl("out_phi", 72),
            phi_decl("ret_m_phi", 73),
        ];
        if mutate_v58 {
            preamble.push(Leaf::Assign {
                target: "v58".to_string(),
                value: strlit("mutated"),
            });
        }

        let throw_catch = catch(
            "e_thr",
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_thr".to_string(),
                    }),
                    decl("thr_m", 80, prop_dyn(tm("it", 75), tm("v58", 58))),
                ]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("thr_m", 80), tm("v59", 59)),
                    vec![run(vec![
                        decl("cl_m", 81, prop_dyn(tm("it", 75), tm("v60", 60))),
                        expr_stmt(Expr::Call {
                            callee: bx(tm("cl_m", 81)),
                            this: Some(bx(tm("it", 75))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        }),
                        decl(
                            "te",
                            82,
                            Expr::Call {
                                callee: bx(ident("TypeError")),
                                this: None,
                                args: vec![],
                                kind: CallKind::New,
                            },
                        ),
                        Leaf::Raw(Stmt::Throw(tm("te", 82))),
                    ])],
                    vec![
                        run(vec![
                            decl(
                                "res_t",
                                83,
                                Expr::Call {
                                    callee: bx(tm("thr_m", 80)),
                                    this: Some(bx(tm("it", 75))),
                                    args: vec![tm("e_thr", 79)],
                                    kind: CallKind::Dynamic,
                                },
                            ),
                            Leaf::Raw(Stmt::ThrowIfNotObject {
                                value: tm("res_t", 83),
                                loc: None,
                            }),
                            decl("done_t", 84, prop_dyn(tm("res_t", 83), tm("v62", 62))),
                        ]),
                        if_node(
                            istrue(tm("done_t", 84)),
                            vec![
                                run(vec![phi_assign("out_phi", tm("res_t", 83))]),
                                SNode::Break {
                                    label: Some("L_outer".to_string()),
                                },
                            ],
                            vec![run(vec![
                                decl(
                                    "y2",
                                    85,
                                    Expr::Yield {
                                        value: bx(tm("res_t", 83)),
                                    },
                                ),
                                phi_assign_to("inner_phi", tm("y2", 85), 2),
                            ])],
                        ),
                    ],
                ),
            ],
        );

        let inner_return_while = SNode::While {
            label: Some("L_inner".to_string()),
            cond: None,
            body: vec![
                run(vec![phi_decl("inner_phi", 71)]),
                if_node(
                    cmp(
                        CmpOp::StrictNotEq,
                        Expr::GeneratorDriver {
                            resume: false,
                            genobj: bx(tm("g", 10)),
                        },
                        tm("v_zero", 64),
                    ),
                    vec![
                        run(vec![phi_assign_to("rv_phi", tm("inner_phi", 71), 1)]),
                        SNode::Continue {
                            label: Some("L_outer".to_string()),
                        },
                    ],
                    vec![],
                ),
                run(vec![decl(
                    "ret_m_raw",
                    90,
                    prop_dyn(tm("it", 75), tm("v60", 60)),
                )]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("ret_m_raw", 90), tm("v59", 59)),
                    vec![run(vec![phi_assign("ret_m_phi", tm("v59", 59))])],
                    vec![run(vec![phi_assign("ret_m_phi", tm("ret_m_raw", 90))])],
                ),
                run(vec![phi_decl("ret_m_phi", 73)]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("ret_m_phi", 73), tm("v59", 59)),
                    vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm(
                        "inner_phi",
                        71,
                    ))))])],
                    vec![],
                ),
                run(vec![
                    decl(
                        "ret_r",
                        91,
                        Expr::Call {
                            callee: bx(tm("ret_m_phi", 73)),
                            this: Some(bx(tm("it", 75))),
                            args: vec![tm("inner_phi", 71)],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("ret_r", 91),
                        loc: None,
                    }),
                    decl("done_r", 92, prop_dyn(tm("ret_r", 91), tm("v62", 62))),
                ]),
                if_node(
                    istrue(tm("done_r", 92)),
                    vec![run(vec![
                        decl("ret_v", 93, prop_dyn(tm("ret_r", 91), tm("v63", 63))),
                        Leaf::Raw(Stmt::Return(Some(tm("ret_v", 93)))),
                    ])],
                    vec![
                        run(vec![
                            decl(
                                "y3",
                                94,
                                Expr::Yield {
                                    value: bx(tm("ret_r", 91)),
                                },
                            ),
                            phi_assign_to("inner_phi", tm("y3", 94), 2),
                        ]),
                        SNode::Continue {
                            label: Some("L_inner".to_string()),
                        },
                    ],
                ),
            ],
        };

        let gen_cont = vec![
            run(vec![
                decl("sym_it", 74, prop(ident("Symbol"), "iterator")),
                decl(
                    "it",
                    75,
                    Expr::Call {
                        callee: bx(prop_dyn(ident("arr"), tm("sym_it", 74))),
                        this: Some(bx(ident("arr"))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 75),
                    loc: None,
                }),
                decl("next_fn", 76, prop_dyn(tm("it", 75), tm("v61", 61))),
                phi_assign_to("rv_phi", tm("v59", 59), 1),
            ]),
            SNode::While {
                label: Some("L_outer".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("rv_phi", 70),
                        decl(
                            "res",
                            77,
                            Expr::Call {
                                callee: bx(tm("next_fn", 76)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("rv_phi", 70)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res", 77),
                            loc: None,
                        }),
                        decl("done0", 78, prop_dyn(tm("res", 77), tm("v62", 62))),
                    ]),
                    if_node(
                        istrue(tm("done0", 78)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res", 77))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![SNode::Try {
                            body: vec![
                                run(vec![
                                    decl(
                                        "y1",
                                        86,
                                        Expr::Yield {
                                            value: bx(tm("res", 77)),
                                        },
                                    ),
                                    phi_assign_to("inner_phi", tm("y1", 86), 2),
                                ]),
                                inner_return_while,
                            ],
                            catches: vec![throw_catch],
                            note: None,
                            finally: None,
                        }],
                    ),
                ],
            },
            run(vec![
                phi_decl("out_phi", 72),
                Leaf::Raw(Stmt::Return(Some(prop_dyn(
                    tm("out_phi", 72),
                    tm("v63", 63),
                )))),
            ]),
        ];

        vec![
            run(preamble),
            if_node(
                cmp(
                    CmpOp::StrictEq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    tm("v_zero", 64),
                ),
                vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("v59", 59))))])],
                gen_cont,
            ),
        ]
    };

    // 1. Positive: folds entry guard + `return yield* arr;` and sweeps all 7 consumed hoisted temps!
    let mut nodes = mk_hoisted_ys_body(false);
    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut nodes,
        FunctionKind::Generator,
        &mut stats,
        &mut meta,
    );
    assert_eq!(stats.gen_driver_entry, 1);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 1);
    let mut saw_return_ys = false;
    let mut remaining_hoisted_decls = Vec::new();
    walk_leaves(&nodes, &mut |l| {
        if matches!(
            l,
            Leaf::Raw(Stmt::Return(Some(Expr::YieldStar { value })))
                if value.as_ref() == &ident("arr")
        ) {
            saw_return_ys = true;
        }
        if let Leaf::Raw(Stmt::Declare { name, .. }) = l {
            remaining_hoisted_decls.push(name.clone());
        }
    });
    assert!(saw_return_ys, "expected `return yield* arr;`: {nodes:?}");
    assert!(
        remaining_hoisted_decls.is_empty(),
        "dead hoisted literal temps v58..v64 and genobj must be swept cleanly: {remaining_hoisted_decls:?}"
    );

    // 2. Negative: if `v58` is mutated (`v58 = "mutated"`), it is excluded from `str_env`
    //    and `yield*` MUST NOT fold!
    let mut bad_nodes = mk_hoisted_ys_body(true);
    let mut bad_stats = FoldStats::default();
    let mut bad_meta = CoroFoldMeta::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut bad_nodes,
        FunctionKind::Generator,
        &mut bad_stats,
        &mut bad_meta,
    );
    assert_eq!(
        bad_stats.yield_star_sites, 0,
        "mutated temp v58 must NOT resolve as constant \"throw\" in str_env"
    );
}

#[test]
fn hbc_legacy_gen_post_finally_pure_literal_return_coalesces_and_folds_yield_star() {
    // Reproduces `v96/test262/language/expressions/yield/star-rhs-iter-rtrn-res-value-final`:
    // Before Step 3 (`fold_plain_yields_and_finally_postorder`), `wrapper_1` (`setup + while`)
    // and `wrapper_2` (`var out_phi; out_phi.value; normalCompletion = true;`) sit inside
    // `try { wrapper_1; wrapper_2 } catch (e_fin) { delegationComplete = true; throw e_fin; }
    //  delegationComplete = true; return undefined;`, so `wrapper_1` (`catch { errorCompletion = true; return undefined; }`)
    // and `wrapper_2` (`catch { errorCompletion = true; }`) cannot coalesce yet (#147).
    // Step 3 recovers `try { wrapper_1; wrapper_2 } finally { delegationComplete = true; } return undefined;`,
    // and Step 3b coalesces `wrapper_1` + `wrapper_2` via `PureLiteralReturnAtEnd` and folds `yield* quickIter;`!
    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };
    let fin_stmt = || {
        run(vec![Leaf::Assign {
            target: "delegationComplete".to_string(),
            value: boolean(true),
        }])
    };
    let err_catch = |ename: &str, eid: u32, with_fin_and_ret: bool| {
        let mut body = vec![run(vec![
            Leaf::Raw(Stmt::CatchBind {
                name: ename.to_string(),
            }),
            Leaf::Assign {
                target: "errorCompletion".to_string(),
                value: boolean(true),
            },
        ])];
        if with_fin_and_ret {
            body.push(fin_stmt());
            body.push(run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]));
        }
        let _ = eid;
        vec![catch(ename, body)]
    };

    let throw_catch = catch(
        "e_thr",
        vec![
            run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e_thr".to_string(),
                }),
                decl("thr_m", 80, prop(tm("it", 75), "throw")),
            ]),
            if_node(
                cmp(CmpOp::StrictEq, tm("thr_m", 80), undef()),
                vec![run(vec![
                    decl("cl_m", 81, prop(tm("it", 75), "return")),
                    expr_stmt(Expr::Call {
                        callee: bx(tm("cl_m", 81)),
                        this: Some(bx(tm("it", 75))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    }),
                    decl(
                        "te",
                        82,
                        Expr::Call {
                            callee: bx(ident("TypeError")),
                            this: None,
                            args: vec![],
                            kind: CallKind::New,
                        },
                    ),
                    Leaf::Raw(Stmt::Throw(tm("te", 82))),
                ])],
                vec![
                    run(vec![
                        decl(
                            "res_t",
                            83,
                            Expr::Call {
                                callee: bx(tm("thr_m", 80)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("e_thr", 79)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res_t", 83),
                            loc: None,
                        }),
                        decl("done_t", 84, prop(tm("res_t", 83), "done")),
                    ]),
                    if_node(
                        istrue(tm("done_t", 84)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res_t", 83))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![run(vec![
                            decl(
                                "y2",
                                85,
                                Expr::Yield {
                                    value: bx(tm("res_t", 83)),
                                },
                            ),
                            phi_assign_to("inner_phi", tm("y2", 85), 2),
                        ])],
                    ),
                ],
            ),
        ],
    );

    let inner_return_while = SNode::While {
        label: Some("L_inner".to_string()),
        cond: None,
        body: vec![
            run(vec![phi_decl("inner_phi", 71)]),
            if_node(
                cmp(
                    CmpOp::StrictNotEq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    num(0.0),
                ),
                vec![
                    run(vec![phi_assign_to("rv_phi", tm("inner_phi", 71), 1)]),
                    SNode::Continue {
                        label: Some("L_outer".to_string()),
                    },
                ],
                vec![],
            ),
            run(vec![
                decl("ret_m_raw", 90, prop(tm("it", 75), "return")),
                phi_assign("ret_m_phi", tm("ret_m_raw", 90)),
                phi_decl("ret_m_phi", 73),
            ]),
            if_node(
                cmp(CmpOp::StrictEq, tm("ret_m_phi", 73), undef()),
                vec![
                    fin_stmt(),
                    run(vec![Leaf::Raw(Stmt::Return(Some(tm("inner_phi", 71))))]),
                ],
                vec![],
            ),
            run(vec![
                decl(
                    "ret_r",
                    91,
                    Expr::Call {
                        callee: bx(tm("ret_m_phi", 73)),
                        this: Some(bx(tm("it", 75))),
                        args: vec![tm("inner_phi", 71)],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("ret_r", 91),
                    loc: None,
                }),
                decl("done_r", 92, prop(tm("ret_r", 91), "done")),
            ]),
            if_node(
                istrue(tm("done_r", 92)),
                vec![
                    run(vec![decl("ret_v", 93, prop(tm("ret_r", 91), "value"))]),
                    fin_stmt(),
                    run(vec![Leaf::Raw(Stmt::Return(Some(tm("ret_v", 93))))]),
                ],
                vec![
                    run(vec![
                        decl(
                            "y3",
                            94,
                            Expr::Yield {
                                value: bx(tm("ret_r", 91)),
                            },
                        ),
                        phi_assign_to("inner_phi", tm("y3", 94), 2),
                    ]),
                    SNode::Continue {
                        label: Some("L_inner".to_string()),
                    },
                ],
            ),
        ],
    };

    let wrapper_1 = SNode::Try {
        body: vec![
            run(vec![
                decl("sym_it", 74, prop(ident("Symbol"), "iterator")),
                decl(
                    "it",
                    75,
                    Expr::Call {
                        callee: bx(Expr::PropDyn {
                            object: bx(ident("quickIter")),
                            key: bx(tm("sym_it", 74)),
                        }),
                        this: Some(bx(ident("quickIter"))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 75),
                    loc: None,
                }),
                decl("next_fn", 76, prop(tm("it", 75), "next")),
                phi_assign_to("rv_phi", undef(), 1),
            ]),
            SNode::While {
                label: Some("L_outer".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("rv_phi", 70),
                        decl(
                            "res",
                            77,
                            Expr::Call {
                                callee: bx(tm("next_fn", 76)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("rv_phi", 70)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res", 77),
                            loc: None,
                        }),
                        decl("done0", 78, prop(tm("res", 77), "done")),
                    ]),
                    if_node(
                        istrue(tm("done0", 78)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res", 77))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![SNode::Try {
                            body: vec![
                                run(vec![
                                    decl(
                                        "y1",
                                        86,
                                        Expr::Yield {
                                            value: bx(tm("res", 77)),
                                        },
                                    ),
                                    phi_assign_to("inner_phi", tm("y1", 86), 2),
                                ]),
                                inner_return_while,
                            ],
                            catches: vec![throw_catch],
                            note: None,
                            finally: None,
                        }],
                    ),
                ],
            },
        ],
        catches: err_catch("e1", 101, true),
        note: None,
        finally: None,
    };

    let wrapper_2 = SNode::Try {
        body: vec![run(vec![
            phi_decl("out_phi", 72),
            expr_stmt(prop(tm("out_phi", 72), "value")),
            Leaf::Assign {
                target: "normalCompletion".to_string(),
                value: boolean(true),
            },
        ])],
        catches: err_catch("e2", 102, false),
        note: None,
        finally: None,
    };

    let outer_fin_try = SNode::Try {
        body: vec![wrapper_1, wrapper_2],
        catches: vec![catch(
            "e_fin",
            vec![
                fin_stmt(),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e_fin", 103)))]),
            ],
        )],
        note: None,
        finally: None,
    };

    let mut nodes = vec![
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
                outer_fin_try,
                fin_stmt(),
                run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]),
            ],
        ),
    ];

    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut nodes,
        FunctionKind::Generator,
        &mut stats,
        &mut meta,
    );
    assert_eq!(stats.gen_driver_entry, 1);
    assert_eq!(stats.finally_fold, 1);
    assert_eq!(
        stats.yield_star_sites, 1,
        "post-finally PureLiteralReturnAtEnd coalescing must fold `yield* quickIter;`: {nodes:?}"
    );
    let mut saw_ys_quick_iter = false;
    walk_leaves(&nodes, &mut |l| {
        if matches!(
            l,
            Leaf::Raw(Stmt::Expr(Expr::YieldStar { value }))
                if value.as_ref() == &ident("quickIter")
        ) {
            saw_ys_quick_iter = true;
        }
    });
    assert!(
        saw_ys_quick_iter,
        "expected `yield* quickIter;` in {nodes:?}"
    );
}

#[test]
fn hbc_legacy_gen_post_finally_2_tok_ssa_return_and_enclosing_finally_peeling() {
    // Exact `v96` `star-rhs-iter-rtrn-res-value-final` interaction:
    // 1. `LoadConstUndefined r2; CompleteGenerator; Ret r2;` produces 2 clean tokens
    //    `[const u = undefined; return u;]` before temp re-inlining runs.
    // 2. Inside `L_outer`, both `.throw()` (`region 0`) and `.return()` (`L_inner`) are
    //    still wrapped in duplicate `catch (e_fin_in) { delegationComplete = true; throw e_fin_in; }`
    //    AND `catch (e_err_in) { errorCompletion = true; const u = undefined; return u; }`
    //    with NO `try region 2` tag on the outer `finally` `Try` (`enclosing.finallys` `fin_dup`).
    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };
    let fin_stmt = || {
        run(vec![Leaf::Assign {
            target: "delegationComplete".to_string(),
            value: boolean(true),
        }])
    };
    let wrap_in_dup_fin_and_err =
        |inner_body: Vec<SNode>, e_err: &str, u_id: u32, e_fin: &str, e_fin_id: u32| -> SNode {
            SNode::Try {
                body: vec![SNode::Try {
                    body: inner_body,
                    catches: vec![catch(
                        e_err,
                        vec![
                            run(vec![
                                Leaf::Assign {
                                    target: "errorCompletion".to_string(),
                                    value: boolean(true),
                                },
                                decl("u_in_c", u_id, undef()),
                            ]),
                            fin_stmt(),
                            run(vec![Leaf::Raw(Stmt::Return(Some(tm("u_in_c", u_id))))]),
                        ],
                    )],
                    note: Some("try region 1: wrapper".to_string()),
                    finally: None,
                }],
                catches: vec![catch(
                    e_fin,
                    vec![
                        fin_stmt(),
                        run(vec![Leaf::Raw(Stmt::Throw(tm(e_fin, e_fin_id)))]),
                    ],
                )],
                note: None,
                finally: None,
            }
        };

    let throw_catch = catch(
        "e_thr",
        vec![
            run(vec![decl("thr_m", 80, prop(tm("it", 75), "throw"))]),
            if_node(
                cmp(CmpOp::StrictEq, tm("thr_m", 80), undef()),
                vec![run(vec![
                    decl("cl_m", 81, prop(tm("it", 75), "return")),
                    expr_stmt(Expr::Call {
                        callee: bx(tm("cl_m", 81)),
                        this: Some(bx(tm("it", 75))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    }),
                    decl(
                        "te",
                        82,
                        Expr::Call {
                            callee: bx(ident("TypeError")),
                            this: None,
                            args: vec![],
                            kind: CallKind::New,
                        },
                    ),
                    Leaf::Raw(Stmt::Throw(tm("te", 82))),
                ])],
                vec![
                    run(vec![
                        decl(
                            "res_t",
                            83,
                            Expr::Call {
                                callee: bx(tm("thr_m", 80)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("e_thr", 79)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res_t", 83),
                            loc: None,
                        }),
                        decl("done_t", 84, prop(tm("res_t", 83), "done")),
                    ]),
                    if_node(
                        istrue(tm("done_t", 84)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res_t", 83))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![run(vec![
                            decl(
                                "y2",
                                85,
                                Expr::Yield {
                                    value: bx(tm("res_t", 83)),
                                },
                            ),
                            phi_assign_to("inner_phi", tm("y2", 85), 2),
                        ])],
                    ),
                ],
            ),
        ],
    );

    let inner_ret_protected = wrap_in_dup_fin_and_err(
        vec![
            run(vec![
                decl("ret_m_raw", 90, prop(tm("it", 75), "return")),
                phi_assign("ret_m_phi", tm("ret_m_raw", 90)),
                phi_decl("ret_m_phi", 73),
            ]),
            if_node(
                cmp(CmpOp::StrictEq, tm("ret_m_phi", 73), undef()),
                vec![
                    fin_stmt(),
                    run(vec![Leaf::Raw(Stmt::Return(Some(tm("inner_phi", 71))))]),
                ],
                vec![],
            ),
            run(vec![
                decl(
                    "ret_r",
                    91,
                    Expr::Call {
                        callee: bx(tm("ret_m_phi", 73)),
                        this: Some(bx(tm("it", 75))),
                        args: vec![tm("inner_phi", 71)],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("ret_r", 91),
                    loc: None,
                }),
                decl("done_r", 92, prop(tm("ret_r", 91), "done")),
            ]),
            if_node(
                istrue(tm("done_r", 92)),
                vec![
                    run(vec![decl("ret_v", 93, prop(tm("ret_r", 91), "value"))]),
                    fin_stmt(),
                    run(vec![Leaf::Raw(Stmt::Return(Some(tm("ret_v", 93))))]),
                ],
                vec![
                    run(vec![
                        decl(
                            "y3",
                            94,
                            Expr::Yield {
                                value: bx(tm("ret_r", 91)),
                            },
                        ),
                        phi_assign_to("inner_phi", tm("y3", 94), 2),
                    ]),
                    SNode::Continue {
                        label: Some("L_inner".to_string()),
                    },
                ],
            ),
        ],
        "e_err_ret",
        301,
        "e_fin_ret",
        302,
    );

    let inner_return_while = SNode::While {
        label: Some("L_inner".to_string()),
        cond: None,
        body: vec![
            run(vec![phi_decl("inner_phi", 71)]),
            if_node(
                cmp(
                    CmpOp::StrictNotEq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    num(0.0),
                ),
                vec![
                    run(vec![phi_assign_to("rv_phi", tm("inner_phi", 71), 1)]),
                    SNode::Continue {
                        label: Some("L_outer".to_string()),
                    },
                ],
                vec![],
            ),
            inner_ret_protected,
        ],
    };

    let loop_rem_protected = wrap_in_dup_fin_and_err(
        vec![
            SNode::Try {
                body: vec![run(vec![
                    decl(
                        "y1",
                        86,
                        Expr::Yield {
                            value: bx(tm("res", 77)),
                        },
                    ),
                    phi_assign_to("inner_phi", tm("y1", 86), 2),
                ])],
                catches: vec![throw_catch.clone()],
                note: None,
                finally: None,
            },
            SNode::Try {
                body: vec![inner_return_while],
                catches: vec![throw_catch],
                note: None,
                finally: None,
            },
        ],
        "e_err_loop",
        303,
        "e_fin_loop",
        304,
    );

    let wrapper_1 = SNode::Try {
        body: vec![
            run(vec![
                decl("sym_it", 74, prop(ident("Symbol"), "iterator")),
                decl(
                    "it",
                    75,
                    Expr::Call {
                        callee: bx(Expr::PropDyn {
                            object: bx(ident("quickIter")),
                            key: bx(tm("sym_it", 74)),
                        }),
                        this: Some(bx(ident("quickIter"))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 75),
                    loc: None,
                }),
                decl("next_fn", 76, prop(tm("it", 75), "next")),
                phi_assign_to("rv_phi", undef(), 1),
            ]),
            SNode::While {
                label: Some("L_outer".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("rv_phi", 70),
                        decl(
                            "res",
                            77,
                            Expr::Call {
                                callee: bx(tm("next_fn", 76)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("rv_phi", 70)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res", 77),
                            loc: None,
                        }),
                        decl("done0", 78, prop(tm("res", 77), "done")),
                    ]),
                    if_node(
                        istrue(tm("done0", 78)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res", 77))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![loop_rem_protected],
                    ),
                ],
            },
        ],
        catches: vec![catch(
            "e1",
            vec![
                run(vec![
                    Leaf::Assign {
                        target: "errorCompletion".to_string(),
                        value: boolean(true),
                    },
                    decl("u_c1", 233, undef()),
                ]),
                fin_stmt(),
                run(vec![Leaf::Raw(Stmt::Return(Some(tm("u_c1", 233))))]),
            ],
        )],
        note: Some("try region 1: wrapper #1".to_string()),
        finally: None,
    };

    let wrapper_2 = SNode::Try {
        body: vec![run(vec![
            phi_decl("out_phi", 72),
            expr_stmt(prop(tm("out_phi", 72), "value")),
            Leaf::Assign {
                target: "normalCompletion".to_string(),
                value: boolean(true),
            },
        ])],
        catches: vec![catch(
            "e2",
            vec![run(vec![Leaf::Assign {
                target: "errorCompletion".to_string(),
                value: boolean(true),
            }])],
        )],
        note: Some("try region 1: wrapper #6".to_string()),
        finally: None,
    };

    let outer_fin_try = SNode::Try {
        body: vec![wrapper_1, wrapper_2],
        catches: vec![catch(
            "e_fin",
            vec![
                fin_stmt(),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e_fin", 103)))]),
            ],
        )],
        note: None,
        finally: None,
    };

    let mut nodes = vec![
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
            vec![run(vec![
                decl("u_entry", 231, undef()),
                Leaf::Raw(Stmt::Return(Some(tm("u_entry", 231)))),
            ])],
            vec![
                outer_fin_try,
                fin_stmt(),
                run(vec![
                    decl("u_tail", 232, undef()),
                    Leaf::Raw(Stmt::Return(Some(tm("u_tail", 232)))),
                ]),
            ],
        ),
    ];

    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut nodes,
        FunctionKind::Generator,
        &mut stats,
        &mut meta,
    );
    assert_eq!(stats.gen_driver_entry, 1);
    assert_eq!(stats.finally_fold, 1);
    assert_eq!(
        stats.yield_star_sites, 1,
        "2-token SSA return + enclosing.finallys peeling must fold `yield* quickIter;`: {nodes:?}"
    );
}

#[test]
fn hbc_yield_star_protocol_cardinality_throw_if_not_object_and_deep_try_guards() {
    #[derive(Clone, Copy)]
    enum HbcMut {
        Baseline,
        DeepNestedTryWrappers,
        DuplicateThrowCallInCatch,
        WrongTinoInReturnArm,
        WrongTinoInOuterHeader,
        WrongTinoInThrowDefArm,
        MissingTypeErrorInUndefArm,
        WrongThrowMethodKey,
        WrongReturnMethodKey,
        CoerciveEqInThrowDispatch,
    }

    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };
    let build_hbc_ys = |mode: HbcMut| -> Vec<SNode> {
        let thr_key = if matches!(mode, HbcMut::WrongThrowMethodKey) {
            "foo"
        } else {
            "throw"
        };
        let ret_key = if matches!(mode, HbcMut::WrongReturnMethodKey) {
            "foo"
        } else {
            "return"
        };
        let undef_arm = if matches!(mode, HbcMut::MissingTypeErrorInUndefArm) {
            vec![run(vec![
                decl("cl_m", 81, prop(tm("it", 75), "return")),
                expr_stmt(Expr::Call {
                    callee: bx(tm("cl_m", 81)),
                    this: Some(bx(tm("it", 75))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                }),
                Leaf::Raw(Stmt::Throw(tm("e_thr", 79))),
            ])]
        } else {
            vec![run(vec![
                decl("cl_m", 81, prop(tm("it", 75), "return")),
                expr_stmt(Expr::Call {
                    callee: bx(tm("cl_m", 81)),
                    this: Some(bx(tm("it", 75))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                }),
                decl(
                    "te",
                    82,
                    Expr::Call {
                        callee: bx(ident("TypeError")),
                        this: None,
                        args: vec![],
                        kind: CallKind::New,
                    },
                ),
                Leaf::Raw(Stmt::Throw(tm("te", 82))),
            ])]
        };

        let mut def_call_leaves = vec![decl(
            "res_t",
            83,
            Expr::Call {
                callee: bx(tm("thr_m", 80)),
                this: Some(bx(tm("it", 75))),
                args: vec![tm("e_thr", 79)],
                kind: CallKind::Dynamic,
            },
        )];
        if matches!(mode, HbcMut::DuplicateThrowCallInCatch) {
            def_call_leaves.push(decl(
                "res_t_dup",
                183,
                Expr::Call {
                    callee: bx(tm("thr_m", 80)),
                    this: Some(bx(tm("it", 75))),
                    args: vec![tm("e_thr", 79)],
                    kind: CallKind::Dynamic,
                },
            ));
        }
        let thr_tino_val = if matches!(mode, HbcMut::WrongTinoInThrowDefArm) {
            tm("wrong_t", 999)
        } else {
            tm("res_t", 83)
        };
        def_call_leaves.push(Leaf::Raw(Stmt::ThrowIfNotObject {
            value: thr_tino_val,
            loc: None,
        }));
        def_call_leaves.push(decl("done_t", 84, prop(tm("res_t", 83), "done")));

        let thr_cond = if matches!(mode, HbcMut::CoerciveEqInThrowDispatch) {
            cmp(CmpOp::Eq, tm("thr_m", 80), num(0.0))
        } else {
            cmp(CmpOp::StrictEq, tm("thr_m", 80), undef())
        };

        let throw_catch = catch(
            "e_thr",
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_thr".to_string(),
                    }),
                    decl("thr_m", 80, prop(tm("it", 75), thr_key)),
                ]),
                if_node(
                    thr_cond,
                    undef_arm,
                    vec![
                        run(def_call_leaves),
                        if_node(
                            istrue(tm("done_t", 84)),
                            vec![
                                run(vec![phi_assign("out_phi", tm("res_t", 83))]),
                                SNode::Break {
                                    label: Some("L_outer".to_string()),
                                },
                            ],
                            vec![run(vec![
                                decl(
                                    "y2",
                                    85,
                                    Expr::Yield {
                                        value: bx(tm("res_t", 83)),
                                    },
                                ),
                                phi_assign_to("inner_phi", tm("y2", 85), 2),
                            ])],
                        ),
                    ],
                ),
            ],
        );

        let ret_tino_val = if matches!(mode, HbcMut::WrongTinoInReturnArm) {
            tm("wrong_t", 999)
        } else {
            tm("ret_r", 91)
        };

        let inner_return_while = SNode::While {
            label: Some("L_inner".to_string()),
            cond: None,
            body: vec![
                run(vec![phi_decl("inner_phi", 71)]),
                if_node(
                    cmp(
                        CmpOp::StrictNotEq,
                        Expr::GeneratorDriver {
                            resume: false,
                            genobj: bx(tm("g", 10)),
                        },
                        num(0.0),
                    ),
                    vec![
                        run(vec![phi_assign_to("rv_phi", tm("inner_phi", 71), 1)]),
                        SNode::Continue {
                            label: Some("L_outer".to_string()),
                        },
                    ],
                    vec![],
                ),
                run(vec![
                    decl("ret_m_raw", 90, prop(tm("it", 75), ret_key)),
                    phi_assign("ret_m_phi", tm("ret_m_raw", 90)),
                    phi_decl("ret_m_phi", 73),
                ]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("ret_m_phi", 73), undef()),
                    vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm(
                        "inner_phi",
                        71,
                    ))))])],
                    vec![],
                ),
                run(vec![
                    decl(
                        "ret_r",
                        91,
                        Expr::Call {
                            callee: bx(tm("ret_m_phi", 73)),
                            this: Some(bx(tm("it", 75))),
                            args: vec![tm("inner_phi", 71)],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: ret_tino_val,
                        loc: None,
                    }),
                    decl("done_r", 92, prop(tm("ret_r", 91), "done")),
                ]),
                if_node(
                    istrue(tm("done_r", 92)),
                    vec![run(vec![
                        decl("ret_v", 93, prop(tm("ret_r", 91), "value")),
                        Leaf::Raw(Stmt::Return(Some(tm("ret_v", 93)))),
                    ])],
                    vec![
                        run(vec![
                            decl(
                                "y3",
                                94,
                                Expr::Yield {
                                    value: bx(tm("ret_r", 91)),
                                },
                            ),
                            phi_assign_to("inner_phi", tm("y3", 94), 2),
                        ]),
                        SNode::Continue {
                            label: Some("L_inner".to_string()),
                        },
                    ],
                ),
            ],
        };

        let hdr_tino_val = if matches!(mode, HbcMut::WrongTinoInOuterHeader) {
            tm("wrong_t", 999)
        } else {
            tm("res", 77)
        };

        let mut core_seq = vec![
            run(vec![
                decl("sym_it", 74, prop(ident("Symbol"), "iterator")),
                decl(
                    "it",
                    75,
                    Expr::Call {
                        callee: bx(Expr::PropDyn {
                            object: bx(ident("quickIter")),
                            key: bx(tm("sym_it", 74)),
                        }),
                        this: Some(bx(ident("quickIter"))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 75),
                    loc: None,
                }),
                decl("next_fn", 76, prop(tm("it", 75), "next")),
                phi_assign_to("rv_phi", undef(), 1),
            ]),
            SNode::While {
                label: Some("L_outer".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("rv_phi", 70),
                        decl(
                            "res",
                            77,
                            Expr::Call {
                                callee: bx(tm("next_fn", 76)),
                                this: Some(bx(tm("it", 75))),
                                args: vec![tm("rv_phi", 70)],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: hdr_tino_val,
                            loc: None,
                        }),
                        decl("done0", 78, prop(tm("res", 77), "done")),
                    ]),
                    if_node(
                        istrue(tm("done0", 78)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res", 77))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![SNode::Try {
                            body: vec![
                                run(vec![
                                    decl(
                                        "y1",
                                        86,
                                        Expr::Yield {
                                            value: bx(tm("res", 77)),
                                        },
                                    ),
                                    phi_assign_to("inner_phi", tm("y1", 86), 2),
                                ]),
                                inner_return_while,
                            ],
                            catches: vec![throw_catch],
                            note: None,
                            finally: None,
                        }],
                    ),
                ],
            },
            run(vec![
                phi_decl("out_phi", 72),
                decl("final_v", 95, prop(tm("out_phi", 72), "value")),
                Leaf::Raw(Stmt::Return(Some(tm("final_v", 95)))),
            ]),
        ];

        if matches!(mode, HbcMut::DeepNestedTryWrappers) {
            for depth in 0..40u32 {
                core_seq = vec![SNode::Try {
                    body: core_seq,
                    catches: vec![catch(
                        &format!("e_wrap_{depth}"),
                        vec![run(vec![
                            Leaf::Raw(Stmt::CatchBind {
                                name: format!("e_wrap_{depth}"),
                            }),
                            expr_stmt(call1(
                                ident("outerHandler"),
                                tm(&format!("e_wrap_{depth}"), 500 + depth),
                            )),
                        ])],
                    )],
                    note: Some(format!("try region {depth}: wrapper #1")),
                    finally: None,
                }];
            }
        }

        vec![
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
                core_seq,
            ),
        ]
    };

    for pos_mode in [HbcMut::Baseline, HbcMut::DeepNestedTryWrappers] {
        let mut nodes = build_hbc_ys(pos_mode);
        let mut stats = FoldStats::default();
        let mut meta = CoroFoldMeta::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut nodes,
            FunctionKind::Generator,
            &mut stats,
            &mut meta,
        );
        assert_eq!(
            stats.yield_star_sites, 1,
            "valid Hermes yield* protocol shape must fold"
        );
    }

    for (label, neg_mode) in [
        (
            "duplicate throw_m.call(it, e)",
            HbcMut::DuplicateThrowCallInCatch,
        ),
        (
            "ThrowIfNotObject(wrongTemp) in .return() arm",
            HbcMut::WrongTinoInReturnArm,
        ),
        (
            "ThrowIfNotObject(wrongTemp) in outer .next() header",
            HbcMut::WrongTinoInOuterHeader,
        ),
        (
            "ThrowIfNotObject(wrongTemp) in .throw() def_arm",
            HbcMut::WrongTinoInThrowDefArm,
        ),
        (
            "missing TypeError throw in undef_arm",
            HbcMut::MissingTypeErrorInUndefArm,
        ),
        (
            "wrong .throw method key \"foo\"",
            HbcMut::WrongThrowMethodKey,
        ),
        (
            "wrong .return method key \"foo\"",
            HbcMut::WrongReturnMethodKey,
        ),
        (
            "coercive == 0 in .throw() dispatch",
            HbcMut::CoerciveEqInThrowDispatch,
        ),
    ] {
        let mut nodes = build_hbc_ys(neg_mode);
        let mut stats = FoldStats::default();
        let mut meta = CoroFoldMeta::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut nodes,
            FunctionKind::Generator,
            &mut stats,
            &mut meta,
        );
        assert_eq!(
            stats.yield_star_sites, 0,
            "corrupted Hermes yield* ({label}) MUST NOT fold (#147): {nodes:?}"
        );
    }
}

#[test]
fn hbc_throw_catch_done_outer_break_not_done_target_and_multi_site_scaling() {
    #[derive(Clone, Copy)]
    enum ThrowFlowMut {
        Valid,
        DoneMissingBreak,
        DoneBreaksInnerWrapperOnly,
        NotDoneWrongContinueLabel,
        NotDoneContinueOuterLabel,
        NotDoneContinueUnlabeled,
        NotDoneUnlabeledBreak,
        NotDoneFallthroughPastHoistedExit,
        Y2TargetsOuterHdrBlock,
    }

    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };

    let build_one_site = |site_k: u32, mode: ThrowFlowMut| -> Vec<SNode> {
        let b = 1000 + site_k * 40;
        let outer_hdr_blk = 10 + site_k * 2;
        let resume_hdr_blk = 11 + site_k * 2;
        let outer_lbl = format!("L_outer_{site_k}");
        let inner_lbl = format!("L_inner_{site_k}");
        let sym_it = format!("sym_it_{site_k}");
        let it = format!("it_{site_k}");
        let next_fn = format!("next_fn_{site_k}");
        let rv_phi = format!("rv_phi_{site_k}");
        let res = format!("res_{site_k}");
        let done0 = format!("done0_{site_k}");
        let out_phi = format!("out_phi_{site_k}");
        let inner_phi = format!("inner_phi_{site_k}");
        let y1 = format!("y1_{site_k}");
        let y2 = format!("y2_{site_k}");
        let y3 = format!("y3_{site_k}");
        let e_thr = format!("e_thr_{site_k}");
        let thr_m = format!("thr_m_{site_k}");
        let cl_m = format!("cl_m_{site_k}");
        let te = format!("te_{site_k}");
        let res_t = format!("res_t_{site_k}");
        let done_t = format!("done_t_{site_k}");
        let ret_m_raw = format!("ret_m_raw_{site_k}");
        let ret_m_phi = format!("ret_m_phi_{site_k}");
        let ret_r = format!("ret_r_{site_k}");
        let done_r = format!("done_r_{site_k}");
        let ret_v = format!("ret_v_{site_k}");
        let final_v = format!("final_v_{site_k}");

        let done_branch_nodes = match mode {
            ThrowFlowMut::DoneMissingBreak => {
                vec![run(vec![phi_assign(&out_phi, tm(&res_t, b + 13))])]
            }
            ThrowFlowMut::DoneBreaksInnerWrapperOnly => vec![
                run(vec![phi_assign(&out_phi, tm(&res_t, b + 13))]),
                SNode::Break {
                    label: Some("L_wrap_inner".to_string()),
                },
            ],
            _ => vec![
                run(vec![phi_assign(&out_phi, tm(&res_t, b + 13))]),
                SNode::Break {
                    label: Some(outer_lbl.clone()),
                },
            ],
        };

        let y2_target_blk = if matches!(mode, ThrowFlowMut::Y2TargetsOuterHdrBlock) {
            outer_hdr_blk
        } else {
            resume_hdr_blk
        };
        let mut not_done_nodes = vec![run(vec![
            decl(
                &y2,
                b + 15,
                Expr::Yield {
                    value: bx(tm(&res_t, b + 13)),
                },
            ),
            phi_assign_to(&inner_phi, tm(&y2, b + 15), y2_target_blk),
        ])];
        match mode {
            ThrowFlowMut::NotDoneWrongContinueLabel => {
                not_done_nodes.push(SNode::Continue {
                    label: Some("L_wrong".to_string()),
                });
            }
            ThrowFlowMut::NotDoneContinueOuterLabel => {
                not_done_nodes.push(SNode::Continue {
                    label: Some(outer_lbl.clone()),
                });
            }
            ThrowFlowMut::NotDoneContinueUnlabeled => {
                not_done_nodes.push(SNode::Continue { label: None });
            }
            ThrowFlowMut::NotDoneUnlabeledBreak => {
                not_done_nodes.push(SNode::Break { label: None });
            }
            _ => {}
        }

        let mut def_arm_nodes = vec![
            run(vec![
                decl(
                    &res_t,
                    b + 13,
                    Expr::Call {
                        callee: bx(tm(&thr_m, b + 10)),
                        this: Some(bx(tm(&it, b + 5))),
                        args: vec![tm(&e_thr, b + 9)],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm(&res_t, b + 13),
                    loc: None,
                }),
                decl(&done_t, b + 14, prop(tm(&res_t, b + 13), "done")),
            ]),
            if_node(
                istrue(tm(&done_t, b + 14)),
                done_branch_nodes,
                not_done_nodes,
            ),
        ];
        if matches!(mode, ThrowFlowMut::DoneBreaksInnerWrapperOnly) {
            def_arm_nodes = vec![SNode::Labeled {
                label: "L_wrap_inner".to_string(),
                body: def_arm_nodes,
            }];
        }

        let throw_catch = catch(
            &e_thr,
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: e_thr.clone(),
                    }),
                    decl(&thr_m, b + 10, prop(tm(&it, b + 5), "throw")),
                ]),
                if_node(
                    cmp(CmpOp::StrictEq, tm(&thr_m, b + 10), undef()),
                    vec![run(vec![
                        decl(&cl_m, b + 11, prop(tm(&it, b + 5), "return")),
                        expr_stmt(Expr::Call {
                            callee: bx(tm(&cl_m, b + 11)),
                            this: Some(bx(tm(&it, b + 5))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        }),
                        decl(
                            &te,
                            b + 12,
                            Expr::Call {
                                callee: bx(ident("TypeError")),
                                this: None,
                                args: vec![],
                                kind: CallKind::New,
                            },
                        ),
                        Leaf::Raw(Stmt::Throw(tm(&te, b + 12))),
                    ])],
                    def_arm_nodes,
                ),
            ],
        );

        let inner_return_while = SNode::While {
            label: Some(inner_lbl.clone()),
            cond: None,
            body: vec![
                run(vec![phi_decl(&inner_phi, b + 1)]),
                if_node(
                    cmp(
                        CmpOp::StrictNotEq,
                        Expr::GeneratorDriver {
                            resume: false,
                            genobj: bx(tm("g", 10)),
                        },
                        num(0.0),
                    ),
                    vec![
                        run(vec![phi_assign_to(
                            &rv_phi,
                            tm(&inner_phi, b + 1),
                            outer_hdr_blk,
                        )]),
                        SNode::Continue {
                            label: Some(outer_lbl.clone()),
                        },
                    ],
                    vec![],
                ),
                run(vec![
                    decl(&ret_m_raw, b + 20, prop(tm(&it, b + 5), "return")),
                    phi_assign(&ret_m_phi, tm(&ret_m_raw, b + 20)),
                    phi_decl(&ret_m_phi, b + 3),
                ]),
                if_node(
                    cmp(CmpOp::StrictEq, tm(&ret_m_phi, b + 3), undef()),
                    vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm(
                        &inner_phi,
                        b + 1,
                    ))))])],
                    vec![],
                ),
                run(vec![
                    decl(
                        &ret_r,
                        b + 21,
                        Expr::Call {
                            callee: bx(tm(&ret_m_phi, b + 3)),
                            this: Some(bx(tm(&it, b + 5))),
                            args: vec![tm(&inner_phi, b + 1)],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm(&ret_r, b + 21),
                        loc: None,
                    }),
                    decl(&done_r, b + 22, prop(tm(&ret_r, b + 21), "done")),
                ]),
                if_node(
                    istrue(tm(&done_r, b + 22)),
                    vec![run(vec![
                        decl(&ret_v, b + 23, prop(tm(&ret_r, b + 21), "value")),
                        Leaf::Raw(Stmt::Return(Some(tm(&ret_v, b + 23)))),
                    ])],
                    vec![
                        run(vec![
                            decl(
                                &y3,
                                b + 24,
                                Expr::Yield {
                                    value: bx(tm(&ret_r, b + 21)),
                                },
                            ),
                            phi_assign_to(&inner_phi, tm(&y3, b + 24), resume_hdr_blk),
                        ]),
                        SNode::Continue {
                            label: Some(inner_lbl),
                        },
                    ],
                ),
            ],
        };

        let exit_stmt = if matches!(mode, ThrowFlowMut::NotDoneFallthroughPastHoistedExit) {
            run(vec![
                phi_decl(&out_phi, b + 2),
                decl(&final_v, b + 25, prop(tm(&out_phi, b + 2), "value")),
                Leaf::Raw(Stmt::Return(Some(tm(&final_v, b + 25)))),
            ])
        } else {
            run(vec![
                phi_decl(&out_phi, b + 2),
                decl(&final_v, b + 25, prop(tm(&out_phi, b + 2), "value")),
                expr_stmt(call1(ident("consume"), tm(&final_v, b + 25))),
            ])
        };

        let mut outer_body = vec![
            run(vec![
                phi_decl(&rv_phi, b),
                decl(
                    &res,
                    b + 7,
                    Expr::Call {
                        callee: bx(tm(&next_fn, b + 6)),
                        this: Some(bx(tm(&it, b + 5))),
                        args: vec![tm(&rv_phi, b)],
                        kind: CallKind::Dynamic,
                    },
                ),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm(&res, b + 7),
                    loc: None,
                }),
                decl(&done0, b + 8, prop(tm(&res, b + 7), "done")),
            ]),
            if_node(
                istrue(tm(&done0, b + 8)),
                vec![
                    run(vec![phi_assign(&out_phi, tm(&res, b + 7))]),
                    SNode::Break {
                        label: Some(outer_lbl.clone()),
                    },
                ],
                vec![SNode::Try {
                    body: vec![
                        run(vec![
                            decl(
                                &y1,
                                b + 16,
                                Expr::Yield {
                                    value: bx(tm(&res, b + 7)),
                                },
                            ),
                            phi_assign_to(&inner_phi, tm(&y1, b + 16), resume_hdr_blk),
                        ]),
                        inner_return_while,
                    ],
                    catches: vec![throw_catch],
                    note: None,
                    finally: None,
                }],
            ),
        ];

        let mut seq = vec![run(vec![
            decl(&sym_it, b + 4, prop(ident("Symbol"), "iterator")),
            decl(
                &it,
                b + 5,
                Expr::Call {
                    callee: bx(Expr::PropDyn {
                        object: bx(ident("quickIter")),
                        key: bx(tm(&sym_it, b + 4)),
                    }),
                    this: Some(bx(ident("quickIter"))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            ),
            Leaf::Raw(Stmt::ThrowIfNotObject {
                value: tm(&it, b + 5),
                loc: None,
            }),
            decl(&next_fn, b + 6, prop(tm(&it, b + 5), "next")),
            phi_assign_to(&rv_phi, undef(), outer_hdr_blk),
        ])];

        if matches!(mode, ThrowFlowMut::NotDoneFallthroughPastHoistedExit) {
            outer_body.push(exit_stmt);
            seq.push(SNode::While {
                label: Some(outer_lbl),
                cond: None,
                body: outer_body,
            });
        } else {
            seq.push(SNode::While {
                label: Some(outer_lbl),
                cond: None,
                body: outer_body,
            });
            seq.push(exit_stmt);
        }
        seq
    };

    let wrap_hbc_gen = |body_seq: Vec<SNode>| -> Vec<SNode> {
        vec![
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
                body_seq,
            ),
        ]
    };

    // 1. Negative `.throw()` continuation and resume-dispatch `BlockId` cases (#147):
    //    all 8 invalid control-flow / phi-target shapes MUST reject!
    for (label, neg_mode) in [
        (
            "missing break in done branch",
            ThrowFlowMut::DoneMissingBreak,
        ),
        (
            "done breaking only inner wrapper label",
            ThrowFlowMut::DoneBreaksInnerWrapperOnly,
        ),
        (
            "not_done continue targeting wrong outer label",
            ThrowFlowMut::NotDoneWrongContinueLabel,
        ),
        (
            "not_done continue targeting outer_while (bypasses inner_while resume dispatch)",
            ThrowFlowMut::NotDoneContinueOuterLabel,
        ),
        (
            "not_done unlabeled continue",
            ThrowFlowMut::NotDoneContinueUnlabeled,
        ),
        (
            "not_done unlabeled break",
            ThrowFlowMut::NotDoneUnlabeledBreak,
        ),
        (
            "not_done fallthrough into hoisted post-if exit in outer_body",
            ThrowFlowMut::NotDoneFallthroughPastHoistedExit,
        ),
        (
            "y2 PhiAssign.to targeting outer_hdr_block instead of shared resume_hdr_block",
            ThrowFlowMut::Y2TargetsOuterHdrBlock,
        ),
    ] {
        let mut nodes = wrap_hbc_gen(build_one_site(0, ThrowFlowMut::Valid));
        let mut bad_nodes = wrap_hbc_gen(build_one_site(0, neg_mode));
        let mut pos_stats = FoldStats::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut nodes,
            FunctionKind::Generator,
            &mut pos_stats,
            &mut CoroFoldMeta::default(),
        );
        assert_eq!(pos_stats.yield_star_sites, 1);

        let mut neg_stats = FoldStats::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut bad_nodes,
            FunctionKind::Generator,
            &mut neg_stats,
            &mut CoroFoldMeta::default(),
        );
        assert_eq!(
            neg_stats.yield_star_sites, 0,
            "invalid Hermes .throw() control-flow ({label}) must NOT fold (#147)"
        );
    }

    // 2. Scaling regression (#147): 32 sequential Hermes `yield*` sites + 200-deep nested
    //    non-matching `Try` tower in one generator function (`O(N)` incremental window counts).
    let mut multi_seq: Vec<SNode> = Vec::new();
    for k in 0..32u32 {
        multi_seq.extend(build_one_site(k, ThrowFlowMut::Valid));
    }
    let mut tower = vec![run(vec![expr_stmt(call0(ident("leafWork")))])];
    for depth in 0..200u32 {
        tower = vec![SNode::Try {
            body: tower,
            catches: vec![catch(
                &format!("et_{depth}"),
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: format!("et_{depth}"),
                    }),
                    expr_stmt(call1(
                        ident("handleTower"),
                        tm(&format!("et_{depth}"), 50_000 + depth),
                    )),
                ])],
            )],
            note: None,
            finally: None,
        }];
    }
    multi_seq.extend(tower);
    multi_seq.push(run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]));

    let mut big_fn = wrap_hbc_gen(multi_seq);
    let mut big_stats = FoldStats::default();
    let mut big_meta = CoroFoldMeta::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut big_fn,
        FunctionKind::Generator,
        &mut big_stats,
        &mut big_meta,
    );
    assert_eq!(
        (big_stats.yield_star_sites, big_stats.yield_star_bound),
        (32, 32),
        "all 32 sequential Hermes yield* sites must fold alongside 200-deep Try tower"
    );

    // 3. External `done0` read after Hermes `yield*` MUST veto folding so `done0`'s
    //    declaration is never deleted while leaving a dangling read (#147)!
    let mut seq_with_external_done = build_one_site(0, ThrowFlowMut::Valid);
    seq_with_external_done.push(run(vec![
        expr_stmt(call1(ident("consume"), tm("done0_0", 108))),
        Leaf::Raw(Stmt::Return(Some(undef()))),
    ]));
    let mut ext_done_nodes = wrap_hbc_gen(seq_with_external_done);
    let mut ext_done_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut ext_done_nodes,
        FunctionKind::Generator,
        &mut ext_done_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        ext_done_stats.yield_star_sites, 0,
        "Hermes yield* followed by `consume(done0_0)` must bail cleanly (#147)"
    );
    let mut done_still_declared = false;
    walk_leaves(&ext_done_nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::Declare { name, .. }) if name == "done0_0") {
            done_still_declared = true;
        }
    });
    assert!(
        done_still_declared,
        "bailing Hermes yield* must preserve `done0_0` declaration: {ext_done_nodes:?}"
    );
}

#[test]
fn sweep_async_machinery_preserves_genobj_read_only_in_main_tree_control_headers() {
    // When `genobj` (or a feeding alias phi) appears ONLY in a main-tree control-header
    // expression (`SNode::If.cond`, `Switch.disc`, `While.cond`, etc.) with empty
    // `extra_live_seqs` / `pending_cleanups`, `sweep_async_machinery` MUST keep
    // `const g = CreateGenerator(...)` (and any feeding alias phi) alive (#147)!
    let genobj = ValueId::new(10);
    let aliases: BTreeSet<ValueId> = [genobj, ValueId::new(20)].into_iter().collect();

    // Case 1: direct `if (g) sideEffect();` in `nodes` with empty `extra_live_seqs`.
    let mut nodes_if = vec![
        run(vec![decl(
            "g",
            10,
            Expr::CreateGenerator { func: bx(undef()) },
        )]),
        if_node(
            tm("g", 10),
            vec![run(vec![expr_stmt(call0(ident("sideEffect")))])],
            vec![],
        ),
    ];
    sweep_async_machinery(&mut nodes_if, genobj, &aliases, &BTreeSet::new());
    let mut saw_create_gen = false;
    walk_leaves(&nodes_if, &mut |l| {
        if matches!(
            l,
            Leaf::Raw(Stmt::Declare { value_id, value: Expr::CreateGenerator { .. }, .. })
                if *value_id == genobj
        ) {
            saw_create_gen = true;
        }
    });
    assert!(
        saw_create_gen,
        "`if (g) sideEffect();` in main tree must preserve `const g = CreateGenerator()` (#147): {nodes_if:?}"
    );

    // Case 2: alias phi `pa = g;` read ONLY in `SNode::If.cond` (`if (pa) sideEffect();`).
    let mut nodes_alias_if = vec![
        run(vec![
            decl("g", 10, Expr::CreateGenerator { func: bx(undef()) }),
            phi_decl("pa", 20),
            phi_assign("pa", tm("g", 10)),
        ]),
        if_node(
            tm("pa", 20),
            vec![run(vec![expr_stmt(call0(ident("sideEffect")))])],
            vec![],
        ),
    ];
    sweep_async_machinery(&mut nodes_alias_if, genobj, &aliases, &BTreeSet::new());
    let SNode::Stmts(head_ls) = &nodes_alias_if[0] else {
        unreachable!()
    };
    assert_eq!(
        head_ls.len(),
        3,
        "feeding `CreateGenerator`, `PhiDecl(pa)`, and `PhiAssign(pa = g)` must all survive when `pa` is read in `If.cond` (#147): {head_ls:?}"
    );
}

#[test]
fn hbc_finally_bails_on_normal_prefix_temp_used_in_suffix_and_preserves_provenance_markers() {
    let wrap_hbc_gen = |body_seq: Vec<SNode>| -> Vec<SNode> {
        vec![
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
                body_seq,
            ),
        ]
    };

    // 1. Case A (post-`try` sibling continuation): normal cleanup prefix declares `t_norm`,
    //    and the retained continuation suffix `return t_norm;` references `t_norm` -> MUST BAIL!
    let try_with_catch_cleanup = SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("protectedWork")))])],
        catches: vec![catch(
            "e",
            vec![run(vec![
                decl("t_catch", 40, call0(ident("finStep"))),
                expr_stmt(call1(ident("sink"), tm("t_catch", 40))),
                Leaf::Raw(Stmt::Throw(tm("e", 39))),
            ])],
        )],
        note: None,
        finally: None,
    };

    let mut dangling_case_a = wrap_hbc_gen(vec![
        try_with_catch_cleanup.clone(),
        run(vec![
            decl("t_norm", 41, call0(ident("finStep"))),
            expr_stmt(call1(ident("sink"), tm("t_norm", 41))),
            Leaf::Raw(Stmt::Return(Some(tm("t_norm", 41)))),
        ]),
    ]);
    let mut bad_a_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut dangling_case_a,
        FunctionKind::Generator,
        &mut bad_a_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        bad_a_stats.finally_fold, 0,
        "Hermes finally Case A must bail when stripped normal prefix declares `t_norm` referenced in retained suffix (#147)"
    );

    // 1b. Case A outer-AST `PhiDecl` reference: normal cleanup prefix inside `if (branch)` `then`
    //     declares `var p_norm; p_norm = finStep();` (empty local suffix), while outer `return p_norm;`
    //     reads `p_norm` -> MUST BAIL!
    let mut outer_phi_case_a = wrap_hbc_gen(vec![
        if_node(
            ident("branch"),
            vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call0(ident("protectedWork")))])],
                    catches: vec![catch(
                        "e",
                        vec![run(vec![
                            phi_decl("p_catch", 42),
                            phi_assign("p_catch", call0(ident("finStep"))),
                            Leaf::Raw(Stmt::Throw(tm("e", 39))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                run(vec![
                    phi_decl("p_norm", 43),
                    phi_assign("p_norm", call0(ident("finStep"))),
                ]),
            ],
            vec![run(vec![phi_assign("p_norm", num(0.0))])],
        ),
        run(vec![Leaf::Raw(Stmt::Return(Some(tm("p_norm", 43))))]),
    ]);
    let mut outer_phi_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut outer_phi_case_a,
        FunctionKind::Generator,
        &mut outer_phi_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        outer_phi_stats.finally_fold, 0,
        "Hermes finally must bail when stripped normal prefix declares a `PhiDecl` referenced in the outer AST (#147)"
    );

    // 2. Case A disjoint prefix + synthetic provenance markers (`__erek_ys_prov:`,
    //    `__erek_for_of_meta:`) in the retained continuation suffix -> FOLDS and PRESERVES markers!
    let mut meta_a = CoroFoldMeta::default();
    let ys_prov_marker = meta_a.register_ys_prov(YieldStarProvMode::FromYieldsOnly {
        primary_yield_val: Some(ValueId::new(77)),
        internal_yields: 3,
    });
    let for_of_marker = meta_a.register_for_of(Some(ValueId::new(88)), BTreeSet::new());
    let mut ok_case_a = wrap_hbc_gen(vec![
        try_with_catch_cleanup,
        run(vec![
            decl("t_norm", 41, call0(ident("finStep"))),
            expr_stmt(call1(ident("sink"), tm("t_norm", 41))),
        ]),
        ys_prov_marker.clone(),
        run(vec![expr_stmt(Expr::YieldStar {
            value: bx(ident("del")),
        })]),
        SNode::ForOf {
            is_await: false,
            binding: "item".to_string(),
            iter: ident("arr"),
            body: vec![
                for_of_marker.clone(),
                run(vec![expr_stmt(call1(ident("consume"), ident("item")))]),
            ],
        },
        run(vec![Leaf::Raw(Stmt::Return(Some(num(1.0))))]),
    ]);
    let mut ok_a_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut ok_case_a,
        FunctionKind::Generator,
        &mut ok_a_stats,
        &mut meta_a,
    );
    assert_eq!(
        ok_a_stats.finally_fold, 1,
        "disjoint normal prefix must fold into `finally` (#147)"
    );
    assert!(
        ok_case_a.contains(&ys_prov_marker),
        "retained Case A suffix must preserve `__erek_ys_prov:` marker (#147): {ok_case_a:?}"
    );
    let has_for_of_marker = ok_case_a.iter().any(|n| {
        matches!(
            n,
            SNode::ForOf { body, .. } if body.first() == Some(&for_of_marker)
        )
    });
    assert!(
        has_for_of_marker,
        "retained Case A suffix must preserve `__erek_for_of_meta:` marker (#147): {ok_case_a:?}"
    );

    // 3. Case B (`extract_absorbed_normal_finally_tail`): bails when absorbed `<F>` declares
    //    `t_norm` referenced by `<AFTER>`, and preserves `__erek_ys_prov:` in `<AFTER>` when disjoint!
    let mk_case_b = |after_uses_f_temp: bool, prov_marker: SNode| -> Vec<SNode> {
        let after_ret_val = if after_uses_f_temp {
            tm("t_norm", 54)
        } else {
            Expr::YieldStar {
                value: bx(ident("del")),
            }
        };
        wrap_hbc_gen(vec![SNode::Try {
            body: vec![
                run(vec![decl(
                    "yv",
                    50,
                    Expr::Yield {
                        value: bx(num(5.0)),
                    },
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
                    vec![run(vec![
                        decl("t_ret", 51, call0(ident("finStep"))),
                        expr_stmt(call1(ident("sink"), tm("t_ret", 51))),
                        Leaf::Raw(Stmt::Return(Some(tm("yv", 50)))),
                    ])],
                    vec![
                        run(vec![
                            decl("t_norm", 54, call0(ident("finStep"))),
                            expr_stmt(call1(ident("sink"), tm("t_norm", 54))),
                        ]),
                        prov_marker,
                        run(vec![Leaf::Raw(Stmt::Return(Some(after_ret_val)))]),
                    ],
                ),
            ],
            catches: vec![catch(
                "e",
                vec![run(vec![
                    decl("t_catch", 52, call0(ident("finStep"))),
                    expr_stmt(call1(ident("sink"), tm("t_catch", 52))),
                    Leaf::Raw(Stmt::Throw(tm("e", 53))),
                ])],
            )],
            note: None,
            finally: None,
        }])
    };

    let mut meta_b_bad = CoroFoldMeta::default();
    let marker_b_bad = meta_b_bad.register_ys_prov(YieldStarProvMode::FromYieldsOnly {
        primary_yield_val: Some(ValueId::new(90)),
        internal_yields: 2,
    });
    let mut bad_case_b = mk_case_b(true, marker_b_bad);
    let mut bad_b_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut bad_case_b,
        FunctionKind::Generator,
        &mut bad_b_stats,
        &mut meta_b_bad,
    );
    assert_eq!(
        bad_b_stats.finally_fold, 0,
        "Hermes finally Case B must bail when absorbed `<F>` declares `t_norm` referenced in `<AFTER>` (#147)"
    );

    let mut meta_b_ok = CoroFoldMeta::default();
    let marker_b_ok = meta_b_ok.register_ys_prov(YieldStarProvMode::FromYieldsOnly {
        primary_yield_val: Some(ValueId::new(91)),
        internal_yields: 2,
    });
    let mut ok_case_b = mk_case_b(false, marker_b_ok.clone());
    let mut ok_b_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut ok_case_b,
        FunctionKind::Generator,
        &mut ok_b_stats,
        &mut meta_b_ok,
    );
    assert_eq!(ok_b_stats.finally_fold, 1);
    assert!(
        ok_case_b.contains(&marker_b_ok),
        "hoisted Case B `<AFTER>` must preserve `__erek_ys_prov:` marker (#147): {ok_case_b:?}"
    );

    // 4. Shared declaration name in BOTH `f_defs` (`catches[0]`) and stripped normal
    //    `finally` copy (`Stmt::Declare { name: "t_shared", .. }`):
    //    Because `finally { ... }` introduces its own JS block scope, any outer-AST
    //    reference to `t_shared` after `try/finally` MUST prevent `finally` folding,
    //    whereas zero outer references must fold cleanly (#147)!
    let mk_shared_decl_outer = |outer_reads_shared: bool| -> Vec<SNode> {
        let post_ret = if outer_reads_shared {
            tm("t_shared", 60)
        } else {
            num(7.0)
        };
        wrap_hbc_gen(vec![
            if_node(
                ident("branch"),
                vec![
                    SNode::Try {
                        body: vec![run(vec![expr_stmt(call0(ident("protectedWork")))])],
                        catches: vec![catch(
                            "e",
                            vec![run(vec![
                                decl("t_shared", 61, call0(ident("finStep"))),
                                expr_stmt(call1(ident("sink"), tm("t_shared", 61))),
                                Leaf::Raw(Stmt::Throw(tm("e", 39))),
                            ])],
                        )],
                        note: None,
                        finally: None,
                    },
                    run(vec![
                        decl("t_shared", 60, call0(ident("finStep"))),
                        expr_stmt(call1(ident("sink"), tm("t_shared", 60))),
                    ]),
                ],
                vec![],
            ),
            run(vec![Leaf::Raw(Stmt::Return(Some(post_ret)))]),
        ])
    };

    let mut shared_decl_used_after = mk_shared_decl_outer(true);
    let mut shared_used_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut shared_decl_used_after,
        FunctionKind::Generator,
        &mut shared_used_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        shared_used_stats.finally_fold, 0,
        "Hermes finally must bail when stripped normal copy's `Stmt::Declare` name (also in `f_defs`) is referenced after `try/finally` (#147)"
    );

    let mut shared_decl_disjoint = mk_shared_decl_outer(false);
    let mut shared_ok_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut shared_decl_disjoint,
        FunctionKind::Generator,
        &mut shared_ok_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        shared_ok_stats.finally_fold, 1,
        "Hermes finally must fold when `t_shared` in `f_defs` and stripped normal copy has zero outer references (#147)"
    );

    // 5. Preserve `.return()` semantics across `yield` / `yield*` + `finally` (#147):
    //    `function* g() { try { yield 1; } catch (e) { cleanup(); throw e; } cleanup(); }`
    //    has a bare `.return()` exit `if (mode === 0) return yv;` on `yield 1` (skipping `cleanup()`).
    //    `hbc_legacy_gen_fold_with_meta` MUST fold `yield 1` and keep `try/catch + cleanup()`,
    //    NEVER synthesizing `try { yield 1; } finally { cleanup(); }`!
    let mut bare_return_yield_try_catch = wrap_hbc_gen(vec![
        SNode::Try {
            body: vec![
                run(vec![decl(
                    "yv",
                    70,
                    Expr::Yield {
                        value: bx(num(1.0)),
                    },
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
                    vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("yv", 70))))])],
                    vec![],
                ),
            ],
            catches: vec![catch(
                "e",
                vec![run(vec![
                    expr_stmt(call0(ident("cleanup"))),
                    Leaf::Raw(Stmt::Throw(tm("e", 71))),
                ])],
            )],
            note: None,
            finally: None,
        },
        run(vec![
            expr_stmt(call0(ident("cleanup"))),
            Leaf::Raw(Stmt::Return(Some(undef()))),
        ]),
    ]);
    let mut bare_yield_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut bare_return_yield_try_catch,
        FunctionKind::Generator,
        &mut bare_yield_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        bare_yield_stats.gen_driver_sites, 2,
        "entry + `yield 1` with bare return-mode exit must fold (#147)"
    );
    assert_eq!(
        bare_yield_stats.finally_fold, 0,
        "`try {{ yield 1; }} catch (e) {{ cleanup(); throw e; }} cleanup();` must NOT fold into `finally` (#147)"
    );
    assert!(
        matches!(
            bare_return_yield_try_catch
                .iter()
                .find(|n| !matches!(n, SNode::Stmts(ls) if ls.is_empty())),
            Some(SNode::Try {
                catches,
                finally: None,
                ..
            }) if catches.len() == 1
        ),
        "retained AST must keep `try {{ yield 1; }} catch (e) {{ cleanup(); throw e; }}` with `finally: None`: {bare_return_yield_try_catch:?}"
    );

    // Nested inner `try { yield 1; } finally { innerClean(); }` inside outer
    // `try { ... } catch (e2) { outerClean(); throw e2; } outerClean();` (where `yield 1`'s
    // `.return()` arm runs ONLY `innerClean()` and skips `outerClean()`) must fold ONLY the
    // inner `finally` (`finally_fold == 1`) and refuse folding the outer `try/catch`!
    let mut inner_finally_outer_catch = wrap_hbc_gen(vec![
        SNode::Try {
            body: vec![SNode::Try {
                body: vec![
                    run(vec![decl(
                        "yv",
                        72,
                        Expr::Yield {
                            value: bx(num(1.0)),
                        },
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
                        vec![run(vec![
                            expr_stmt(call0(ident("innerClean"))),
                            Leaf::Raw(Stmt::Return(Some(tm("yv", 72)))),
                        ])],
                        vec![run(vec![expr_stmt(call0(ident("innerClean")))])],
                    ),
                ],
                catches: vec![catch(
                    "e1",
                    vec![run(vec![
                        expr_stmt(call0(ident("innerClean"))),
                        Leaf::Raw(Stmt::Throw(tm("e1", 73))),
                    ])],
                )],
                note: None,
                finally: None,
            }],
            catches: vec![catch(
                "e2",
                vec![run(vec![
                    expr_stmt(call0(ident("outerClean"))),
                    Leaf::Raw(Stmt::Throw(tm("e2", 74))),
                ])],
            )],
            note: None,
            finally: None,
        },
        run(vec![
            expr_stmt(call0(ident("outerClean"))),
            Leaf::Raw(Stmt::Return(Some(undef()))),
        ]),
    ]);
    let mut nested_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut inner_finally_outer_catch,
        FunctionKind::Generator,
        &mut nested_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        nested_stats.finally_fold, 1,
        "only inner `finally {{ innerClean(); }}` may fold when `yield 1`'s return-mode exit lacks `outerClean()` (#147)"
    );
    assert!(
        matches!(
            inner_finally_outer_catch
                .iter()
                .find(|n| !matches!(n, SNode::Stmts(ls) if ls.is_empty())),
            Some(SNode::Try {
                catches,
                finally: None,
                ..
            }) if catches.len() == 1
        ),
        "outer `try/catch` must keep `finally: None`: {inner_finally_outer_catch:?}"
    );

    // Unmarked `yield*` inside `try { yield* del; } catch (e) { cleanup(); throw e; } cleanup();`
    // (empty `.return()` cleanup) must also refuse synthesizing `finally` (#147):
    let mut unmarked_ys_try_catch = wrap_hbc_gen(vec![
        SNode::Try {
            body: vec![run(vec![expr_stmt(Expr::YieldStar {
                value: bx(ident("del")),
            })])],
            catches: vec![catch(
                "e",
                vec![run(vec![
                    expr_stmt(call0(ident("cleanup"))),
                    Leaf::Raw(Stmt::Throw(tm("e", 75))),
                ])],
            )],
            note: None,
            finally: None,
        },
        run(vec![
            expr_stmt(call0(ident("cleanup"))),
            Leaf::Raw(Stmt::Return(Some(undef()))),
        ]),
    ]);
    let mut unmarked_ys_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut unmarked_ys_try_catch,
        FunctionKind::Generator,
        &mut unmarked_ys_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        unmarked_ys_stats.finally_fold, 0,
        "`try {{ yield* del; }} catch (e) {{ cleanup(); throw e; }} cleanup();` with empty `.return()` cleanup must NOT fold into `finally` (#147)"
    );

    // 6. `Expr::GlobalThis` collision in Hermes reference / name-count walkers (#147):
    //    Stripped normal-copy declaration named `"globalThis"` colliding with `Expr::GlobalThis`
    //    in the retained body or outer continuation MUST be rejected!
    let mut hbc_global_this_collision = wrap_hbc_gen(vec![
        if_node(
            ident("branch"),
            vec![
                SNode::Try {
                    body: vec![run(vec![expr_stmt(call1(
                        ident("observe"),
                        Expr::GlobalThis,
                    ))])],
                    catches: vec![catch(
                        "e",
                        vec![run(vec![
                            decl("t_catch", 80, call0(ident("finStep"))),
                            expr_stmt(call1(ident("sink"), tm("t_catch", 80))),
                            Leaf::Raw(Stmt::Throw(tm("e", 81))),
                        ])],
                    )],
                    note: None,
                    finally: None,
                },
                run(vec![
                    decl("globalThis", 82, call0(ident("finStep"))),
                    expr_stmt(call1(ident("sink"), tm("globalThis", 82))),
                ]),
            ],
            vec![],
        ),
        run(vec![Leaf::Raw(Stmt::Return(Some(Expr::GlobalThis)))]),
    ]);
    let mut hbc_gt_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut hbc_global_this_collision,
        FunctionKind::Generator,
        &mut hbc_gt_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(
        hbc_gt_stats.finally_fold, 0,
        "Hermes finally must reject stripped normal-copy declaration named `globalThis` colliding with `Expr::GlobalThis` (#147)"
    );
}

#[test]
fn hbc_legacy_gen_rejects_explicit_dot_call_across_all_yield_star_protocol_calls() {
    #[derive(Clone, Copy, Debug)]
    enum Site {
        Baseline,
        GetIterPropName,
        GetIterPropDyn,
        NextPropName,
        NextPropDyn,
        ClosePropName,
        ClosePropDyn,
        ThrowPropName,
        ThrowPropDyn,
        ReturnPropName,
        ReturnPropDyn,
    }

    let phi_assign_to = |target: &str, value: Expr, to_blk: u32| -> Leaf {
        Leaf::Raw(Stmt::PhiAssign {
            target: target.to_string(),
            value,
            to: BlockId::new(to_blk),
            exceptional: false,
        })
    };
    let prop_dyn = |obj: Expr, key: Expr| Expr::PropDyn {
        object: bx(obj),
        key: bx(key),
    };
    let mk_dot_call = |fn_expr: Expr, use_dyn: bool, args: Vec<Expr>| -> Expr {
        let callee = if use_dyn {
            prop_dyn(fn_expr.clone(), strlit("call"))
        } else {
            prop(fn_expr.clone(), "call")
        };
        Expr::Call {
            callee: bx(callee),
            this: Some(bx(fn_expr)),
            args,
            kind: CallKind::Dynamic,
        }
    };

    let build_body = |site: Site| -> Vec<SNode> {
        let preamble = vec![
            decl("g", 10, Expr::CreateGenerator { func: bx(undef()) }),
            decl("v_zero", 64, num(0.0)),
            phi_decl("rv_phi", 70),
            phi_decl("inner_phi", 71),
            phi_decl("out_phi", 72),
            phi_decl("ret_m_phi", 73),
        ];

        let close_call = match site {
            Site::ClosePropName => mk_dot_call(tm("cl_m", 81), false, vec![tm("it", 75)]),
            Site::ClosePropDyn => mk_dot_call(tm("cl_m", 81), true, vec![tm("it", 75)]),
            _ => Expr::Call {
                callee: bx(tm("cl_m", 81)),
                this: Some(bx(tm("it", 75))),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        };
        let throw_call = match site {
            Site::ThrowPropName => {
                mk_dot_call(tm("thr_m", 80), false, vec![tm("it", 75), tm("e_thr", 79)])
            }
            Site::ThrowPropDyn => {
                mk_dot_call(tm("thr_m", 80), true, vec![tm("it", 75), tm("e_thr", 79)])
            }
            _ => Expr::Call {
                callee: bx(tm("thr_m", 80)),
                this: Some(bx(tm("it", 75))),
                args: vec![tm("e_thr", 79)],
                kind: CallKind::Dynamic,
            },
        };
        let return_call = match site {
            Site::ReturnPropName => mk_dot_call(
                tm("ret_m_phi", 73),
                false,
                vec![tm("it", 75), tm("inner_phi", 71)],
            ),
            Site::ReturnPropDyn => mk_dot_call(
                tm("ret_m_phi", 73),
                true,
                vec![tm("it", 75), tm("inner_phi", 71)],
            ),
            _ => Expr::Call {
                callee: bx(tm("ret_m_phi", 73)),
                this: Some(bx(tm("it", 75))),
                args: vec![tm("inner_phi", 71)],
                kind: CallKind::Dynamic,
            },
        };
        let next_call = match site {
            Site::NextPropName => mk_dot_call(
                tm("next_fn", 76),
                false,
                vec![tm("it", 75), tm("rv_phi", 70)],
            ),
            Site::NextPropDyn => mk_dot_call(
                tm("next_fn", 76),
                true,
                vec![tm("it", 75), tm("rv_phi", 70)],
            ),
            _ => Expr::Call {
                callee: bx(tm("next_fn", 76)),
                this: Some(bx(tm("it", 75))),
                args: vec![tm("rv_phi", 70)],
                kind: CallKind::Dynamic,
            },
        };
        let iter_call = match site {
            Site::GetIterPropName => mk_dot_call(tm("it_fn", 79), false, vec![ident("arr")]),
            Site::GetIterPropDyn => mk_dot_call(tm("it_fn", 79), true, vec![ident("arr")]),
            _ => Expr::Call {
                callee: bx(tm("it_fn", 79)),
                this: Some(bx(ident("arr"))),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        };

        let throw_catch = catch(
            "e_thr",
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_thr".to_string(),
                    }),
                    decl("thr_m", 80, prop(tm("it", 75), "throw")),
                ]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("thr_m", 80), undef()),
                    vec![run(vec![
                        decl("cl_m", 81, prop(tm("it", 75), "return")),
                        expr_stmt(close_call),
                        decl(
                            "te",
                            82,
                            Expr::Call {
                                callee: bx(ident("TypeError")),
                                this: None,
                                args: vec![],
                                kind: CallKind::New,
                            },
                        ),
                        Leaf::Raw(Stmt::Throw(tm("te", 82))),
                    ])],
                    vec![
                        run(vec![
                            decl("res_t", 83, throw_call),
                            Leaf::Raw(Stmt::ThrowIfNotObject {
                                value: tm("res_t", 83),
                                loc: None,
                            }),
                            decl("done_t", 84, prop(tm("res_t", 83), "done")),
                        ]),
                        if_node(
                            istrue(tm("done_t", 84)),
                            vec![
                                run(vec![phi_assign("out_phi", tm("res_t", 83))]),
                                SNode::Break {
                                    label: Some("L_outer".to_string()),
                                },
                            ],
                            vec![run(vec![
                                decl(
                                    "y2",
                                    85,
                                    Expr::Yield {
                                        value: bx(tm("res_t", 83)),
                                    },
                                ),
                                phi_assign_to("inner_phi", tm("y2", 85), 2),
                            ])],
                        ),
                    ],
                ),
            ],
        );

        let inner_return_while = SNode::While {
            label: Some("L_inner".to_string()),
            cond: None,
            body: vec![
                run(vec![phi_decl("inner_phi", 71)]),
                if_node(
                    cmp(
                        CmpOp::StrictNotEq,
                        Expr::GeneratorDriver {
                            resume: false,
                            genobj: bx(tm("g", 10)),
                        },
                        tm("v_zero", 64),
                    ),
                    vec![
                        run(vec![phi_assign_to("rv_phi", tm("inner_phi", 71), 1)]),
                        SNode::Continue {
                            label: Some("L_outer".to_string()),
                        },
                    ],
                    vec![],
                ),
                run(vec![decl("ret_m_raw", 90, prop(tm("it", 75), "return"))]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("ret_m_raw", 90), undef()),
                    vec![run(vec![phi_assign("ret_m_phi", undef())])],
                    vec![run(vec![phi_assign("ret_m_phi", tm("ret_m_raw", 90))])],
                ),
                run(vec![phi_decl("ret_m_phi", 73)]),
                if_node(
                    cmp(CmpOp::StrictEq, tm("ret_m_phi", 73), undef()),
                    vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm(
                        "inner_phi",
                        71,
                    ))))])],
                    vec![],
                ),
                run(vec![
                    decl("ret_r", 91, return_call),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("ret_r", 91),
                        loc: None,
                    }),
                    decl("done_r", 92, prop(tm("ret_r", 91), "done")),
                ]),
                if_node(
                    istrue(tm("done_r", 92)),
                    vec![run(vec![
                        decl("ret_v", 93, prop(tm("ret_r", 91), "value")),
                        Leaf::Raw(Stmt::Return(Some(tm("ret_v", 93)))),
                    ])],
                    vec![
                        run(vec![
                            decl(
                                "y3",
                                94,
                                Expr::Yield {
                                    value: bx(tm("ret_r", 91)),
                                },
                            ),
                            phi_assign_to("inner_phi", tm("y3", 94), 2),
                        ]),
                        SNode::Continue {
                            label: Some("L_inner".to_string()),
                        },
                    ],
                ),
            ],
        };

        let gen_cont = vec![
            run(vec![
                decl("sym_it", 74, prop(ident("Symbol"), "iterator")),
                decl("it_fn", 79, prop_dyn(ident("arr"), tm("sym_it", 74))),
                decl("it", 75, iter_call),
                Leaf::Raw(Stmt::ThrowIfNotObject {
                    value: tm("it", 75),
                    loc: None,
                }),
                decl("next_fn", 76, prop(tm("it", 75), "next")),
                phi_assign_to("rv_phi", undef(), 1),
            ]),
            SNode::While {
                label: Some("L_outer".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("rv_phi", 70),
                        decl("res", 77, next_call),
                        Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("res", 77),
                            loc: None,
                        }),
                        decl("done0", 78, prop(tm("res", 77), "done")),
                    ]),
                    if_node(
                        istrue(tm("done0", 78)),
                        vec![
                            run(vec![phi_assign("out_phi", tm("res", 77))]),
                            SNode::Break {
                                label: Some("L_outer".to_string()),
                            },
                        ],
                        vec![SNode::Try {
                            body: vec![
                                run(vec![
                                    decl(
                                        "y1",
                                        86,
                                        Expr::Yield {
                                            value: bx(tm("res", 77)),
                                        },
                                    ),
                                    phi_assign_to("inner_phi", tm("y1", 86), 2),
                                ]),
                                inner_return_while,
                            ],
                            catches: vec![throw_catch],
                            note: None,
                            finally: None,
                        }],
                    ),
                ],
            },
            run(vec![
                phi_decl("out_phi", 72),
                Leaf::Raw(Stmt::Return(Some(prop(tm("out_phi", 72), "value")))),
            ]),
        ];

        vec![
            run(preamble),
            if_node(
                cmp(
                    CmpOp::StrictEq,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: bx(tm("g", 10)),
                    },
                    tm("v_zero", 64),
                ),
                vec![run(vec![Leaf::Raw(Stmt::Return(Some(undef())))])],
                gen_cont,
            ),
        ]
    };

    // Positive baseline with genuine receiver-bound calls (`this: Some(...)`) folds cleanly!
    let mut pos = build_body(Site::Baseline);
    let mut pos_stats = FoldStats::default();
    crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
        &mut pos,
        FunctionKind::Generator,
        &mut pos_stats,
        &mut CoroFoldMeta::default(),
    );
    assert_eq!(pos_stats.yield_star_sites, 1);

    // Every explicit `.call` property lookup (`PropName("call")` and `PropDyn("call")`)
    // across `[Symbol.iterator]`, `next`, `close`, `throw`, and `return` MUST NOT fold!
    for bad_site in [
        Site::GetIterPropName,
        Site::GetIterPropDyn,
        Site::NextPropName,
        Site::NextPropDyn,
        Site::ClosePropName,
        Site::ClosePropDyn,
        Site::ThrowPropName,
        Site::ThrowPropDyn,
        Site::ReturnPropName,
        Site::ReturnPropDyn,
    ] {
        let mut neg = build_body(bad_site);
        let mut neg_stats = FoldStats::default();
        crate::folds::machines::hbc_legacy_gen::hbc_legacy_gen_fold_with_meta(
            &mut neg,
            FunctionKind::Generator,
            &mut neg_stats,
            &mut CoroFoldMeta::default(),
        );
        assert_eq!(
            neg_stats.yield_star_sites, 0,
            "explicit `.call` property lookup at {bad_site:?} must NOT fold in hbc_legacy_gen"
        );
    }
}
