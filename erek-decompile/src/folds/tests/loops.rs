//! Iterator-loop (`for..of`, `for..in`, `for await..of`) and loop-test fold unit tests.

use super::*;

#[test]
fn for_of_fold_positive_and_normalized_test_form() {
    let mut nodes = for_of_site();
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_of, 1);
    assert_eq!(
        nodes,
        vec![SNode::ForOf {
            is_await: false,
            binding: "v".to_string(),
            iter: ident("src"),
            body: vec![run(vec![expr_stmt(call1(ident("print"), tm("v", 26)))])],
        }]
    );
    // The `while (true) { wiring; if (t) break; … }` emission form
    // normalizes to the same fold: the loop test becomes an
    // `if (done) break` after the header wiring run.
    let mut nodes = for_of_site();
    let SNode::While { body, cond, .. } = &mut nodes[1] else {
        unreachable!()
    };
    let _ = cond.take();
    let test_if = if_node(
        istrue(tm("done", 25)),
        vec![SNode::Break { label: None }],
        vec![],
    );
    body.insert(1, test_if);
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_of, 1);
    assert!(matches!(&nodes[0], SNode::ForOf { .. }));
    // An async iterator marks the folded loop `for await…of`.
    let mut nodes = for_of_site();
    let SNode::Stmts(pre) = &mut nodes[0] else {
        unreachable!()
    };
    pre[0] = decl(
        "it",
        10,
        Expr::Iter {
            op: IterOp::GetAsyncIterator,
            obj: bx(ident("src")),
            status: NodeStatus::Plumbing,
        },
    );
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_await_of, 1);
    assert!(matches!(&nodes[0], SNode::ForOf { is_await: true, .. }));
}

#[test]
fn for_of_match_bail_pins() {
    let site = for_of_site();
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
    assert!(match_for_of(&pre, &wcond, &body).is_some());
    // Truncated pre-run: no room for the iterator pair.
    assert!(match_for_of(&pre[..1], &wcond, &body).is_none());
    // The iterator declare must be GetIterator/GetAsyncIterator.
    let mut bad = pre.clone();
    bad[0] = decl("it", 10, ident("notiter"));
    assert!(match_for_of(&bad, &wcond, &body).is_none());
    // The `next` declare must load `.next` off the iterator.
    let mut bad = pre.clone();
    bad[1] = decl("next", 11, prop(tm("it", 10), "previous"));
    assert!(match_for_of(&bad, &wcond, &body).is_none());
    // The header must be a statement run.
    let mut bbody = body.clone();
    bbody[0] = SNode::Honest("h".to_string());
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    // … and carry at least one phi.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr.remove(0);
    hdr.remove(0);
    // (phi decls removed; res call's callee is then no phi)
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    // The res call must be an argument-free call of a header phi.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr[2] = decl("res", 23, call1(tm("np", 20), ident("x")));
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr[2] = decl("res", 23, call0(tm("other", 99)));
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    // Elided guards between the call and the done decl are skipped.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr.insert(3, elided("Guard"));
    assert!(match_for_of(&pre, &wcond, &bbody).is_some());
    // The done decl must read `.done` off the res temp.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr[3] = decl("done", 25, prop(tm("res", 23), "finished"));
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    // Trailing header junk bails.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr.push(expr_stmt(ident("extra")));
    assert!(match_for_of(&pre, &wcond, &bbody).is_none());
    // The while test must be the `!done` entry / `done` break test (wrappers stripped; #147).
    assert!(match_for_of(&pre, &isfalse(tm("done", 25)), &body).is_some());
    assert!(match_for_of(&pre, &istrue(tm("done", 25)), &body).is_none());
    assert!(
        crate::folds::loops::match_for_of_with_polarity(&pre, &istrue(tm("done", 25)), true, &body)
            .is_some()
    );
    assert!(
        crate::folds::loops::match_for_of_with_polarity(
            &pre,
            &isfalse(tm("done", 25)),
            true,
            &body
        )
        .is_none()
    );
    assert!(match_for_of(&pre, &ident("other"), &body).is_none());
    assert!(match_for_of(&pre, &num(1.0), &body).is_none());
    // The pre-loop assigns must wire `next` into the call's phi.
    let mut bad = pre.clone();
    bad[2] = phi_assign("np", tm("it", 10));
    assert!(match_for_of(&bad, &wcond, &body).is_none());
}

#[test]
fn for_in_fold_positive_with_hoisted_phi_and_copy_elimination() {
    let mut nodes = for_in_site();
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_in, 1);
    // The pass-through phi's wiring is hoisted above the loop.
    assert_eq!(
        nodes[0],
        run(vec![
            phi_decl("xp", 21),
            phi_assign("xp", ident("invariant"))
        ])
    );
    let SNode::ForIn { binding, obj, body } = &nodes[1] else {
        panic!("expected ForIn: {nodes:?}")
    };
    assert_eq!(binding, "k");
    assert_eq!(obj, &ident("src"));
    // The copy-phi chain and self-assigns are gone.
    assert_eq!(
        body.as_slice(),
        [
            run(vec![expr_stmt(call1(ident("print"), tm("k", 31)))]),
            if_node(ident("c"), vec![], vec![]),
        ]
    );
}

#[test]
fn for_in_match_bail_pins() {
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
    assert!(match_for_in(&pre, &wcond, &body).is_some());
    // Header: phi decls then exactly the NextPropName declare.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr.push(expr_stmt(ident("extra")));
    assert!(match_for_in(&pre, &wcond, &bbody).is_none());
    // NextPropName must read a header phi.
    let mut bbody = body.clone();
    let SNode::Stmts(hdr) = &mut bbody[0] else {
        unreachable!()
    };
    hdr[2] = decl(
        "k",
        31,
        Expr::Iter {
            op: IterOp::NextPropName,
            obj: bx(tm("other", 99)),
            status: NodeStatus::Plumbing,
        },
    );
    assert!(match_for_in(&pre, &wcond, &bbody).is_none());
    // Every header phi needs exactly one wiring assign.
    let mut bad = pre.clone();
    bad.remove(1);
    assert!(match_for_in(&bad, &wcond, &body).is_none());
    // The iterator phi's value must be the GetPropIterator.
    let mut bad = pre.clone();
    bad[0] = phi_assign("ip", ident("src"));
    assert!(match_for_in(&bad, &wcond, &body).is_none());
    // An extra phi's initial value must not reference the internals.
    let mut bad = pre.clone();
    bad[1] = phi_assign("xp", tm("ip", 20));
    assert!(match_for_in(&bad, &wcond, &body).is_none());
    // The condition must be `undefined == k` (either order/op).
    assert!(match_for_in(&pre, &cmp(CmpOp::NotEq, tm("k", 31), undef()), &body).is_some());
    assert!(match_for_in(&pre, &cmp(CmpOp::Eq, ident("u"), tm("k", 31)), &body).is_none());
    assert!(match_for_in(&pre, &ident("k"), &body).is_none());
}

#[test]
fn elim_internal_copy_phis_bail_pins() {
    let mut roots: BTreeMap<String, Expr> = BTreeMap::new();
    roots.insert("r".to_string(), tm("r", 60));
    // A phi with a non-temp source is not a copy.
    let mut out = vec![run(vec![
        phi_decl("cp", 40),
        phi_assign("cp", num(1.0)),
        expr_stmt(tm("cp", 40)),
    ])];
    elim_internal_copy_phis(&mut out, &roots);
    assert!(nodes_use_any(&out, &["cp".to_string()]));
    // Sources resolving to different roots disqualify the phi.
    roots.insert("s".to_string(), tm("s", 61));
    let mut out = vec![run(vec![
        phi_decl("cp", 40),
        phi_assign("cp", tm("r", 60)),
        phi_assign("cp", tm("s", 61)),
    ])];
    elim_internal_copy_phis(&mut out, &roots);
    let SNode::Stmts(kept) = &out[0] else {
        unreachable!()
    };
    assert!(kept.len() == 3, "not a copy: {kept:?}");
    // An assign-less phi is skipped entirely.
    let mut out = vec![run(vec![phi_decl("cp", 40)])];
    elim_internal_copy_phis(&mut out, &roots);
    assert_eq!(out.len(), 1);
    // drop_self_assign_tail shapes.
    let mut out: Vec<SNode> = vec![];
    drop_self_assign_tail(&mut out);
    let mut out = vec![SNode::Continue { label: None }];
    drop_self_assign_tail(&mut out);
    assert_eq!(out.len(), 1);
    let mut out = vec![run(vec![phi_assign("q", ident("z"))])];
    drop_self_assign_tail(&mut out);
    assert_eq!(out.len(), 1, "not a self-assign run");
    let mut out = vec![
        run(vec![expr_stmt(ident("a"))]),
        run(vec![phi_assign("q", tm("q", 5))]),
        SNode::Break { label: None },
    ];
    drop_self_assign_tail(&mut out);
    assert_eq!(out.len(), 2, "the self-assign run before a break drops");
    // take_value_declare: only a leading `.value` load declare.
    let mut leaves = vec![decl("v", 1, prop(tm("res", 2), "value"))];
    assert_eq!(
        take_value_declare(&mut leaves, "res"),
        Some("v".to_string())
    );
    assert!(leaves.is_empty());
    let mut leaves = vec![decl("v", 1, prop(tm("res", 2), "other"))];
    assert_eq!(take_value_declare(&mut leaves, "res"), None);
}

#[test]
fn single_pass_for_in_positive_and_bail_pins() {
    let mut nodes = single_pass_for_in_site(cmp(CmpOp::Eq, tm("k", 31), undef()));
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_in, 1);
    // The assign run survives (its other leaves stay); the folded
    // ForIn replaces the header run + exit test.
    assert!(matches!(&nodes[0], SNode::Stmts(_)));
    let SNode::ForIn { binding, obj, body } = &nodes[1] else {
        panic!("expected ForIn: {nodes:?}")
    };
    assert_eq!(binding, "k");
    assert_eq!(obj, &ident("src"));
    // The non-diverging one-shot body gains a trailing break.
    assert_eq!(body.last(), Some(&SNode::Break { label: None }), "{body:?}");
    // Polarity variants: NotEq puts the body on the then arm.
    let mut site = single_pass_for_in_site(cmp(CmpOp::NotEq, tm("k", 31), undef()));
    let SNode::If {
        then, otherwise, ..
    } = &mut site[2]
    else {
        unreachable!()
    };
    let body_nodes = std::mem::take(otherwise);
    *then = body_nodes;
    assert!(match_single_pass_for_in(&site, 1).is_some());
    // Wrapped tests (isfalse/isnot invert the arms).
    let mut site = single_pass_for_in_site(isfalse(cmp(CmpOp::Eq, tm("k", 31), undef())));
    let SNode::If {
        then, otherwise, ..
    } = &mut site[2]
    else {
        unreachable!()
    };
    let body_nodes = std::mem::take(otherwise);
    *then = body_nodes;
    assert!(match_single_pass_for_in(&site, 1).is_some());
    let site = single_pass_for_in_site(istrue(cmp(CmpOp::StrictEq, undef(), tm("k", 31))));
    assert!(match_single_pass_for_in(&site, 1).is_some());

    let good = single_pass_for_in_site(cmp(CmpOp::Eq, tm("k", 31), undef()));
    // The header must be exactly [PhiDecl it, NextPropName declare].
    let mut bad = good.clone();
    bad[1] = SNode::Honest("h".to_string());
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    let mut bad = good.clone();
    let SNode::Stmts(hdr) = &mut bad[1] else {
        unreachable!()
    };
    hdr.push(expr_stmt(ident("x")));
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // The NextPropName must read the phi-declared iterator.
    let mut bad = good.clone();
    let SNode::Stmts(hdr) = &mut bad[1] else {
        unreachable!()
    };
    hdr[1] = decl(
        "k",
        31,
        Expr::Iter {
            op: IterOp::NextPropName,
            obj: bx(tm("other", 99)),
            status: NodeStatus::Plumbing,
        },
    );
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // There must be a previous non-Honest statement run…
    assert!(match_single_pass_for_in(&good[1..], 0).is_none());
    // … whose last leaf is the GetPropIterator phi-assign…
    let mut bad = good.clone();
    bad[0] = SNode::Honest("h".to_string());
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    let mut bad = good.clone();
    let SNode::Stmts(pre) = &mut bad[0] else {
        unreachable!()
    };
    pre[1] = phi_assign("it", ident("src"));
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // … targeting the same iterator temp.
    let mut bad = good.clone();
    let SNode::Stmts(pre) = &mut bad[0] else {
        unreachable!()
    };
    pre[1] = phi_assign(
        "other",
        Expr::Iter {
            op: IterOp::GetPropIterator,
            obj: bx(ident("src")),
            status: NodeStatus::Plumbing,
        },
    );
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // The exit test must be an if…
    let mut bad = good.clone();
    bad[2] = SNode::Honest("h".to_string());
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // … a compare against undefined …
    let mut bad = good.clone();
    bad[2] = if_node(ident("k"), vec![], vec![run(vec![])]);
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    let mut bad = good.clone();
    bad[2] = if_node(cmp(CmpOp::Eq, ident("u"), ident("v")), vec![], vec![]);
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // … with the body on the not-done arm and the other arm empty.
    let mut bad = good.clone();
    bad[2] = if_node(
        cmp(CmpOp::Eq, tm("k", 31), undef()),
        vec![run(vec![expr_stmt(ident("x"))])],
        vec![run(vec![expr_stmt(ident("y"))])],
    );
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // The iterated expression must not reference the internals.
    let mut bad = good.clone();
    let SNode::Stmts(pre) = &mut bad[0] else {
        unreachable!()
    };
    pre[1] = phi_assign(
        "it",
        Expr::Iter {
            op: IterOp::GetPropIterator,
            obj: bx(tm("k", 31)),
            status: NodeStatus::Plumbing,
        },
    );
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // Nothing outside the matched trio may use the internals.
    let mut bad = good.clone();
    bad.push(run(vec![expr_stmt(tm("k", 31))]));
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // The assign run's earlier leaves must not use them either.
    let mut bad = good.clone();
    let SNode::Stmts(pre) = &mut bad[0] else {
        unreachable!()
    };
    pre[0] = expr_stmt(tm("it", 30));
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // The body must not reference the iterator plumbing…
    let mut bad = good.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    otherwise[0] = run(vec![expr_stmt(tm("it", 30))]);
    assert!(match_single_pass_for_in(&bad, 1).is_none());
    // … nor grow a stray continue.
    let mut bad = good.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    otherwise.push(SNode::Continue { label: None });
    assert!(match_single_pass_for_in(&bad, 1).is_none());
}

#[test]
fn normalize_loop_test_and_pre_leaf_trims() {
    // normalize_loop_test shape guards.
    let body = vec![
        run(vec![expr_stmt(ident("a"))]),
        if_node(ident("t"), vec![SNode::Break { label: None }], vec![]),
        run(vec![expr_stmt(ident("b"))]),
    ];
    let (test, new_body) = normalize_loop_test(&body).expect("the d-P4 form");
    assert_eq!(test, ident("t"));
    assert_eq!(new_body.len(), 2);
    // Not [Stmts, If, ..].
    assert!(normalize_loop_test(&[run(vec![])]).is_none());
    assert!(
        normalize_loop_test(&[SNode::Honest("h".to_string()), SNode::Break { label: None }])
            .is_none()
    );
    // The break arm must be exactly an unlabeled break with no else.
    assert!(
        normalize_loop_test(&[run(vec![]), if_node(ident("t"), vec![run(vec![])], vec![]),])
            .is_none()
    );
    assert!(
        normalize_loop_test(&[
            run(vec![]),
            if_node(
                ident("t"),
                vec![SNode::Break { label: None }],
                vec![run(vec![])]
            ),
        ])
        .is_none()
    );
    // merged_pre_leaves concatenates adjacent runs only.
    let nodes = vec![
        SNode::Honest("h".to_string()),
        run(vec![expr_stmt(ident("a"))]),
        run(vec![expr_stmt(ident("b"))]),
        SNode::Break { label: None },
    ];
    assert_eq!(merged_pre_leaves(&nodes, 3).len(), 2);
    assert!(merged_pre_leaves(&nodes, 1).is_empty());
    // trim_pre_leaves walks backwards, removing emptied nodes and
    // stopping at a non-run node.
    let mut nodes = vec![
        SNode::Honest("h".to_string()),
        run(vec![expr_stmt(ident("a")), expr_stmt(ident("b"))]),
        run(vec![expr_stmt(ident("c"))]),
        SNode::Break { label: None },
    ];
    let removed = trim_pre_leaves(&mut nodes, 3, 3);
    assert_eq!(removed, 2);
    assert_eq!(
        nodes,
        vec![SNode::Honest("h".to_string()), SNode::Break { label: None }]
    );
    // An Honest node stops the backwards walk before the cut
    // completes; already-empty runs still count as removals.
    let mut nodes = vec![
        SNode::Honest("h".to_string()),
        run(vec![expr_stmt(ident("a"))]),
        SNode::Break { label: None },
    ];
    let removed = trim_pre_leaves(&mut nodes, 2, 5);
    assert_eq!(removed, 1);
    assert_eq!(nodes.len(), 2);
    // trim_driver_pre_leaves skips honesty comments and empty runs.
    let mut nodes = vec![
        run(vec![expr_stmt(ident("a")), expr_stmt(ident("b"))]),
        SNode::Honest("h".to_string()),
        run(vec![]),
        run(vec![expr_stmt(ident("c"))]),
        SNode::Break { label: None },
    ];
    let removed = trim_driver_pre_leaves(&mut nodes, 4, 3);
    assert_eq!(removed, 3);
    assert_eq!(nodes.len(), 2, "{nodes:?}");
    assert!(matches!(&nodes[0], SNode::Honest(_)));
    // gather_driver_pre_leaves likewise skips comments/empty runs.
    let nodes = vec![
        run(vec![expr_stmt(ident("a"))]),
        SNode::Honest("h".to_string()),
        run(vec![]),
        run(vec![expr_stmt(ident("b"))]),
        SNode::Break { label: None },
    ];
    let got = gather_driver_pre_leaves(&nodes, 4);
    assert_eq!(got.len(), 2);
}

#[test]
fn dead_loop_exit_throw_sweep() {
    // The N70 residue: an unlabeled `while (true)` whose header
    // declares an uncaught-await temp, followed by `throw <temp>`.
    let site = || {
        vec![
            SNode::While {
                label: None,
                cond: None,
                body: vec![
                    run(vec![decl(
                        "a",
                        50,
                        Expr::Await {
                            value: bx(ident("p")),
                            uncaught: true,
                        },
                    )]),
                    SNode::Honest("h".to_string()),
                ],
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("a", 50)))]),
        ]
    };
    let mut nodes = site();
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 1);
    assert!(matches!(&nodes[1], SNode::Honest(_)));
    // A trailing `Unreachable` marker rides along.
    let mut nodes = site();
    let SNode::Stmts(tail) = &mut nodes[1] else {
        unreachable!()
    };
    tail.push(Leaf::Raw(Stmt::Unreachable));
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 1);
    // Bails: a loop with a label is never a candidate.
    let mut nodes = site();
    let SNode::While { label, .. } = &mut nodes[0] else {
        unreachable!()
    };
    *label = Some("l".to_string());
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // The residue must be a sibling run…
    let mut nodes = site();
    nodes.pop();
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // … of exactly the throw (+marker) shape…
    let mut nodes = site();
    nodes[1] = run(vec![expr_stmt(ident("x"))]);
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // … throwing a header await temp…
    let mut nodes = site();
    nodes[1] = run(vec![Leaf::Raw(Stmt::Throw(tm("other", 99)))]);
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // … with no header await, nothing is swept.
    let mut nodes = site();
    let SNode::While { body, .. } = &mut nodes[0] else {
        unreachable!()
    };
    body[0] = run(vec![decl("a", 50, ident("p"))]);
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // A live exit break keeps the residue.
    let mut nodes = site();
    let SNode::While { body, .. } = &mut nodes[0] else {
        unreachable!()
    };
    body.push(SNode::Break { label: None });
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // A labeled jump anywhere in the subtree keeps it too.
    let mut nodes = site();
    let SNode::While { body, .. } = &mut nodes[0] else {
        unreachable!()
    };
    body.push(SNode::Break {
        label: Some("l".to_string()),
    });
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
    // Honest markers and empty runs between the loop and the
    // residue are skipped by the sibling scan.
    let mut nodes = site();
    nodes.insert(1, SNode::Honest("cut".to_string()));
    nodes.insert(2, run(vec![]));
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 1);
    // A caught await (uncaught: false) is not the dispatch temp.
    let mut nodes = site();
    let SNode::While { body, .. } = &mut nodes[0] else {
        unreachable!()
    };
    body[0] = run(vec![decl(
        "a",
        50,
        Expr::Await {
            value: bx(ident("p")),
            uncaught: false,
        },
    )]);
    let mut stats = FoldStats::default();
    sweep_dead_loop_exit_throws(&mut nodes, &mut stats);
    assert_eq!(stats.dead_exit_throw, 0);
}

#[test]
fn for_await_driver_positive_fold() {
    let mut nodes = driver_shape();
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_await_of, 1);
    let SNode::ForOf {
        is_await: true,
        binding,
        iter,
        body,
    } = &nodes[0]
    else {
        panic!("expected the folded for-await: {nodes:?}")
    };
    assert_eq!(binding, "x");
    assert_eq!(iter, &ident("src"));
    // The bookkeeping phi collapsed to its invariant source.
    assert_eq!(
        body.as_slice(),
        [run(vec![Leaf::Raw(Stmt::StoreProp {
            object: ident("out"),
            name: "items".to_string(),
            dot_legal: true,
            value: tm("x", 26),
            own: false,
        })])]
    );
    // The done-arm tail was re-homed after the loop.
    assert_eq!(
        nodes[1],
        run(vec![expr_stmt(call1(ident("print"), ident("out")))])
    );
    assert_eq!(nodes.len(), 2);
}

#[test]
fn for_await_driver_try_wrapped_binding() {
    let mut nodes = driver_shape();
    let body = driver_body(&mut nodes);
    let SNode::If { otherwise, .. } = &mut body[3] else {
        unreachable!()
    };
    otherwise[0] = SNode::Try {
        body: vec![run(vec![
            decl("x", 26, prop(tm("aw", 24), "value")),
            exc_assign("it2", tm("ip", 21)),
            Leaf::Raw(Stmt::StoreProp {
                object: tm("bk", 22),
                name: "items".to_string(),
                dot_legal: true,
                value: tm("x", 26),
                own: false,
            }),
        ])],
        catches: vec![catch(
            "ce",
            vec![
                run(vec![
                    phi_decl("it2", 54),
                    decl("rr", 55, prop(tm("it2", 54), "return")),
                ]),
                if_node(
                    cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(Expr::Call {
                        callee: bx(tm("rr", 55)),
                        this: Some(bx(tm("it2", 54))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    })])],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
            ],
        )],
        note: None,
        finally: None,
    };
    assert!(match_for_await_driver(&nodes, 1).is_some());
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_await_of, 1);
    let SNode::ForOf { body, .. } = &nodes[0] else {
        unreachable!()
    };
    // The cleanup try dissolved loudly; the store survived.
    assert!(matches!(&body[0], SNode::Honest(_)), "{body:?}");
    assert!(matches!(&body[1], SNode::Stmts(_)));
    // A handler that is NOT the cleanup shape bails the fold.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise[0] = SNode::Try {
            body: vec![run(vec![decl("x", 26, prop(tm("aw", 24), "value"))])],
            catches: vec![catch("ce", vec![run(vec![expr_stmt(ident("x"))])])],
            note: None,
            finally: None,
        };
    });
}

#[test]
fn for_await_driver_bail_pins() {
    // The iterator setup must be a GetAsyncIterator declare…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[0] = decl(
            "it",
            10,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(ident("src")),
                status: NodeStatus::Plumbing,
            },
        );
    });
    // … followed by the `.next` load on it.
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[1] = decl("next", 11, prop(tm("it", 10), "previous"));
    });
    // Every trailing assign must target a header phi.
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre.push(phi_assign("stray", ident("v")));
    });
    // The body scan accepts only runs / honesty comments before the
    // dispatch.
    driver_bails(|nodes| {
        driver_body(nodes).insert(1, SNode::Break { label: None });
    });
    // Nothing significant may follow the dispatch.
    driver_bails(|nodes| {
        driver_body(nodes).push(run(vec![expr_stmt(ident("extra"))]));
    });
    // The header must open with phi decls.
    driver_bails(|nodes| {
        driver_body(nodes)[0] = run(vec![]);
    });
    // The res call must be an argument-free call…
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[0] = decl(
            "res",
            23,
            Expr::Call {
                callee: bx(tm("np", 20)),
                this: Some(bx(tm("ip", 21))),
                args: vec![ident("x")],
                kind: CallKind::Direct,
            },
        );
    });
    // … of a header phi…
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[0] = decl("res", 23, call0(tm("other", 99)));
    });
    // … with the receiver phi as `this`.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[0] = decl("res", 23, call0(tm("np", 20)));
    });
    // The folded dispatch's await of `res` is required…
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[2] = decl(
            "aw",
            24,
            Expr::Await {
                value: bx(tm("res", 23)),
                uncaught: false,
            },
        );
    });
    // … and `done` must load `.done` off the await temp.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[4] = decl("done", 25, prop(tm("aw", 24), "finished"));
    });
    // No trailing header junk.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr.push(expr_stmt(ident("extra")));
    });
    // The wiring must feed both call phis.
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[2] = phi_assign("np", tm("it", 10));
    });
    // The done test is a POSITIVE test of the done temp: an
    // inverted or foreign test bails.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { cond, .. } = &mut body[3] else {
            unreachable!()
        };
        *cond = isfalse(tm("done", 25));
    });
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { cond, .. } = &mut body[3] else {
            unreachable!()
        };
        *cond = istrue(tm("other", 99));
    });
    // The done arm must end in the exit break.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { then, .. } = &mut body[3] else {
            unreachable!()
        };
        then.retain(|n| !matches!(n, SNode::Break { .. }));
    });
    // The else arm must yield the value binding…
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        let SNode::Stmts(bind) = &mut otherwise[0] else {
            unreachable!()
        };
        bind.remove(0);
    });
    // … from a run or cleanup try, not an arbitrary node.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise[0] = SNode::While {
            label: None,
            cond: None,
            body: vec![],
        };
    });
    // A bookkeeping phi with two different sources…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre.push(phi_assign("bk", ident("other")));
    });
    // … or an effectful source…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[4] = phi_assign("bk", call0(ident("f")));
    });
    // … or a phi-valued source…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[4] = phi_assign("bk", tm("np", 20));
    });
    // … bails. So does an unread-source phi still read in the body…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre.remove(4);
    });
    // … or referenced after the loop.
    driver_bails(|nodes| {
        nodes.push(run(vec![expr_stmt(tm("bk", 22))]));
    });
    // An internal temp surviving in the kept body bails.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        let SNode::Stmts(bind) = &mut otherwise[0] else {
            unreachable!()
        };
        bind.push(expr_stmt(tm("res", 23)));
    });
    // A surviving declare of a folded phi bails (without counting
    // as a use — the synthetic decl is name-only).
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        let SNode::Stmts(bind) = &mut otherwise[0] else {
            unreachable!()
        };
        bind.push(Leaf::Decl {
            name: "np".to_string(),
            mutable: true,
            value: None,
        });
    });
}

#[test]
fn for_of_cleanup_try_binding() {
    // The value binding may sit inside the iterator-cleanup try
    // (which dissolves loudly when the handlers are cleanup-shaped).
    let mut nodes = for_of_site();
    let SNode::While { body, .. } = &mut nodes[1] else {
        unreachable!()
    };
    let binding_run = body[1].clone();
    body[1] = SNode::Try {
        body: vec![SNode::Honest("cut".to_string()), binding_run],
        catches: vec![catch(
            "ce",
            vec![
                run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                if_node(
                    cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                    vec![run(vec![expr_stmt(Expr::Call {
                        callee: bx(tm("rr", 55)),
                        this: Some(bx(tm("it", 10))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    })])],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
            ],
        )],
        note: None,
        finally: None,
    };
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_of, 1);
    let SNode::ForOf { body, .. } = &nodes[0] else {
        unreachable!()
    };
    assert!(matches!(&body[0], SNode::Honest(_)), "{body:?}");
    assert!(
        body.iter().any(|n| matches!(n, SNode::Stmts(_))),
        "{body:?}"
    );
    // A non-cleanup handler keeps the loop unfolded.
    let mut nodes = for_of_site();
    let SNode::While { body, .. } = &mut nodes[1] else {
        unreachable!()
    };
    let binding_run = body[1].clone();
    body[1] = SNode::Try {
        body: vec![binding_run],
        catches: vec![catch("ce", vec![run(vec![expr_stmt(ident("x"))])])],
        note: None,
        finally: None,
    };
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_of, 0);
    // A try whose body lacks the binding is just the body.
    let mut nodes = for_of_site();
    let SNode::While { body, .. } = &mut nodes[1] else {
        unreachable!()
    };
    body[1] = SNode::Try {
        body: vec![run(vec![expr_stmt(ident("unrelated"))])],
        catches: vec![],
        note: None,
        finally: None,
    };
    let mut nodes2 = body.clone();
    // rebuild_loop_body with the binding still in the NEXT run.
    let mut stats = FoldStats::default();
    fold(&mut nodes2, &mut stats);
    let _ = nodes;
    let _ = stats;
}

#[test]
fn for_await_driver_same_source_backedge() {
    // A bookkeeping phi fed the SAME invariant source by two
    // pre-loop assigns (the try-splitting duplicates regions).
    let mut nodes = driver_shape();
    let SNode::Stmts(pre) = &mut nodes[0] else {
        unreachable!()
    };
    pre.push(phi_assign("bk", ident("out")));
    assert!(match_for_await_driver(&nodes, 1).is_some());
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_await_of, 1);
}

#[test]
fn residual_driver_checkpoint_pins() {
    // The candidate node must be an unlabeled `while (true)`.
    let mut nodes = driver_shape();
    nodes[1] = SNode::Honest("h".to_string());
    assert!(match_for_await_driver(&nodes, 1).is_none());
    let mut nodes = driver_shape();
    let SNode::While { label, .. } = &mut nodes[1] else {
        unreachable!()
    };
    *label = Some("l".to_string());
    assert!(match_for_await_driver(&nodes, 1).is_none());
    // The call's receiver must be a header phi (callee covered
    // elsewhere).
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::Stmts(hdr) = &mut body[2] else {
            unreachable!()
        };
        hdr[0] = decl(
            "res",
            23,
            Expr::Call {
                callee: bx(tm("np", 20)),
                this: Some(bx(tm("not_a_phi", 99))),
                args: vec![],
                kind: CallKind::Direct,
            },
        );
    });
    // The binding scan skips leading honesty comments in the body.
    let mut nodes = driver_shape();
    {
        let body = driver_body(&mut nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise.insert(0, SNode::Honest("note".to_string()));
    }
    assert!(match_for_await_driver(&nodes, 1).is_some());
    // A cleanup try WITHOUT the value binding ends the scan with
    // none.
    driver_bails(|nodes| {
        let body = driver_body(nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise[0] = try_node(vec![run(vec![expr_stmt(ident("x"))])], vec![]);
    });
    // A no-source bookkeeping phi is foldable only when unused:
    // unused folds (dropped assigns)…
    let mut nodes = driver_shape();
    {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre.remove(4); // the bk ← out entry assign
        let body = driver_body(&mut nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        let SNode::Stmts(bind) = &mut otherwise[0] else {
            unreachable!()
        };
        bind.remove(1); // and the store reading bk
    }
    assert!(match_for_await_driver(&nodes, 1).is_some());
    // … used in the re-homed tail bails…
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre.remove(4);
        let body = driver_body(nodes);
        let SNode::If {
            otherwise, then, ..
        } = &mut body[3]
        else {
            unreachable!()
        };
        let SNode::Stmts(bind) = &mut otherwise[0] else {
            unreachable!()
        };
        bind.remove(1);
        let SNode::Stmts(tail) = &mut then[0] else {
            unreachable!()
        };
        tail.push(expr_stmt(tm("bk", 22)));
    });
    // … and a phi source that is itself a header phi bails (no
    // chains).
    driver_bails(|nodes| {
        let SNode::Stmts(pre) = &mut nodes[0] else {
            unreachable!()
        };
        pre[4] = phi_assign("bk", tm("ip", 21));
    });
}

#[test]
fn rebuild_loop_body_shape_bails() {
    let folded = || LoopFold {
        is_await: false,
        is_in: false,
        iter: ident("src"),
        iter_val: None,
        pre_cut: 0,
        phi_names: vec!["np".to_string()],
        res_name: Some("res".to_string()),
        done_name: Some("done".to_string()),
        done_flag_seeds: vec![],
        done_falsy_seeds: vec![],
        extra_internals: vec!["it".to_string(), "next".to_string()],
        hoisted: vec![],
    };
    let hdr = || {
        run(vec![
            phi_decl("np", 20),
            decl("res", 23, call0(tm("np", 20))),
            decl("done", 25, prop(tm("res", 23), "done")),
        ])
    };
    let binding = || {
        run(vec![
            decl("v", 26, prop(tm("res", 23), "value")),
            expr_stmt(call1(ident("print"), tm("v", 26))),
        ])
    };
    // The positive: header + binding run.
    let body = vec![hdr(), binding()];
    let (b, out) = rebuild_loop_body(&body, &folded()).expect("corpus shape");
    assert_eq!(b, "v");
    assert_eq!(out.len(), 1);
    // The body must outlive its header.
    assert!(rebuild_loop_body(&[], &folded()).is_none());
    // The binding must be a `.value` declare…
    assert!(rebuild_loop_body(&[hdr(), run(vec![expr_stmt(ident("x"))])], &folded()).is_none());
    // … in a run or cleanup try, not an arbitrary node.
    assert!(rebuild_loop_body(&[hdr(), SNode::Honest("h".to_string())], &folded()).is_none());
    // Internal temps must not survive in the kept body.
    assert!(
        rebuild_loop_body(
            &[hdr(), {
                let mut b = binding();
                let SNode::Stmts(r) = &mut b else {
                    unreachable!()
                };
                r.push(expr_stmt(tm("np", 20)));
                b
            }],
            &folded(),
        )
        .is_none()
    );
    // The for-in rebuild: header must be a run, and the binding is
    // its last declare.
    let folded_in = || LoopFold {
        is_await: false,
        is_in: true,
        iter: ident("src"),
        iter_val: None,
        pre_cut: 0,
        phi_names: vec!["ip".to_string()],
        res_name: None,
        done_name: None,
        done_flag_seeds: vec![],
        done_falsy_seeds: vec![],
        extra_internals: vec!["ip".to_string()],
        hoisted: vec![],
    };
    let in_hdr = || {
        run(vec![
            phi_decl("ip", 20),
            decl(
                "k",
                31,
                Expr::Iter {
                    op: IterOp::NextPropName,
                    obj: bx(tm("ip", 20)),
                    status: NodeStatus::Plumbing,
                },
            ),
        ])
    };
    let (b, out) = rebuild_loop_body(
        &[
            in_hdr(),
            run(vec![expr_stmt(call1(ident("print"), tm("k", 31)))]),
        ],
        &folded_in(),
    )
    .expect("for-in rebuild");
    assert_eq!(b, "k");
    assert_eq!(out.len(), 1);
    assert!(rebuild_loop_body(&[SNode::Honest("h".to_string())], &folded_in()).is_none());
    assert!(rebuild_loop_body(&[run(vec![phi_decl("ip", 20)])], &folded_in()).is_none());
    // … and the internals must not be read post-elimination.
    assert!(
        rebuild_loop_body(
            &[in_hdr(), run(vec![expr_stmt(tm("ip", 20))])],
            &folded_in(),
        )
        .is_none()
    );
    // fold_loops leaves a non-matching loop alone.
    let mut nodes = vec![SNode::While {
        label: Some("l".to_string()),
        cond: Some(ident("c")),
        body: vec![],
    }];
    let before = nodes.clone();
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(nodes, before);
}

#[test]
fn single_pass_residual_pins() {
    // A pre-run holding ONLY the wiring assign is consumed whole.
    let mut nodes = single_pass_for_in_site(cmp(CmpOp::Eq, tm("k", 31), undef()));
    let SNode::Stmts(pre) = &mut nodes[0] else {
        unreachable!()
    };
    pre.remove(0); // drop the setup call; only the assign remains
    let mut stats = FoldStats::default();
    fold(&mut nodes, &mut stats);
    assert_eq!(stats.for_in, 1);
    assert_eq!(nodes.len(), 1, "the emptied run is removed: {nodes:?}");
    // The nearest previous non-Honest node must be a statement run.
    let mut nodes = single_pass_for_in_site(cmp(CmpOp::Eq, tm("k", 31), undef()));
    nodes[0] = SNode::Break { label: None };
    assert!(match_single_pass_for_in(&nodes, 1).is_none());
    // Honest markers between the assign run and the header are
    // skipped by the backward scan.
    let mut nodes = single_pass_for_in_site(cmp(CmpOp::Eq, tm("k", 31), undef()));
    nodes.insert(1, SNode::Honest("dissolved".to_string()));
    assert!(match_single_pass_for_in(&nodes, 2).is_some());
}

#[test]
fn hermes_for_of_declines_early_break_with_post_tail_and_preserves_foreign_iter_close_try() {
    let mk_hermes_for_of = |exit_arm: Vec<SNode>, extra_body: Vec<SNode>| -> Vec<SNode> {
        let mut iter_arm = extra_body;
        iter_arm.push(run(vec![
            expr_stmt(call1(ident("work"), tm("val_p", 30))),
            phi_assign("it_p", tm("next_it", 31)),
        ]));
        iter_arm.push(SNode::Continue {
            label: Some("L$0".to_string()),
        });
        vec![
            run(vec![
                decl(
                    "it",
                    10,
                    Expr::Iter {
                        op: IterOp::GetIterator,
                        obj: bx(ident("src")),
                        status: NodeStatus::Plumbing,
                    },
                ),
                phi_assign("it_p", tm("it", 10)),
            ]),
            SNode::While {
                label: Some("L$0".to_string()),
                cond: None,
                body: vec![
                    run(vec![
                        phi_decl("it_p", 20),
                        decl("nxt", 21, prop(tm("it_p", 20), "next")),
                        decl(
                            "res",
                            22,
                            Expr::Call {
                                callee: bx(tm("nxt", 21)),
                                this: Some(bx(tm("it_p", 20))),
                                args: vec![],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        decl("done", 23, prop(tm("res", 22), "done")),
                    ]),
                    if_node(
                        tm("done", 23),
                        vec![run(vec![
                            phi_assign("val_p", undef()),
                            phi_assign("next_it", undef()),
                        ])],
                        vec![run(vec![
                            phi_assign("val_p", prop(tm("res", 22), "value")),
                            phi_assign("next_it", tm("it_p", 20)),
                        ])],
                    ),
                    run(vec![phi_decl("val_p", 30), phi_decl("next_it", 31)]),
                    if_node(
                        cmp(CmpOp::StrictEq, tm("next_it", 31), undef()),
                        exit_arm,
                        iter_arm,
                    ),
                ],
            },
        ]
    };

    // When `exit_arm` carries a non-empty `post_tail` (`afterLoop()`), a free
    // `break L$0;` inside `iter_arm` MUST decline the fold so an early `break` never
    // falsely executes `afterLoop()`.
    let early_break = vec![if_node(
        ident("stop"),
        vec![SNode::Break {
            label: Some("L$0".to_string()),
        }],
        vec![],
    )];
    let mut with_post_tail_and_break = mk_hermes_for_of(
        vec![
            run(vec![expr_stmt(call0(ident("afterLoop")))]),
            SNode::Break {
                label: Some("L$0".to_string()),
            },
        ],
        early_break.clone(),
    );
    let mut stats_declined = FoldStats::default();
    fold(&mut with_post_tail_and_break, &mut stats_declined);
    assert_eq!(
        stats_declined.for_of, 0,
        "Hermes for..of with early loop break and non-empty post_tail must decline: {with_post_tail_and_break:?}"
    );

    // When `post_tail` is empty (only `break L$0;`), the same early `break` folds cleanly!
    let mut empty_post_tail_with_break = mk_hermes_for_of(
        vec![SNode::Break {
            label: Some("L$0".to_string()),
        }],
        early_break,
    );
    let mut stats_ok = FoldStats::default();
    fold(&mut empty_post_tail_with_break, &mut stats_ok);
    assert_eq!(stats_ok.for_of, 1);

    // Explicit `PropName("call")` (`nxt.call(it_p)`) in the `for-of` header MUST NOT fold!
    let mut explicit_dot_call_hdr = mk_hermes_for_of(
        vec![SNode::Break {
            label: Some("L$0".to_string()),
        }],
        vec![],
    );
    if let SNode::While { body, .. } = &mut explicit_dot_call_hdr[1]
        && let SNode::Stmts(hdr_ls) = &mut body[0]
    {
        hdr_ls[2] = decl(
            "res",
            22,
            Expr::Call {
                callee: bx(prop(tm("nxt", 21), "call")),
                this: Some(bx(tm("nxt", 21))),
                args: vec![tm("it_p", 20)],
                kind: CallKind::Dynamic,
            },
        );
    }
    let mut dot_call_hdr_stats = FoldStats::default();
    fold(&mut explicit_dot_call_hdr, &mut dot_call_hdr_stats);
    assert_eq!(
        dot_call_hdr_stats.for_of, 0,
        "explicit `PropName(\"call\")` on `nxt.call(it_p)` in for-of header must NOT fold"
    );

    // Both dynamic `.abc` `for..of` and Hermes `for..of` MUST preserve an inner
    // user `try { ... } catch (e) { other_it.return(); throw e; }` closing a DIFFERENT
    // iterator `other_it` (only THIS loop's iterator cleanup may dissolve).
    let mk_foreign_close_try = |body_expr: Expr| -> SNode {
        SNode::Try {
            body: vec![run(vec![expr_stmt(body_expr)])],
            catches: vec![catch(
                "ce",
                vec![run(vec![
                    decl("rm", 77, prop(ident("other_it"), "return")),
                    expr_stmt(Expr::Call {
                        callee: bx(tm("rm", 77)),
                        this: Some(bx(ident("other_it"))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    }),
                    Leaf::Raw(Stmt::Throw(tm("ce", 78))),
                ])],
            )],
            note: None,
            finally: None,
        }
    };

    let mut abc_foreign = for_of_site();
    {
        let SNode::While { body, .. } = &mut abc_foreign[1] else {
            unreachable!()
        };
        body[1] = run(vec![decl("v", 26, prop(tm("res", 23), "value"))]);
        body.insert(2, mk_foreign_close_try(call1(ident("print"), tm("v", 26))));
    }
    let mut stats_abc = FoldStats::default();
    fold(&mut abc_foreign, &mut stats_abc);
    assert_eq!(stats_abc.for_of, 1);
    let SNode::ForOf {
        body: abc_for_body, ..
    } = &abc_foreign[0]
    else {
        panic!("expected ForOf: {abc_foreign:?}");
    };
    assert!(
        abc_for_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "dynamic .abc for..of must preserve inner Try closing foreign iterator other_it: {abc_for_body:?}"
    );

    let mut hbc_foreign = mk_hermes_for_of(
        vec![SNode::Break {
            label: Some("L$0".to_string()),
        }],
        vec![mk_foreign_close_try(call0(ident("guarded_step")))],
    );
    let mut stats_hbc = FoldStats::default();
    fold(&mut hbc_foreign, &mut stats_hbc);
    assert_eq!(stats_hbc.for_of, 1);
    let SNode::ForOf {
        body: hbc_for_body, ..
    } = &hbc_foreign[0]
    else {
        panic!("expected ForOf: {hbc_foreign:?}");
    };
    assert!(
        hbc_for_body.iter().any(|n| matches!(n, SNode::Try { .. })),
        "Hermes for..of must preserve inner Try closing foreign iterator other_it: {hbc_for_body:?}"
    );
}

#[test]
fn for_of_and_for_await_preserve_try_with_user_finally() {
    // An `SNode::Try` inside `for..of` or `for await..of` that carries (#147)
    // `finally: Some(_)` MUST NEVER be unwrapped as an `IteratorClose` wrapper
    // (dropping the user `finally` body)!
    let mut nodes_sync = for_of_site();
    {
        let SNode::While { body, .. } = &mut nodes_sync[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![run(vec![
                    decl("rr", 55, prop(tm("it", 10), "return")),
                    expr_stmt(Expr::Call {
                        callee: bx(tm("rr", 55)),
                        this: Some(bx(tm("it", 10))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    }),
                    Leaf::Raw(Stmt::Throw(tm("ce", 56))),
                ])],
            )],
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident(
                "user_sync_finally",
            )))])]),
        };
    }
    let mut stats_sync = FoldStats::default();
    fold(&mut nodes_sync, &mut stats_sync);
    let mut saw_sync_finally = false;
    walk_leaves(&nodes_sync, &mut |l| {
        if leaf_uses_name(l, "user_sync_finally") {
            saw_sync_finally = true;
        }
    });
    assert!(
        saw_sync_finally,
        "for..of must never delete user finally when unwrapping IteratorClose Try: {nodes_sync:?}"
    );

    // Also test non-binding body `Try` with `finally: Some(_)` inside a folded `for..of`:
    let mut nodes_sync_inner = for_of_site();
    {
        let SNode::While { body, .. } = &mut nodes_sync_inner[1] else {
            unreachable!()
        };
        body[1] = run(vec![decl("v", 26, prop(tm("res", 23), "value"))]);
        body.insert(
            2,
            SNode::Try {
                body: vec![run(vec![expr_stmt(call1(ident("print"), tm("v", 26)))])],
                catches: vec![catch(
                    "ce",
                    vec![run(vec![
                        decl("rr", 55, prop(tm("it", 10), "return")),
                        expr_stmt(Expr::Call {
                            callee: bx(tm("rr", 55)),
                            this: Some(bx(tm("it", 10))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        }),
                        Leaf::Raw(Stmt::Throw(tm("ce", 56))),
                    ])],
                )],
                note: None,
                finally: Some(vec![run(vec![expr_stmt(call0(ident(
                    "inner_user_finally",
                )))])]),
            },
        );
    }
    let mut stats_inner = FoldStats::default();
    fold(&mut nodes_sync_inner, &mut stats_inner);
    assert_eq!(
        stats_inner.for_of, 0,
        "Try with finally: Some(_) referencing `it` must NOT be dissolved as IteratorClose"
    );
    let mut saw_inner_finally = false;
    walk_leaves(&nodes_sync_inner, &mut |l| {
        if leaf_uses_name(l, "inner_user_finally") {
            saw_inner_finally = true;
        }
    });
    assert!(
        saw_inner_finally,
        "for..of must preserve inner Try with user finally: {nodes_sync_inner:?}"
    );

    // And when an inner `Try` inside `for..of` has `finally: Some(_)` without referencing `it`,
    // `for..of` folds cleanly while preserving the inner `Try` and its `finally`!
    let mut nodes_sync_user_fin = for_of_site();
    {
        let SNode::While { body, .. } = &mut nodes_sync_user_fin[1] else {
            unreachable!()
        };
        body[1] = run(vec![decl("v", 26, prop(tm("res", 23), "value"))]);
        body.insert(
            2,
            SNode::Try {
                body: vec![run(vec![expr_stmt(call1(ident("print"), tm("v", 26)))])],
                catches: Vec::new(),
                note: None,
                finally: Some(vec![run(vec![expr_stmt(call0(ident(
                    "preserved_body_finally",
                )))])]),
            },
        );
    }
    let mut stats_user_fin = FoldStats::default();
    fold(&mut nodes_sync_user_fin, &mut stats_user_fin);
    assert_eq!(stats_user_fin.for_of, 1);
    let mut saw_body_fin = false;
    walk_leaves(&nodes_sync_user_fin, &mut |l| {
        if leaf_uses_name(l, "preserved_body_finally") {
            saw_body_fin = true;
        }
    });
    assert!(
        saw_body_fin,
        "folded for..of body must preserve inner Try/finally: {nodes_sync_user_fin:?}"
    );

    // `for await..of` with `finally: Some(_)` on the binding `Try`:
    let mut nodes_async = driver_shape();
    {
        let body = driver_body(&mut nodes_async);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise[0] = SNode::Try {
            body: vec![run(vec![
                decl("x", 26, prop(tm("aw", 24), "value")),
                exc_assign("it2", tm("ip", 21)),
                Leaf::Raw(Stmt::StoreProp {
                    object: tm("bk", 22),
                    name: "items".to_string(),
                    dot_legal: true,
                    value: tm("x", 26),
                    own: false,
                }),
            ])],
            catches: vec![catch(
                "ce",
                vec![run(vec![
                    phi_decl("it2", 54),
                    decl("rr", 55, prop(tm("it2", 54), "return")),
                    expr_stmt(Expr::Call {
                        callee: bx(tm("rr", 55)),
                        this: Some(bx(tm("it2", 54))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    }),
                    Leaf::Raw(Stmt::Throw(tm("ce", 56))),
                ])],
            )],
            note: None,
            finally: Some(vec![run(vec![expr_stmt(call0(ident(
                "user_async_finally",
            )))])]),
        };
    }
    assert!(
        match_for_await_driver(&nodes_async, 1).is_none(),
        "for await..of matcher must refuse to treat a Try with finally: Some(_) as pure IteratorClose"
    );
    let mut stats_async = FoldStats::default();
    fold(&mut nodes_async, &mut stats_async);
    let mut saw_async_finally = false;
    walk_leaves(&nodes_async, &mut |l| {
        if leaf_uses_name(l, "user_async_finally") {
            saw_async_finally = true;
        }
    });
    assert!(
        saw_async_finally,
        "for await..of must preserve user finally: {nodes_async:?}"
    );
}

#[test]
fn for_of_rejects_inverted_polarity_and_separates_falsy_done_from_exact_false_flags() {
    // 1. Inverted `while (done)` and `while (true) { hdr; if (!done) break; ... }` MUST NOT fold (#147).
    let mut inv_while = for_of_site();
    if let SNode::While { cond, .. } = &mut inv_while[1] {
        *cond = Some(istrue(tm("done", 25)));
    }
    let mut inv_stats = FoldStats::default();
    fold(&mut inv_while, &mut inv_stats);
    assert_eq!(
        inv_stats.for_of, 0,
        "inverted `while (done)` must never fold to `for..of` (#147)"
    );

    let mut inv_break = for_of_site();
    if let SNode::While { body, cond, .. } = &mut inv_break[1] {
        let _ = cond.take();
        body.insert(
            1,
            if_node(
                isfalse(tm("done", 25)),
                vec![SNode::Break { label: None }],
                vec![],
            ),
        );
    }
    let mut inv_break_stats = FoldStats::default();
    fold(&mut inv_break, &mut inv_break_stats);
    assert_eq!(
        inv_break_stats.for_of, 0,
        "inverted `if (!done) break;` must never fold to `for..of` (#147)"
    );

    // 2. Inside a valid `while (!done)` loop, `done = res.done` is `FalsyUnknown`:
    //    `if (r != null && !done) r.call(it)` folds (`!FalsyUnknown == Bool(true)`), whereas
    //    `if (r != null && done === false) r.call(it)` MUST NOT unwrap (`FalsyUnknown === false` is `Unknown`,
    //    since `{ value: 1 }` has `done === undefined`)!
    let mk_for_of_with_close_guard = |extra_guard: Expr| -> Vec<SNode> {
        let mut nodes = for_of_site();
        let SNode::While { body, .. } = &mut nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        Expr::Logical {
                            op: crate::sugar::LogicalOp::And,
                            left: bx(cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null))),
                            right: bx(extra_guard),
                        },
                        vec![run(vec![expr_stmt(Expr::Call {
                            callee: bx(tm("rr", 55)),
                            this: Some(bx(tm("it", 10))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        })])],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
        nodes
    };

    let mut ok_not_done = mk_for_of_with_close_guard(isfalse(tm("done", 25)));
    let mut ok_stats = FoldStats::default();
    fold(&mut ok_not_done, &mut ok_stats);
    assert_eq!(
        ok_stats.for_of, 1,
        "`!done` guard on falsy `done` must unwrap cleanup try and fold `for..of` (#147)"
    );

    let mut bad_strict_eq_done =
        mk_for_of_with_close_guard(cmp(CmpOp::StrictEq, tm("done", 25), boolean(false)));
    let mut bad_stats = FoldStats::default();
    fold(&mut bad_strict_eq_done, &mut bad_stats);
    assert_eq!(
        bad_stats.for_of, 0,
        "`done === false` on truthiness-derived `res.done` must NOT unwrap cleanup try (#147)"
    );
}

#[test]
fn for_of_and_for_await_reject_detached_return_call_unrelated_await_and_surviving_res_uses() {
    let mk_bound_ret_call = |fn_name: &str, fn_vid: u32, recv: Expr| -> Expr {
        Expr::Call {
            callee: bx(tm(fn_name, fn_vid)),
            this: Some(bx(recv)),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };

    // 0. Explicit `.call` property lookup `rr.call(it)` (`PropName { object: rr, name: "call" }`)
    //    inside `for..of` MUST NOT unwrap the cleanup try (observable `.call` lookup on
    //    non-callable `{ call() { sideEffect() } }`).
    let mut explicit_dot_call_for_of = for_of_site();
    {
        let SNode::While { body, .. } = &mut explicit_dot_call_for_of[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(Expr::Call {
                            callee: bx(prop(tm("rr", 55), "call")),
                            this: Some(bx(tm("rr", 55))),
                            args: vec![tm("it", 10)],
                            kind: CallKind::Dynamic,
                        })])],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
    }
    let mut dot_call_stats = FoldStats::default();
    fold(&mut explicit_dot_call_for_of, &mut dot_call_stats);
    assert_eq!(
        dot_call_stats.for_of, 0,
        "explicit `PropName(\"call\")` property lookup on `rr` must NOT fold as IteratorClose"
    );

    // 1. Detached `const rr = it.return; if (rr != null) rr(); throw ce;` (`this: None`)
    //    inside `for..of` MUST NOT unwrap the cleanup try (#147).
    let mut detached_for_of = for_of_site();
    {
        let SNode::While { body, .. } = &mut detached_for_of[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![run(vec![expr_stmt(call0(tm("rr", 55)))])],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
    }
    let mut detached_stats = FoldStats::default();
    fold(&mut detached_for_of, &mut detached_stats);
    assert_eq!(
        detached_stats.for_of, 0,
        "detached `rr()` (`this: None`) binds `this` to undefined and must NOT fold IteratorClose (#147)"
    );

    // 2. `await rr.call(it)` inside SYNC `for..of` cleanup MUST be rejected,
    //    whereas `await rr.call(it)` inside `for await..of` cleanup MUST succeed (#147),
    //    and `await unrelated` alongside `rr.call(it)` inside `for await..of` MUST be rejected!
    let mk_for_of_with_await_cleanup = |async_iter: bool, extra_await_other: bool| -> Vec<SNode> {
        let mut nodes = for_of_site();
        if async_iter {
            let SNode::Stmts(pre) = &mut nodes[0] else {
                unreachable!()
            };
            pre[0] = decl(
                "it",
                10,
                Expr::Iter {
                    op: IterOp::GetAsyncIterator,
                    obj: bx(ident("src")),
                    status: NodeStatus::Plumbing,
                },
            );
        }
        let SNode::While { body, .. } = &mut nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        let mut call_leaves = vec![expr_stmt(Expr::Await {
            value: bx(mk_bound_ret_call("rr", 55, tm("it", 10))),
            uncaught: true,
        })];
        if extra_await_other {
            call_leaves[0] = expr_stmt(mk_bound_ret_call("rr", 55, tm("it", 10)));
            call_leaves.push(expr_stmt(Expr::Await {
                value: bx(tm("unrelated_promise", 901)),
                uncaught: true,
            }));
        }
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![run(call_leaves)],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
        nodes
    };

    let mut sync_with_await = mk_for_of_with_await_cleanup(false, false);
    let mut sync_await_stats = FoldStats::default();
    fold(&mut sync_with_await, &mut sync_await_stats);
    assert_eq!(
        sync_await_stats.for_of, 0,
        "`await rr.call(it)` inside sync `for..of` cleanup must be rejected (#147)"
    );

    let mut async_valid_await = mk_for_of_with_await_cleanup(true, false);
    let mut async_ok_stats = FoldStats::default();
    fold(&mut async_valid_await, &mut async_ok_stats);
    assert_eq!(
        async_ok_stats.for_await_of, 1,
        "valid `await rr.call(it)` inside `for await..of` cleanup must fold (#147)"
    );

    let mut async_unrelated_await = mk_for_of_with_await_cleanup(true, true);
    let mut async_bad_stats = FoldStats::default();
    fold(&mut async_unrelated_await, &mut async_bad_stats);
    assert_eq!(
        async_bad_stats.for_await_of, 0,
        "`await unrelated_promise` inside `for await..of` cleanup must be rejected (#147)"
    );

    // Also test `match_for_await_driver` (`for_await.rs`) with valid `await rr.call(it2)` vs `await other`:
    let mk_driver_with_close = |close_leaves: Vec<Leaf>| -> Vec<SNode> {
        let mut nodes = driver_shape();
        let body = driver_body(&mut nodes);
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        otherwise[0] = SNode::Try {
            body: vec![run(vec![
                decl("x", 26, prop(tm("aw", 24), "value")),
                exc_assign("it2", tm("ip", 21)),
                Leaf::Raw(Stmt::StoreProp {
                    object: tm("bk", 22),
                    name: "items".to_string(),
                    dot_legal: true,
                    value: tm("x", 26),
                    own: false,
                }),
            ])],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![
                        phi_decl("it2", 54),
                        decl("rr", 55, prop(tm("it2", 54), "return")),
                    ]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![run(close_leaves)],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
        nodes
    };
    let driver_valid_two_step_await = mk_driver_with_close(vec![
        decl("close_res", 57, mk_bound_ret_call("rr", 55, tm("it2", 54))),
        decl(
            "close_aw",
            58,
            Expr::Await {
                value: bx(tm("close_res", 57)),
                uncaught: true,
            },
        ),
        Leaf::Raw(Stmt::ThrowIfNotObject {
            value: tm("close_aw", 58),
            loc: None,
        }),
    ]);
    assert!(
        match_for_await_driver(&driver_valid_two_step_await, 1).is_some(),
        "valid two-step `const close_res = rr.call(it2); const close_aw = await close_res;` must fold (#147)"
    );
    let driver_bad_other_await = mk_driver_with_close(vec![
        expr_stmt(mk_bound_ret_call("rr", 55, tm("it2", 54))),
        expr_stmt(Expr::Await {
            value: bx(tm("unrelated_p", 902)),
            uncaught: true,
        }),
    ]);
    assert!(
        match_for_await_driver(&driver_bad_other_await, 1).is_none(),
        "`await unrelated_p` inside `for_await` driver cleanup must bail (#147)"
    );

    // 3. Surviving `res` (`res_name`) reference inside `for..of` body (`const v = res.value; consume(res);`)
    //    AND after `for..of` loop (`consume(res)` / `consume(np)` in `nodes[i + 1..]`) MUST bail (#147)!
    let mut body_uses_res = for_of_site();
    {
        let SNode::While { body, .. } = &mut body_uses_res[1] else {
            unreachable!()
        };
        let SNode::Stmts(leaves) = &mut body[1] else {
            unreachable!()
        };
        leaves.push(expr_stmt(call1(ident("consume"), tm("res", 23))));
    }
    let mut body_res_stats = FoldStats::default();
    fold(&mut body_uses_res, &mut body_res_stats);
    assert_eq!(
        body_res_stats.for_of, 0,
        "surviving `consume(res)` inside `for..of` body must veto folding (#147)"
    );

    let mut post_loop_uses_res = for_of_site();
    post_loop_uses_res.push(run(vec![expr_stmt(call1(ident("consume"), tm("res", 23)))]));
    let mut post_res_stats = FoldStats::default();
    fold(&mut post_loop_uses_res, &mut post_res_stats);
    assert_eq!(
        post_res_stats.for_of, 0,
        "post-loop `consume(res)` must veto `for..of` folding (#147)"
    );

    let mut post_loop_uses_np = for_of_site();
    post_loop_uses_np.push(run(vec![expr_stmt(call1(ident("consume"), tm("np", 20)))]));
    let mut post_np_stats = FoldStats::default();
    fold(&mut post_loop_uses_np, &mut post_np_stats);
    assert_eq!(
        post_np_stats.for_of, 0,
        "post-loop `consume(np)` header-phi read must veto `for..of` folding (#147)"
    );
}

#[test]
fn iterator_close_rejects_zero_call_uninitialized_nested_catch_and_outer_phi_assign() {
    let mk_bound_ret_call = |fn_name: &str, fn_vid: u32, recv: Expr| -> Expr {
        Expr::Call {
            callee: bx(tm(fn_name, fn_vid)),
            this: Some(bx(recv)),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };

    // 1. Nested `catch (e_in) { var p; if (c) p = ce; throw p; }` (0 close calls in
    //    nested catch, uninitialized `p` on `!c` path) MUST be rejected (`req_mask != 0`),
    //    nested `catch (e_in) { throw e_in; }` propagating the inner `.return()` exception
    //    instead of outer `ce` MUST be rejected (ECMA-262 §7.4.6 step 6), whereas definite
    //    assignment of outer `ce` on all branches succeeds (#147).
    let mk_nested_catch_close = |assign_both_arms: bool, throw_inner: bool| -> Vec<SNode> {
        let mut nodes = for_of_site();
        let SNode::While { body, .. } = &mut nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        let src_err = if throw_inner {
            ident("e_in")
        } else {
            tm("ce", 56)
        };
        let else_arm = if assign_both_arms {
            vec![run(vec![phi_assign("p_in", src_err.clone())])]
        } else {
            vec![]
        };
        let nested_catch_body = vec![
            run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e_in".to_string(),
                }),
                phi_decl("p_in", 88),
            ]),
            if_node(
                tm("c", 95),
                vec![run(vec![phi_assign("p_in", src_err)])],
                else_arm,
            ),
            run(vec![Leaf::Raw(Stmt::Throw(tm("p_in", 88)))]),
        ];
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![SNode::Try {
                            body: vec![run(vec![expr_stmt(mk_bound_ret_call(
                                "rr",
                                55,
                                tm("it", 10),
                            ))])],
                            catches: vec![catch("e_in", nested_catch_body)],
                            note: None,
                            finally: None,
                        }],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
        nodes
    };

    let mut bad_nested = mk_nested_catch_close(false, false);
    let mut bad_nested_stats = FoldStats::default();
    fold(&mut bad_nested, &mut bad_nested_stats);
    assert_eq!(
        bad_nested_stats.for_of, 0,
        "0-call nested catch with uninitialized rethrow alias `p_in` path must be rejected (#147)"
    );

    let mut bad_nested_inner_err = mk_nested_catch_close(true, true);
    let mut bad_nested_inner_stats = FoldStats::default();
    fold(&mut bad_nested_inner_err, &mut bad_nested_inner_stats);
    assert_eq!(
        bad_nested_inner_stats.for_of, 0,
        "nested catch propagating inner `.return()` exception `e_in` instead of outer `ce` must be rejected (#147)"
    );

    let mut ok_nested = mk_nested_catch_close(true, false);
    let mut ok_nested_stats = FoldStats::default();
    fold(&mut ok_nested, &mut ok_nested_stats);
    assert_eq!(
        ok_nested_stats.for_of, 1,
        "0-call nested catch with definitely-assigned outer rethrow alias `p_in` must fold (#147)"
    );

    // 2. Outer `PhiAssign`: `outer_p` has its `PhiDecl` OUTSIDE the cleanup catch region,
    //    and inside the cleanup catch `if (q) outer_p = false; if (!outer_p && rr != null) rr.call(it);`
    //    MUST be rejected (ignoring external entry value of `outer_p` is unsound, #147).
    let mut outer_phi_nodes = for_of_site();
    {
        let SNode::Stmts(pre) = &mut outer_phi_nodes[0] else {
            unreachable!()
        };
        pre.insert(0, phi_assign("outer_p", boolean(true)));
        pre.insert(0, phi_decl("outer_p", 77));
        let SNode::While { body, .. } = &mut outer_phi_nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch(
                "ce",
                vec![
                    if_node(
                        tm("q", 96),
                        vec![run(vec![phi_assign("outer_p", boolean(false))])],
                        vec![],
                    ),
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        isfalse(tm("outer_p", 77)),
                        vec![if_node(
                            cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                            vec![run(vec![expr_stmt(mk_bound_ret_call(
                                "rr",
                                55,
                                tm("it", 10),
                            ))])],
                            vec![],
                        )],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
            )],
            note: None,
            finally: None,
        };
    }
    let mut outer_phi_stats = FoldStats::default();
    fold(&mut outer_phi_nodes, &mut outer_phi_stats);
    assert_eq!(
        outer_phi_stats.for_of, 0,
        "conditional `PhiAssign` to outer `outer_p` inside cleanup catch must NOT fold as constant false (#147)"
    );
}

#[test]
fn for_await_cleanup_rejects_mixed_or_nullish_branch_return_res_await_and_accepts_guarded() {
    let mk_bound_ret_call = |fn_name: &str, fn_vid: u32, recv: Expr| -> Expr {
        Expr::Call {
            callee: bx(tm(fn_name, fn_vid)),
            this: Some(bx(recv)),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };

    let mk_for_await_with_catch_body = |catch_body: Vec<SNode>| -> Vec<SNode> {
        let mut nodes = for_of_site();
        {
            let SNode::Stmts(pre) = &mut nodes[0] else {
                unreachable!()
            };
            pre[0] = decl(
                "it",
                10,
                Expr::Iter {
                    op: IterOp::GetAsyncIterator,
                    obj: bx(ident("src")),
                    status: NodeStatus::Plumbing,
                },
            );
        }
        let SNode::While { body, .. } = &mut nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch("ce", catch_body)],
            note: None,
            finally: None,
        };
        nodes
    };

    // 1. Mixed-result `if (rr != null) p = rr.call(it); else p = unrelated; await p;` -> REJECTED!
    let mut mixed_res = mk_for_await_with_catch_body(vec![
        run(vec![
            decl("rr", 55, prop(tm("it", 10), "return")),
            phi_decl("p", 57),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
            vec![run(vec![phi_assign(
                "p",
                mk_bound_ret_call("rr", 55, tm("it", 10)),
            )])],
            vec![run(vec![phi_assign("p", tm("unrelated", 900))])],
        ),
        run(vec![
            expr_stmt(Expr::Await {
                value: bx(tm("p", 57)),
                uncaught: true,
            }),
            Leaf::Raw(Stmt::Throw(tm("ce", 56))),
        ]),
    ]);
    let mut mixed_stats = FoldStats::default();
    fold(&mut mixed_res, &mut mixed_stats);
    assert_eq!(
        mixed_stats.for_await_of, 0,
        "mixed-result `if (r != null) p = r.call(it); else p = unrelated; await p;` must be rejected (#147)"
    );

    // 2. Nullish-else unguarded `if (rr != null) p = rr.call(it); else p = undefined; await p;` -> REJECTED!
    let mut nullish_branch_await = mk_for_await_with_catch_body(vec![
        run(vec![
            decl("rr", 55, prop(tm("it", 10), "return")),
            phi_decl("p", 57),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
            vec![run(vec![phi_assign(
                "p",
                mk_bound_ret_call("rr", 55, tm("it", 10)),
            )])],
            vec![run(vec![phi_assign("p", undef())])],
        ),
        run(vec![
            expr_stmt(Expr::Await {
                value: bx(tm("p", 57)),
                uncaught: true,
            }),
            Leaf::Raw(Stmt::Throw(tm("ce", 56))),
        ]),
    ]);
    let mut nullish_await_stats = FoldStats::default();
    fold(&mut nullish_branch_await, &mut nullish_await_stats);
    assert_eq!(
        nullish_await_stats.for_await_of, 0,
        "`if (r != null) p = r.call(it); else p = undefined; await p;` suspends microtask when `.return` is absent and must be rejected (#147)"
    );

    // 3. Valid guarded `if (rr != null) { const p = rr.call(it); await p; } throw ce;` -> SUCCEEDS!
    let mut valid_guarded_await = mk_for_await_with_catch_body(vec![
        run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
        if_node(
            cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
            vec![run(vec![
                decl("p", 57, mk_bound_ret_call("rr", 55, tm("it", 10))),
                expr_stmt(Expr::Await {
                    value: bx(tm("p", 57)),
                    uncaught: true,
                }),
            ])],
            vec![],
        ),
        run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
    ]);
    let mut valid_stats = FoldStats::default();
    fold(&mut valid_guarded_await, &mut valid_stats);
    assert_eq!(
        valid_stats.for_await_of, 1,
        "valid `if (r != null) {{ const p = r.call(it); await p; }}` must fold (#147)"
    );
}

#[test]
fn loop_head_bindings_never_shadow_iterable_expr_and_single_pass_false_phi_worklist() {
    // 1. Unused `for..of` over an iterable named `_unused` MUST mint `_unused$1`,
    //    never `for (const _unused of _unused)` (TDZ ReferenceError, #147).
    let mut unused_over_unused = for_of_site();
    {
        let SNode::Stmts(pre) = &mut unused_over_unused[0] else {
            unreachable!()
        };
        pre[0] = decl(
            "it",
            10,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(ident("_unused")),
                status: NodeStatus::Plumbing,
            },
        );
        let SNode::While { body, .. } = &mut unused_over_unused[1] else {
            unreachable!()
        };
        body[1] = run(vec![
            expr_stmt(prop(tm("res", 23), "value")),
            expr_stmt(call0(ident("tick"))),
        ]);
    }
    let mut unused_stats = FoldStats::default();
    fold(&mut unused_over_unused, &mut unused_stats);
    assert_eq!(unused_stats.for_of, 1);
    let Some(SNode::ForOf { binding, iter, .. }) = unused_over_unused
        .iter()
        .find(|n| matches!(n, SNode::ForOf { .. }))
    else {
        panic!("expected folded SNode::ForOf: {unused_over_unused:?}");
    };
    assert_eq!(
        binding, "_unused$1",
        "unused for..of over `_unused` must mint `_unused$1` (#147)"
    );
    assert_eq!(*iter, ident("_unused"));

    // 2. Used `for..of` where `<iter>` references outer `x` (`ValueId(1)`) while the
    //    element binding is also named `"x"` (`ValueId(26)`): head binding + body uses
    //    rename to `"x$1"`, leaving `<iter>` as outer `"x"` (#147).
    let mut used_self_named = for_of_site();
    {
        let SNode::Stmts(pre) = &mut used_self_named[0] else {
            unreachable!()
        };
        pre[0] = decl(
            "it",
            10,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(tm("x", 1)),
                status: NodeStatus::Plumbing,
            },
        );
        let SNode::While { body, .. } = &mut used_self_named[1] else {
            unreachable!()
        };
        body[1] = run(vec![
            decl("x", 26, prop(tm("res", 23), "value")),
            expr_stmt(call1(ident("useItem"), tm("x", 26))),
        ]);
    }
    let mut self_stats = FoldStats::default();
    fold(&mut used_self_named, &mut self_stats);
    assert_eq!(self_stats.for_of, 1);
    let Some(SNode::ForOf {
        binding: b2,
        iter: it2,
        body: body2,
        ..
    }) = used_self_named
        .iter()
        .find(|n| matches!(n, SNode::ForOf { .. }))
    else {
        panic!("expected folded SNode::ForOf: {used_self_named:?}");
    };
    assert_eq!(b2, "x$1");
    assert_eq!(*it2, tm("x", 1), "iter expr must still reference outer `x`");
    assert!(
        nodes_use_any(body2, &["x$1".to_string()]) && !nodes_use_any(body2, &["x".to_string()]),
        "body references to inner binding_vid must rewrite to `x$1`: {body2:?}"
    );

    // 3. Multi-hop `false`-invariant loop-phi Kahn worklist (`p3 <- p2 <- p1 <- flag = false`,
    //    plus `bad_phi` mutated to `true` on one branch excluded from seeds; #147).
    let pre_assigns = vec![
        ("p1".to_string(), tm("flag", 5)),
        ("p2".to_string(), tm("p1", 6)),
        ("p3".to_string(), tm("p2", 7)),
        ("bad_phi".to_string(), boolean(false)),
    ];
    let loop_body = vec![
        run(vec![
            phi_decl("p1", 6),
            phi_decl("p2", 7),
            phi_decl("p3", 8),
            phi_decl("bad_phi", 9),
        ]),
        if_node(
            ident("branch"),
            vec![run(vec![phi_assign("bad_phi", boolean(true))])],
            vec![run(vec![
                phi_assign("p1", tm("p1", 6)),
                phi_assign("p2", tm("p1", 6)),
                phi_assign("p3", tm("p2", 7)),
            ])],
        ),
    ];
    let seeds = collect_false_invariant_loop_seeds(
        Some("flag"),
        &[
            "p3".to_string(),
            "p2".to_string(),
            "p1".to_string(),
            "bad_phi".to_string(),
        ],
        &pre_assigns,
        &loop_body,
    );
    assert_eq!(
        seeds,
        vec![
            "flag".to_string(),
            "p3".to_string(),
            "p2".to_string(),
            "p1".to_string()
        ]
    );

    // 4. Unused `for..of` over `Expr::SelfFunction("_unused")` MUST mint `_unused$1`,
    //    and `for..of` with `binding == "globalThis"` over `Expr::GlobalThis` MUST
    //    disambiguate to `"globalThis$1"` (#147)!
    let mut self_fn_unused = for_of_site();
    {
        let SNode::Stmts(pre) = &mut self_fn_unused[0] else {
            unreachable!()
        };
        pre[0] = decl(
            "it",
            10,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(Expr::SelfFunction("_unused".to_string())),
                status: NodeStatus::Plumbing,
            },
        );
        let SNode::While { body, .. } = &mut self_fn_unused[1] else {
            unreachable!()
        };
        body[1] = run(vec![
            expr_stmt(prop(tm("res", 23), "value")),
            expr_stmt(call0(ident("tick"))),
        ]);
    }
    let mut self_fn_stats = FoldStats::default();
    fold(&mut self_fn_unused, &mut self_fn_stats);
    assert_eq!(self_fn_stats.for_of, 1);
    let Some(SNode::ForOf {
        binding: sf_binding,
        iter: sf_iter,
        ..
    }) = self_fn_unused
        .iter()
        .find(|n| matches!(n, SNode::ForOf { .. }))
    else {
        panic!("expected folded SNode::ForOf: {self_fn_unused:?}");
    };
    assert_eq!(
        sf_binding, "_unused$1",
        "unused for..of over `Expr::SelfFunction(\"_unused\")` must mint `_unused$1` (#147)"
    );
    assert_eq!(*sf_iter, Expr::SelfFunction("_unused".to_string()));

    let mut global_this_head = for_of_site();
    {
        let SNode::Stmts(pre) = &mut global_this_head[0] else {
            unreachable!()
        };
        pre[0] = decl(
            "it",
            10,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(prop(Expr::GlobalThis, "items")),
                status: NodeStatus::Plumbing,
            },
        );
        let SNode::While { body, .. } = &mut global_this_head[1] else {
            unreachable!()
        };
        body[1] = run(vec![
            decl("globalThis", 26, prop(tm("res", 23), "value")),
            expr_stmt(call1(ident("useItem"), tm("globalThis", 26))),
        ]);
    }
    let mut gt_stats = FoldStats::default();
    fold(&mut global_this_head, &mut gt_stats);
    assert_eq!(gt_stats.for_of, 1);
    let Some(SNode::ForOf {
        binding: gt_binding,
        ..
    }) = global_this_head
        .iter()
        .find(|n| matches!(n, SNode::ForOf { .. }))
    else {
        panic!("expected folded SNode::ForOf: {global_this_head:?}");
    };
    assert_eq!(
        gt_binding, "globalThis$1",
        "binding named `globalThis` over `globalThis.items` must disambiguate to `globalThis$1` (#147)"
    );

    // 5. `catch { flag = true; continue; }` jumps to the next loop iteration with
    //    `flag == true`, so `collect_false_invariant_loop_seeds` MUST disqualify `flag`
    //    (while an abrupt `catch { flag = true; throw e; }` exiting the loop keeps `flag`, #147)!
    let continue_catch_body = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step")))])],
        catches: vec![catch(
            "e",
            vec![
                run(vec![phi_assign("flag", boolean(true))]),
                SNode::Continue { label: None },
            ],
        )],
        note: None,
        finally: None,
    }];
    let continue_seeds =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &continue_catch_body);
    assert!(
        continue_seeds.is_empty(),
        "`catch {{ flag = true; continue; }}` must disqualify `flag` from false-invariant loop seeds (#147)"
    );

    let rethrow_catch_body = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step")))])],
        catches: vec![catch(
            "e",
            vec![run(vec![
                phi_assign("flag", boolean(true)),
                Leaf::Raw(Stmt::Throw(tm("e", 99))),
            ])],
        )],
        note: None,
        finally: None,
    }];
    let rethrow_seeds =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &rethrow_catch_body);
    assert_eq!(
        rethrow_seeds,
        vec!["flag".to_string()],
        "abrupt loop-exiting `catch {{ flag = true; throw e; }}` must preserve `flag` (#147)"
    );

    // 6. Nested loop inside abrupt `catch` executing `continue outer;` (#147):
    //    `outer: for (...) { try { ... } catch (e) { while (cond) { flag = true; continue outer; } throw e; } }`
    //    Even though `c.body` ends with `throw e;` and `continue outer;` sits inside a
    //    nested `while (cond)`, `continue outer;` targets the enclosing `outer` loop
    //    (unbound inside `c.body`), so `flag` MUST be disqualified!
    let nested_labeled_continue_outer = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step")))])],
        catches: vec![catch(
            "e",
            vec![
                SNode::While {
                    label: None,
                    cond: Some(tm("cond", 91)),
                    body: vec![
                        run(vec![phi_assign("flag", boolean(true))]),
                        SNode::Continue {
                            label: Some("outer".to_string()),
                        },
                    ],
                },
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 99)))]),
            ],
        )],
        note: None,
        finally: None,
    }];
    let outer_cont_seeds =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &nested_labeled_continue_outer);
    assert!(
        outer_cont_seeds.is_empty(),
        "`while (cond) {{ flag = true; continue outer; }} throw e;` inside catch must disqualify `flag` (#147)"
    );

    // Positive control: `inner: while (cond) { flag = true; continue inner; } throw e;`
    // binds `inner` INSIDE `c.body` itself and cannot re-enter the enclosing loop!
    let nested_labeled_continue_inner = vec![SNode::Try {
        body: vec![run(vec![expr_stmt(call0(ident("step")))])],
        catches: vec![catch(
            "e",
            vec![
                SNode::While {
                    label: Some("inner".to_string()),
                    cond: Some(tm("cond", 91)),
                    body: vec![
                        run(vec![phi_assign("flag", boolean(true))]),
                        SNode::Continue {
                            label: Some("inner".to_string()),
                        },
                    ],
                },
                run(vec![Leaf::Raw(Stmt::Throw(tm("e", 99)))]),
            ],
        )],
        note: None,
        finally: None,
    }];
    let inner_cont_seeds =
        collect_false_invariant_loop_seeds(Some("flag"), &[], &[], &nested_labeled_continue_inner);
    assert_eq!(
        inner_cont_seeds,
        vec!["flag".to_string()],
        "self-bound `inner: while (cond) {{ flag = true; continue inner; }} throw e;` inside catch must preserve `flag` (#147)"
    );
}

#[test]
fn iterator_close_rejects_unavailable_or_dropped_honest_markers_and_allows_info_notes() {
    let mk_bound_ret_call = |fn_nm: &str, fn_id: u32, recv: Expr| -> Expr {
        Expr::Call {
            callee: bx(tm(fn_nm, fn_id)),
            this: Some(bx(recv)),
            args: vec![],
            kind: CallKind::Dynamic,
        }
    };

    let mk_candidate = |is_await: bool, nested_catch_honest: SNode| -> Vec<SNode> {
        let mut nodes = for_of_site();
        if is_await {
            let SNode::Stmts(pre) = &mut nodes[0] else {
                unreachable!()
            };
            pre[0] = decl(
                "it",
                10,
                Expr::Iter {
                    op: IterOp::GetAsyncIterator,
                    obj: bx(ident("src")),
                    status: NodeStatus::Plumbing,
                },
            );
        }
        let SNode::While { body, .. } = &mut nodes[1] else {
            unreachable!()
        };
        let binding_run = body[1].clone();
        let ret_call = if is_await {
            vec![
                decl("p", 57, mk_bound_ret_call("rr", 55, tm("it", 10))),
                expr_stmt(Expr::Await {
                    value: bx(tm("p", 57)),
                    uncaught: true,
                }),
            ]
        } else {
            vec![expr_stmt(mk_bound_ret_call("rr", 55, tm("it", 10)))]
        };
        let outer_catch_body = vec![
            SNode::Try {
                body: vec![
                    run(vec![decl("rr", 55, prop(tm("it", 10), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("rr", 55), Expr::Lit(Lit::Null)),
                        vec![run(ret_call)],
                        vec![],
                    ),
                    run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
                ],
                catches: vec![catch("e_inner", vec![nested_catch_honest])],
                note: None,
                finally: None,
            },
            run(vec![Leaf::Raw(Stmt::Throw(tm("ce", 56)))]),
        ];
        body[1] = SNode::Try {
            body: vec![binding_run],
            catches: vec![catch("ce", outer_catch_body)],
            note: None,
            finally: None,
        };
        nodes
    };

    // 1. `"body unavailable"` inside a nested catch of `IteratorClose` / `AsyncIteratorClose`
    //    MUST reject both `for-of` and `for-await-of` folding.
    for is_await in [false, true] {
        let mut nodes = mk_candidate(
            is_await,
            SNode::Honest(
                "handler B17: body unavailable (no shim — exotic entry shape)".to_string(),
            ),
        );
        let mut stats = FoldStats::default();
        fold(&mut nodes, &mut stats);
        assert_eq!(
            (stats.for_of, stats.for_await_of),
            (0, 0),
            "`body unavailable` Honest marker inside nested catch must reject loop fold (is_await={is_await}): {nodes:?}"
        );
    }

    // 2. `"content dropped"` marker MUST also reject folding.
    {
        let mut nodes = mk_candidate(
            true,
            SNode::Honest(
                "malformed alternates node (no labeled arms) — content dropped".to_string(),
            ),
        );
        let mut stats = FoldStats::default();
        fold(&mut nodes, &mut stats);
        assert_eq!(
            (stats.for_of, stats.for_await_of),
            (0, 0),
            "`content dropped` Honest marker inside nested catch must reject loop fold: {nodes:?}"
        );
    }

    // 3. Informational `SNode::Honest` notes (not dropped/unavailable AST) remain
    //    valid no-op `Fallthrough` and fold cleanly.
    {
        let mut nodes = mk_candidate(
            true,
            SNode::Honest("try region 0: the protected range cuts a structured region".to_string()),
        );
        let mut stats = FoldStats::default();
        fold(&mut nodes, &mut stats);
        assert_eq!(
            stats.for_await_of, 1,
            "informational `SNode::Honest` note must remain fallthrough and allow `for-await-of` fold"
        );
    }
}
