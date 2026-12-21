//! Synchronous `yield*` loop, arm, tail, bare, and fragment fold unit tests.

use super::*;

#[test]
fn yield_star_sync_positive() {
    let mut nodes = ys_sync_shape();
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 1);
    assert_eq!(
        nodes,
        vec![
            run(vec![decl(
                "vval",
                150,
                Expr::YieldStar {
                    value: bx(ident("src")),
                },
            )]),
            run(vec![expr_stmt(tm("vval", 150))]),
        ],
        "{nodes:?}"
    );
    // The kind gate: only Generator/AsyncGenerator.
    let mut nodes = ys_sync_shape();
    let before = nodes.clone();
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Async, &mut stats);
    assert_eq!(nodes, before);
}

#[test]
fn ys_match_loop_bail_pins() {
    // A helper: mutate the While of the sync shape; the loop match
    // must fail.
    fn bail(mutate: impl FnOnce(&mut SNode)) {
        let mut nodes = ys_sync_shape();
        mutate(ys_while(&mut nodes));
        assert!(
            ys_match_loop(&nodes[2], false).is_none(),
            "near-miss matched"
        );
    }
    // The candidate must be a `while (true)`.
    bail(|w| {
        let SNode::While { cond, .. } = w else {
            unreachable!()
        };
        *cond = Some(ident("c"));
    });
    // The significant-node skeleton: [header, dispatch, precall, …].
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body.truncate(2);
    });
    // The header must be a statement run…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body[0] = SNode::Honest("h".to_string());
    });
    // … non-empty…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body[0] = run(vec![]);
    });
    // … of phi decls…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body[0] = run(vec![
            expr_stmt(ident("x")),
            decl("vexit0", 105, boolean(false)),
        ]);
    });
    // … closed by the `exitReturn = false` declare.
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::Stmts(hdr) = &mut body[0] else {
            unreachable!()
        };
        hdr[5] = decl("vexit0", 105, boolean(true));
    });
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::Stmts(hdr) = &mut body[0] else {
            unreachable!()
        };
        hdr[5] = phi_decl("vexit0", 105);
    });
    // The dispatch must be an if…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body[1] = run(vec![phi_assign("vm0", tm("vnext", 201))]);
    });
    // … testing the mode phi…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { cond, .. } = &mut body[1] else {
            unreachable!()
        };
        *cond = istrue(tm("vrt", 100));
    });
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { cond, .. } = &mut body[1] else {
            unreachable!()
        };
        *cond = isfalse(cmp(CmpOp::StrictEq, tm("other", 99), num(2.0)));
    });
    // … whose NEXT arm opens with the call-block assigns.
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { otherwise, .. } = &mut body[1] else {
            unreachable!()
        };
        otherwise[0] = SNode::Honest("h".to_string());
    });
    // The THROW/RETURN split must be a single if…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { then, .. } = &mut body[1] else {
            unreachable!()
        };
        *then = vec![];
    });
    // … testing the same mode temp for THROW(1).
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { then, .. } = &mut body[1] else {
            unreachable!()
        };
        let SNode::If { cond, .. } = &mut then[0] else {
            unreachable!()
        };
        *cond = isfalse(cmp(CmpOp::StrictEq, tm("vrt", 100), num(2.0)));
    });
    // The RETURN arm must match…
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { then, .. } = &mut body[1] else {
            unreachable!()
        };
        let SNode::If { then: ret, .. } = &mut then[0] else {
            unreachable!()
        };
        *ret = vec![];
    });
    // … and so must the THROW arm.
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        let SNode::If { then, .. } = &mut body[1] else {
            unreachable!()
        };
        let SNode::If { otherwise, .. } = &mut then[0] else {
            unreachable!()
        };
        *otherwise = vec![];
    });
    // … and the tail must match.
    bail(|w| {
        let SNode::While { body, .. } = w else {
            unreachable!()
        };
        body.truncate(6); // drop the trailing continue
    });
}

#[test]
fn ys_match_return_arm_bail_pins() {
    let phis: BTreeMap<String, ValueId> = [
        ("vrt".to_string(), ValueId::new(100)),
        ("vrv".to_string(), ValueId::new(101)),
        ("vit".to_string(), ValueId::new(102)),
    ]
    .into_iter()
    .collect();
    let arm: Vec<SNode> = ys_ret_arm(false);
    let refs: Vec<&SNode> = arm.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_some());
    // The undefined test must be a `method == undefined` test…
    let mut bad = arm.clone();
    let SNode::If { cond, .. } = &mut bad[2] else {
        unreachable!()
    };
    *cond = isfalse(tm("vret", 121));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // … on the looked-up method temp.
    let mut bad = arm.clone();
    let SNode::If { cond, .. } = &mut bad[2] else {
        unreachable!()
    };
    *cond = isfalse(cmp(CmpOp::Eq, tm("other", 99), undef()));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // The method-exists arm must be exactly one assign run…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[2] else {
        unreachable!()
    };
    *then = vec![];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // … to the call block…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[2] else {
        unreachable!()
    };
    let SNode::Stmts(assigns) = &mut then[0] else {
        unreachable!()
    };
    assigns[0] = Leaf::Raw(Stmt::PhiAssign {
        target: "vexit".to_string(),
        value: tm("vt", 120),
        to: BlockId::new(8),
        exceptional: false,
    });
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // … wiring the exitReturn phi to the `true` decl…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[2] else {
        unreachable!()
    };
    let SNode::Stmts(assigns) = &mut then[0] else {
        unreachable!()
    };
    assigns[0] = phi_assign("vexit", tm("other", 99));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // … with the not-exists arm being exactly `break`.
    let mut bad = arm.clone();
    let SNode::If { otherwise, .. } = &mut bad[2] else {
        unreachable!()
    };
    *otherwise = vec![];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // The arm contains only runs and the method-test if.
    let mut bad = arm.clone();
    bad.push(SNode::Continue { label: None });
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // No method test at all.
    let bad = [arm[0].clone(), arm[1].clone()];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // The sync propagation return must read a header phi.
    let mut bad = arm.clone();
    bad[1] = run(vec![Leaf::Raw(Stmt::Return(Some(tm("other", 99))))]);
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // Unrecognized side-effectful call inside `Stmts(run)` MUST bail (#147)!
    let mut bad = arm.clone();
    let SNode::Stmts(pre_run) = &mut bad[0] else {
        unreachable!()
    };
    pre_run.push(expr_stmt(call0(ident("evil_user_side_effect"))));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), false).is_none());
    // The async form: no propagation return needed.
    let arm: Vec<SNode> = ys_ret_arm(true);
    let refs: Vec<&SNode> = arm.iter().collect();
    assert!(ys_match_return_arm(&refs, &phis, BlockId::new(7), true).is_some());
}

#[test]
fn ys_match_throw_arm_bail_pins() {
    let phis: BTreeMap<String, ValueId> = [("vflag".to_string(), ValueId::new(104))]
        .into_iter()
        .collect();
    let arm: Vec<SNode> = ys_throw_arm();
    let refs: Vec<&SNode> = arm.iter().collect();
    let ok = ys_match_throw_arm(
        &refs,
        ValueId::new(102),
        "vexit",
        ValueId::new(105),
        BlockId::new(7),
        &phis,
    );
    assert_eq!(ok, Some(ValueId::new(104)));
    // The method lookup must read `it.throw`…
    let mut bad = arm.clone();
    let SNode::Stmts(decls) = &mut bad[0] else {
        unreachable!()
    };
    decls[0] = decl("vthrow", 130, prop(tm("other", 99), "throw"));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // … with the `throwM == undefined` temp tested next.
    let mut bad = arm.clone();
    let SNode::Stmts(decls) = &mut bad[0] else {
        unreachable!()
    };
    decls[1] = decl("veq", 131, cmp(CmpOp::Eq, tm("other", 99), undef()));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // The method-exists if must test `!eqM`…
    let mut bad = arm.clone();
    let SNode::If { cond, .. } = &mut bad[1] else {
        unreachable!()
    };
    *cond = istrue(tm("veq", 131));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // … its then being exactly the call-block assigns…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[1] else {
        unreachable!()
    };
    *then = vec![];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // … to the right block…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[1] else {
        unreachable!()
    };
    let SNode::Stmts(assigns) = &mut then[0] else {
        unreachable!()
    };
    assigns[0] = Leaf::Raw(Stmt::PhiAssign {
        target: "vexit".to_string(),
        value: tm("vexit0", 105),
        to: BlockId::new(8),
        exceptional: false,
    });
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // … wiring the exit phi to the exitReturn decl…
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[1] else {
        unreachable!()
    };
    let SNode::Stmts(assigns) = &mut then[0] else {
        unreachable!()
    };
    assigns[0] = phi_assign("vexit", tm("other", 99));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // … with an empty else.
    let mut bad = arm.clone();
    let SNode::If { otherwise, .. } = &mut bad[1] else {
        unreachable!()
    };
    *otherwise = vec![SNode::Break { label: None }];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // The close if must contain the elided ThrowNotExists.
    let mut bad = arm.clone();
    let SNode::If { then, .. } = &mut bad[2] else {
        unreachable!()
    };
    *then = vec![run(vec![expr_stmt(ident("x"))])];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // No close if at all.
    let bad = [arm[0].clone(), arm[1].clone()];
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // An if on a non-phi temp is neither dispatch.
    let mut bad = arm.clone();
    let SNode::If { cond, .. } = &mut bad[2] else {
        unreachable!()
    };
    *cond = istrue(tm("other", 99));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // The arm contains only runs and ifs.
    let mut bad = arm.clone();
    bad.push(SNode::Break { label: None });
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
    // Unrecognized side-effectful statement inside `Stmts(run)` MUST bail (#147)!
    let mut bad = arm.clone();
    let SNode::Stmts(pre_run) = &mut bad[0] else {
        unreachable!()
    };
    pre_run.push(expr_stmt(call0(ident("evil_throw_side_effect"))));
    let refs: Vec<&SNode> = bad.iter().collect();
    assert!(
        ys_match_throw_arm(
            &refs,
            ValueId::new(102),
            "vexit",
            ValueId::new(105),
            BlockId::new(7),
            &phis
        )
        .is_none()
    );
}

#[test]
fn ys_match_loop_tail_sync_bail_pins() {
    fn bail(mutate: impl FnOnce(&mut Vec<SNode>)) {
        let mut nodes = ys_sync_shape();
        let SNode::While { body, .. } = ys_while(&mut nodes) else {
            unreachable!()
        };
        mutate(body);
        assert!(
            ys_match_loop(&nodes[2], false).is_none(),
            "near-miss matched"
        );
    }
    // The precall run opens with the phi decls incl. the exit phi.
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre.remove(0); // the exitReturn phi decl
    });
    // The call's callee must be a precall phi…
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre[2] = decl("vres", 112, call1(tm("other", 99), tm("vrv", 101)));
    });
    // … its `this` must be the iterator phi…
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre[2] = decl(
            "vres",
            112,
            Expr::Call {
                callee: bx(tm("vm", 111)),
                this: Some(bx(tm("other", 99))),
                args: vec![tm("vrv", 101)],
                kind: CallKind::Dynamic,
            },
        );
    });
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre[2] = decl("vres", 112, call0(tm("vm", 111)));
    });
    // … and its single argument the received-value phi.
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre[2] = decl(
            "vres",
            112,
            Expr::Call {
                callee: bx(tm("vm", 111)),
                this: Some(bx(tm("vit", 102))),
                args: vec![tm("other", 99)],
                kind: CallKind::Dynamic,
            },
        );
    });
    // `done` must read `.done` off the call result.
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre[3] = decl("vdone", 113, prop(tm("vres", 112), "finished"));
    });
    // Foreign precall leaves bail.
    bail(|body| {
        let SNode::Stmts(pre) = &mut body[2] else {
            unreachable!()
        };
        pre.push(expr_stmt(ident("extra")));
    });
    // The done test must be a positive flag test of `done`…
    bail(|body| {
        let SNode::If { cond, .. } = &mut body[3] else {
            unreachable!()
        };
        *cond = isfalse(tm("vdone", 113));
    });
    bail(|body| {
        let SNode::If { cond, .. } = &mut body[3] else {
            unreachable!()
        };
        *cond = istrue(tm("other", 99));
    });
    // … whose then arm is exactly `break`…
    bail(|body| {
        let SNode::If { then, .. } = &mut body[3] else {
            unreachable!()
        };
        *then = vec![];
    });
    // … with an empty else.
    bail(|body| {
        let SNode::If { otherwise, .. } = &mut body[3] else {
            unreachable!()
        };
        *otherwise = vec![run(vec![expr_stmt(ident("x"))])];
    });
    // The suspend run: `[yield res, resume = ResumeGenerator(g)]`.
    bail(|body| {
        let SNode::Stmts(susp) = &mut body[4] else {
            unreachable!()
        };
        susp[0] = expr_stmt(Expr::Yield {
            value: bx(tm("other", 99)),
        });
    });
    bail(|body| {
        let SNode::Stmts(susp) = &mut body[4] else {
            unreachable!()
        };
        susp[1] = decl("vresume", 140, ident("not_a_driver"));
    });
    bail(|body| {
        let SNode::Stmts(susp) = &mut body[4] else {
            unreachable!()
        };
        susp[1] = decl(
            "vresume",
            140,
            Expr::GeneratorDriver {
                resume: true,
                genobj: bx(tm("other", 99)),
            },
        );
    });
    // The loop-back assigns must carry both the mode and the value.
    bail(|body| {
        let SNode::Stmts(lb) = &mut body[5] else {
            unreachable!()
        };
        lb.remove(0);
    });
    bail(|body| {
        let SNode::Stmts(lb) = &mut body[5] else {
            unreachable!()
        };
        lb[1] = phi_assign("vrv", tm("other", 99));
    });
}

#[test]
fn ys_apply_bare_bail_pins() {
    // The loop must match…
    let mut nodes = ys_sync_shape();
    let SNode::While { body, .. } = ys_while(&mut nodes) else {
        unreachable!()
    };
    body.truncate(2);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
    // … and sit at index ≥ 2 (setup + init precede it).
    let mut full = ys_sync_shape();
    let mut nodes = full.split_off(2);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
    // The setup run must match.
    let mut nodes = ys_sync_shape();
    nodes[0] = run(vec![expr_stmt(ident("x"))]);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
    // The init run must match.
    let mut nodes = ys_sync_shape();
    nodes[1] = run(vec![expr_stmt(ident("x"))]);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
    // The sync completion dispatch must be the next sibling.
    let mut nodes = ys_sync_shape();
    nodes.pop();
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
    let mut nodes = ys_sync_shape();
    nodes[3] = SNode::Honest("h".to_string());
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 0);
}

#[test]
fn ys_apply_fragments_sync_positive_and_bails() {
    // Arrangement B: the structurer's try-fragment split.
    let sync_fragments = || {
        let [setup, init] = ys_setup_init(false);
        let full = ys_sync_shape();
        let w = full[2].clone();
        let exit = full[3].clone();
        vec![
            try_node(vec![setup, init], vec![]),
            try_node(vec![w], vec![]),
            try_node(vec![exit], vec![]),
        ]
    };
    let mut nodes = sync_fragments();
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 1);
    // The loop fragment now holds the yield* stmt; the setup
    // fragment dropped both plumbing runs; the exit fragment holds
    // the continuation.
    let SNode::Try { body, .. } = &nodes[1] else {
        unreachable!()
    };
    assert!(
        matches!(&body[0], SNode::Stmts(run) if matches!(&run[0], Leaf::Raw(Stmt::Declare { value: Expr::YieldStar { .. }, .. }))),
        "{body:?}"
    );
    let SNode::Try { body, .. } = &nodes[0] else {
        unreachable!()
    };
    assert!(body.is_empty(), "{body:?}");
    let SNode::Try { body, .. } = &nodes[2] else {
        unreachable!()
    };
    assert!(
        matches!(&body[0], SNode::Stmts(run) if run.len() == 1),
        "the exit fragment holds the continuation: {body:?}"
    );
    // Nested single-child try wrappers descend to the innermost.
    let mut nodes = sync_fragments();
    nodes[1] = try_node(vec![nodes[1].clone()], vec![]);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    // Bail pins (each refuses the fold).
    let bail = |mut nodes: Vec<SNode>| {
        let mut stats = FoldStats::default();
        yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
        assert_eq!(stats.yield_star_sites, 0, "{nodes:?}");
    };
    // The loop fragment must be a try holding a While…
    bail(vec![SNode::Honest("h".to_string())]);
    // … at the END of its innermost body.
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[1] else {
        unreachable!()
    };
    body.push(SNode::Honest("h".to_string()));
    bail(bad);
    // … matching the full driver shape.
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[1] else {
        unreachable!()
    };
    body[0] = SNode::While {
        label: None,
        cond: None,
        body: vec![],
    };
    bail(bad);
    // The setup fragment must exist…
    let bad = sync_fragments().split_off(1);
    bail(bad);
    // … be a try…
    let mut bad = sync_fragments();
    bad[0] = run(vec![]);
    bail(bad);
    // … with at least the setup + init runs…
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[0] else {
        unreachable!()
    };
    body.truncate(1);
    bail(bad);
    // … whose setup matches…
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[0] else {
        unreachable!()
    };
    body[0] = run(vec![expr_stmt(ident("x"))]);
    bail(bad);
    // … and whose init matches.
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[0] else {
        unreachable!()
    };
    body[1] = run(vec![expr_stmt(ident("x"))]);
    bail(bad);
    // The sync exit fragment must exist…
    let mut bad = sync_fragments();
    bad.pop();
    bail(bad);
    // … and match the completion dispatch.
    let mut bad = sync_fragments();
    let SNode::Try { body, .. } = &mut bad[2] else {
        unreachable!()
    };
    body[0] = run(vec![expr_stmt(ident("x"))]);
    bail(bad);
}

#[test]
fn ys_apply_fragments_async_positive() {
    let [setup, init] = ys_setup_init(true);
    let full = ys_async_shape();
    let w = full[2].clone();
    let mut nodes = vec![
        try_node(vec![setup, init], vec![]),
        try_node(vec![w], vec![]),
    ];
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 1);
    // The loop fragment holds the yield* stmt + the in-loop
    // continuation; no exit fragment is needed for async.
    let SNode::Try { body, .. } = &nodes[1] else {
        unreachable!()
    };
    assert!(
        matches!(&body[0], SNode::Stmts(run) if matches!(&run[0], Leaf::Raw(Stmt::Declare { value: Expr::YieldStar { .. }, .. }))),
        "{body:?}"
    );
    assert!(
        body.len() == 2,
        "yield* + the done-arm continuation: {body:?}"
    );
}

#[test]
fn ys_unbound_and_prefixed_positives() {
    // The unbound form: the completion value unused → bare
    // `yield* src;`.
    let mut nodes = ys_sync_shape();
    let SNode::If { then, .. } = &mut nodes[3] else {
        unreachable!()
    };
    *then = vec![run(vec![expr_stmt(prop(tm("vres", 112), "value"))])];
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 0);
    assert_eq!(
        nodes[0],
        run(vec![expr_stmt(Expr::YieldStar {
            value: bx(ident("src")),
        })])
    );
    // A setup prefix survives the fold, hoisted above the yield*.
    let mut nodes = ys_sync_shape();
    let SNode::Stmts(setup) = &mut nodes[0] else {
        unreachable!()
    };
    setup.insert(0, expr_stmt(call0(ident("warmup"))));
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(nodes[0], run(vec![expr_stmt(call0(ident("warmup")))]));
    // … and likewise through the fragments arrangement.
    let mut nodes = ys_sync_shape();
    let SNode::Stmts(setup) = &mut nodes[0] else {
        unreachable!()
    };
    setup.insert(0, expr_stmt(call0(ident("warmup"))));
    let mut nodes = vec![
        try_node(vec![nodes[0].clone(), nodes[1].clone()], vec![]),
        try_node(vec![nodes[2].clone()], vec![]),
        try_node(vec![nodes[3].clone()], vec![]),
    ];
    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    let SNode::Try { body, .. } = &nodes[0] else {
        unreachable!()
    };
    assert_eq!(body.len(), 1, "the prefix replaced the setup run: {body:?}");
    // A temp delegate with an empty prefix stops the inline walk.
    let run0 = run(vec![
        decl(
            "vit0",
            200,
            Expr::Iter {
                op: IterOp::GetIterator,
                obj: bx(tm("td", 205)),
                status: NodeStatus::Plumbing,
            },
        ),
        decl("vnext", 201, prop(tm("vit0", 200), "next")),
    ]);
    let uses: BTreeMap<ValueId, usize> = [(ValueId::new(205), 1)].into_iter().collect();
    let (delegate, ..) = ys_match_setup(&run0, false, &uses).expect("temp delegate, no prefix");
    assert_eq!(delegate, tm("td", 205));
    // ys_match_exit: the return arm's run must be the load+return pair.
    let full = ys_sync_shape();
    let lp = ys_match_loop(&full[2], false).expect("loop");
    let res = ys_sync_res(&full[2]).unwrap();
    let bad = if_node(
        isfalse(tm("vexit", 110)),
        vec![run(vec![expr_stmt(prop(tm("vres", 112), "value"))])],
        vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("vv2", 151))))])],
    );
    assert!(ys_match_exit(&bad, lp.exit_phi.0, res).is_none());
    // ys_apply_fragments directly: the entry guards.
    let mut nodes = vec![SNode::Honest("h".to_string())];
    let uses = BTreeMap::new();
    let mut stats = FoldStats::default();
    assert!(!ys_apply_fragments(&mut nodes, 0, false, &uses, &mut stats));
    let mut nodes = vec![try_node(vec![], vec![])];
    assert!(!ys_apply_fragments(&mut nodes, 0, false, &uses, &mut stats));
    // The setup fragment must be a try.
    let mut full = vec![
        try_node(
            vec![
                ys_setup_init(false)[0].clone(),
                ys_setup_init(false)[1].clone(),
            ],
            vec![],
        ),
        try_node(vec![ys_sync_shape()[2].clone()], vec![]),
        try_node(vec![ys_sync_shape()[3].clone()], vec![]),
    ];
    full[0] = SNode::Honest("h".to_string());
    assert!(!ys_apply_fragments(&mut full, 1, false, &uses, &mut stats));
    // The exit fragment's innermost body must hold a significant
    // node.
    let mut full = vec![
        try_node(
            vec![
                ys_setup_init(false)[0].clone(),
                ys_setup_init(false)[1].clone(),
            ],
            vec![],
        ),
        try_node(vec![ys_sync_shape()[2].clone()], vec![]),
        try_node(vec![SNode::Honest("h".to_string())], vec![]),
    ];
    assert!(!ys_apply_fragments(&mut full, 1, false, &uses, &mut stats));
}

#[test]
fn ys_negated_polarity_and_loop_exit_pins() {
    let lnot = |e| Expr::Unary {
        op: UnOp::LogicalNot,
        operand: bx(e),
    };
    let flag_e = tm("t", 5);
    let neg_flag = crate::structure::negate(&flag_e);
    assert_eq!(ys_flag_test(&neg_flag), Some((ValueId::new(5), false)));
    assert_eq!(
        ys_flag_test(&lnot(neg_flag.clone())),
        Some((ValueId::new(5), true))
    );
    assert_eq!(
        ys_flag_test_pair(&neg_flag),
        Some(((ValueId::new(5), "t".to_string()), false))
    );

    // `ast::negate` flips `StrictEq` → `StrictNotEq` and `Eq` → `NotEq`.
    let mode_eq = cmp(CmpOp::StrictEq, tm("m", 5), num(2.0));
    let mode_neq = crate::structure::negate(&mode_eq);
    assert_eq!(
        ys_mode_test_pol(&mode_eq, 2.0),
        Some((ValueId::new(5), true))
    );
    assert_eq!(
        ys_mode_test_pol(&mode_neq, 2.0),
        Some((ValueId::new(5), false))
    );
    assert_eq!(
        ys_mode_test_pol(&lnot(mode_eq), 2.0),
        Some((ValueId::new(5), false))
    );
    assert_eq!(
        ys_mode_test_pol(&lnot(mode_neq), 2.0),
        Some((ValueId::new(5), true))
    );

    let undef_eq = cmp(CmpOp::Eq, tm("m", 5), undef());
    let undef_neq = crate::structure::negate(&undef_eq);
    assert_eq!(ys_undefined_test(&undef_eq), Some((ValueId::new(5), false)));
    assert_eq!(ys_undefined_test(&undef_neq), Some((ValueId::new(5), true)));
    assert_eq!(
        ys_undefined_test(&lnot(undef_eq)),
        Some((ValueId::new(5), true))
    );
    assert_eq!(
        ys_undefined_test(&lnot(undef_neq)),
        Some((ValueId::new(5), false))
    );

    assert!(
        ys_mode_neq_test(
            &lnot(cmp(CmpOp::Eq, tm("m", 5), num(0.0))),
            ValueId::new(5),
            0.0
        )
        .is_some()
    );
    assert!(
        ys_mode_eq_test(
            &lnot(cmp(CmpOp::NotEq, tm("m", 5), num(1.0))),
            ValueId::new(5),
            1.0
        )
        .is_some()
    );

    let drv_g = Expr::GeneratorDriver {
        resume: false,
        genobj: bx(tm("g", 7)),
    };
    let throw_arm = vec![run(vec![
        Leaf::Raw(Stmt::Throw(tm("r", 6))),
        Leaf::Raw(Stmt::Unreachable),
    ])];
    let cont_arm = vec![SNode::Honest("cont".to_string())];
    assert_eq!(
        ys_async_throw_dispatch_arms(
            &cmp(CmpOp::NotEq, drv_g.clone(), num(1.0)),
            &cont_arm,
            &throw_arm,
            ValueId::new(7),
            ValueId::new(6),
        )
        .map(|s| s.len()),
        Some(1)
    );
    assert_eq!(
        ys_async_throw_dispatch_arms(
            &lnot(cmp(CmpOp::Eq, drv_g, num(1.0))),
            &cont_arm,
            &throw_arm,
            ValueId::new(7),
            ValueId::new(6),
        )
        .map(|s| s.len()),
        Some(1)
    );

    // `ys_continuation_exits_loop` pins.
    let ret_run = || run(vec![Leaf::Raw(Stmt::Return(Some(undef())))]);
    assert!(ys_continuation_exits_loop(&[ret_run()]));
    assert!(ys_continuation_exits_loop(&[if_node(
        ident("c"),
        vec![ret_run()],
        vec![SNode::Break { label: None }],
    )]));
    assert!(!ys_continuation_exits_loop(&[if_node(
        ident("c"),
        vec![ret_run()],
        vec![],
    )]));
    assert!(!ys_continuation_exits_loop(&[
        SNode::Continue { label: None },
        ret_run(),
    ]));
    assert!(!ys_continuation_exits_loop(&[SNode::Labeled {
        label: "L0".to_string(),
        body: vec![if_node(
            ident("c"),
            vec![SNode::Break {
                label: Some("L0".to_string()),
            }],
            vec![ret_run()],
        )],
    }]));

    // `ys_match_return_arm`: direct `else { return received }` without trailing `return`.
    let phis: BTreeMap<String, ValueId> = [("vrv".to_string(), ValueId::new(101))]
        .into_iter()
        .collect();
    let direct_arm = [
        run(vec![
            decl("vtrue", 120, Expr::Lit(Lit::Bool(true))),
            decl("vretm", 121, prop(tm("vit", 102), "return")),
        ]),
        if_node(
            cmp(CmpOp::NotEq, tm("vretm", 121), undef()),
            vec![run(vec![phi_assign("vexit", tm("vtrue", 120))])],
            vec![run(vec![Leaf::Raw(Stmt::Return(Some(tm("vrv", 101))))])],
        ),
    ];
    let refs: Vec<&SNode> = direct_arm.iter().collect();
    let matched = ys_match_return_arm(&refs, &phis, BlockId::new(7), false).expect("direct return");
    assert_eq!(matched.0.0, ValueId::new(102));
    assert_eq!(matched.2, ValueId::new(101));
}

#[test]
fn ys_const_env_single_stmts_setup_init_and_dead_genobj_sweep() {
    let mut base = ys_sync_shape();
    // Replace inline `1.0` and `2.0` in `init` (`base[1]`) and `While` (`base[2]`)
    // with `const_env` temp refs `tm("c1", 501)` and `tm("c2", 502)`.
    if let SNode::Stmts(init_ls) = &mut base[1] {
        for l in init_ls.iter_mut() {
            if let Leaf::Raw(Stmt::PhiAssign { target, value, .. }) = l
                && target == "vrt"
            {
                *value = tm("c2", 502);
            }
        }
    }
    if let SNode::While { body, .. } = &mut base[2]
        && let SNode::If { cond, then, .. } = &mut body[1]
    {
        *cond = isfalse(cmp(CmpOp::StrictEq, tm("vrt", 100), tm("c2", 502)));
        if let SNode::If {
            cond: inner_cond, ..
        } = &mut then[0]
        {
            *inner_cond = isfalse(cmp(CmpOp::StrictEq, tm("vrt", 100), tm("c1", 501)));
        }
    }

    // Merge `[CreateGenerator("vg0", 202), const c1 = 1.0, const c2 = 2.0, user_prefix, setup, init]`
    // into a SINGLE `SNode::Stmts` node right before `While`!
    let mut combined = vec![
        decl(
            "vg0",
            202,
            Expr::CreateGenerator {
                func: bx(ident("this")),
            },
        ),
        decl("c1", 501, num(1.0)),
        decl("c2", 502, num(2.0)),
        expr_stmt(call0(ident("beforeYs"))),
    ];
    if let SNode::Stmts(setup_ls) = &mut base[0] {
        combined.append(setup_ls);
    }
    if let SNode::Stmts(init_ls) = &mut base[1] {
        combined.append(init_ls);
    }
    let mut nodes = vec![run(combined), base[2].clone(), base[3].clone()];

    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(stats.yield_star_sites, 1);
    assert_eq!(stats.yield_star_bound, 1);

    // Verify `beforeYs()` survived, `YieldStar` folded, and dead `CreateGenerator` + `c1`/`c2` were swept!
    let mut saw_before = false;
    let mut saw_ys = false;
    walk_leaves(&nodes, &mut |l| match l {
        Leaf::Raw(Stmt::Expr(Expr::Call { callee, .. })) if matches!(callee.as_ref(), Expr::Ident(id) if id == "beforeYs") =>
        {
            saw_before = true;
        }
        Leaf::Raw(Stmt::Declare {
            value: Expr::YieldStar { .. },
            ..
        }) => {
            saw_ys = true;
        }
        Leaf::Raw(Stmt::Declare { name, .. }) => {
            assert!(
                name != "vg0" && name != "c1" && name != "c2",
                "dead CreateGenerator / numeric const temp must be swept: {l:?}"
            );
        }
        _ => {}
    });
    assert!(saw_before && saw_ys, "unexpected folded AST: {nodes:?}");
}

#[test]
fn ys_throw_close_subtree_and_async_return_undef_reject_user_effects() {
    // 1. Positive control: valid sync `.throw()` close subtree with `it.return()` + `ThrowNotExists` folds!
    let mut valid_sync = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut valid_sync)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
        && let SNode::If {
            then: close_then, ..
        } = &mut throw_arm[2]
    {
        *close_then = vec![
            run(vec![decl("vret_cl", 301, prop(tm("vit", 102), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("vret_cl", 301), undef()),
                vec![run(vec![
                    decl(
                        "vcl_res",
                        302,
                        Expr::Call {
                            callee: bx(tm("vret_cl", 301)),
                            this: Some(bx(tm("vit", 102))),
                            args: vec![],
                            kind: CallKind::Dynamic,
                        },
                    ),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("vcl_res", 302),
                        loc: None,
                    }),
                ])],
                vec![],
            ),
            run(vec![elided("ThrowNotExists")]),
        ];
    }
    let mut stats = FoldStats::default();
    yield_star_fold(&mut valid_sync, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 1,
        "valid IteratorClose + ThrowNotExists in .throw() arm must fold"
    );

    // 2. Negative (#147): `userEffect()` before `ThrowNotExists` in sync `.throw()` arm MUST bail!
    let mut bad_sync_throw = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_sync_throw)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
        && let SNode::If {
            then: close_then, ..
        } = &mut throw_arm[2]
    {
        *close_then = vec![run(vec![
            expr_stmt(call0(ident("userEffect"))),
            elided("ThrowNotExists"),
        ])];
    }
    let mut stats = FoldStats::default();
    yield_star_fold(&mut bad_sync_throw, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "userEffect() before ThrowNotExists in sync .throw() arm must NOT be erased (#147)"
    );

    // 3. Negative (#147): `userEffect()` before `ThrowNotExists` in async `.throw()` arm MUST bail!
    let mut bad_async_throw = ys_async_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_async_throw)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
        && let SNode::If {
            then: close_then, ..
        } = &mut throw_arm[2]
    {
        *close_then = vec![run(vec![
            expr_stmt(call0(ident("userEffect"))),
            elided("ThrowNotExists"),
        ])];
    }
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut bad_async_throw,
        FunctionKind::AsyncGenerator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 0,
        "userEffect() before ThrowNotExists in async .throw() arm must NOT be erased (#147)"
    );

    // 4. Positive control: valid async `.return()` `retM == undefined` completion (`const aw = await vrv; return aw;`) folds!
    let mut valid_async_ret = ys_async_shape();
    if let SNode::While { body, .. } = ys_while(&mut valid_async_ret)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If { then: ret_arm, .. } = &mut then[0]
        && let SNode::If {
            otherwise: undef_ret_branch,
            ..
        } = &mut ret_arm[1]
    {
        *undef_ret_branch = vec![run(vec![
            decl(
                "vaw_ret",
                310,
                Expr::Await {
                    value: bx(tm("vrv", 101)),
                    uncaught: true,
                },
            ),
            Leaf::Raw(Stmt::Return(Some(tm("vaw_ret", 310)))),
        ])];
    }
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut valid_async_ret,
        FunctionKind::AsyncGenerator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 1,
        "valid async .return() `await vrv; return` arm must fold"
    );

    // 5. Negative (#147): `userEffect()` inside async `.return()` `retM == undefined` `bsig` MUST bail!
    let mut bad_async_ret_bsig = ys_async_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_async_ret_bsig)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If { then: ret_arm, .. } = &mut then[0]
        && let SNode::If {
            otherwise: undef_ret_branch,
            ..
        } = &mut ret_arm[1]
    {
        *undef_ret_branch = vec![
            run(vec![expr_stmt(call0(ident("userEffect")))]),
            SNode::Break { label: None },
        ];
    }
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut bad_async_ret_bsig,
        FunctionKind::AsyncGenerator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 0,
        "userEffect() in async .return() `retM == undefined` branch must NOT fold (#147)"
    );

    // 6. Negative (#147): `userEffect()` in trailing `arm_nodes[idx + 1..]` of async `.return()` arm MUST bail!
    let mut bad_async_ret_tail = ys_async_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_async_ret_tail)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If { then: ret_arm, .. } = &mut then[0]
    {
        ret_arm.push(run(vec![expr_stmt(call0(ident("userEffect")))]));
    }
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut bad_async_ret_tail,
        FunctionKind::AsyncGenerator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 0,
        "trailing userEffect() after async .return() If must NOT fold (#147)"
    );
}

#[test]
fn ys_apply_fragments_requires_equivalent_enclosing_try_catches_chain() {
    let mk_handler = |ename: &str, eid: u32, callee_name: &str| -> Vec<CatchClause> {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                expr_stmt(call1(ident(callee_name), tm(ename, eid))),
            ])],
        )]
    };

    let build_frags = |h0: Vec<CatchClause>, h1: Vec<CatchClause>, h2: Vec<CatchClause>| {
        let [setup, init] = ys_setup_init(false);
        let full = ys_sync_shape();
        vec![
            try_node(vec![setup, init], h0),
            try_node(vec![full[2].clone()], h1),
            try_node(vec![full[3].clone()], h2),
        ]
    };

    // 1. Negative (#147): `Try(setup+init)` has `handlerA` while `Try(While)` has `handlerB` -> MUST NOT fold!
    let mut mismatch_setup_loop = build_frags(
        mk_handler("e1", 401, "handlerA"),
        mk_handler("e2", 402, "handlerB"),
        mk_handler("e3", 403, "handlerB"),
    );
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut mismatch_setup_loop,
        FunctionKind::Generator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 0,
        "differing catch handlers between setup+init and While fragments must NOT fold (#147)"
    );

    // 2. Negative (#147): `Try(exit)` has `handlerB` while `setup+init` and `While` have `handlerA` -> MUST NOT fold!
    let mut mismatch_exit = build_frags(
        mk_handler("e1", 401, "handlerA"),
        mk_handler("e2", 402, "handlerA"),
        mk_handler("e3", 403, "handlerB"),
    );
    let mut stats = FoldStats::default();
    yield_star_fold(&mut mismatch_exit, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "differing catch handler on exit fragment must NOT fold (#147)"
    );

    // 3. Positive: all 3 fragments share alpha-equivalent `handlerA` -> folds cleanly!
    let mut matching_all = build_frags(
        mk_handler("e1", 401, "handlerA"),
        mk_handler("e2", 402, "handlerA"),
        mk_handler("e3", 403, "handlerA"),
    );
    let mut stats = FoldStats::default();
    yield_star_fold(&mut matching_all, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 1,
        "matching alpha-equivalent enclosing Try catch chains must fold"
    );
}

#[test]
fn ys_fragmented_in_loop_exit_subtracts_surviving_continuation_yield_provenance() {
    use crate::anchor::{
        BlockProvenance, ExprProvKind, FuncProvenance, TrackedOrigin, anchors_for_inst,
        finalize_anchors,
    };
    use crate::{EmitOptions, Emitter, LineColIndex};
    use erek_ir::function::{Block, FunctionData};
    use erek_ir::id::InstId;
    use erek_ir::module::{ClassData, ClassRole, Module};
    use std::collections::VecDeque;

    // Build fragmented sync `yield*` with `in_loop_exit: true` whose `done` continuation
    // contains a surviving `yield vval; return after;`!
    let [setup, init] = ys_setup_init(false);
    let mut full = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut full) {
        let rest = body.split_off(4);
        if let SNode::If {
            then, otherwise, ..
        } = &mut body[3]
        {
            *then = vec![
                if_node(
                    isfalse(tm("vexit", 110)),
                    vec![run(vec![
                        decl("vval", 150, prop(tm("vres", 112), "value")),
                        decl(
                            "vafter",
                            160,
                            Expr::Yield {
                                value: bx(tm("vval", 150)),
                            },
                        ),
                        Leaf::Raw(Stmt::Return(Some(tm("vafter", 160)))),
                    ])],
                    vec![run(vec![
                        decl("vv2", 151, prop(tm("vres", 112), "value")),
                        Leaf::Raw(Stmt::Return(Some(tm("vv2", 151)))),
                    ])],
                ),
                SNode::Break { label: None },
            ];
            *otherwise = rest;
        }
    }

    let handler = || {
        vec![catch(
            "e",
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e".to_string(),
                }),
                expr_stmt(call1(ident("onErr"), tm("e", 500))),
            ])],
        )]
    };
    let mut nodes = vec![
        try_node(vec![setup, init], handler()),
        try_node(vec![full[2].clone()], handler()),
    ];

    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    yield_star_fold_with_meta(&mut nodes, FunctionKind::Generator, &mut stats, &mut meta);
    assert_eq!(stats.yield_star_sites, 1);
    finalize_coro_provenance_in_emission_order(&mut nodes, &mut stats, &mut meta);
    assert_eq!(
        meta.yield_star_modes,
        VecDeque::from([YieldStarProvMode::FromIter {
            iter_val: Some(ValueId::new(200)),
            internal_yields: 1,
        }]),
        "fragmented in_loop_exit yield* must subtract surviving continuation yield (2 - 1 = 1; #147)"
    );

    // Verify end-to-end `SourceAnchor` line provenance through `FuncProvenance` + `Emitter`:
    // - `InstId(0)` = `GetIterator` (`ValueId(200)`)
    // - `InstId(1)` = internal `yield*` `SuspendGenerator` (`Op::Yield`)
    // - `InstId(2)` = surviving continuation `yield vval` (`Op::Yield`)
    let mut m = Module::new();
    let sym_cls = m.sym.intern("Lgen;");
    let mut cls = ClassData::new(sym_cls, sym_cls);
    cls.role = ClassRole::ModuleRecord;
    m.classes.push(cls);
    let fid = FuncId::new(0);
    let sym_fn = m.sym.intern("fragGen");
    let mut fd = FunctionData::new(
        erek_ir::id::ClassId::new(0),
        sym_fn,
        FunctionKind::Generator,
    );
    let bid = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let inst_get_iter = InstId::new(0);
    let inst_internal_ys_yield = InstId::new(1);
    let inst_surviving_cont_yield = InstId::new(2);

    let mut prov = FuncProvenance::new(fid);
    prov.block_order.push(bid);
    prov.iter_insts.push(inst_get_iter);
    prov.val_origins
        .insert(ValueId::new(200), TrackedOrigin::exact(inst_get_iter));
    let mut bp = BlockProvenance::default();
    bp.exprs.push((
        ExprProvKind::Yield,
        Some(TrackedOrigin::exact(inst_internal_ys_yield)),
    ));
    bp.exprs.push((
        ExprProvKind::Yield,
        Some(TrackedOrigin::exact(inst_surviving_cont_yield)),
    ));
    prov.per_block.insert(bid, bp);
    prov.set_coro_fold_meta(&meta);

    let opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let mut emitter = Emitter::new_internal(&m, None, &opts, erek_ir::Dialect::DynamicEcma);
    emitter.current_kind = FunctionKind::Generator;
    emitter.anchor_cursors.push(prov.cursor());
    let mut emitted_text = String::new();
    emitter.emit_nodes(&nodes, 1, &mut emitted_text);
    emitter.anchor_cursors.pop();

    let anchors =
        finalize_anchors(emitted_text.len(), true, None, emitter.anchors).expect("valid anchors");
    let lc = LineColIndex::new(&emitted_text);

    let ys_anchors: Vec<_> = anchors_for_inst(&anchors, inst_get_iter).collect();
    assert!(
        !ys_anchors.is_empty(),
        "expected GetIterator anchor on yield* in:\n{emitted_text}\nanchors={anchors:#?}"
    );
    let ys_slice =
        &emitted_text[ys_anchors[0].text_span.start as usize..ys_anchors[0].text_span.end as usize];
    assert!(
        ys_slice.contains("yield* src"),
        "GetIterator InstId(0) must anchor `yield* src`, got `{ys_slice}`"
    );

    let cont_yield_anchors: Vec<_> =
        anchors_for_inst(&anchors, inst_surviving_cont_yield).collect();
    assert!(
        !cont_yield_anchors.is_empty(),
        "surviving continuation yield InstId(2) must retain its own SourceAnchor (#147) in:\n{emitted_text}\nanchors={anchors:#?}"
    );
    let cont_slice = &emitted_text[cont_yield_anchors[0].text_span.start as usize
        ..cont_yield_anchors[0].text_span.end as usize];
    assert!(
        cont_slice.starts_with("yield "),
        "surviving continuation yield InstId(2) must slice `yield ...`, got `{cont_slice}`"
    );
    let ys_line = lc
        .byte_offset_to_line_col(&emitted_text, ys_anchors[0].text_span.start)
        .line;
    let cont_line = lc
        .byte_offset_to_line_col(&emitted_text, cont_yield_anchors[0].text_span.start)
        .line;
    assert!(
        cont_line > ys_line,
        "surviving continuation `yield` line ({cont_line}) must follow `yield*` line ({ys_line}) in:\n{emitted_text}"
    );
}

#[test]
fn ys_throw_close_unreachable_enclosing_try_handler_wrappers_positive_and_bails() {
    let mk_e1_catch = |ename: &str| -> Vec<CatchClause> {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                Leaf::Assign {
                    target: "errorCompletion".to_string(),
                    value: boolean(true),
                },
            ])],
        )]
    };
    let mk_e2_catch = |ename: &str, eid: u32| -> Vec<CatchClause> {
        vec![catch(
            ename,
            vec![run(vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: ename.to_string(),
                }),
                phi_assign("v97", tm(ename, eid)),
            ])],
        )]
    };

    #[derive(Clone, Copy)]
    enum WrapperCase {
        Positive,
        UnmatchedOuterCatch,
        ThrowInsideWrapperBody,
        InnerCatchMayThrow,
    }

    let build_case = |mode: WrapperCase| -> Vec<SNode> {
        let [setup, init] = ys_setup_init(false);
        let mut full = ys_sync_shape();

        if let SNode::While { body, .. } = ys_while(&mut full)
            && let SNode::If { then, .. } = &mut body[1]
            && let SNode::If {
                otherwise: throw_arm,
                ..
            } = &mut then[0]
        {
            let mut inner_catch_leaves = vec![
                Leaf::Raw(Stmt::CatchBind {
                    name: "e".to_string(),
                }),
                phi_assign("v49", ident("e")),
                phi_assign("v52", tm("v43", 343)),
            ];
            if matches!(mode, WrapperCase::InnerCatchMayThrow) {
                inner_catch_leaves.push(expr_stmt(call0(ident("mayThrow"))));
            }
            let inner_close_try = try_node(
                vec![
                    run(vec![
                        decl("v43", 343, undef()),
                        decl("v44", 344, Expr::Lit(Lit::Hole)),
                        decl("vret_cl", 345, prop(tm("vit", 102), "return")),
                    ]),
                    if_node(
                        cmp(CmpOp::Eq, tm("vret_cl", 345), undef()),
                        vec![SNode::Break {
                            label: Some("L$18".to_string()),
                        }],
                        vec![],
                    ),
                    run(vec![
                        decl(
                            "v48",
                            348,
                            Expr::Call {
                                callee: bx(tm("vret_cl", 345)),
                                this: Some(bx(tm("vit", 102))),
                                args: vec![],
                                kind: CallKind::Dynamic,
                            },
                        ),
                        phi_assign("v49", tm("v44", 344)),
                        phi_assign("v52", tm("v48", 348)),
                    ]),
                ],
                vec![catch("e", vec![run(inner_catch_leaves)])],
            );

            let dup_e1_catch = if matches!(mode, WrapperCase::UnmatchedOuterCatch) {
                vec![catch(
                    "e$1",
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: "e$1".to_string(),
                        }),
                        expr_stmt(call0(ident("userSideEffect"))),
                    ])],
                )]
            } else {
                mk_e1_catch("e$1")
            };

            let post_join_check = vec![
                run(vec![phi_decl("v49", 349), phi_decl("v52", 352)]),
                if_node(
                    cmp(CmpOp::NotEq, Expr::Lit(Lit::Hole), tm("v49", 349)),
                    vec![run(vec![Leaf::Raw(Stmt::Throw(tm("v49", 349)))])],
                    vec![
                        run(vec![Leaf::Raw(Stmt::ThrowIfNotObject {
                            value: tm("v52", 352),
                            loc: None,
                        })]),
                        SNode::Break {
                            label: Some("L$18".to_string()),
                        },
                    ],
                ),
            ];

            let if_flag_body = if matches!(mode, WrapperCase::ThrowInsideWrapperBody) {
                let mut e1_body = vec![inner_close_try];
                e1_body.extend(post_join_check);
                vec![
                    try_node(
                        vec![try_node(e1_body, dup_e1_catch)],
                        mk_e2_catch("e$2", 602),
                    ),
                    SNode::Break {
                        label: Some("A$0".to_string()),
                    },
                ]
            } else {
                let mut seq = vec![try_node(
                    vec![try_node(vec![inner_close_try], dup_e1_catch)],
                    mk_e2_catch("e$2", 602),
                )];
                seq.extend(post_join_check);
                seq.push(SNode::Break {
                    label: Some("A$0".to_string()),
                });
                seq
            };

            throw_arm[2] = SNode::Labeled {
                label: "A$0".to_string(),
                body: vec![
                    SNode::Labeled {
                        label: "L$18".to_string(),
                        body: vec![if_node(
                            Expr::Unary {
                                op: UnOp::LogicalNot,
                                operand: bx(tm("vflag", 104)),
                            },
                            if_flag_body,
                            vec![],
                        )],
                    },
                    run(vec![Leaf::Raw(Stmt::Throw(Expr::Call {
                        callee: bx(ident("ReferenceError")),
                        this: None,
                        args: vec![strlit("Variable does not exist")],
                        kind: CallKind::New,
                    }))]),
                ],
            };
        }

        vec![
            try_node(
                vec![
                    try_node(vec![setup, init], mk_e1_catch("e1_setup")),
                    try_node(vec![full[2].clone()], mk_e1_catch("e1_loop")),
                    try_node(vec![full[3].clone()], mk_e1_catch("e1_exit")),
                ],
                mk_e2_catch("e2_outer", 600),
            ),
            run(vec![phi_decl("v97", 697)]),
        ]
    };

    // Positive: duplicated `catch (e1)` + `catch (e2)` around non-throwing catch-all `IteratorClose` folds!
    let mut pos = build_case(WrapperCase::Positive);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut pos, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 1,
        "unreachable duplicated enclosing Try handler wrappers around IteratorClose must fold: {pos:?}"
    );

    // Negative 1: `catch (e1) { userSideEffect(); }` is NOT in `enclosing_catches` -> MUST reject!
    let mut neg_unmatched = build_case(WrapperCase::UnmatchedOuterCatch);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut neg_unmatched, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "wrapper catch not matching enclosing_catches must NOT fold"
    );

    // Negative 2: `throw v49` sits inside `catch (e1)` wrapper body alongside `inner_try` -> MUST reject!
    let mut neg_reachable_throw = build_case(WrapperCase::ThrowInsideWrapperBody);
    let mut stats = FoldStats::default();
    yield_star_fold(
        &mut neg_reachable_throw,
        FunctionKind::Generator,
        &mut stats,
    );
    assert_eq!(
        stats.yield_star_sites, 0,
        "throw v49 inside wrapper Try body makes outer catch reachable and must NOT fold"
    );

    // Negative 3: `inner_try`'s catch body contains `mayThrow()` -> MUST reject!
    let mut neg_inner_throws = build_case(WrapperCase::InnerCatchMayThrow);
    let mut stats = FoldStats::default();
    yield_star_fold(&mut neg_inner_throws, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "throwing inner IteratorClose catch makes outer catch reachable and must NOT fold"
    );
}

#[test]
fn async_return_undef_role_dataflow_rejects_wrong_phi_iter_result_and_loose_eq() {
    let mutate_async_undef_ret = |undef_branch: Vec<SNode>| -> FoldStats {
        let mut nodes = ys_async_shape();
        if let SNode::While { body, .. } = ys_while(&mut nodes)
            && let SNode::If { then, .. } = &mut body[1]
            && let SNode::If { then: ret_arm, .. } = &mut then[0]
            && let SNode::If {
                otherwise: undef_ret_branch,
                ..
            } = &mut ret_arm[1]
        {
            *undef_ret_branch = undef_branch;
        }
        let mut stats = FoldStats::default();
        yield_star_fold(&mut nodes, FunctionKind::AsyncGenerator, &mut stats);
        stats
    };

    // Positive control: awaiting `vrv` (101) and returning `{ value: vaw, done: true }` folds!
    let pos_iter_res = mutate_async_undef_ret(vec![run(vec![
        decl(
            "vaw",
            310,
            Expr::Await {
                value: bx(tm("vrv", 101)),
                uncaught: true,
            },
        ),
        Leaf::Raw(Stmt::Return(Some(Expr::IterResultObj {
            value: bx(tm("vaw", 310)),
            done: bx(boolean(true)),
        }))),
    ])]);
    assert_eq!(
        pos_iter_res.yield_star_sites, 1,
        "awaiting vrv and returning IterResultObj(vaw, true) must fold"
    );

    // (a) Substituting `vit` (102) or `vflag` (104) or `vrt` (100) for `vrv` (101) MUST reject!
    for (label, wrong_phi) in [
        ("vit", tm("vit", 102)),
        ("vflag", tm("vflag", 104)),
        ("vrt", tm("vrt", 100)),
    ] {
        let bad_stats = mutate_async_undef_ret(vec![run(vec![
            decl(
                "vaw_bad",
                310,
                Expr::Await {
                    value: bx(wrong_phi),
                    uncaught: true,
                },
            ),
            Leaf::Raw(Stmt::Return(Some(tm("vaw_bad", 310)))),
        ])]);
        assert_eq!(
            bad_stats.yield_star_sites, 0,
            "substituting `{label}` for `vrv` in async retM == undefined arm must reject (#147)"
        );
    }

    // (b) `IterResultObj` with wrong `value` (`vit`) or `done: false` MUST reject!
    let bad_iter_obj_val = mutate_async_undef_ret(vec![run(vec![
        decl(
            "vaw",
            310,
            Expr::Await {
                value: bx(tm("vrv", 101)),
                uncaught: true,
            },
        ),
        Leaf::Raw(Stmt::Return(Some(Expr::IterResultObj {
            value: bx(tm("vit", 102)),
            done: bx(boolean(true)),
        }))),
    ])]);
    assert_eq!(
        bad_iter_obj_val.yield_star_sites, 0,
        "IterResultObj with wrong `value` (`vit`) must reject (#147)"
    );

    let bad_iter_obj_done = mutate_async_undef_ret(vec![run(vec![
        decl(
            "vaw",
            310,
            Expr::Await {
                value: bx(tm("vrv", 101)),
                uncaught: true,
            },
        ),
        Leaf::Raw(Stmt::Return(Some(Expr::IterResultObj {
            value: bx(tm("vaw", 310)),
            done: bx(boolean(false)),
        }))),
    ])]);
    assert_eq!(
        bad_iter_obj_done.yield_star_sites, 0,
        "IterResultObj with `done: false` in return completion must reject (#147)"
    );

    // (c) Loose `Eq` numeric comparison on `vrv == 1.0` MUST reject!
    let bad_loose_eq = mutate_async_undef_ret(vec![if_node(
        cmp(CmpOp::Eq, tm("vrv", 101), num(1.0)),
        vec![SNode::Break { label: None }],
        vec![run(vec![
            decl(
                "vaw",
                310,
                Expr::Await {
                    value: bx(tm("vrv", 101)),
                    uncaught: true,
                },
            ),
            Leaf::Raw(Stmt::Return(Some(tm("vaw", 310)))),
        ])],
    )]);
    assert_eq!(
        bad_loose_eq.yield_star_sites, 0,
        "loose Eq numeric comparison `vrv == 1.0` must reject (#147)"
    );

    // (d) `AsyncDriver { resolve: false, .. }` (`AsyncReject`) in `retM == undefined`
    //     return completion MUST reject (#147)!
    let bad_async_reject = mutate_async_undef_ret(vec![run(vec![Leaf::Raw(Stmt::Return(Some(
        Expr::AsyncDriver {
            resolve: false,
            value: bx(tm("vrv", 101)),
        },
    )))])]);
    assert_eq!(
        bad_async_reject.yield_star_sites, 0,
        "AsyncDriver with `resolve: false` (AsyncReject) in return completion must reject (#147)"
    );

    // (e) Standalone `SNode::Stmts(vec![exc_assign(..., evilInAsyncReturn())])` run in
    //     `retM == undefined` arm MUST NOT be blindly skipped (#147)!
    let bad_async_exc_run = mutate_async_undef_ret(vec![
        run(vec![exc_assign(
            "v_exc_bad",
            call0(ident("evilInAsyncReturn")),
        )]),
        SNode::Break { label: None },
    ]);
    assert_eq!(
        bad_async_exc_run.yield_star_sites, 0,
        "standalone side-effecting exceptional PhiAssign run in async return arm must reject (#147)"
    );
}

#[test]
fn throw_close_rejects_reachable_foreign_for_of_catch_and_throwing_exceptional_phi() {
    // 1. Reachable `try { IteratorClose(vit) } catch (e) { foreign.return(); throw e; }`
    //    (not in `enclosing_catches`) MUST reject (`stats.yield_star_sites == 0`, #147)!
    let mut bad_foreign_close = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_foreign_close)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
    {
        let delegate_close_body = vec![
            run(vec![decl("vret_c", 410, prop(tm("vit", 102), "return"))]),
            if_node(
                cmp(CmpOp::NotEq, tm("vret_c", 410), undef()),
                vec![run(vec![expr_stmt(Expr::Call {
                    callee: bx(tm("vret_c", 410)),
                    this: Some(bx(tm("vit", 102))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                })])],
                vec![],
            ),
        ];
        let foreign_for_of_catch = vec![catch(
            "e_for",
            vec![
                run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_for".to_string(),
                    }),
                    decl("f_ret", 420, prop(tm("foreign_it", 421), "return")),
                ]),
                if_node(
                    cmp(CmpOp::NotEq, tm("f_ret", 420), undef()),
                    vec![run(vec![expr_stmt(Expr::Call {
                        callee: bx(tm("f_ret", 420)),
                        this: Some(bx(tm("foreign_it", 421))),
                        args: vec![],
                        kind: CallKind::Dynamic,
                    })])],
                    vec![],
                ),
                run(vec![Leaf::Raw(Stmt::Throw(tm("e_for", 422)))]),
            ],
        )];
        throw_arm[2] = if_node(
            istrue(tm("vflag", 104)),
            vec![run(vec![elided("ThrowNotExists")])],
            vec![
                try_node(delegate_close_body, foreign_for_of_catch),
                run(vec![elided("ThrowNotExists")]),
            ],
        );
    }
    let mut stats = FoldStats::default();
    yield_star_fold(&mut bad_foreign_close, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "reachable try/catch closing foreign iterator (not in enclosing_catches) must reject (#147)"
    );

    // 2. Throwing `Stmt::PhiAssign { exceptional: true, value: call0(ident(\"evil\")) }`
    //    inside `inner_c.body` of an enclosing-catch wrapper MUST reject!
    let outer_handler = vec![catch(
        "e_out",
        vec![run(vec![
            Leaf::Raw(Stmt::CatchBind {
                name: "e_out".to_string(),
            }),
            expr_stmt(call1(ident("outerCatch"), tm("e_out", 500))),
        ])],
    )];
    let mut full = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut full)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
    {
        let inner_close_try = try_node(
            vec![run(vec![
                decl("vret_c", 410, prop(tm("vit", 102), "return")),
                expr_stmt(Expr::Call {
                    callee: bx(tm("vret_c", 410)),
                    this: Some(bx(tm("vit", 102))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                }),
            ])],
            vec![catch(
                "e_in",
                vec![run(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    }),
                    exc_assign("v_exc_bad", call0(ident("evilInCatch"))),
                ])],
            )],
        );
        throw_arm[2] = if_node(
            istrue(tm("vflag", 104)),
            vec![run(vec![elided("ThrowNotExists")])],
            vec![
                try_node(vec![inner_close_try], outer_handler.clone()),
                run(vec![elided("ThrowNotExists")]),
            ],
        );
    }
    let mut wrapped = vec![try_node(full, outer_handler.clone())];
    let mut stats2 = FoldStats::default();
    yield_star_fold(&mut wrapped, FunctionKind::Generator, &mut stats2);
    assert_eq!(
        stats2.yield_star_sites, 0,
        "throwing exceptional PhiAssign RHS inside inner catch must reject (#147)"
    );

    // 3. Splitting `CatchBind` and `SNode::Stmts(vec![exc_assign(..., evilInCatch())])`
    //    into SEPARATE `SNode::Stmts` runs MUST ALSO reject (#147)!
    let mut full_split = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut full_split)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
    {
        let inner_close_try_split = try_node(
            vec![run(vec![
                decl("vret_c", 410, prop(tm("vit", 102), "return")),
                expr_stmt(Expr::Call {
                    callee: bx(tm("vret_c", 410)),
                    this: Some(bx(tm("vit", 102))),
                    args: vec![],
                    kind: CallKind::Dynamic,
                }),
            ])],
            vec![catch(
                "e_in",
                vec![
                    run(vec![Leaf::Raw(Stmt::CatchBind {
                        name: "e_in".to_string(),
                    })]),
                    run(vec![exc_assign("v_exc_bad", call0(ident("evilInCatch")))]),
                ],
            )],
        );
        throw_arm[2] = if_node(
            istrue(tm("vflag", 104)),
            vec![run(vec![elided("ThrowNotExists")])],
            vec![
                try_node(vec![inner_close_try_split], outer_handler.clone()),
                run(vec![elided("ThrowNotExists")]),
            ],
        );
    }
    let mut wrapped_split = vec![try_node(full_split, outer_handler)];
    let mut stats3 = FoldStats::default();
    yield_star_fold(&mut wrapped_split, FunctionKind::Generator, &mut stats3);
    assert_eq!(
        stats3.yield_star_sites, 0,
        "standalone SNode::Stmts([exc_assign(..., evilInCatch())]) run in inner catch must reject (#147)"
    );

    // 4. Standalone `SNode::Stmts(vec![exc_assign(..., evilInClose())])` run directly inside
    //    `ys_verify_throw_close_subtree` MUST ALSO reject (#147)!
    let mut bad_direct_exc = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_direct_exc)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
    {
        throw_arm[2] = if_node(
            istrue(tm("vflag", 104)),
            vec![run(vec![elided("ThrowNotExists")])],
            vec![
                run(vec![exc_assign("v_exc_bad", call0(ident("evilInClose")))]),
                run(vec![elided("ThrowNotExists")]),
            ],
        );
    }
    let mut stats4 = FoldStats::default();
    yield_star_fold(&mut bad_direct_exc, FunctionKind::Generator, &mut stats4);
    assert_eq!(
        stats4.yield_star_sites, 0,
        "standalone throwing exceptional PhiAssign run in throw-close subtree must reject (#147)"
    );
}

#[test]
fn fragmented_yield_star_rejects_prefix_stmts_before_while_in_loop_fragment() {
    let [setup, init] = ys_setup_init(false);
    let full = ys_sync_shape();
    let w = full[2].clone();
    let exit = full[3].clone();
    let mut frags = vec![
        try_node(vec![setup, init], vec![]),
        try_node(vec![w], vec![]),
        try_node(vec![exit], vec![]),
    ];
    let SNode::Try { body, .. } = &mut frags[1] else {
        unreachable!();
    };
    body.insert(0, run(vec![expr_stmt(call0(ident("audit")))]));

    let mut stats = FoldStats::default();
    yield_star_fold(&mut frags, FunctionKind::Generator, &mut stats);
    assert_eq!(
        stats.yield_star_sites, 0,
        "executable statement before While inside loop fragment must NOT reorder ahead of GetIterator (#147)"
    );
}

#[test]
fn yield_star_32_sequential_sites_and_200_nested_try_tower_scaling() {
    let build_distinct_bare_site = |site_k: u32| -> Vec<SNode> {
        let off = site_k * 200;
        let map_name = |nm: &str| -> String {
            if nm == "src" {
                format!("src_{site_k}")
            } else {
                format!("{nm}_{site_k}")
            }
        };
        let remap_expr = |e: &mut Expr| {
            let mut estack = vec![e];
            while let Some(cur) = estack.pop() {
                match cur {
                    Expr::Temp { value, name } => {
                        *value = ValueId::new(value.index() as u32 + off);
                        *name = map_name(name);
                    }
                    Expr::Ident(id) if id == "src" => {
                        *id = map_name(id);
                    }
                    Expr::PropName { object, .. }
                    | Expr::Unary {
                        operand: object, ..
                    }
                    | Expr::Iter { obj: object, .. }
                    | Expr::GeneratorDriver { genobj: object, .. }
                    | Expr::Yield { value: object }
                    | Expr::YieldStar { value: object }
                    | Expr::Await { value: object, .. } => estack.push(object),
                    Expr::Compare { left, right, .. } | Expr::Logical { left, right, .. } => {
                        estack.push(right);
                        estack.push(left);
                    }
                    Expr::Call {
                        callee, this, args, ..
                    } => {
                        for a in args {
                            estack.push(a);
                        }
                        if let Some(t) = this {
                            estack.push(t);
                        }
                        estack.push(callee);
                    }
                    _ => {}
                }
            }
        };

        let mut site = ys_sync_shape();
        let mut stack: Vec<&mut [SNode]> = vec![&mut site];
        while let Some(slice) = stack.pop() {
            let Some((first, rest)) = slice.split_first_mut() else {
                continue;
            };
            if !rest.is_empty() {
                stack.push(rest);
            }
            match first {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
                                *name = map_name(name);
                                *value_id = ValueId::new(value_id.index() as u32 + off);
                            }
                            Leaf::Raw(Stmt::Declare {
                                name,
                                value,
                                value_id,
                                ..
                            }) => {
                                *name = map_name(name);
                                *value_id = ValueId::new(value_id.index() as u32 + off);
                                remap_expr(value);
                            }
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                                *target = map_name(target);
                                remap_expr(value);
                            }
                            Leaf::Raw(Stmt::Expr(e) | Stmt::Return(Some(e)) | Stmt::Throw(e)) => {
                                remap_expr(e);
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    remap_expr(cond);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        remap_expr(c);
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try { body, catches, .. } => {
                    for c in catches.iter_mut().rev() {
                        stack.push(&mut c.body);
                    }
                    stack.push(body);
                }
                _ => {}
            }
        }
        site
    };

    let mut nodes: Vec<SNode> = Vec::new();
    for k in 0..32u32 {
        nodes.extend(build_distinct_bare_site(k));
    }
    // Add two adjacent 200-deep nested non-matching `Try` towers (`prev_frag_idx` exists!).
    for t_idx in 0..2u32 {
        let mut tower = vec![SNode::While {
            label: None,
            cond: None,
            body: vec![
                run(vec![expr_stmt(call0(ident("nonCoroWork")))]),
                SNode::Break { label: None },
            ],
        }];
        for depth in 0..200u32 {
            tower = vec![SNode::Try {
                body: tower,
                catches: vec![catch(
                    &format!("ec_{t_idx}_{depth}"),
                    vec![run(vec![
                        Leaf::Raw(Stmt::CatchBind {
                            name: format!("ec_{t_idx}_{depth}"),
                        }),
                        expr_stmt(call1(
                            ident("onTowerErr"),
                            tm(&format!("ec_{t_idx}_{depth}"), 90_000 + t_idx * 300 + depth),
                        )),
                    ])],
                )],
                note: None,
                finally: None,
            }];
        }
        nodes.extend(tower);
    }

    let mut stats = FoldStats::default();
    yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
    assert_eq!(
        (stats.yield_star_sites, stats.yield_star_bound),
        (32, 32),
        "32 sequential yield* sites + 200-deep non-matching Try towers must fold in linear time"
    );
}

#[test]
fn async_generator_entry_suspend_yield_star_and_ordinary_yield_provenance() {
    use crate::LineColIndex;
    use crate::anchor::{
        BlockProvenance, ExprProvKind, FuncProvenance, TrackedOrigin, anchors_for_inst,
        finalize_anchors,
    };
    use crate::emit::{EmitOptions, Emitter};
    use erek_ir::function::{Block, FunctionData};
    use erek_ir::id::{BlockId, FuncId, InstId};
    use erek_ir::module::{ClassData, ClassRole, Module};

    // Build an `AsyncGenerator` body containing:
    // 1. Entry `SuspendGenerator(undefined)` (`InstId(0)`, elided by `async_generator_machine_fold` -> `agen_entry == 1`)
    // 2. Async `yield* src` delegation (`GetAsyncIterator` = `InstId(1)` on `vit0` `ValueId(200)`,
    //    3 internal `Yield`s in `ys_async_tail` = `InstId(2..=4)`)
    // 3. Surviving ordinary `yield vval` (`InstId(5)`)
    let mut async_ys = ys_async_shape();
    // Append a surviving ordinary `yield vval` inside `done` normal continuation (`then` of `body[3]`)!
    if let SNode::While { body, .. } = ys_while(&mut async_ys)
        && let SNode::If { then: cont_arm, .. } = &mut body[3]
        && let SNode::If { then: done_arm, .. } = &mut cont_arm[1]
        && let SNode::If { then: normal, .. } = &mut done_arm[0]
    {
        normal[0] = run(vec![
            decl("vval", 150, prop(tm("vres1", 142), "value")),
            expr_stmt(Expr::Yield {
                value: bx(tm("vval", 150)),
            }),
        ]);
    }

    let mut nodes = vec![run(vec![
        decl(
            "vg0",
            202,
            Expr::CreateGenerator {
                func: bx(ident("agenFn")),
            },
        ),
        expr_stmt(Expr::Yield { value: bx(undef()) }),
        expr_stmt(Expr::GeneratorDriver {
            resume: true,
            genobj: bx(tm("vg0", 202)),
        }),
        expr_stmt(Expr::GeneratorDriver {
            resume: false,
            genobj: bx(tm("vg0", 202)),
        }),
    ])];
    nodes.extend(async_ys);

    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    crate::folds::async_generator_machine_fold(
        &mut nodes,
        FunctionKind::AsyncGenerator,
        &mut stats,
    );
    assert_eq!(
        stats.agen_entry, 1,
        "AsyncGenerator entry suspend must be elided (agen_entry == 1)"
    );
    crate::folds::yield_star_fold_with_meta(
        &mut nodes,
        FunctionKind::AsyncGenerator,
        &mut stats,
        &mut meta,
    );
    assert_eq!(stats.yield_star_sites, 1);
    crate::folds::fold_with_params_and_meta(&mut nodes, &[], &mut stats, &mut meta);

    let mut m = Module::new();
    let sym_cls = m.sym.intern("Lagen;");
    let mut cls = ClassData::new(sym_cls, sym_cls);
    cls.role = ClassRole::ModuleRecord;
    m.classes.push(cls);
    let fid = FuncId::new(0);
    let sym_fn = m.sym.intern("agenFn");
    let mut fd = FunctionData::new(
        erek_ir::id::ClassId::new(0),
        sym_fn,
        FunctionKind::AsyncGenerator,
    );
    let bid = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let inst_entry_suspend = InstId::new(0);
    let inst_get_async_iter = InstId::new(1);
    let inst_internal_ys_yield_1 = InstId::new(2);
    let inst_internal_ys_yield_2 = InstId::new(3);
    let inst_internal_ys_yield_3 = InstId::new(4);
    let inst_ordinary_yield = InstId::new(5);

    let mut prov = FuncProvenance::new(fid);
    prov.iter_insts.push(inst_get_async_iter);
    // `ys_setup_init(true)` declares `vit0` (`ValueId(200)`) as `GetAsyncIterator(src)`.
    prov.val_origins
        .insert(ValueId::new(200), TrackedOrigin::exact(inst_get_async_iter));
    let mut bp = BlockProvenance::default();
    for iid in [
        inst_entry_suspend,
        inst_internal_ys_yield_1,
        inst_internal_ys_yield_2,
        inst_internal_ys_yield_3,
        inst_ordinary_yield,
    ] {
        bp.exprs
            .push((ExprProvKind::Yield, Some(TrackedOrigin::exact(iid))));
    }
    prov.per_block.insert(bid, bp);
    prov.set_linearized_order(vec![bid], &stats);
    prov.set_coro_fold_meta(&meta);

    let opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let mut emitter = Emitter::new_internal(&m, None, &opts, erek_ir::Dialect::DynamicEcma);
    emitter.current_kind = FunctionKind::AsyncGenerator;
    emitter.anchor_cursors.push(prov.cursor());
    let mut emitted_text = String::new();
    emitter.emit_nodes(&nodes, 1, &mut emitted_text);
    emitter.anchor_cursors.pop();

    let anchors =
        finalize_anchors(emitted_text.len(), true, None, emitter.anchors).expect("valid anchors");
    let lc = LineColIndex::new(&emitted_text);

    assert_eq!(
        anchors_for_inst(&anchors, inst_entry_suspend).count(),
        0,
        "elided AsyncGenerator entry suspend InstId(0) must be drained, not attached to surviving yields:\n{emitted_text}\nanchors={anchors:#?}"
    );

    let ys_anchors: Vec<_> = anchors_for_inst(&anchors, inst_get_async_iter).collect();
    assert!(
        !ys_anchors.is_empty(),
        "GetAsyncIterator InstId(1) must anchor `yield* src`:\n{emitted_text}\nanchors={anchors:#?}"
    );
    let ys_slice =
        &emitted_text[ys_anchors[0].text_span.start as usize..ys_anchors[0].text_span.end as usize];
    assert!(
        ys_slice.contains("yield* src"),
        "expected `yield* src` in slice `{ys_slice}`"
    );

    let ord_yield_anchors: Vec<_> = anchors_for_inst(&anchors, inst_ordinary_yield).collect();
    assert!(
        !ord_yield_anchors.is_empty(),
        "surviving ordinary `yield` in AsyncGenerator must resolve to InstId(4), not shifted by unpopped agen_entry:\n{emitted_text}\nanchors={anchors:#?}"
    );
    let ord_slice = &emitted_text[ord_yield_anchors[0].text_span.start as usize
        ..ord_yield_anchors[0].text_span.end as usize];
    assert!(
        ord_slice.starts_with("yield "),
        "expected ordinary `yield ...` in slice `{ord_slice}`"
    );
    let ys_line = lc
        .byte_offset_to_line_col(&emitted_text, ys_anchors[0].text_span.start)
        .line;
    let ord_line = lc
        .byte_offset_to_line_col(&emitted_text, ord_yield_anchors[0].text_span.start)
        .line;
    assert!(
        ord_line > ys_line,
        "ordinary `yield` line ({ord_line}) must follow `yield*` line ({ys_line}) in:\n{emitted_text}"
    );
}

#[test]
fn outer_loop_arms_reject_impure_standalone_exceptional_phi_runs() {
    let impure_exc_run = || run(vec![exc_assign("v_exc_bad", call0(ident("evilCall")))]);

    // 1. Impure standalone exceptional `PhiAssign` run prepended to `throw_arm` MUST reject (#147).
    let mut bad_throw_arm = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_throw_arm)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If {
            otherwise: throw_arm,
            ..
        } = &mut then[0]
    {
        throw_arm.insert(0, impure_exc_run());
    }
    let mut stats_throw = FoldStats::default();
    yield_star_fold(
        &mut bad_throw_arm,
        FunctionKind::Generator,
        &mut stats_throw,
    );
    assert_eq!(
        stats_throw.yield_star_sites, 0,
        "impure standalone exceptional PhiAssign run in throw_arm must be rejected by outer loop matcher (#147)"
    );

    // 2. Impure standalone exceptional `PhiAssign` run prepended to `ret_arm` MUST reject (#147).
    let mut bad_ret_arm = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_ret_arm)
        && let SNode::If { then, .. } = &mut body[1]
        && let SNode::If { then: ret_arm, .. } = &mut then[0]
    {
        ret_arm.insert(0, impure_exc_run());
    }
    let mut stats_ret = FoldStats::default();
    yield_star_fold(&mut bad_ret_arm, FunctionKind::Generator, &mut stats_ret);
    assert_eq!(
        stats_ret.yield_star_sites, 0,
        "impure standalone exceptional PhiAssign run in ret_arm must be rejected by outer loop matcher (#147)"
    );

    // 3. Impure standalone exceptional `PhiAssign` run prepended to `next_arm` MUST reject (#147).
    let mut bad_next_arm = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut bad_next_arm)
        && let SNode::If {
            otherwise: next_arm,
            ..
        } = &mut body[1]
    {
        next_arm.insert(0, impure_exc_run());
    }
    let mut stats_next = FoldStats::default();
    yield_star_fold(&mut bad_next_arm, FunctionKind::Generator, &mut stats_next);
    assert_eq!(
        stats_next.yield_star_sites, 0,
        "impure standalone exceptional PhiAssign run in next_arm must be rejected by outer loop matcher (#147)"
    );
}

#[test]
fn single_genobj_sweep_preserves_consumed_consts_and_genobj_aliases_used_in_pending_cleanups() {
    // Build a single-`genobj` function (`vg0 = CreateGenerator(g)`) with:
    // - `vg_alias = vg0` (alias of `genobj`),
    // - `c_two = 2.0` (a `consumed_consts` literal passed into `init`'s `vrt = c_two`),
    // - a trailing `.return()` cleanup `<C>` referencing BOTH `c_two` and `vg_alias` so
    //   `yield_star_fold_with_meta` stashes `<C>` into `meta.pending_ys_cleanups` (#147).
    let cleanup_stmt = || {
        run(vec![expr_stmt(Expr::Call {
            callee: bx(ident("cleanupObserve")),
            this: None,
            args: vec![tm("c_two", 204), tm("vg_alias", 203)],
            kind: CallKind::Dynamic,
        })])
    };

    let mut site = ys_sync_shape();
    // Use `tm("c_two", 204)` for `vrt` in `init` so `ValueId(204)` enters `consumed_consts`,
    // and `tm("vg_alias", 203)` for `vg` so `vg_alias` is an alias of `genobj`.
    if let SNode::Stmts(init_ls) = &mut site[1] {
        init_ls[0] = phi_assign("vrt", tm("c_two", 204));
        init_ls[4] = phi_assign("vg", tm("vg_alias", 203));
    }
    // Switch `While` + exit dispatch to the in-loop exit shape with `ret_cleanup = [cleanup_stmt()]`.
    if let SNode::While { body, .. } = ys_while(&mut site) {
        if let SNode::If { then, .. } = &mut body[1]
            && let SNode::If { then: ret_arm, .. } = &mut then[0]
        {
            *ret_arm = vec![
                run(vec![
                    decl("vt", 120, boolean(true)),
                    decl("vret", 121, prop(tm("vit", 102), "return")),
                ]),
                if_node(
                    isfalse(cmp(CmpOp::Eq, tm("vret", 121), undef())),
                    vec![run(vec![
                        phi_assign("vexit", tm("vt", 120)),
                        phi_assign("vm1", tm("vnext", 201)),
                    ])],
                    vec![
                        cleanup_stmt(),
                        run(vec![Leaf::Raw(Stmt::Return(Some(tm("vrv", 101))))]),
                    ],
                ),
            ];
        }
        let rest = body.split_off(4);
        if let SNode::If {
            then, otherwise, ..
        } = &mut body[3]
        {
            *then = vec![
                if_node(
                    isfalse(tm("vexit", 110)),
                    vec![run(vec![
                        decl("vval", 150, prop(tm("vres", 112), "value")),
                        expr_stmt(tm("vval", 150)),
                    ])],
                    vec![
                        run(vec![decl("vv2", 151, prop(tm("vres", 112), "value"))]),
                        cleanup_stmt(),
                        run(vec![Leaf::Raw(Stmt::Return(Some(tm("vv2", 151))))]),
                    ],
                ),
                SNode::Break { label: None },
            ];
            *otherwise = rest;
        }
    }
    site.truncate(3); // remove post-loop exit dispatch (`in_loop_exit == true`)

    let mut nodes = vec![run(vec![
        decl(
            "vg0",
            202,
            Expr::CreateGenerator {
                func: bx(ident("g")),
            },
        ),
        decl("vg_alias", 203, tm("vg0", 202)),
        decl("c_two", 204, num(2.0)),
    ])];
    nodes.extend(site);

    let mut stats = FoldStats::default();
    let mut meta = CoroFoldMeta::default();
    yield_star_fold_with_meta(&mut nodes, FunctionKind::Generator, &mut stats, &mut meta);

    assert_eq!(stats.yield_star_sites, 1, "expected yield* site to fold");
    assert!(
        !meta.pending_ys_cleanups.is_empty(),
        "expected trailing return cleanup to be stashed in meta.pending_ys_cleanups"
    );

    let mut surviving_decls = BTreeSet::new();
    walk_leaves(&nodes, &mut |l| {
        if let Leaf::Raw(Stmt::Declare { value_id, .. }) = l {
            surviving_decls.insert(*value_id);
        }
    });
    assert!(
        surviving_decls.contains(&ValueId::new(204)),
        "consumed_consts Declare `c_two` referenced in pending_ys_cleanups must NOT be swept: {nodes:#?}"
    );
    assert!(
        surviving_decls.contains(&ValueId::new(202))
            && surviving_decls.contains(&ValueId::new(203)),
        "genobj `vg0` and alias `vg_alias` referenced in pending_ys_cleanups must NOT be swept: {nodes:#?}"
    );

    // Control-header liveness (#147): even when a stashed `pending_ys_cleanups` entry
    // references `genobj` (`tm("vg0", 202)`) ONLY inside `SNode::If { cond, .. }`
    // (zero leaf occurrences), `ys_sweep_dead_genobj_and_consts` MUST still preserve `vg0`!
    let header_only_cleanup = || {
        if_node(
            tm("vg0", 202),
            vec![run(vec![expr_stmt(call0(ident("onLiveGenObj")))])],
            vec![],
        )
    };
    let mut site2 = ys_sync_shape();
    if let SNode::While { body, .. } = ys_while(&mut site2) {
        if let SNode::If { then, .. } = &mut body[1]
            && let SNode::If { then: ret_arm, .. } = &mut then[0]
        {
            *ret_arm = vec![
                run(vec![
                    decl("vt", 120, boolean(true)),
                    decl("vret", 121, prop(tm("vit", 102), "return")),
                ]),
                if_node(
                    isfalse(cmp(CmpOp::Eq, tm("vret", 121), undef())),
                    vec![run(vec![
                        phi_assign("vexit", tm("vt", 120)),
                        phi_assign("vm1", tm("vnext", 201)),
                    ])],
                    vec![
                        header_only_cleanup(),
                        run(vec![Leaf::Raw(Stmt::Return(Some(tm("vrv", 101))))]),
                    ],
                ),
            ];
        }
        let rest = body.split_off(4);
        if let SNode::If {
            then, otherwise, ..
        } = &mut body[3]
        {
            *then = vec![
                if_node(
                    isfalse(tm("vexit", 110)),
                    vec![run(vec![
                        decl("vval", 150, prop(tm("vres", 112), "value")),
                        expr_stmt(tm("vval", 150)),
                    ])],
                    vec![
                        run(vec![decl("vv2", 151, prop(tm("vres", 112), "value"))]),
                        header_only_cleanup(),
                        run(vec![Leaf::Raw(Stmt::Return(Some(tm("vv2", 151))))]),
                    ],
                ),
                SNode::Break { label: None },
            ];
            *otherwise = rest;
        }
    }
    site2.truncate(3);

    let mut nodes2 = vec![run(vec![decl(
        "vg0",
        202,
        Expr::CreateGenerator {
            func: bx(ident("g")),
        },
    )])];
    nodes2.extend(site2);

    let mut stats2 = FoldStats::default();
    let mut meta2 = CoroFoldMeta::default();
    yield_star_fold_with_meta(
        &mut nodes2,
        FunctionKind::Generator,
        &mut stats2,
        &mut meta2,
    );
    assert_eq!(stats2.yield_star_sites, 1);
    assert!(!meta2.pending_ys_cleanups.is_empty());

    let mut surviving_decls2 = BTreeSet::new();
    walk_leaves(&nodes2, &mut |l| {
        if let Leaf::Raw(Stmt::Declare { value_id, .. }) = l {
            surviving_decls2.insert(*value_id);
        }
    });
    assert!(
        surviving_decls2.contains(&ValueId::new(202)),
        "genobj `vg0` referenced solely in `If.cond` of pending_ys_cleanups must NOT be swept (#147): {nodes2:#?}"
    );
}

#[test]
fn throw_close_rejects_explicit_dot_call_and_mismatched_return_receiver() {
    let build_with_close_call = |use_ret_temp: bool, close_call: Expr| -> FoldStats {
        let mut nodes = ys_sync_shape();
        if let SNode::While { body, .. } = ys_while(&mut nodes)
            && let SNode::If { then, .. } = &mut body[1]
            && let SNode::If {
                otherwise: throw_arm,
                ..
            } = &mut then[0]
        {
            let close_stmts = if use_ret_temp {
                vec![
                    run(vec![decl("vret_cl", 345, prop(tm("vit", 102), "return"))]),
                    if_node(
                        cmp(CmpOp::NotEq, tm("vret_cl", 345), undef()),
                        vec![run(vec![
                            decl("v48", 348, close_call),
                            Leaf::Raw(Stmt::ThrowIfNotObject {
                                value: tm("v48", 348),
                                loc: None,
                            }),
                        ])],
                        vec![],
                    ),
                ]
            } else {
                vec![run(vec![
                    decl("v48", 348, close_call),
                    Leaf::Raw(Stmt::ThrowIfNotObject {
                        value: tm("v48", 348),
                        loc: None,
                    }),
                ])]
            };
            let mut else_body = close_stmts;
            else_body.push(run(vec![elided("ThrowNotExists")]));
            throw_arm[2] = if_node(
                istrue(tm("vflag", 104)),
                vec![run(vec![elided("ThrowNotExists")])],
                else_body,
            );
        }
        let mut stats = FoldStats::default();
        yield_star_fold(&mut nodes, FunctionKind::Generator, &mut stats);
        stats
    };

    // Positive controls: receiver-bound `vret_cl` call and `vit.return()` (with `this: None`
    // or `this: Some(vit)`) fold cleanly.
    assert_eq!(
        build_with_close_call(
            true,
            Expr::Call {
                callee: bx(tm("vret_cl", 345)),
                this: Some(bx(tm("vit", 102))),
                args: vec![],
                kind: CallKind::Dynamic,
            },
        )
        .yield_star_sites,
        1
    );
    for valid_this in [None, Some(bx(tm("vit", 102)))] {
        assert_eq!(
            build_with_close_call(
                false,
                Expr::Call {
                    callee: bx(prop(tm("vit", 102), "return")),
                    this: valid_this,
                    args: vec![],
                    kind: CallKind::Dynamic,
                },
            )
            .yield_star_sites,
            1
        );
    }

    // Negative 1: Explicit `.call` property lookups (`PropName("call")` and `PropDyn("call")`)
    // on `vret_cl` MUST NOT fold!
    for bad_dot_call in [
        Expr::Call {
            callee: bx(prop(tm("vret_cl", 345), "call")),
            this: Some(bx(tm("vret_cl", 345))),
            args: vec![tm("vit", 102)],
            kind: CallKind::Dynamic,
        },
        Expr::Call {
            callee: bx(Expr::PropDyn {
                object: bx(tm("vret_cl", 345)),
                key: bx(strlit("call")),
            }),
            this: Some(bx(tm("vret_cl", 345))),
            args: vec![tm("vit", 102)],
            kind: CallKind::Dynamic,
        },
    ] {
        assert_eq!(
            build_with_close_call(true, bad_dot_call.clone()).yield_star_sites,
            0,
            "explicit `.call` property lookup in yield* IteratorClose must not fold: {bad_dot_call:?}"
        );
    }

    // Negative 2: `vit.return()` with mismatched `this` receiver MUST NOT fold!
    let mismatched_this_stats = build_with_close_call(
        false,
        Expr::Call {
            callee: bx(prop(tm("vit", 102), "return")),
            this: Some(bx(ident("other_recv"))),
            args: vec![],
            kind: CallKind::Dynamic,
        },
    );
    assert_eq!(
        mismatched_this_stats.yield_star_sites, 0,
        "`vit.return` called with mismatched `this` receiver must not fold"
    );
}
