//! Iterator loops (`for..of`, `for await..of`, `for..in`) and dead loop-exit throw sweep.

use super::*;

// ── d-P17 (N70 residual 2): dead loop-exit dispatch throw sweep ────
//
// The async machine fold's break-routed dispatch (N70: a loop-internal
// await whose `mode == THROW` arm exits the loop) leaves the after-loop
// `throw <resume temp>` block in place — d-P16 kept it conservatively.
// Post-fold it is dead: the folded `await` rejects inline, so the break
// that routed to the exit block is gone. This pass removes the residue,
// but only under a whole-node unreachability proof; any doubt keeps it.

/// Termination/divergence facts for the unreachability proof.
pub(in crate::folds) use super::for_await::*;

pub(in crate::folds) struct SeqFlow {
    /// A statically LIVE unlabeled `break` exists (one that would exit
    /// the loop whose body is being analyzed — nested loops'/switches'
    /// breaks are inner-scoped and never reported).
    pub(in crate::folds) live_break: bool,
    /// Control can never pass the end of the sequence.
    pub(in crate::folds) diverges: bool,
}

pub(in crate::folds) const FLOW_FALLTHROUGH: SeqFlow = SeqFlow {
    live_break: false,
    diverges: false,
};

/// Sequence flow: nodes after a diverging node are statically dead —
/// their breaks do not count as live.
pub(in crate::folds) fn seq_flow(nodes: &[SNode]) -> SeqFlow {
    run_flow_steps(FlowStep::Seq {
        slice: nodes,
        idx: 0,
        acc: FLOW_FALLTHROUGH,
        awaiting_child: false,
    })
}

#[cfg(test)]
pub(in crate::folds) fn node_flow(n: &SNode) -> SeqFlow {
    run_flow_steps(FlowStep::Node(n))
}

enum FlowStep<'a> {
    Seq {
        slice: &'a [SNode],
        idx: usize,
        acc: SeqFlow,
        awaiting_child: bool,
    },
    Node(&'a SNode),
    FinishIf {
        non_empty: bool,
    },
    FinishLabeled {
        can_break_out: bool,
    },
    FinishInfiniteWhile,
    FinishTry {
        count: usize,
    },
}

/// Whether `nodes` contains a `Break { label: Some(target) }` not shadowed by
/// an inner construct carrying the same `target` label.
fn slice_breaks_to_label(nodes: &[SNode], target: &str) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Break { label: Some(l) } if l == target => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Labeled { label, body } => {
                    if label != target {
                        stack.push(body);
                    }
                }
                SNode::While { label, body, .. } | SNode::DoWhile { label, body, .. } => {
                    if label.as_deref() != Some(target) {
                        stack.push(body);
                    }
                }
                SNode::Block(body) | SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => {
                    stack.push(body);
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
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn run_flow_steps(initial: FlowStep<'_>) -> SeqFlow {
    let mut steps: Vec<FlowStep<'_>> = vec![initial];
    let mut vals: Vec<SeqFlow> = Vec::new();
    while let Some(step) = steps.pop() {
        match step {
            FlowStep::Seq {
                slice,
                idx,
                mut acc,
                awaiting_child,
            } => {
                if awaiting_child {
                    let f = vals.pop().unwrap_or(FLOW_FALLTHROUGH);
                    acc.live_break |= f.live_break;
                    acc.diverges = f.diverges;
                }
                if acc.diverges || idx >= slice.len() {
                    vals.push(acc);
                } else {
                    steps.push(FlowStep::Seq {
                        slice,
                        idx: idx + 1,
                        acc,
                        awaiting_child: true,
                    });
                    steps.push(FlowStep::Node(&slice[idx]));
                }
            }
            FlowStep::Node(n) => match n {
                SNode::Stmts(run) => vals.push(SeqFlow {
                    live_break: false,
                    diverges: run
                        .iter()
                        .any(|l| matches!(l, Leaf::Raw(Stmt::Throw(_) | Stmt::Return(_))))
                        || (!run.is_empty()
                            && run
                                .iter()
                                .all(|l| matches!(l, Leaf::Raw(Stmt::Unreachable)))),
                }),
                SNode::Break { label: None } => vals.push(SeqFlow {
                    live_break: true,
                    diverges: true,
                }),
                SNode::Break { label: Some(_) } => vals.push(SeqFlow {
                    live_break: false,
                    diverges: true,
                }),
                SNode::Continue { .. } => vals.push(SeqFlow {
                    live_break: false,
                    diverges: true,
                }),
                SNode::Honest(_) => vals.push(FLOW_FALLTHROUGH),
                SNode::If {
                    then, otherwise, ..
                } => {
                    steps.push(FlowStep::FinishIf {
                        non_empty: !then.is_empty() && !otherwise.is_empty(),
                    });
                    steps.push(FlowStep::Seq {
                        slice: otherwise,
                        idx: 0,
                        acc: FLOW_FALLTHROUGH,
                        awaiting_child: false,
                    });
                    steps.push(FlowStep::Seq {
                        slice: then,
                        idx: 0,
                        acc: FLOW_FALLTHROUGH,
                        awaiting_child: false,
                    });
                }
                SNode::While {
                    cond: None, body, ..
                } => {
                    steps.push(FlowStep::FinishInfiniteWhile);
                    steps.push(FlowStep::Seq {
                        slice: body,
                        idx: 0,
                        acc: FLOW_FALLTHROUGH,
                        awaiting_child: false,
                    });
                }
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Switch { .. } => vals.push(FLOW_FALLTHROUGH),
                SNode::Labeled { label, body } => {
                    steps.push(FlowStep::FinishLabeled {
                        can_break_out: slice_breaks_to_label(body, label),
                    });
                    steps.push(FlowStep::Seq {
                        slice: body,
                        idx: 0,
                        acc: FLOW_FALLTHROUGH,
                        awaiting_child: false,
                    });
                }
                SNode::Block(body) => steps.push(FlowStep::Seq {
                    slice: body,
                    idx: 0,
                    acc: FLOW_FALLTHROUGH,
                    awaiting_child: false,
                }),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let count = 1 + catches.len() + usize::from(finally.is_some());
                    steps.push(FlowStep::FinishTry { count });
                    if let Some(f) = finally {
                        steps.push(FlowStep::Seq {
                            slice: f,
                            idx: 0,
                            acc: FLOW_FALLTHROUGH,
                            awaiting_child: false,
                        });
                    }
                    for c in catches.iter().rev() {
                        steps.push(FlowStep::Seq {
                            slice: &c.body,
                            idx: 0,
                            acc: FLOW_FALLTHROUGH,
                            awaiting_child: false,
                        });
                    }
                    steps.push(FlowStep::Seq {
                        slice: body,
                        idx: 0,
                        acc: FLOW_FALLTHROUGH,
                        awaiting_child: false,
                    });
                }
            },
            FlowStep::FinishIf { non_empty } => {
                let o = vals.pop().unwrap_or(FLOW_FALLTHROUGH);
                let t = vals.pop().unwrap_or(FLOW_FALLTHROUGH);
                vals.push(SeqFlow {
                    live_break: t.live_break || o.live_break,
                    diverges: non_empty && t.diverges && o.diverges,
                });
            }
            FlowStep::FinishLabeled { can_break_out } => {
                let mut b = vals.pop().unwrap_or(FLOW_FALLTHROUGH);
                if can_break_out {
                    b.diverges = false;
                }
                vals.push(b);
            }
            FlowStep::FinishInfiniteWhile => {
                let b = vals.pop().unwrap_or(FLOW_FALLTHROUGH);
                vals.push(SeqFlow {
                    live_break: false,
                    diverges: !b.live_break,
                });
            }
            FlowStep::FinishTry { count } => {
                let start = vals.len().saturating_sub(count);
                let live = vals.drain(start..).any(|f| f.live_break);
                vals.push(SeqFlow {
                    live_break: live,
                    diverges: false,
                });
            }
        }
    }
    vals.pop().unwrap_or(FLOW_FALLTHROUGH)
}

/// Any FREE labeled break/continue anywhere in the subtree (one whose target
/// label is not bound within `nodes` itself) → the caller bails (an escaping
/// labeled jump could target a label between the loop and the residue).
pub(in crate::folds) fn subtree_has_labeled_jump(nodes: &[SNode]) -> bool {
    enum JumpScan<'a> {
        Seq(&'a [SNode]),
        PopLabel,
    }
    let mut stack: Vec<JumpScan<'_>> = vec![JumpScan::Seq(nodes)];
    let mut bound: Vec<&str> = Vec::new();
    while let Some(item) = stack.pop() {
        let JumpScan::Seq(seq) = item else {
            bound.pop();
            continue;
        };
        if let Some((n, rest)) = seq.split_first() {
            if !rest.is_empty() {
                stack.push(JumpScan::Seq(rest));
            }
            match n {
                SNode::Break { label: Some(l) } | SNode::Continue { label: Some(l) } => {
                    if !bound.contains(&l.as_str()) {
                        return true;
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(JumpScan::Seq(otherwise));
                    stack.push(JumpScan::Seq(then));
                }
                SNode::Labeled { label, body } => {
                    bound.push(label.as_str());
                    stack.push(JumpScan::PopLabel);
                    stack.push(JumpScan::Seq(body));
                }
                SNode::While { label, body, .. } | SNode::DoWhile { label, body, .. } => {
                    if let Some(lbl) = label.as_deref() {
                        bound.push(lbl);
                        stack.push(JumpScan::PopLabel);
                    }
                    stack.push(JumpScan::Seq(body));
                }
                SNode::Block(body) | SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => {
                    stack.push(JumpScan::Seq(body));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(JumpScan::Seq(f));
                    }
                    for c in catches.iter().rev() {
                        stack.push(JumpScan::Seq(&c.body));
                    }
                    stack.push(JumpScan::Seq(body));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(JumpScan::Seq(&c.body));
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { label: None }
                | SNode::Continue { label: None }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// Sweep the dead loop-exit dispatch throws. A trailing `throw <t>`
/// run (optionally followed by the `Unreachable` marker) after a
/// `while (true)` loop is removed iff ALL of:
///
/// 1. **Residue shape**: the next significant sibling (skipping
///    honesty comments and empty statement runs) is a single run of
///    exactly `throw <t>` (+ `Unreachable`), where `t` is a temp the
///    loop's own header declares as an uncaught `await` (the folded
///    dispatch's resumption temp — this scopes the sweep to the N70
///    residue; arbitrary dead code is not touched).
/// 2. **No normal exit**: the loop is an unlabeled `while (true)` (no
///    condition — it cannot fall through; no label — a labeled break
///    from inside would land on the residue).
/// 3. **No live exit break (preds)**: every unlabeled `break` in the
///    loop body is statically dead (a diverging statement precedes it
///    in its sequence), and no labeled `break`/`continue` appears
///    anywhere in the subtree.
/// 4. **Exceptional edges**: an exception raised inside the loop
///    propagates to the nearest enclosing CATCH — never to a plain
///    sibling statement — so the residue (a fall-through sibling in
///    the same node sequence, not a handler) is unreachable from the
///    loop's exceptional exits. The region tree is already reflected
///    in the sibling structure this pass runs on (it runs after
///    rethrow-try dissolution in [`fold_seq`]).
///
/// The removed run is replaced by an honesty comment.
pub(in crate::folds) fn sweep_dead_loop_exit_throws(nodes: &mut [SNode], stats: &mut FoldStats) {
    let mut i = 0;
    while i < nodes.len() {
        let fire = match &nodes[i] {
            SNode::While {
                label: None,
                cond: None,
                body,
            } => residue_match(nodes, i, body),
            _ => None,
        };
        let Some(j) = fire else {
            i += 1;
            continue;
        };
        stats.dead_exit_throw += 1;
        nodes[j] = SNode::Honest(
            "dead loop-exit dispatch residue elided (provably unreachable: unlabeled `while (true)` with no live exit break — the folded await rejects inline; N70 residual)"
                .to_string(),
        );
        i += 1;
    }
}

/// The residue check for one candidate loop at `nodes[i]`: the index
/// of the removable throw run when every proof obligation holds.
pub(in crate::folds) fn residue_match(nodes: &[SNode], i: usize, body: &[SNode]) -> Option<usize> {
    // Obligation 1a: the loop header's own (direct) statement runs
    // declare an uncaught `await` temp — the folded dispatch's
    // resumption temp.
    let mut header_awaits: BTreeSet<ValueId> = BTreeSet::new();
    for n in body {
        let SNode::Stmts(run) = n else { break };
        for l in run {
            if let Leaf::Raw(Stmt::Declare {
                value: Expr::Await { uncaught: true, .. },
                value_id,
                ..
            }) = l
            {
                header_awaits.insert(*value_id);
            }
        }
    }
    if header_awaits.is_empty() {
        return None;
    }
    // Obligation 1b: the next significant sibling is exactly the throw
    // residue run.
    let mut j = i + 1;
    while j < nodes.len() {
        match &nodes[j] {
            SNode::Honest(_) => j += 1,
            SNode::Stmts(run) if run.is_empty() => j += 1,
            _ => break,
        }
    }
    let SNode::Stmts(run) = nodes.get(j)? else {
        return None;
    };
    let thrown = match run.as_slice() {
        [Leaf::Raw(Stmt::Throw(e))] | [Leaf::Raw(Stmt::Throw(e)), Leaf::Raw(Stmt::Unreachable)] => {
            temp_value(e)?
        }
        _ => return None,
    };
    if !header_awaits.contains(&thrown) {
        return None;
    }
    // Obligations 2–3 (the loop shape is checked by the caller): no
    // labeled jumps anywhere, no live unlabeled exit break.
    if subtree_has_labeled_jump(body) || seq_flow(body).live_break {
        return None;
    }
    Some(j)
}

// ── Folds 3+4: iterator loops ────────────────────────────────────────

/// What the for-of/for-in matcher extracts from a candidate site.
pub(in crate::folds) struct LoopFold {
    pub(in crate::folds) is_await: bool,
    pub(in crate::folds) is_in: bool,
    /// The iterated object.
    pub(in crate::folds) iter: Expr,
    /// SSA `ValueId` of the matched `GetIterator`/`GetAsyncIterator` declaration (#147).
    pub(in crate::folds) iter_val: Option<ValueId>,
    /// Trailing leaves of the merged pre-loop run to consume.
    pub(in crate::folds) pre_cut: usize,
    /// The header phi names (plumbing).
    pub(in crate::folds) phi_names: Vec<String>,
    /// The `res = next()` temp (for-of only).
    pub(in crate::folds) res_name: Option<String>,
    /// The `done` temp (for-of only).
    pub(in crate::folds) done_name: Option<String>,
    /// Further internal temps (`it`, `next`, the for-in header phis).
    pub(in crate::folds) extra_internals: Vec<String>,
    /// Loop-internal exact-`false` (`Lit::Bool(false)`) seed names (#147).
    pub(in crate::folds) done_flag_seeds: Vec<String>,
    /// Loop-internal truthiness-derived falsy `done` (`res.done`) seed names (#147).
    pub(in crate::folds) done_falsy_seeds: Vec<String>,
    /// Extra header-phi wiring to hoist ABOVE the folded loop (for-in
    /// only, N74): `let`-less `var` decl + the pre-loop assign of each
    /// loop-invariant pass-through phi, emitted as one `Stmts` node
    /// immediately before the `ForIn`.
    pub(in crate::folds) hoisted: Vec<Leaf>,
}

/// Normalize the two loop-test emission shapes to `(test, body)`:
/// `while (test) { body }` directly, and the sound d-P4 form
/// `while (true) { wiring…; if (test) break; body }` (emitted when the
/// loop header carries statements the condition reads — the clean form
/// would reference them before their declaration). The `break` node is
/// consumed by the normalization.
pub(in crate::folds) fn normalize_loop_test(body: &[SNode]) -> Option<(Expr, Vec<SNode>)> {
    // The header run, then `if (test) break;` (no else), then the rest.
    let [
        SNode::Stmts(_),
        SNode::If {
            cond,
            then,
            otherwise,
        },
        rest @ ..,
    ] = body
    else {
        return None;
    };
    if !matches!(then.as_slice(), [SNode::Break { label: None }]) || !otherwise.is_empty() {
        return None;
    }
    let mut new_body = body.to_vec();
    new_body.remove(1);
    let _ = rest;
    Some((cond.clone(), new_body))
}

fn unlabel_direct_loop_jumps(nodes: &mut [SNode]) {
    for node in nodes.iter_mut() {
        let (SNode::While {
            label: label_opt,
            body,
            ..
        }
        | SNode::DoWhile {
            label: label_opt,
            body,
            ..
        }) = node
        else {
            continue;
        };
        let Some(target_lbl) = label_opt.clone() else {
            continue;
        };
        if !target_lbl.starts_with("L$") {
            continue;
        }
        // Rewrite `continue <target_lbl>` / `break <target_lbl>` that are NOT
        // enclosed in an inner loop or switch to `label: None`.
        let mut saw_rewritten_jump = false;
        let mut stack: Vec<&mut [SNode]> = vec![body.as_mut_slice()];
        while let Some(slice) = stack.pop() {
            let Some((first, rest)) = slice.split_first_mut() else {
                continue;
            };
            if !rest.is_empty() {
                stack.push(rest);
            }
            match first {
                SNode::Break { label } | SNode::Continue { label } => {
                    if label.as_deref() == Some(target_lbl.as_str()) {
                        *label = None;
                        saw_rewritten_jump = true;
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) => stack.push(b),
                SNode::Labeled { label: l, body: b } => {
                    if l != &target_lbl {
                        stack.push(b);
                    }
                }
                SNode::Try {
                    body: tb,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter_mut().rev() {
                        stack.push(&mut c.body);
                    }
                    stack.push(tb);
                }
                SNode::Switch { .. }
                | SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Stmts(_)
                | SNode::Honest(_) => {}
            }
        }
        // If zero references to `target_lbl` remain anywhere in `body`, drop the label.
        let mut still_used = false;
        let mut rstack: Vec<&[SNode]> = vec![body.as_slice()];
        while let Some(slice) = rstack.pop() {
            for n in slice {
                match n {
                    SNode::Break { label: Some(l) } | SNode::Continue { label: Some(l) }
                        if l == &target_lbl =>
                    {
                        still_used = true;
                        break;
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        rstack.push(otherwise);
                        rstack.push(then);
                    }
                    SNode::Block(b)
                    | SNode::ForOf { body: b, .. }
                    | SNode::ForIn { body: b, .. } => rstack.push(b),
                    SNode::Labeled { label: l, body: b } => {
                        if l != &target_lbl {
                            rstack.push(b);
                        }
                    }
                    SNode::While {
                        label: l, body: b, ..
                    }
                    | SNode::DoWhile {
                        label: l, body: b, ..
                    } => {
                        if l.as_deref() != Some(target_lbl.as_str()) {
                            rstack.push(b);
                        }
                    }
                    SNode::Try {
                        body: tb,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(f) = finally {
                            rstack.push(f);
                        }
                        for c in catches.iter().rev() {
                            rstack.push(&c.body);
                        }
                        rstack.push(tb);
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases.iter().rev() {
                            rstack.push(&c.body);
                        }
                    }
                    _ => {}
                }
            }
            if still_used {
                break;
            }
        }
        if saw_rewritten_jump && !still_used {
            *label_opt = None;
        }
    }
}

pub(in crate::folds) fn fold_loops_with_meta(
    nodes: &mut Vec<SNode>,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    unlabel_direct_loop_jumps(nodes);
    let mut i = 0;
    while i < nodes.len() {
        let normalized: Option<(Expr, Vec<SNode>, bool)> = match &nodes[i] {
            SNode::While {
                label: None,
                cond: Some(wcond),
                body,
            } => Some((wcond.clone(), body.clone(), false)),
            SNode::While {
                label: None,
                cond: None,
                body,
            } => normalize_loop_test(body).map(|(c, b)| (c, b, true)),
            _ => None,
        };
        let folded = normalized.and_then(|(test, body, cond_is_break)| {
            let pre = merged_pre_leaves(nodes, i);
            match_for_of_with_polarity(&pre, &test, cond_is_break, &body)
                .or_else(|| match_for_in(&pre, &test, &body))
                .map(|f| (f, body))
        });
        let Some((folded, norm_body)) = folded else {
            if matches!(
                &nodes[i],
                SNode::While {
                    label,
                    cond: None,
                    ..
                } if label.as_deref().is_none_or(|l| l.starts_with("L$"))
            ) {
                if matches!(&nodes[i], SNode::While { label: None, .. })
                    && let Some(plan) = match_for_await_driver(nodes, i)
                {
                    i = apply_for_await_driver_with_meta(nodes, i, plan, stats, meta);
                    continue;
                }
                if let Some(next_i) = try_fold_hermes_for_of(nodes, i, stats, meta) {
                    i = next_i;
                    continue;
                }
            }
            i += 1;
            continue;
        };
        if !matches!(&nodes[i], SNode::While { label: None, .. }) {
            unreachable!()
        }
        // Consumed pre-loop declares (everything in `extra_internals` except
        // hoisted pass-through phis) must not be referenced past the loop.
        let hoisted_names: BTreeSet<&str> = folded
            .hoisted
            .iter()
            .filter_map(|l| match l {
                Leaf::Raw(Stmt::PhiDecl { name, .. }) => Some(name.as_str()),
                _ => None,
            })
            .collect();
        let consumed_set: BTreeSet<String> = folded
            .extra_internals
            .iter()
            .chain(folded.phi_names.iter())
            .chain(folded.res_name.iter())
            .chain(folded.done_name.iter())
            .filter(|n| !hoisted_names.contains(n.as_str()))
            .cloned()
            .collect();
        let consumed_names: Vec<String> = consumed_set.into_iter().collect();
        if !consumed_names.is_empty() && nodes_use_any(&nodes[i + 1..], &consumed_names) {
            i += 1;
            continue;
        }
        let Some((binding, binding_vid, mut new_body)) =
            rebuild_loop_body_with_vid(&norm_body, &folded)
        else {
            i += 1;
            continue;
        };
        if !folded.is_in
            && binding_vid != ValueId::new(u32::MAX)
            && nodes_use_temp(&nodes[i + 1..], binding_vid)
        {
            i += 1;
            continue;
        }
        if folded.is_in {
            stats.for_in += 1;
        } else {
            let iter_aliases =
                collect_pure_iter_aliases(&norm_body, &loop_fold_seed_iters(&folded));
            let done_flags = LoopDoneFlags {
                exact_false: collect_pure_iter_aliases(&norm_body, &folded.done_flag_seeds),
                falsy: collect_pure_iter_aliases(&norm_body[1..], &folded.done_falsy_seeds),
            };
            let for_of_marker = meta.register_for_of_with_flags(
                folded.is_await,
                folded.iter_val,
                iter_aliases,
                done_flags,
            );
            new_body.insert(0, for_of_marker);
            if folded.is_await {
                stats.for_await_of += 1;
            } else {
                stats.for_of += 1;
            }
        }
        // N74: a for-in with extra pass-through header phis re-emits
        // their (loop-invariant) wiring as one `Stmts` node ABOVE the
        // folded loop (LICM — see `match_for_in`).
        let advanced = if folded.is_in && !folded.hoisted.is_empty() {
            let for_in = SNode::ForIn {
                binding,
                obj: folded.iter,
                body: new_body,
            };
            nodes.splice(i..i + 1, [SNode::Stmts(folded.hoisted.clone()), for_in]);
            2
        } else {
            nodes[i] = if folded.is_in {
                SNode::ForIn {
                    binding,
                    obj: folded.iter,
                    body: new_body,
                }
            } else {
                SNode::ForOf {
                    is_await: folded.is_await,
                    binding,
                    iter: folded.iter,
                    body: new_body,
                }
            };
            1
        };
        // Trim the consumed tail of the pre-loop run (this may remove
        // nodes BEFORE i, shifting it left).
        let removed = trim_pre_leaves(nodes, i, folded.pre_cut);
        i = i + advanced - removed;
    }
}

/// N74 residual (test262 `language/statements/labeled/S12.12_A1_T1`):
/// the DEGENERATE for-in. `L: for (k in obj) { body; break L; }` — an
/// unconditional break at the body's tail — compiles (opt-level 0) to
/// a loop head whose ONLY back-edge is unreachable, so the structurer
/// sees an acyclic region and builds no `While` node at all. The
/// iterator machinery is left in straight-line code as siblings:
///
/// ```text
/// … it = GetPropIterator(obj) /* phi-assign ending its Stmts run */
/// var it; /* phi */  const k = NextPropName(it);
/// if (k == undefined) {} else { body }
/// ```
///
/// and the plumbing fallback binds `k` to the OBJECT, not the first
/// key — the body then computes garbage (the labeled row's
/// `result += object[i]` became `0 + object[object]` = NaN and the
/// test's assertion threw). The region provably runs the body AT MOST
/// ONCE, for the FIRST enumerated key (a live back-edge would have
/// produced a `While` — that is exactly why none exists here), so the
/// faithful reconstruction is a for-in whose body breaks at the tail:
/// `for (const k in obj) { body; break; }`.
pub(in crate::folds) fn fold_single_pass_for_ins(nodes: &mut Vec<SNode>, stats: &mut FoldStats) {
    let mut i = 0;
    while i < nodes.len() {
        if let Some(plan) = match_single_pass_for_in(nodes, i) {
            let SinglePassForIn {
                assign,
                binding,
                obj,
                body,
            } = plan;
            // Consume the plumbing phi-assign from its run (drop the
            // run itself when it held only that leaf).
            let SNode::Stmts(pre) = &mut nodes[assign] else {
                unreachable!()
            };
            pre.pop();
            let mut body = body;
            if !seq_flow(&body).diverges {
                body.push(SNode::Break { label: None });
            }
            let for_in = SNode::ForIn { binding, obj, body };
            nodes.splice(i..i + 2, [for_in]);
            if matches!(&nodes[assign], SNode::Stmts(pre) if pre.is_empty()) {
                nodes.remove(assign);
                i = assign;
            } else {
                i = assign + 1;
            }
            stats.for_in += 1;
            continue;
        }
        i += 1;
    }
}

/// The extracted pieces of one degenerate for-in match.
pub(in crate::folds) struct SinglePassForIn {
    /// Index of the `Stmts` run whose LAST leaf is the
    /// `GetPropIterator` phi-assign (the leaf is consumed).
    pub(in crate::folds) assign: usize,
    /// The key binding (the `NextPropName` result temp).
    pub(in crate::folds) binding: String,
    /// The enumerated object.
    pub(in crate::folds) obj: Expr,
    /// The single-pass body (the non-taken exit arm of the test).
    pub(in crate::folds) body: Vec<SNode>,
}

/// Match the degenerate for-in with the header `Stmts` at index `i`:
/// `[PhiDecl it, const k = NextPropName(it)]` at `i`, the
/// `it = GetPropIterator(obj)` phi-assign as the LAST leaf of the
/// nearest previous non-`Honest` `Stmts` run, and the
/// `if (k == undefined) {} else { body }` exit test at `i + 1`.
pub(in crate::folds) fn match_single_pass_for_in(
    nodes: &[SNode],
    i: usize,
) -> Option<SinglePassForIn> {
    let SNode::Stmts(hdr) = &nodes[i] else {
        return None;
    };
    let [
        Leaf::Raw(Stmt::PhiDecl { name: it, .. }),
        Leaf::Raw(Stmt::Declare {
            name: k,
            value:
                Expr::Iter {
                    op: IterOp::NextPropName,
                    obj: it_ref,
                    ..
                },
            value_id: k_vid,
            ..
        }),
    ] = hdr.as_slice()
    else {
        return None;
    };
    if temp_name(it_ref) != Some(it.as_str()) {
        return None;
    }
    // The iterator wiring: the last leaf of the nearest previous
    // non-`Honest` node (a dissolved rethrow-only try leaves an
    // `Honest` marker between the pre-leaves and the assign).
    let mut a = i;
    while a > 0 && matches!(&nodes[a - 1], SNode::Honest(_)) {
        a -= 1;
    }
    a = a.checked_sub(1)?;
    let SNode::Stmts(pre) = &nodes[a] else {
        return None;
    };
    let Some(Leaf::Raw(Stmt::PhiAssign {
        target,
        value:
            Expr::Iter {
                op: IterOp::GetPropIterator,
                obj,
                ..
            },
        ..
    })) = pre.last()
    else {
        return None;
    };
    if target != it {
        return None;
    }
    // The exit test: `k == undefined` (any polarity/wrapping) with the
    // body on the not-done arm and the other arm empty.
    let Some(SNode::If {
        cond,
        then,
        otherwise,
    }) = nodes.get(i + 1)
    else {
        return None;
    };
    let mut e = cond;
    let mut inverted = false;
    loop {
        match e {
            Expr::Unary {
                op: UnOp::IsTrue | UnOp::JumpNez,
                operand,
            } => e = operand,
            Expr::Unary {
                op: UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                operand,
            } => {
                inverted = !inverted;
                e = operand;
            }
            _ => break,
        }
    }
    let Expr::Compare { op, left, right } = e else {
        return None;
    };
    let eq = matches!(op, CmpOp::Eq | CmpOp::StrictEq);
    let neq = matches!(op, CmpOp::NotEq | CmpOp::StrictNotEq);
    let tests_undef = (matches!(left.as_ref(), Expr::Lit(Lit::Undefined))
        && temp_name(right) == Some(k.as_str()))
        || (matches!(right.as_ref(), Expr::Lit(Lit::Undefined))
            && temp_name(left) == Some(k.as_str()));
    if !tests_undef || !(eq || neq) {
        return None;
    }
    // The body runs when the key is NOT undefined.
    let body_on_otherwise = eq != inverted;
    let (body, empty_arm) = if body_on_otherwise {
        (otherwise, then)
    } else {
        (then, otherwise)
    };
    if !empty_arm.is_empty() {
        return None;
    }
    let internals = [it.clone(), k.clone()];
    // The iterated expression must not reference the internals…
    if internals.iter().any(|n| expr_uses_name(obj, n)) {
        return None;
    }
    // …and NOTHING outside the three matched nodes may use them (the
    // phi-decl/plumbing temps die with the fold; the binding lives on
    // as the for-in binding, so uses inside the body stay valid).
    for (j, n) in nodes.iter().enumerate() {
        if j == a || j == i || j == i + 1 {
            continue;
        }
        if node_uses_any(n, &internals) {
            return None;
        }
    }
    // The assign run's remaining leaves must not use the internals
    // either (they precede the assign, so only a pathological
    // re-declaration could).
    if pre[..pre.len() - 1]
        .iter()
        .any(|l| internals.iter().any(|n| leaf_uses_name(l, n)))
    {
        return None;
    }
    if nodes_use_any(body, &internals[..1]) {
        return None;
    }
    // A stray `continue` would bind to the NEW loop and re-iterate —
    // the acyclic region this shape comes from cannot contain one.
    if subtree_has_continue(body) {
        return None;
    }
    let mut cloned_body = body.clone();
    let binding = disambiguate_loop_const_binding(k.clone(), *k_vid, obj, &mut cloned_body);
    Some(SinglePassForIn {
        assign: a,
        binding,
        obj: obj.as_ref().clone(),
        body: cloned_body,
    })
}

/// A `continue` anywhere in the subtree (the degenerate for-in's body
/// must not grow one — see the matcher's guard).
pub(in crate::folds) fn subtree_has_continue(nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Continue { .. } => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                // A nested loop's continues target THAT loop — stop the walk.
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. } => {}
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Stmts(_) | SNode::Break { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// The concatenated leaf run of the adjacent `Stmts` nodes immediately
/// before index `i`.
pub(in crate::folds) fn merged_pre_leaves(nodes: &[SNode], i: usize) -> Vec<Leaf> {
    let mut out: Vec<Leaf> = Vec::new();
    let mut j = i;
    while j > 0 {
        match &nodes[j - 1] {
            SNode::Stmts(leaves) => {
                out.splice(0..0, leaves.iter().cloned());
                j -= 1;
            }
            _ => break,
        }
    }
    out
}

/// Drop `cut` trailing leaves of the merged pre-run (walking backwards
/// through adjacent `Stmts` nodes); removes nodes left empty. Returns
/// how many nodes were removed (the caller's index shifts left).
pub(in crate::folds) fn trim_pre_leaves(nodes: &mut Vec<SNode>, i: usize, cut: usize) -> usize {
    let mut remaining = cut;
    let mut removed = 0;
    let mut j = i;
    while j > 0 && remaining > 0 {
        match &mut nodes[j - 1] {
            SNode::Stmts(leaves) => {
                let take = remaining.min(leaves.len());
                leaves.truncate(leaves.len() - take);
                remaining -= take;
                if leaves.is_empty() {
                    nodes.remove(j - 1);
                    removed += 1;
                }
                j -= 1;
            }
            _ => break,
        }
    }
    removed
}

/// for-of / for-await-of: the es2abc shape (probe-verified stable
/// across all 6 corpus es2abc versions).
#[cfg(test)]
pub(in crate::folds) fn match_for_of(
    pre: &[Leaf],
    wcond: &Expr,
    body: &[SNode],
) -> Option<LoopFold> {
    match_for_of_with_polarity(pre, wcond, false, body)
}

pub(in crate::folds) fn match_for_of_with_polarity(
    pre: &[Leaf],
    wcond: &Expr,
    cond_is_break: bool,
    body: &[SNode],
) -> Option<LoopFold> {
    // Pre-loop tail: `const it = get-iterator(obj)` (or async),
    // `const next = it.next`, then phi assigns into the header phis.
    let mut tail = pre.len();
    // Trailing phi assigns (their values may be constants — the done
    // flag initializes to `false`; skip those).
    let mut assigns: Vec<(String, Expr)> = Vec::new();
    while tail > 0 {
        match &pre[tail - 1] {
            Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                assigns.push((target.clone(), value.clone()));
                tail -= 1;
            }
            _ => break,
        }
    }
    // Braun trivial-phi elimination collapses a loop-invariant done-flag
    // header phi into a pre-loop `const flag = false;` declare right after
    // `const next = it.next;`.
    let mut flag_decl: Option<String> = None;
    if tail >= 3
        && let Leaf::Raw(Stmt::Declare {
            name: fname,
            value: Expr::Lit(Lit::Bool(false)),
            ..
        }) = &pre[tail - 1]
        && matches!(
            &pre[tail - 3],
            Leaf::Raw(Stmt::Declare {
                value: Expr::Iter {
                    op: IterOp::GetIterator | IterOp::GetAsyncIterator,
                    ..
                },
                ..
            })
        )
    {
        flag_decl = Some(fname.clone());
        tail -= 1;
    }
    if tail < 2 {
        return None;
    }
    let (it_name, it_vid, iter_expr, is_await) = match &pre[tail - 2] {
        Leaf::Raw(Stmt::Declare {
            name: it_name,
            value:
                Expr::Iter {
                    op: IterOp::GetIterator,
                    obj,
                    ..
                },
            value_id,
            ..
        }) => (it_name.clone(), *value_id, obj.as_ref().clone(), false),
        Leaf::Raw(Stmt::Declare {
            name: it_name,
            value:
                Expr::Iter {
                    op: IterOp::GetAsyncIterator,
                    obj,
                    ..
                },
            value_id,
            ..
        }) => (it_name.clone(), *value_id, obj.as_ref().clone(), true),
        _ => return None,
    };
    let next_name = match &pre[tail - 1] {
        Leaf::Raw(Stmt::Declare {
            name: next_name,
            value: Expr::PropName { object, name, .. },
            ..
        }) if name == "next" && temp_name(object) == Some(it_name.as_str()) => next_name.clone(),
        _ => return None,
    };
    // The header: [phi decls], `res = <next>()` / `next.call(it)`,
    // [elided guards], `done = res.done` — and nothing else.
    let SNode::Stmts(hdr) = body.first()? else {
        return None;
    };
    let mut k = 0;
    let mut phi_names: Vec<String> = Vec::new();
    while let Some(Leaf::Raw(Stmt::PhiDecl { name, .. })) = hdr.get(k) {
        phi_names.push(name.clone());
        k += 1;
    }
    if !assigns.iter().all(|(t, _)| phi_names.contains(t)) {
        return None;
    }
    let (res_name, callee_name, recv_name) = match hdr.get(k) {
        Some(Leaf::Raw(Stmt::Declare {
            name: res,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                    ..
                },
            ..
        })) if args.is_empty() => {
            let callee = temp_name(callee)?.to_string();
            let recv = match this {
                Some(r) => Some(temp_name(r)?.to_string()),
                None => None,
            };
            (res.clone(), callee, recv)
        }
        _ => return None,
    };
    let callee_ok = if phi_names.contains(&callee_name) {
        assigns
            .iter()
            .any(|(t, v)| *t == callee_name && temp_name(v) == Some(next_name.as_str()))
    } else {
        callee_name == next_name && assigns.is_empty()
    };
    if !callee_ok {
        return None;
    }
    if let Some(recv) = &recv_name {
        let recv_ok = if phi_names.contains(recv) {
            assigns
                .iter()
                .any(|(t, v)| t == recv && temp_name(v) == Some(it_name.as_str()))
        } else {
            *recv == it_name
        };
        if !recv_ok {
            return None;
        }
    }
    k += 1;
    while matches!(
        hdr.get(k),
        Some(Leaf::Raw(
            Stmt::Elided { .. } | Stmt::ThrowIfNotObject { .. }
        ))
    ) {
        k += 1;
    }
    let done_name = match hdr.get(k) {
        Some(Leaf::Raw(Stmt::Declare {
            name: done,
            value: Expr::PropName { object, name, .. },
            ..
        })) if name == "done" && temp_name(object) == Some(res_name.as_str()) => done.clone(),
        _ => return None,
    };
    k += 1;
    if k != hdr.len() {
        return None;
    }
    // The while condition must be the `!done` entry / `done` break test (#147).
    // Inverted `while (done)` / `if (!done) break;` never folds to `for..of`.
    // Note that `done = res.done` is only guaranteed falsy (not exact `false`, e.g.
    // `{ value: 1 }` has `done === undefined`), so `done_name` seeds `done_falsy_seeds`
    // (`CloseVal::FalsyUnknown`) rather than `done_flag_seeds` (`CloseVal::Bool(false)`).
    let (wcond_inner, w_pos) = strip_cond_with_polarity(wcond);
    if temp_name(wcond_inner)? != done_name {
        return None;
    }
    let done_is_false_in_body = if cond_is_break { w_pos } else { !w_pos };
    if !done_is_false_in_body {
        return None;
    }
    let mut extra = vec![it_name.clone(), next_name, done_name.clone()];
    for (t, v) in &assigns {
        if temp_name(v) == Some(it_name.as_str()) && !extra.contains(t) {
            extra.push(t.clone());
        }
    }
    let mut done_falsy_seeds = Vec::new();
    if !nodes_have_any_write_to(&done_name, &body[1..]) {
        done_falsy_seeds.push(done_name.clone());
    }
    let done_flag_seeds =
        collect_false_invariant_loop_seeds(flag_decl.as_deref(), &phi_names, &assigns, body);
    if let Some(f) = flag_decl {
        extra.push(f);
    }
    Some(LoopFold {
        is_await,
        is_in: false,
        iter: iter_expr,
        iter_val: Some(it_vid),
        pre_cut: pre.len() - tail + 2,
        phi_names,
        res_name: Some(res_name),
        done_name: Some(done_name),
        extra_internals: extra,
        done_flag_seeds,
        done_falsy_seeds,
        hoisted: Vec::new(),
    })
}

/// for-in: `it = get-prop-iterator(obj)` (header phi or direct pre-loop
/// declare when Braun trivial-phi elimination collapsed the self-phi),
/// `k = next-prop-name(it)`, `undefined == k` exit test.
///
/// N74: the header may carry EXTRA phis besides the iterator — any
/// register live across the loop gets a pass-through phi (e.g. the
/// OUTER for-in's iterator in nested loops: its value never changes
/// inside, so the back-edge is a self-assign). Those extra phis are
/// loop-invariant bindings: the fold hoists their decl + pre-loop
/// wiring assign ABOVE the folded `for…in` (LICM — the value is the
/// same on every iteration), so no use of them can dangle afterwards.
pub(in crate::folds) fn match_for_in(
    pre: &[Leaf],
    wcond: &Expr,
    body: &[SNode],
) -> Option<LoopFold> {
    // The header: zero or more phi decls, then `const k = next-prop-name(it)`
    // — and nothing else.
    let SNode::Stmts(hdr) = body.first()? else {
        return None;
    };
    let mut k = 0;
    let mut phi_names: Vec<String> = Vec::new();
    while let Some(Leaf::Raw(Stmt::PhiDecl { name, .. })) = hdr.get(k) {
        phi_names.push(name.clone());
        k += 1;
    }
    if k + 1 != hdr.len() {
        return None;
    }
    let (binding, it_name) = match &hdr[k] {
        Leaf::Raw(Stmt::Declare {
            name,
            value:
                Expr::Iter {
                    op: IterOp::NextPropName,
                    obj: it,
                    ..
                },
            ..
        }) => (name.clone(), temp_name(it)?.to_string()),
        _ => return None,
    };
    // The pre-loop tail: one wiring phi-assign per header phi (any order),
    // preceded (when `it_name` is not itself a header phi) by the direct
    // `const it = GetPropIterator(obj)` declare.
    let mut tail = pre.len();
    let mut wiring: BTreeMap<String, Leaf> = BTreeMap::new();
    while tail > 0 {
        match &pre[tail - 1] {
            Leaf::Raw(Stmt::PhiAssign { target, .. })
                if phi_names.contains(target) && !wiring.contains_key(target) =>
            {
                wiring.insert(target.clone(), pre[tail - 1].clone());
                tail -= 1;
            }
            _ => break,
        }
    }
    if wiring.len() != phi_names.len() {
        return None;
    }
    let it_in_phis = phi_names.contains(&it_name);
    let obj = if it_in_phis {
        match &wiring.remove(&it_name) {
            Some(Leaf::Raw(Stmt::PhiAssign {
                value:
                    Expr::Iter {
                        op: IterOp::GetPropIterator,
                        obj,
                        ..
                    },
                ..
            })) => obj.as_ref().clone(),
            _ => return None,
        }
    } else {
        if tail == 0 {
            return None;
        }
        match &pre[tail - 1] {
            Leaf::Raw(Stmt::Declare {
                name: decl_name,
                value:
                    Expr::Iter {
                        op: IterOp::GetPropIterator,
                        obj,
                        ..
                    },
                ..
            }) if *decl_name == it_name => {
                tail -= 1;
                obj.as_ref().clone()
            }
            _ => return None,
        }
    };
    // The extra phis' initial values must not reference any header
    // internal — the hoisted assign is emitted ABOVE the loop, where
    // those temps no longer exist (the fold consumes their decls).
    if wiring.values().any(|l| {
        let Leaf::Raw(Stmt::PhiAssign { value, .. }) = l else {
            unreachable!()
        };
        expr_uses_name(value, &it_name) || phi_names.iter().any(|n| expr_uses_name(value, n))
    }) {
        return None;
    }
    // The hoisted wiring, in header order: the phi decl + its pre-loop
    // assign (the iterator's own wiring is consumed by the fold).
    let mut hoisted: Vec<Leaf> = Vec::new();
    for (idx, name) in phi_names.iter().enumerate() {
        if *name == it_name {
            continue;
        }
        hoisted.push(hdr[idx].clone());
        hoisted.push(wiring[name].clone());
    }
    // The condition: `undefined == k` (any wrapper depth, any equality).
    let eq_ok = match strip_cond(wcond) {
        Expr::Compare {
            op:
                erek_ir::op::CmpOp::Eq
                | erek_ir::op::CmpOp::NotEq
                | erek_ir::op::CmpOp::StrictEq
                | erek_ir::op::CmpOp::StrictNotEq,
            left,
            right,
        } => {
            (matches!(left.as_ref(), Expr::Lit(Lit::Undefined))
                && temp_name(right) == Some(binding.as_str()))
                || (matches!(right.as_ref(), Expr::Lit(Lit::Undefined))
                    && temp_name(left) == Some(binding.as_str()))
        }
        _ => false,
    };
    if !eq_ok {
        return None;
    }
    let mut extra_internals = phi_names.clone();
    if !it_in_phis {
        extra_internals.push(it_name);
    }
    Some(LoopFold {
        is_await: false,
        is_in: true,
        iter: obj,
        iter_val: None,
        pre_cut: pre.len() - tail,
        phi_names,
        res_name: None,
        done_name: None,
        extra_internals,
        done_flag_seeds: Vec::new(),
        done_falsy_seeds: Vec::new(),
        hoisted,
    })
}

/// Rebuild the folded loop body: remove the header plumbing, extract
/// the value binding, drop the back-edge self-assigns and (checked)
/// the iterator-cleanup try. Returns `(binding, new_body)`.
#[cfg(test)]
pub(in crate::folds) fn rebuild_loop_body(
    body: &[SNode],
    folded: &LoopFold,
) -> Option<(String, Vec<SNode>)> {
    rebuild_loop_body_with_vid(body, folded).map(|(binding, _, out)| (binding, out))
}

fn rebuild_loop_body_with_vid(
    body: &[SNode],
    folded: &LoopFold,
) -> Option<(String, ValueId, Vec<SNode>)> {
    if folded.is_in {
        let Some(SNode::Stmts(hdr)) = &body.first() else {
            return None;
        };
        // The header phi temps (the iterator + any pass-through phis)
        // with their SSA provenance — the copy-elimination roots.
        let mut roots: BTreeMap<String, Expr> = BTreeMap::new();
        for l in hdr.iter() {
            if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
                roots.insert(
                    name.clone(),
                    Expr::Temp {
                        name: name.clone(),
                        value: *value_id,
                    },
                );
            }
        }
        let (binding, binding_vid) = match hdr.last() {
            Some(Leaf::Raw(Stmt::Declare {
                name,
                value,
                value_id,
                ..
            })) => {
                if let Expr::Iter {
                    op: IterOp::NextPropName,
                    obj,
                    ..
                } = value
                    && let Expr::Temp {
                        name: it_n,
                        value: it_v,
                    } = obj.as_ref()
                {
                    roots.entry(it_n.clone()).or_insert_with(|| Expr::Temp {
                        name: it_n.clone(),
                        value: *it_v,
                    });
                }
                (name.clone(), *value_id)
            }
            _ => return None,
        };
        let mut out: Vec<SNode> = body.to_vec();
        out.remove(0);
        // N74: the for-in iterator is a stateful, loop-invariant object
        // (`NextPropName` advances it internally) and any extra header
        // phi is a loop-invariant pass-through by construction — but
        // es2abc merges their registers through the loop body's branch
        // joins, leaving redundant copy phis (`v335 = phi(v325, v325)`)
        // and self-assign back-edges (`v325 = v325`, possibly nested in
        // an early-continue arm). Their assigns veto the fold via the
        // internal-temp use check below, and the fallback emission's
        // self-assign back-edge stalls the loop forever. Eliminate the
        // identity copies and no-op self-assigns first.
        elim_internal_copy_phis(&mut out, &roots);
        drop_self_assign_tail(&mut out);
        if nodes_use_any(&out, &folded.extra_internals) {
            return None;
        }
        let binding = disambiguate_loop_const_binding(binding, binding_vid, &folded.iter, &mut out);
        return Some((binding, binding_vid, out));
    }
    let res_name = folded.res_name.clone()?;
    let mut roots: BTreeMap<String, Expr> = BTreeMap::new();
    if let Some(SNode::Stmts(hdr)) = body.first() {
        for l in hdr {
            if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
                roots.insert(
                    name.clone(),
                    Expr::Temp {
                        name: name.clone(),
                        value: *value_id,
                    },
                );
            }
        }
    }
    let mut out: Vec<SNode> = body.to_vec();
    if out.is_empty() {
        return None;
    }
    out.remove(0); // the header stmts (matched exhaustively)
    drop_self_assign_tail(&mut out);
    // The value binding: first declare (or dead `res.value;` expr stmt when
    // the loop variable was unread in source) of the first remaining node.
    let mut binding: Option<(String, ValueId)> = None;
    let mut splice_idx: Option<usize> = None;
    let fresh_unused_candidate = mint_unused_for_of_binding(&out, &folded.iter);
    let loop_iter_aliases = collect_pure_iter_aliases(body, &loop_fold_seed_iters(folded));
    let loop_done_flags = LoopDoneFlags {
        exact_false: collect_pure_iter_aliases(body, &folded.done_flag_seeds),
        falsy: collect_pure_iter_aliases(&body[1..], &folded.done_falsy_seeds),
    };
    for (bi, n) in out.iter_mut().enumerate() {
        match n {
            SNode::Honest(_) => continue,
            SNode::Stmts(leaves) if leaves.is_empty() => continue,
            SNode::Stmts(leaves) => {
                let extracted = take_value_declare_with_id(leaves, &res_name).or_else(|| {
                    take_unused_value_expr_load(leaves, &res_name)
                        .then(|| (fresh_unused_candidate.clone(), ValueId::new(u32::MAX)))
                });
                if let Some(b) = extracted {
                    binding = Some(b);
                    let empty = leaves.is_empty();
                    let next_idx = if empty {
                        out.remove(bi);
                        bi
                    } else {
                        bi + 1
                    };
                    let mut ti = next_idx;
                    while ti < out.len()
                        && matches!(
                            &out[ti],
                            SNode::Honest(_) | SNode::Stmts(_)
                                if matches!(&out[ti], SNode::Honest(_))
                                    || matches!(&out[ti], SNode::Stmts(r) if r.is_empty())
                        )
                    {
                        ti += 1;
                    }
                    if let Some(SNode::Try {
                        catches,
                        finally: None,
                        ..
                    }) = out.get(ti)
                        && out[ti + 1..].iter().all(|tail_n| {
                            matches!(tail_n, SNode::Honest(_) | SNode::Continue { label: None })
                                || matches!(tail_n, SNode::Stmts(r) if r.is_empty())
                        })
                        && cleanup_handlers_ok_for_iters_with_flags(
                            catches,
                            Some(&loop_iter_aliases),
                            &loop_done_flags,
                            folded.is_await,
                        )
                    {
                        splice_idx = Some(ti);
                    }
                }
                break;
            }
            SNode::Try {
                body: tbody,
                catches,
                finally: None,
                ..
            } => {
                for n2 in tbody.iter_mut() {
                    if let SNode::Stmts(leaves) = n2 {
                        if let Some(b) = take_value_declare_with_id(leaves, &res_name) {
                            binding = Some(b);
                            break;
                        } else if take_unused_value_expr_load(leaves, &res_name) {
                            binding =
                                Some((fresh_unused_candidate.clone(), ValueId::new(u32::MAX)));
                            break;
                        }
                    }
                }
                if binding.is_some() {
                    if !cleanup_handlers_ok_for_iters_with_flags(
                        catches,
                        Some(&loop_iter_aliases),
                        &loop_done_flags,
                        folded.is_await,
                    ) {
                        return None;
                    }
                    splice_idx = Some(bi);
                }
                break;
            }
            _ => break,
        }
    }
    let (binding, binding_vid) = binding?;
    if binding == res_name {
        return None;
    }
    if let Some(ti) = splice_idx {
        let Some(SNode::Try {
            body: inner,
            catches,
            ..
        }) = out.get(ti)
        else {
            return None;
        };
        let extra_phis = crate::folds::control::extract_phi_decls_from_catches(catches);
        let inner = inner.clone();
        let mut replacement: Vec<SNode> = vec![SNode::Honest(
            "iterator-cleanup try/catch folded into for-of's implicit cleanup (ECMA-262 §14.7.5)"
                .to_string(),
        )];
        replacement.extend(inner);
        out.splice(ti..ti + 1, replacement);
        retain_live_unwrapped_phi_decls(&mut out, extra_phis);
    }
    // Also unwrap any remaining top-level `IteratorClose` `SNode::Try` wrappers
    // closing THIS loop's iterator (#147).
    unwrap_top_level_cleanup_trys_with_flags(
        &mut out,
        Some(&loop_iter_aliases),
        &loop_done_flags,
        folded.is_await,
    );
    if !roots.is_empty() {
        elim_internal_copy_phis(&mut out, &roots);
        drop_self_assign_tail(&mut out);
    }
    // No remaining uses of the loop's internal temps (including `res_name`, #147).
    let mut internals: Vec<String> = folded.phi_names.clone();
    internals.extend(folded.extra_internals.iter().cloned());
    if let Some(d) = &folded.done_name {
        internals.push(d.clone());
    }
    internals.push(res_name);
    internals.retain(|n| n != &binding);
    if nodes_use_any(&out, &internals) {
        return None;
    }
    let binding = disambiguate_loop_const_binding(binding, binding_vid, &folded.iter, &mut out);
    Some((binding, binding_vid, out))
}

// ── d-P17 (N70 residual 1): the plain-async `for await` driver ──────
//
// A plain-async function driving `for await (const x of …)` lowers to
// the corpus for-of shape PLUS the async suspend/resume machinery;
// after [`async_machine_fold`] (N70, d-P16) the loop is a working
// `while (true)` driver with plain awaits — but not the literal source
// form. The corpus matcher ([`match_for_of`]) cannot take it from
// there: the driver's shape differs on every axis:
//
// - the header carries the folded dispatch's await temp
//   (`res = next.call(it); tmp = await res; done = tmp.done`) — the
//   corpus shape reads `done` off the call result directly;
// - the header is split across several statement runs (empty runs and
//   elided guards interleaved);
// - the call goes through the phis as `next_phi.call(iter_phi)` (a
//   `this`-carrying call), not a bare `next_phi()`;
// - the loop test is the break-routed dispatch `if (done) { TAIL;
//   break } else { body; continue }` whose done arm ABSORBED the
//   post-loop tail (print + return) — the structurer placed the
//   loop's nominal continuation (the dead dispatch throw, swept by
//   [`sweep_dead_loop_exit_throws`]) after the loop instead;
// - extra loop-carried bookkeeping phis (the accumulated array, the
//   not-no-iter flag) are USED in the body — they collapse to their
//   single invariant source by substitution.
//
/// Substitute every reference to temp `vid` by a clone of
/// `replacement` (value positions only — binding sites are names).
pub(in crate::folds) fn subst_temp_in_expr(e: &mut Expr, vid: ValueId, replacement: &Expr) {
    let mut stack: Vec<&mut Expr> = vec![e];
    while let Some(cur) = stack.pop() {
        if temp_value(cur) == Some(vid) {
            *cur = replacement.clone();
            continue;
        }
        for c in expr_children_mut(cur).into_iter().rev() {
            stack.push(c);
        }
    }
}

pub(in crate::folds) fn subst_temp_in_leaf(l: &mut Leaf, vid: ValueId, replacement: &Expr) {
    match l {
        Leaf::Raw(s) => match s {
            Stmt::Declare { value, .. }
            | Stmt::PhiAssign { value, .. }
            | Stmt::Expr(value)
            | Stmt::Throw(value)
            | Stmt::ThrowIfNotObject { value, .. } => subst_temp_in_expr(value, vid, replacement),
            Stmt::Return(Some(e)) => subst_temp_in_expr(e, vid, replacement),
            Stmt::StoreProp { object, value, .. } => {
                subst_temp_in_expr(object, vid, replacement);
                subst_temp_in_expr(value, vid, replacement);
            }
            Stmt::StoreIndex {
                object,
                index,
                value,
                ..
            } => {
                subst_temp_in_expr(object, vid, replacement);
                subst_temp_in_expr(index, vid, replacement);
                subst_temp_in_expr(value, vid, replacement);
            }
            Stmt::StoreDyn {
                object, key, value, ..
            } => {
                subst_temp_in_expr(object, vid, replacement);
                subst_temp_in_expr(key, vid, replacement);
                subst_temp_in_expr(value, vid, replacement);
            }
            Stmt::DefineMethod { object, func, .. } => {
                subst_temp_in_expr(object, vid, replacement);
                subst_temp_in_expr(func, vid, replacement);
            }
            Stmt::StorePrivate { object, value, .. } => {
                subst_temp_in_expr(object, vid, replacement);
                subst_temp_in_expr(value, vid, replacement);
            }
            Stmt::StoreSuper { key, value, .. } => {
                if let Some(k) = key {
                    subst_temp_in_expr(k, vid, replacement);
                }
                subst_temp_in_expr(value, vid, replacement);
            }
            Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. } => subst_temp_in_expr(value, vid, replacement),
            Stmt::CondBranch { cond, .. } => subst_temp_in_expr(cond, vid, replacement),
            Stmt::Switch { disc, cases, .. } => {
                subst_temp_in_expr(disc, vid, replacement);
                for (c, _) in cases {
                    subst_temp_in_expr(c, vid, replacement);
                }
            }
            _ => {}
        },
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            subst_temp_in_expr(obj, vid, replacement)
        }
        Leaf::Decl { value: Some(v), .. } => subst_temp_in_expr(v, vid, replacement),
        Leaf::Decl { value: None, .. } => {}
        Leaf::Assign { value, .. } => subst_temp_in_expr(value, vid, replacement),
    }
}

pub(in crate::folds) fn subst_temp_in_nodes(nodes: &mut [SNode], vid: ValueId, replacement: &Expr) {
    let mut stack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        subst_temp_in_leaf(l, vid, replacement);
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    subst_temp_in_expr(cond, vid, replacement);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        subst_temp_in_expr(c, vid, replacement);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    subst_temp_in_expr(cond, vid, replacement);
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter_mut().rev() {
                        stack.push(&mut c.body);
                    }
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    subst_temp_in_expr(iter, vid, replacement);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    subst_temp_in_expr(obj, vid, replacement);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    subst_temp_in_expr(disc, vid, replacement);
                    for c in cases.iter_mut().rev() {
                        for t in &mut c.tests {
                            subst_temp_in_expr(t, vid, replacement);
                        }
                        stack.push(&mut c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

/// Any surviving declare/phi-decl/phi-assign of `name` (binding sites
/// of a temp the fold consumed).
pub(in crate::folds) fn nodes_declare_or_assign(nodes: &[SNode], name: &str) -> bool {
    let mut found = false;
    walk_leaves(nodes, &mut |l| {
        if found {
            return;
        }
        found = match l {
            Leaf::Raw(Stmt::Declare { name: n, .. })
            | Leaf::Raw(Stmt::PhiDecl { name: n, .. })
            | Leaf::Raw(Stmt::PhiAssign { target: n, .. })
            | Leaf::Decl { name: n, .. }
            | Leaf::Assign { target: n, .. } => n == name,
            _ => false,
        };
    });
    found
}

/// Take the leading `const v = res.value` declare out of a leaf list.
#[cfg(test)]
pub(in crate::folds) fn take_value_declare(
    leaves: &mut Vec<Leaf>,
    res_name: &str,
) -> Option<String> {
    take_value_declare_with_id(leaves, res_name).map(|(name, _)| name)
}

/// Take the leading `const v = res.value` declare along with its SSA [`ValueId`].
pub(in crate::folds) fn take_value_declare_with_id(
    leaves: &mut Vec<Leaf>,
    res_name: &str,
) -> Option<(String, ValueId)> {
    match leaves.first() {
        Some(Leaf::Raw(Stmt::Declare {
            name,
            value: Expr::PropName {
                object, name: prop, ..
            },
            value_id,
            ..
        })) if prop == "value" && temp_name(object) == Some(res_name) => {
            let out = (name.clone(), *value_id);
            leaves.remove(0);
            Some(out)
        }
        _ => None,
    }
}

/// Disambiguate a `for (const <binding> of/in <head_expr>)` head binding whenever
/// `body` also declares or mutates `<binding>` (e.g. `for (let x of arr) { x = ... }`
/// where debug local names give `"x"` to both the header SSA temp and the
/// mutable body lexical slot), OR whenever `<head_expr>` references `<binding>`
/// (preventing ECMA-262 §14.7.5.6 head-evaluation TDZ `ReferenceError`s, `#147`).
pub(in crate::folds) fn disambiguate_loop_const_binding(
    binding: String,
    binding_vid: ValueId,
    head_expr: &Expr,
    body: &mut [SNode],
) -> String {
    if !nodes_bind_or_mutate_name(body, &binding)
        && !expr_mentions_ident_or_sanitized(head_expr, &binding)
    {
        return binding;
    }
    let mut taken: BTreeSet<String> = BTreeSet::new();
    taken.insert(binding.clone());
    taken.insert(crate::legalize::sanitize(&binding));
    collect_all_names_in_nodes(body, &mut taken);
    collect_all_names_in_expr(head_expr, &mut taken);
    let sanitized = crate::legalize::sanitize(&binding);
    let base = sanitized.split('$').next().unwrap_or(&sanitized);
    let base = if base.is_empty() { "item" } else { base };
    let mut idx = 1usize;
    let fresh = loop {
        let cand = format!("{base}${idx}");
        if !taken.contains(&cand) && crate::legalize::is_legal_ident(&cand) {
            break cand;
        }
        idx += 1;
    };
    subst_temp_in_nodes(
        body,
        binding_vid,
        &Expr::Temp {
            value: binding_vid,
            name: fresh.clone(),
        },
    );
    fresh
}

/// True when `root` mentions `target` either verbatim or after [`crate::legalize::sanitize`] (`#147`).
pub(in crate::folds) fn expr_mentions_ident_or_sanitized(root: &Expr, target: &str) -> bool {
    let target_san = crate::legalize::sanitize(target);
    let matches_target = |n: &str| {
        n == target || n == target_san || {
            let n_san = crate::legalize::sanitize(n);
            n_san == target || n_san == target_san
        }
    };
    let mut estack = vec![root];
    while let Some(cur) = estack.pop() {
        match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } | Expr::SelfFunction(n)
                if matches_target(n) =>
            {
                return true;
            }
            Expr::GlobalThis if matches_target("globalThis") => {
                return true;
            }
            _ => {}
        }
        estack.extend(expr_children(cur));
    }
    false
}

fn nodes_bind_or_mutate_name(nodes: &[SNode], target: &str) -> bool {
    let target_san = crate::legalize::sanitize(target);
    let matches_target = |n: &str| {
        n == target || n == target_san || {
            let n_san = crate::legalize::sanitize(n);
            n_san == target || n_san == target_san
        }
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        let hit = match l {
                            Leaf::Decl { name: nm, .. } | Leaf::Assign { target: nm, .. } => {
                                matches_target(nm)
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                matches_target(rest) || keys.iter().any(|(_, t)| matches_target(t))
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                keys.iter().any(|(_, t)| matches_target(t))
                            }
                            Leaf::Raw(
                                Stmt::Declare { name: nm, .. }
                                | Stmt::PhiDecl { name: nm, .. }
                                | Stmt::PhiAssign { target: nm, .. }
                                | Stmt::CatchBind { name: nm }
                                | Stmt::LexStore { name: nm, .. }
                                | Stmt::GlobalStore { name: nm, .. }
                                | Stmt::ModuleStore { name: nm, .. },
                            ) => matches_target(nm),
                            _ => false,
                        };
                        if hit {
                            return true;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    if matches_target(binding) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Block(body)
                | SNode::Labeled { body, .. }
                | SNode::While { body, .. }
                | SNode::DoWhile { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        if c.binding.as_deref().is_some_and(&matches_target) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

pub(in crate::folds) fn collect_all_names_in_expr(root: &Expr, out: &mut BTreeSet<String>) {
    let mut estack = vec![root];
    while let Some(cur) = estack.pop() {
        match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } | Expr::SelfFunction(n) => {
                out.insert(n.clone());
                out.insert(crate::legalize::sanitize(n));
            }
            Expr::GlobalThis => {
                out.insert("globalThis".to_string());
            }
            _ => {}
        }
        estack.extend(expr_children(cur));
    }
}

pub(in crate::folds) fn collect_all_names_in_nodes(nodes: &[SNode], out: &mut BTreeSet<String>) {
    let insert_raw_and_sanitized = |nm: &str, out: &mut BTreeSet<String>| {
        out.insert(nm.to_string());
        out.insert(crate::legalize::sanitize(nm));
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name: nm, .. } | Leaf::Assign { target: nm, .. } => {
                                insert_raw_and_sanitized(nm, out);
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                insert_raw_and_sanitized(rest, out);
                                for (_, t) in keys {
                                    insert_raw_and_sanitized(t, out);
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    insert_raw_and_sanitized(t, out);
                                }
                            }
                            Leaf::Raw(
                                Stmt::Declare { name: nm, .. }
                                | Stmt::PhiDecl { name: nm, .. }
                                | Stmt::PhiAssign { target: nm, .. }
                                | Stmt::CatchBind { name: nm }
                                | Stmt::LexStore { name: nm, .. }
                                | Stmt::GlobalStore { name: nm, .. }
                                | Stmt::ModuleStore { name: nm, .. },
                            ) => {
                                insert_raw_and_sanitized(nm, out);
                            }
                            _ => {}
                        }
                        for e in leaf_exprs(l) {
                            collect_all_names_in_expr(e, out);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_all_names_in_expr(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_all_names_in_expr(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_all_names_in_expr(cond, out);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    insert_raw_and_sanitized(binding, out);
                    collect_all_names_in_expr(iter, out);
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    insert_raw_and_sanitized(binding, out);
                    collect_all_names_in_expr(obj, out);
                    stack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        if let Some(b) = &c.binding {
                            insert_raw_and_sanitized(b, out);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_all_names_in_expr(disc, out);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_all_names_in_expr(t, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

/// Drop a trailing `Stmts` node consisting only of self-copy phi
/// assigns (the back-edge plumbing), tolerating a `continue`/`break`
/// trailer after it.
pub(in crate::folds) fn drop_self_assign_tail(out: &mut Vec<SNode>) {
    let idx = match out.last() {
        Some(SNode::Continue { .. } | SNode::Break { .. }) if out.len() >= 2 => out.len() - 2,
        _ => out.len().saturating_sub(1),
    };
    if out.is_empty() {
        return;
    }
    if let Some(SNode::Stmts(tail)) = out.get(idx)
        && !tail.is_empty()
        && tail.iter().all(|l| {
            matches!(l, Leaf::Raw(Stmt::PhiAssign { target, value, .. }) if temp_name(value) == Some(target.as_str()))
        })
    {
        out.remove(idx);
    }
}

/// N74: eliminate the redundant identity copies of the for-in loop's
/// header-internal temps inside the loop body. The header internals
/// (`roots`: the iterator phi + any pass-through phis) are loop-
/// invariant by construction — the iterator is a stateful object that
/// `NextPropName` advances INTERNALLY (its register value never
/// changes), and a pass-through phi's only in-body assigns are
/// self-assigns. es2abc keeps those registers live across the loop
/// body's branch joins, and out-of-SSA recovery renders each join as a
/// merge phi (`v335 = phi(v325, v325)`) — an identity copy of a root.
///
/// A body phi whose EVERY incoming value resolves (transitively) to the
/// SAME root is such an identity copy: every use of it is substituted
/// by the root temp (sound for ANY use position), then the plumbing is
/// stripped — the copy phis' assigns/decls and the roots' (post-
/// substitution) self-assigns, which are no-ops at ANY position (a
/// branch arm's early-continue back-edge included, not just the loop
/// tail). A phi whose incoming values are anything else (a real merge)
/// keeps its uses; remaining assigns/uses of an internal likewise keep
/// the caller's `nodes_use_any` veto authoritative. Everything runs on
/// the caller's CLONE of the body, so a rejected fold leaves the tree
/// untouched.
pub(in crate::folds) fn elim_internal_copy_phis(
    out: &mut Vec<SNode>,
    roots: &BTreeMap<String, Expr>,
) {
    // Collect the body's phi decls and phi-assign sources.
    let mut decls: Vec<(String, ValueId)> = Vec::new();
    let mut sources: Vec<(String, Option<String>)> = Vec::new();
    walk_leaves(out, &mut |l| match l {
        Leaf::Raw(Stmt::PhiDecl { name, value_id }) => decls.push((name.clone(), *value_id)),
        Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
            sources.push((target.clone(), temp_name(value).map(str::to_string)))
        }
        _ => {}
    });
    // Fixpoint: a phi joins the copy set when it has at least one
    // assign and EVERY assign source resolves to the SAME root (a root
    // temp, or an already-classified copy of it). A non-temp source — a
    // real value — or sources resolving to different roots disqualify
    // the phi.
    let mut copy_root: BTreeMap<String, (ValueId, String)> = BTreeMap::new();
    loop {
        let mut grew = false;
        for (name, vid) in &decls {
            if roots.contains_key(name.as_str()) || copy_root.contains_key(name.as_str()) {
                continue;
            }
            let feeds: Vec<Option<&str>> = sources
                .iter()
                .filter(|(t, _)| t == name)
                .map(|(_, s)| s.as_deref())
                .collect();
            if feeds.is_empty() {
                continue;
            }
            let mut root: Option<&str> = None;
            let mut ok = true;
            for f in feeds {
                let r = match f {
                    Some(s) if roots.contains_key(s) => Some(s),
                    Some(s) => copy_root.get(s).map(|(_, r)| r.as_str()),
                    None => None,
                };
                match r {
                    Some(r) if root.is_none() || root == Some(r) => root = Some(r),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && let Some(r) = root {
                copy_root.insert(name.clone(), (*vid, r.to_string()));
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for (vid, r) in copy_root.values() {
        subst_temp_in_nodes(out, *vid, &roots[r]);
    }
    let copy_names: BTreeSet<&str> = copy_root.keys().map(String::as_str).collect();
    let root_names: BTreeSet<&str> = roots.keys().map(String::as_str).collect();
    strip_internal_phi_plumbing(out, &root_names, &copy_names);
}

/// Strip the plumbing leaves of the eliminated internal-copy phis
/// (N74): the copy phis' own assigns and decls, plus the internal
/// temps' self-assigns (no-op back-edges at ANY body position). Nested
/// bodies are recursed into (the branch joins feeding a copy phi sit
/// inside the body's if/switch arms); statement runs left empty are
/// removed.
pub(in crate::folds) fn strip_internal_phi_plumbing(
    out: &mut Vec<SNode>,
    roots: &BTreeSet<&str>,
    copies: &BTreeSet<&str>,
) {
    fold_snode_vecs_postorder(out, |seq| {
        seq.retain_mut(|n| match n {
            SNode::Stmts(run) => {
                run.retain(|l| match l {
                    Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                        !(copies.contains(target.as_str())
                            || roots.contains(target.as_str())
                                && temp_name(value) == Some(target.as_str()))
                    }
                    Leaf::Raw(Stmt::PhiDecl { name, .. }) => !copies.contains(name.as_str()),
                    _ => true,
                });
                !run.is_empty()
            }
            _ => true,
        });
    });
}

/// Whether any node mentions any of the temp names.
pub(in crate::folds) fn nodes_use_any(nodes: &[SNode], names: &[String]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    if names.iter().any(|nm| leaves_use_name(leaves, nm)) {
                        return true;
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if names.iter().any(|nm| expr_uses_name(cond, nm)) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond
                        .as_ref()
                        .is_some_and(|c| names.iter().any(|nm| expr_uses_name(c, nm)))
                    {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if names.iter().any(|nm| expr_uses_name(cond, nm)) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if names.iter().any(|nm| expr_uses_name(iter, nm)) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if names.iter().any(|nm| expr_uses_name(obj, nm)) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if names.iter().any(|nm| expr_uses_name(disc, nm)) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests
                            .iter()
                            .any(|t| names.iter().any(|nm| expr_uses_name(t, nm)))
                        {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

pub(in crate::folds) fn node_uses_any(n: &SNode, names: &[String]) -> bool {
    nodes_use_any(std::slice::from_ref(n), names)
}

fn loop_fold_seed_iters(folded: &LoopFold) -> Vec<String> {
    let mut seeds = Vec::new();
    if let Some(it) = folded.extra_internals.first() {
        seeds.push(it.clone());
    }
    for cand_phi in folded.extra_internals.iter().skip(3) {
        if folded.phi_names.contains(cand_phi) && !seeds.contains(cand_phi) {
            seeds.push(cand_phi.clone());
        }
    }
    seeds
}

/// Compute the transitive pure-copy alias closure of `seed_iters` across `nodes`
/// (including `es2abc` catch-context phi copies `v_ctx = it_phi;`) so `for..of`
/// cleanup stripping only unwraps `IteratorClose` handlers targeting THIS loop's
/// iterator (#147).
pub(in crate::folds) fn collect_pure_iter_aliases(
    nodes: &[SNode],
    seed_iters: &[String],
) -> BTreeSet<String> {
    let mut aliases: BTreeSet<String> = seed_iters.iter().cloned().collect();
    if aliases.is_empty() {
        return aliases;
    }
    let mut assign_sources: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    let mut disallowed: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                            | Leaf::Assign { target, value } => {
                                assign_sources
                                    .entry(target.clone())
                                    .or_default()
                                    .push(pure_temp_name(value).map(str::to_string));
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                assign_sources
                                    .entry(name.clone())
                                    .or_default()
                                    .push(pure_temp_name(value).map(str::to_string));
                            }
                            Leaf::Decl {
                                name,
                                value: Some(value),
                                ..
                            } => {
                                assign_sources
                                    .entry(name.clone())
                                    .or_default()
                                    .push(pure_temp_name(value).map(str::to_string));
                            }
                            Leaf::Decl {
                                name, value: None, ..
                            } => {
                                assign_sources.entry(name.clone()).or_default().push(None);
                            }
                            Leaf::Raw(
                                Stmt::LexStore { name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            ) => {
                                disallowed.insert(name.clone());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                disallowed.insert(rest.clone());
                                for (_, t) in keys {
                                    disallowed.insert(t.clone());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    disallowed.insert(t.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    disallowed.insert(binding.clone());
                    stack.push(body);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        if let Some(b) = &c.binding {
                            disallowed.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    // Propagate via reverse-dependency adjacency + worklist in `O((V + E) log V)` (#147).
    let mut rem_deps: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut work: Vec<String> = Vec::new();
    for (target, srcs) in &assign_sources {
        if aliases.contains(target) || disallowed.contains(target) || srcs.is_empty() {
            continue;
        }
        let mut non_self_deps: BTreeSet<&str> = BTreeSet::new();
        let mut all_some = true;
        for s in srcs {
            match s.as_deref() {
                Some(nm) if nm == target => {}
                Some(nm) => {
                    non_self_deps.insert(nm);
                }
                None => {
                    all_some = false;
                    break;
                }
            }
        }
        if !all_some || non_self_deps.is_empty() {
            continue;
        }
        let mut missing = 0usize;
        for dep in non_self_deps {
            if !aliases.contains(dep) {
                missing += 1;
                dependents
                    .entry(dep.to_string())
                    .or_default()
                    .push(target.clone());
            }
        }
        if missing == 0 {
            if aliases.insert(target.clone()) {
                work.push(target.clone());
            }
        } else {
            rem_deps.insert(target.clone(), missing);
        }
    }
    while let Some(ready) = work.pop() {
        if let Some(users) = dependents.get(&ready) {
            for u in users {
                if aliases.contains(u) {
                    continue;
                }
                if let Some(rem) = rem_deps.get_mut(u) {
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 && aliases.insert(u.clone()) {
                        work.push(u.clone());
                    }
                }
            }
        }
    }
    aliases
}

/// True when `target` is bound or written anywhere in `nodes` (#147).
pub(in crate::folds) fn nodes_have_any_write_to(target: &str, nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        let hit = match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::PhiAssign { target: name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            )
                            | Leaf::Decl { name, .. }
                            | Leaf::Assign { target: name, .. } => name == target,
                            Leaf::Destructure { keys, rest, .. } => {
                                rest == target || keys.iter().any(|(_, t)| t == target)
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                keys.iter().any(|(_, t)| t == target)
                            }
                            _ => false,
                        };
                        if hit {
                            return true;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    if binding == target {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        if c.binding.as_deref() == Some(target) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// Precompute in two linear `O(|loop_body|)` passes (bottom-up intrinsic escape +
/// throw summary, then top-down enclosing-handler propagation) the pointer set of
/// every [`crate::structure::CatchClause`] inside `loop_body` whose execution can
/// stay inside `loop_body` — either intrinsically (falling through, `continue`, or
/// `break` to an in-loop target) or by throwing / flowing through a `finally` into
/// an enclosing in-loop `SNode::Try` handler that stays in `loop_body` (`#147`).
fn precompute_loop_staying_catches(
    loop_body: &[SNode],
    abrupt_seqs: &BTreeMap<(usize, usize), bool>,
) -> BTreeSet<usize> {
    fn expr_can_throw(root: &Expr) -> bool {
        let mut stack = vec![root];
        while let Some(e) = stack.pop() {
            match e {
                Expr::Lit(_)
                | Expr::Temp { .. }
                | Expr::GlobalThis
                | Expr::SelfFunction(_)
                | Expr::Closure { .. } => {}
                Expr::Logical { left, right, .. } => {
                    stack.push(right);
                    stack.push(left);
                }
                Expr::Conditional {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    stack.push(else_expr);
                    stack.push(then_expr);
                    stack.push(cond);
                }
                _ => return true,
            }
        }
        false
    }

    fn leaf_can_throw(l: &Leaf) -> bool {
        match l {
            Leaf::Raw(
                Stmt::PhiDecl { .. }
                | Stmt::CatchBind { .. }
                | Stmt::Unreachable
                | Stmt::Elided { .. },
            ) => false,
            Leaf::Raw(
                Stmt::Declare { value, .. } | Stmt::PhiAssign { value, .. } | Stmt::Expr(value),
            )
            | Leaf::Assign { value, .. } => expr_can_throw(value),
            Leaf::Decl { value, .. } => value.as_ref().is_some_and(expr_can_throw),
            Leaf::Raw(Stmt::Return(v)) => v.as_ref().is_some_and(expr_can_throw),
            _ => true,
        }
    }

    let slice_is_abrupt = |sub: &[SNode]| -> bool {
        !sub.is_empty()
            && abrupt_seqs
                .get(&(sub.as_ptr() as usize, sub.len()))
                .copied()
                .unwrap_or(false)
    };

    enum EscapeTask<'a> {
        EnterSlice {
            slice: &'a [SNode],
            cur_depth: u32,
            loop_depth: u32,
            breakable_depth: u32,
        },
        EnterNode {
            node: &'a SNode,
            cur_depth: u32,
            loop_depth: u32,
            breakable_depth: u32,
        },
        PopLabel(&'a str),
        ReduceSlice {
            count: usize,
            head_throws: bool,
        },
        FinishCatch {
            catch_ptr: usize,
            abrupt: bool,
            catch_depth: u32,
        },
        FinishTry {
            try_ptr: usize,
            num_catches: usize,
            has_catch_all: bool,
            fin_depth: Option<u32>,
        },
    }

    let mut intrinsic_staying: BTreeSet<usize> = BTreeSet::new();
    let mut catch_can_throw: BTreeSet<usize> = BTreeSet::new();
    let mut finally_overrides: BTreeSet<usize> = BTreeSet::new();
    let mut finally_throws: BTreeSet<usize> = BTreeSet::new();
    let mut label_depths: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
    let mut results: Vec<(u32, bool)> = Vec::new();
    let mut stack: Vec<EscapeTask<'_>> = vec![EscapeTask::EnterSlice {
        slice: loop_body,
        cur_depth: 0,
        loop_depth: 0,
        breakable_depth: 0,
    }];

    while let Some(task) = stack.pop() {
        match task {
            EscapeTask::PopLabel(lbl) => {
                let remove_entry = if let Some(depths) = label_depths.get_mut(lbl) {
                    let _ = depths.pop();
                    depths.is_empty()
                } else {
                    false
                };
                if remove_entry {
                    label_depths.remove(lbl);
                }
            }
            EscapeTask::ReduceSlice { count, head_throws } => {
                let mut acc_esc = u32::MAX;
                let mut acc_thr = head_throws;
                for _ in 0..count {
                    if let Some((esc, thr)) = results.pop() {
                        if esc < acc_esc {
                            acc_esc = esc;
                        }
                        acc_thr |= thr;
                    }
                }
                results.push((acc_esc, acc_thr));
            }
            EscapeTask::FinishCatch {
                catch_ptr,
                abrupt,
                catch_depth,
            } => {
                let (min_escape, can_throw) = results.last().copied().unwrap_or((u32::MAX, true));
                if !abrupt || min_escape < catch_depth {
                    intrinsic_staying.insert(catch_ptr);
                }
                if can_throw {
                    catch_can_throw.insert(catch_ptr);
                }
            }
            EscapeTask::FinishTry {
                try_ptr,
                num_catches,
                has_catch_all,
                fin_depth,
            } => {
                let mut min_esc = u32::MAX;
                let mut fin_thr = false;
                if let Some(fd) = fin_depth {
                    let (f_esc, f_thr) = results.pop().unwrap_or((u32::MAX, true));
                    min_esc = min_esc.min(f_esc);
                    fin_thr = f_thr;
                    if f_esc < fd {
                        finally_overrides.insert(try_ptr);
                    }
                    if f_thr {
                        finally_throws.insert(try_ptr);
                    }
                }
                let mut any_catch_thr = false;
                for _ in 0..num_catches {
                    let (c_esc, c_thr) = results.pop().unwrap_or((u32::MAX, true));
                    min_esc = min_esc.min(c_esc);
                    any_catch_thr |= c_thr;
                }
                let (b_esc, b_thr) = results.pop().unwrap_or((u32::MAX, true));
                min_esc = min_esc.min(b_esc);
                let try_thr = (b_thr && !has_catch_all) || any_catch_thr || fin_thr;
                results.push((min_esc, try_thr));
            }
            EscapeTask::EnterSlice {
                slice,
                cur_depth,
                loop_depth,
                breakable_depth,
            } => {
                if slice.is_empty() {
                    results.push((u32::MAX, false));
                    continue;
                }
                if slice.len() > 1 {
                    stack.push(EscapeTask::ReduceSlice {
                        count: slice.len(),
                        head_throws: false,
                    });
                }
                for n in slice.iter().rev() {
                    stack.push(EscapeTask::EnterNode {
                        node: n,
                        cur_depth,
                        loop_depth,
                        breakable_depth,
                    });
                }
            }
            EscapeTask::EnterNode {
                node,
                cur_depth,
                loop_depth,
                breakable_depth,
            } => match node {
                SNode::Continue { label: None } => {
                    results.push((loop_depth, false));
                }
                SNode::Continue { label: Some(lbl) } => {
                    let d_lbl = label_depths
                        .get(lbl.as_str())
                        .and_then(|v| v.last())
                        .copied()
                        .unwrap_or(0);
                    results.push((loop_depth.min(d_lbl), false));
                }
                SNode::Break { label: None } => {
                    if breakable_depth >= 1 {
                        results.push((breakable_depth, false));
                    } else {
                        results.push((u32::MAX, false));
                    }
                }
                SNode::Break { label: Some(lbl) } => {
                    let d_lbl = label_depths
                        .get(lbl.as_str())
                        .and_then(|v| v.last())
                        .copied()
                        .unwrap_or(0);
                    if d_lbl >= 1 {
                        results.push((d_lbl, false));
                    } else {
                        results.push((u32::MAX, false));
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    stack.push(EscapeTask::ReduceSlice {
                        count: 2,
                        head_throws: expr_can_throw(cond),
                    });
                    stack.push(EscapeTask::EnterSlice {
                        slice: otherwise,
                        cur_depth,
                        loop_depth,
                        breakable_depth,
                    });
                    stack.push(EscapeTask::EnterSlice {
                        slice: then,
                        cur_depth,
                        loop_depth,
                        breakable_depth,
                    });
                }
                SNode::Labeled { label, body } => {
                    let d = cur_depth.saturating_add(1);
                    label_depths.entry(label.as_str()).or_default().push(d);
                    stack.push(EscapeTask::PopLabel(label.as_str()));
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth: d,
                        loop_depth,
                        breakable_depth,
                    });
                }
                SNode::While {
                    label, cond, body, ..
                } => {
                    let d = cur_depth.saturating_add(1);
                    if let Some(lbl) = label.as_deref() {
                        label_depths.entry(lbl).or_default().push(d);
                        stack.push(EscapeTask::PopLabel(lbl));
                    }
                    if cond.as_ref().is_some_and(expr_can_throw) {
                        stack.push(EscapeTask::ReduceSlice {
                            count: 1,
                            head_throws: true,
                        });
                    }
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth: d,
                        loop_depth: d,
                        breakable_depth: d,
                    });
                }
                SNode::DoWhile {
                    label, body, cond, ..
                } => {
                    let d = cur_depth.saturating_add(1);
                    if let Some(lbl) = label.as_deref() {
                        label_depths.entry(lbl).or_default().push(d);
                        stack.push(EscapeTask::PopLabel(lbl));
                    }
                    if expr_can_throw(cond) {
                        stack.push(EscapeTask::ReduceSlice {
                            count: 1,
                            head_throws: true,
                        });
                    }
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth: d,
                        loop_depth: d,
                        breakable_depth: d,
                    });
                }
                SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => {
                    let d = cur_depth.saturating_add(1);
                    stack.push(EscapeTask::ReduceSlice {
                        count: 1,
                        head_throws: true,
                    });
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth: d,
                        loop_depth: d,
                        breakable_depth: d,
                    });
                }
                SNode::Block(body) => {
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth,
                        loop_depth,
                        breakable_depth,
                    });
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let d_sub = cur_depth.saturating_add(1);
                    stack.push(EscapeTask::FinishTry {
                        try_ptr: std::ptr::from_ref(node) as usize,
                        num_catches: catches.len(),
                        has_catch_all: catches.iter().any(|c| c.type_classes.is_empty()),
                        fin_depth: finally.is_some().then_some(d_sub),
                    });
                    if let Some(f) = finally {
                        stack.push(EscapeTask::EnterSlice {
                            slice: f,
                            cur_depth: d_sub,
                            loop_depth,
                            breakable_depth,
                        });
                    }
                    for c in catches.iter().rev() {
                        stack.push(EscapeTask::FinishCatch {
                            catch_ptr: std::ptr::from_ref(c) as usize,
                            abrupt: slice_is_abrupt(&c.body),
                            catch_depth: d_sub,
                        });
                        stack.push(EscapeTask::EnterSlice {
                            slice: &c.body,
                            cur_depth: d_sub,
                            loop_depth,
                            breakable_depth,
                        });
                    }
                    stack.push(EscapeTask::EnterSlice {
                        slice: body,
                        cur_depth,
                        loop_depth,
                        breakable_depth,
                    });
                }
                SNode::Switch { disc, cases } => {
                    let head_throws = expr_can_throw(disc)
                        || cases.iter().any(|c| c.tests.iter().any(expr_can_throw));
                    if cases.is_empty() {
                        results.push((u32::MAX, head_throws));
                    } else {
                        let d = cur_depth.saturating_add(1);
                        if cases.len() > 1 || head_throws {
                            stack.push(EscapeTask::ReduceSlice {
                                count: cases.len(),
                                head_throws,
                            });
                        }
                        for c in cases.iter().rev() {
                            stack.push(EscapeTask::EnterSlice {
                                slice: &c.body,
                                cur_depth: d,
                                loop_depth,
                                breakable_depth: d,
                            });
                        }
                    }
                }
                SNode::Stmts(ls) => {
                    results.push((u32::MAX, ls.iter().any(leaf_can_throw)));
                }
                SNode::Honest(_) => {
                    results.push((u32::MAX, false));
                }
            },
        }
    }

    debug_assert_eq!(results.len(), 1);

    // Pass 2: top-down linear propagation of enclosing loop-staying catch / finally handlers.
    let mut staying = intrinsic_staying;
    let mut prop_stack: Vec<(&[SNode], bool, bool)> = vec![(loop_body, false, false)];
    while let Some((slice, fin_stays, catch_stays)) = prop_stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
                SNode::If {
                    then, otherwise, ..
                } => {
                    prop_stack.push((otherwise, fin_stays, catch_stays));
                    prop_stack.push((then, fin_stays, catch_stays));
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => {
                    prop_stack.push((b, fin_stays, catch_stays));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        prop_stack.push((&c.body, fin_stays, catch_stays));
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let try_ptr = std::ptr::from_ref(n) as usize;
                    let inner_fin_stays = fin_stays
                        || finally_overrides.contains(&try_ptr)
                        || (catch_stays && finally_throws.contains(&try_ptr));
                    let mut any_own_catch_stays = false;
                    let mut has_catch_all = false;
                    for c in catches {
                        if c.type_classes.is_empty() {
                            has_catch_all = true;
                        }
                        let c_ptr = std::ptr::from_ref(c) as usize;
                        let c_stays = staying.contains(&c_ptr)
                            || inner_fin_stays
                            || (catch_stays && catch_can_throw.contains(&c_ptr));
                        if c_stays {
                            staying.insert(c_ptr);
                            any_own_catch_stays = true;
                        }
                    }
                    if let Some(f) = finally {
                        prop_stack.push((f, fin_stays, catch_stays));
                    }
                    for c in catches.iter().rev() {
                        prop_stack.push((&c.body, inner_fin_stays, catch_stays));
                    }
                    let body_catch_stays = if has_catch_all {
                        any_own_catch_stays
                    } else {
                        any_own_catch_stays || catch_stays
                    };
                    prop_stack.push((body, inner_fin_stays, body_catch_stays));
                }
            }
        }
    }

    staying
}

/// Compute all exact-`false`-invariant loop seed names (`flag_decl` and any
/// qualifying header phis in `candidate_phis`) in a single iterative pass over
/// `pre_assigns` and `loop_body` followed by an `O((V + E) log V)` Kahn worklist (`#147`).
pub(in crate::folds) fn collect_false_invariant_loop_seeds(
    flag_decl: Option<&str>,
    candidate_phis: &[String],
    pre_assigns: &[(String, Expr)],
    loop_body: &[SNode],
) -> Vec<String> {
    let mut tracked: BTreeSet<&str> = candidate_phis.iter().map(String::as_str).collect();
    if let Some(f) = flag_decl {
        tracked.insert(f);
    }
    if tracked.is_empty() {
        return Vec::new();
    }

    let (abrupt_seqs, _) = crate::folds::machines::async_fn::precompute_abrupt_seqs(loop_body);
    let staying_catches = precompute_loop_staying_catches(loop_body, &abrupt_seqs);

    let mut saw_pre: BTreeSet<&str> = BTreeSet::new();
    let mut writes_by_var: BTreeMap<&str, Vec<&Expr>> = BTreeMap::new();
    let mut disallowed: BTreeSet<&str> = BTreeSet::new();

    for (t, v) in pre_assigns {
        if let Some(&key) = tracked.get(t.as_str()) {
            saw_pre.insert(key);
            writes_by_var.entry(key).or_default().push(v);
        }
    }

    let mut stack: Vec<&[SNode]> = vec![loop_body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                            | Leaf::Assign { target, value } => {
                                if let Some(&key) = tracked.get(target.as_str()) {
                                    writes_by_var.entry(key).or_default().push(value);
                                }
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                if let Some(&key) = tracked.get(name.as_str()) {
                                    writes_by_var.entry(key).or_default().push(value);
                                }
                            }
                            Leaf::Decl { name, value, .. } => {
                                if let Some(&key) = tracked.get(name.as_str()) {
                                    match value {
                                        Some(v) => {
                                            writes_by_var.entry(key).or_default().push(v);
                                        }
                                        None => {
                                            disallowed.insert(key);
                                        }
                                    }
                                }
                            }
                            Leaf::Raw(
                                Stmt::CatchBind { name }
                                | Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            ) => {
                                if let Some(&key) = tracked.get(name.as_str()) {
                                    disallowed.insert(key);
                                }
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                if let Some(&key) = tracked.get(rest.as_str()) {
                                    disallowed.insert(key);
                                }
                                for (_, t) in keys {
                                    if let Some(&key) = tracked.get(t.as_str()) {
                                        disallowed.insert(key);
                                    }
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    if let Some(&key) = tracked.get(t.as_str()) {
                                        disallowed.insert(key);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    if let Some(&key) = tracked.get(binding.as_str()) {
                        disallowed.insert(key);
                    }
                    stack.push(body);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => {
                    stack.push(b);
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
                    for c in catches.iter().rev() {
                        if staying_catches.contains(&(std::ptr::from_ref(c) as usize)) {
                            if let Some(cb) = c.binding.as_deref()
                                && let Some(&key) = tracked.get(cb)
                            {
                                disallowed.insert(key);
                            }
                            stack.push(&c.body);
                        }
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    let mut false_set: BTreeSet<&str> = BTreeSet::new();
    let mut rem_deps: BTreeMap<&str, usize> = BTreeMap::new();
    let mut users: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut work: Vec<&str> = Vec::new();

    for &nm in &tracked {
        if disallowed.contains(nm) {
            continue;
        }
        let is_flag = flag_decl == Some(nm);
        if !is_flag && !saw_pre.contains(nm) {
            continue;
        }
        let mut has_false_lit = is_flag;
        let mut deps: BTreeSet<&str> = BTreeSet::new();
        let mut eligible = true;
        if let Some(vals) = writes_by_var.get(nm) {
            for v in vals {
                if matches!(v, Expr::Lit(Lit::Bool(false))) {
                    has_false_lit = true;
                } else if let Some(src) = pure_temp_name(v) {
                    if src != nm {
                        if let Some(&dep_key) = tracked.get(src) {
                            deps.insert(dep_key);
                        } else {
                            eligible = false;
                            break;
                        }
                    }
                } else {
                    eligible = false;
                    break;
                }
            }
        }
        if !eligible || (!has_false_lit && deps.is_empty()) {
            continue;
        }
        if deps.is_empty() {
            if false_set.insert(nm) {
                work.push(nm);
            }
        } else {
            rem_deps.insert(nm, deps.len());
            for d in deps {
                users.entry(d).or_default().push(nm);
            }
        }
    }

    while let Some(ready) = work.pop() {
        if let Some(us) = users.get(ready) {
            for &u in us {
                if false_set.contains(u) {
                    continue;
                }
                if let Some(rem) = rem_deps.get_mut(u) {
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 && false_set.insert(u) {
                        work.push(u);
                    }
                }
            }
        }
    }

    let mut emitted: BTreeSet<&str> = BTreeSet::new();
    let mut out: Vec<String> = Vec::new();
    if let Some(f) = flag_decl
        && false_set.contains(f)
        && emitted.insert(f)
    {
        out.push(f.to_string());
    }
    for p in candidate_phis {
        if false_set.contains(p.as_str()) && emitted.insert(p.as_str()) {
            out.push(p.clone());
        }
    }
    out
}

/// The iterator-cleanup handler check: every handler body performs an exact
/// 1-call `IteratorClose` sequence and rethrows its catch binding without
/// side-effecting stores.
#[cfg(test)]
pub(in crate::folds) fn cleanup_handlers_ok(catches: &[crate::structure::CatchClause]) -> bool {
    cleanup_handlers_ok_for_iters_with_flags(catches, None, &LoopDoneFlags::default(), false)
}

#[cfg(test)]
pub(in crate::folds) fn cleanup_handlers_ok_async(
    catches: &[crate::structure::CatchClause],
) -> bool {
    cleanup_handlers_ok_for_iters_with_flags(catches, None, &LoopDoneFlags::default(), true)
}

#[cfg(test)]
pub(in crate::folds) fn cleanup_handlers_ok_with_known_false_flags(
    catches: &[crate::structure::CatchClause],
    known_false_flags: &BTreeSet<String>,
) -> bool {
    let flags = LoopDoneFlags {
        exact_false: known_false_flags.clone(),
        falsy: BTreeSet::new(),
    };
    cleanup_handlers_ok_for_iters_with_flags(catches, None, &flags, false)
}

#[cfg(test)]
pub(in crate::folds) fn cleanup_handlers_ok_with_done_flags(
    catches: &[crate::structure::CatchClause],
    done_flags: &LoopDoneFlags,
) -> bool {
    cleanup_handlers_ok_for_iters_with_flags(catches, None, done_flags, false)
}

pub(in crate::folds) fn cleanup_handlers_ok_for_iters_with_flags(
    catches: &[crate::structure::CatchClause],
    allowed_iters: Option<&BTreeSet<String>>,
    done_flags: &LoopDoneFlags,
    allow_await: bool,
) -> bool {
    if allowed_iters.is_some_and(BTreeSet::is_empty) {
        return false;
    }
    !catches.is_empty()
        && catches.iter().all(|c| {
            let binding = c.binding.clone().unwrap_or_default();
            let mut counts = CleanupCounts::default();
            let mut has_rethrow = false;
            let mut bad = false;
            walk_cleanup_for_iters(
                &c.body,
                &binding,
                allowed_iters,
                done_flags,
                allow_await,
                &mut has_rethrow,
                &mut counts,
                &mut bad,
            );
            let await_ok = if allow_await {
                counts.await_count <= counts.return_call_count
            } else {
                counts.await_count == 0
            };
            let exact_cardinality = counts.return_call_count == 1
                && await_ok
                && ((counts.iter_op_return_count == 1 && counts.return_load_count == 0)
                    || (counts.iter_op_return_count == 0 && counts.return_load_count == 1));
            has_rethrow && exact_cardinality && !bad
        })
}

#[derive(Clone, Copy, Default)]
struct CleanupCounts {
    return_load_count: usize,
    return_call_count: usize,
    iter_op_return_count: usize,
    await_count: usize,
}

#[cfg(test)]
pub(in crate::folds) fn walk_cleanup(
    nodes: &[SNode],
    binding: &str,
    rethrow: &mut bool,
    return_load: &mut bool,
    bad: &mut bool,
) {
    let mut counts = CleanupCounts::default();
    walk_cleanup_for_iters(
        nodes,
        binding,
        None,
        &LoopDoneFlags::default(),
        false,
        rethrow,
        &mut counts,
        bad,
    );
    *return_load = counts.return_load_count > 0 || counts.iter_op_return_count > 0;
}

/// Top-level direct `.return` property load target temp name (`it.return` or `it["return"]`),
/// excluding compound/comparison expressions wrapping a `.return` load (#147).
pub(in crate::folds) fn expr_direct_return_load_target(e: &Expr) -> Option<&str> {
    match e {
        Expr::PropName { object, name, .. } if name == "return" => temp_name(object),
        Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
            match key.as_ref() {
                Expr::Lit(Lit::String(s)) if s == "return" => temp_name(object),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Resolve a pure SSA temp (`Expr::Temp`) or an unshadowed `CatchClause` binding
/// (`Expr::Ident`, which Stage-A emits for `ValueDef::ExceptionParam`), rejecting
/// all other `Expr::Ident` references (#147).
#[inline]
pub(in crate::folds) fn temp_or_catch_param_name<'a>(
    e: &'a Expr,
    catch_params: &BTreeSet<String>,
) -> Option<&'a str> {
    match e {
        Expr::Temp { name, .. } => Some(name.as_str()),
        Expr::Ident(name) if catch_params.contains(name) => Some(name.as_str()),
        _ => None,
    }
}

pub(in crate::folds) enum RetWrite {
    DirectLoad(String),
    TempCopy(String),
}

#[derive(Default)]
pub(in crate::folds) struct RetVarWrites {
    pub(in crate::folds) non_exc_writes: usize,
    pub(in crate::folds) has_other_write: bool,
    pub(in crate::folds) writes: Vec<RetWrite>,
}

impl RetVarWrites {
    pub(in crate::folds) fn record_value_write(&mut self, value: &Expr, non_exc: bool) {
        if non_exc {
            self.non_exc_writes += 1;
            if let Some(it) = expr_direct_return_load_target(value) {
                self.writes.push(RetWrite::DirectLoad(it.to_string()));
                return;
            }
        }
        if let Some(src) = pure_temp_name(value) {
            self.writes.push(RetWrite::TempCopy(src.to_string()));
        } else {
            self.has_other_write = true;
        }
    }

    pub(in crate::folds) fn record_disallowed_overwrite(&mut self) {
        self.has_other_write = true;
    }
}

/// Compute `return_fn_temps` purely in memory in `O((V + E) log V)`: a temp `nm`
/// joins iff it has `>= 1` non-exceptional write, zero non-return/non-copy writes
/// or local overwrites, every write is either a direct `.return` load on a member
/// of `allowed_targets` or a pure `Temp` copy from another member of `return_fn_temps`
/// (or self), and `nm` is grounded in at least one direct `.return` load (#147).
pub(in crate::folds) fn compute_return_fn_temps(
    ret_writes: &BTreeMap<String, RetVarWrites>,
    allowed_targets: &BTreeSet<String>,
) -> BTreeSet<String> {
    if allowed_targets.is_empty() {
        return BTreeSet::new();
    }
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    let mut forward_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut direct_seeds: Vec<String> = Vec::new();
    for (nm, info) in ret_writes {
        if info.non_exc_writes == 0 || info.has_other_write || info.writes.is_empty() {
            continue;
        }
        let mut has_direct = false;
        let all_plausible = info.writes.iter().all(|w| match w {
            RetWrite::DirectLoad(it) => {
                if allowed_targets.contains(it) {
                    has_direct = true;
                    true
                } else {
                    false
                }
            }
            RetWrite::TempCopy(_) => true,
        });
        if !all_plausible {
            continue;
        }
        candidates.insert(nm.clone());
        if has_direct {
            direct_seeds.push(nm.clone());
        }
        for w in &info.writes {
            if let RetWrite::TempCopy(src) = w
                && src != nm
            {
                forward_users
                    .entry(src.clone())
                    .or_default()
                    .push(nm.clone());
            }
        }
    }
    if candidates.is_empty() || direct_seeds.is_empty() {
        return BTreeSet::new();
    }

    let mut bad_q: Vec<String> = Vec::new();
    for nm in &candidates {
        if let Some(info) = ret_writes.get(nm)
            && info.writes.iter().any(
                |w| matches!(w, RetWrite::TempCopy(src) if src != nm && !candidates.contains(src)),
            )
        {
            bad_q.push(nm.clone());
        }
    }
    for b in &bad_q {
        candidates.remove(b);
    }
    while let Some(removed) = bad_q.pop() {
        if let Some(dsts) = forward_users.get(&removed) {
            for dst in dsts {
                if candidates.remove(dst) {
                    bad_q.push(dst.clone());
                }
            }
        }
    }
    if candidates.is_empty() {
        return BTreeSet::new();
    }

    let mut grounded: BTreeSet<String> = BTreeSet::new();
    let mut reach_q: Vec<String> = Vec::new();
    for s in direct_seeds {
        if candidates.contains(&s) && grounded.insert(s.clone()) {
            reach_q.push(s);
        }
    }
    while let Some(cur) = reach_q.pop() {
        if let Some(dsts) = forward_users.get(&cur) {
            for dst in dsts {
                if candidates.contains(dst) && grounded.insert(dst.clone()) {
                    reach_q.push(dst.clone());
                }
            }
        }
    }

    let mut ungrounded_q: Vec<String> = Vec::new();
    for nm in &grounded {
        if let Some(info) = ret_writes.get(nm)
            && info.writes.iter().any(
                |w| matches!(w, RetWrite::TempCopy(src) if src != nm && !grounded.contains(src)),
            )
        {
            ungrounded_q.push(nm.clone());
        }
    }
    for u in &ungrounded_q {
        grounded.remove(u);
    }
    while let Some(removed) = ungrounded_q.pop() {
        if let Some(dsts) = forward_users.get(&removed) {
            for dst in dsts {
                if grounded.remove(dst) {
                    ungrounded_q.push(dst.clone());
                }
            }
        }
    }
    grounded
}

pub(in crate::folds) fn close_copy_set_in_memory(
    copy_edges: &BTreeMap<String, Vec<String>>,
    set: &mut BTreeSet<String>,
) {
    let mut work: Vec<String> = set.iter().cloned().collect();
    while let Some(cur) = work.pop() {
        if let Some(dsts) = copy_edges.get(&cur) {
            for dst in dsts {
                if set.insert(dst.clone()) {
                    work.push(dst.clone());
                }
            }
        }
    }
}

#[derive(Default)]
struct RethrowVarWrites<'a> {
    non_exc_writes: usize,
    has_disallowed_write: bool,
    raw_values: Vec<&'a Expr>,
}

struct RethrowRegionEntry<'a> {
    slice: &'a [SNode],
    own_catch_binding: Option<String>,
    tin: usize,
    tout: usize,
    local_mentioned: BTreeSet<String>,
    local_phi_decls: BTreeSet<String>,
    local_disallowed: BTreeSet<String>,
    local_writes: BTreeMap<String, RethrowVarWrites<'a>>,
    child_trys: Vec<(usize, Vec<usize>)>,
}

impl<'a> RethrowRegionEntry<'a> {
    fn new(slice: &'a [SNode], own_catch_binding: Option<&str>) -> Self {
        let mut local_mentioned = BTreeSet::new();
        let own_cb = own_catch_binding
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if let Some(ref cb) = own_cb {
            local_mentioned.insert(cb.clone());
        }
        Self {
            slice,
            own_catch_binding: own_cb,
            tin: 0,
            tout: 0,
            local_mentioned,
            local_phi_decls: BTreeSet::new(),
            local_disallowed: BTreeSet::new(),
            local_writes: BTreeMap::new(),
            child_trys: Vec::new(),
        }
    }
}

/// Pre-indexed `O(|AST|)` region partition for rethrow-alias and catch-parameter
/// resolution across nested `Try.catches` without re-traversing descendant catch
/// subtrees at every ancestor level (#147).
pub(in crate::folds) struct RethrowRegionIndex<'a> {
    regions: Vec<RethrowRegionEntry<'a>>,
    tin_to_reg: Vec<usize>,
    catch_ptr_to_reg: BTreeMap<usize, usize>,
    global_disallowed_tins: BTreeMap<String, Vec<usize>>,
    global_phi_decl_tins: BTreeMap<String, Vec<usize>>,
    global_write_tins: BTreeMap<String, Vec<usize>>,
}

impl<'a> RethrowRegionIndex<'a> {
    pub(in crate::folds) fn build(
        root_nodes: &'a [SNode],
        root_catch_binding: Option<&str>,
    ) -> Self {
        enum BuildTask {
            Enter(usize),
            Leave(usize),
        }
        let record_expr_mentions = |root: &Expr, out: &mut BTreeSet<String>| {
            let mut estack = vec![root];
            while let Some(cur) = estack.pop() {
                if let Expr::Temp { name, .. } | Expr::Ident(name) = cur {
                    out.insert(name.clone());
                }
                estack.extend(expr_children(cur));
            }
        };

        let mut regions = vec![RethrowRegionEntry::new(root_nodes, root_catch_binding)];
        let mut tin_to_reg = Vec::new();
        let mut catch_ptr_to_reg = BTreeMap::new();
        let mut global_disallowed_tins: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut global_phi_decl_tins: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        let mut global_write_tins: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        let mut tasks = vec![BuildTask::Enter(0)];
        while let Some(task) = tasks.pop() {
            match task {
                BuildTask::Leave(reg_id) => {
                    regions[reg_id].tout = tin_to_reg.len();
                }
                BuildTask::Enter(reg_id) => {
                    let tin = tin_to_reg.len();
                    regions[reg_id].tin = tin;
                    tin_to_reg.push(reg_id);
                    tasks.push(BuildTask::Leave(reg_id));

                    let slice = regions[reg_id].slice;
                    let own_cb = regions[reg_id].own_catch_binding.clone();
                    let mut mentioned = std::mem::take(&mut regions[reg_id].local_mentioned);
                    let mut phi_decls = BTreeSet::new();
                    let mut disallowed = BTreeSet::new();
                    let mut writes_map: BTreeMap<String, RethrowVarWrites<'a>> = BTreeMap::new();
                    let mut child_trys: Vec<(usize, Vec<usize>)> = Vec::new();
                    let mut direct_child_regs: Vec<usize> = Vec::new();

                    let mut scan_stack: Vec<(&'a [SNode], bool)> = vec![(slice, false)];
                    while let Some((seq, in_try_finally)) = scan_stack.pop() {
                        for n in seq {
                            match n {
                                SNode::Stmts(leaves) => {
                                    for l in leaves {
                                        for e in leaf_exprs(l) {
                                            record_expr_mentions(e, &mut mentioned);
                                        }
                                        match l {
                                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                                mentioned.insert(name.clone());
                                                phi_decls.insert(name.clone());
                                            }
                                            Leaf::Raw(Stmt::CatchBind { name }) => {
                                                mentioned.insert(name.clone());
                                                if in_try_finally
                                                    || own_cb.as_deref() != Some(name.as_str())
                                                {
                                                    disallowed.insert(name.clone());
                                                }
                                            }
                                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                                mentioned.insert(name.clone());
                                                let entry =
                                                    writes_map.entry(name.clone()).or_default();
                                                entry.non_exc_writes += 1;
                                                entry.raw_values.push(value);
                                            }
                                            Leaf::Raw(Stmt::PhiAssign {
                                                target: name,
                                                value,
                                                exceptional,
                                                ..
                                            }) => {
                                                mentioned.insert(name.clone());
                                                let entry =
                                                    writes_map.entry(name.clone()).or_default();
                                                if !*exceptional {
                                                    entry.non_exc_writes += 1;
                                                }
                                                entry.raw_values.push(value);
                                            }
                                            Leaf::Decl { name, .. }
                                            | Leaf::Assign { target: name, .. }
                                            | Leaf::Raw(
                                                Stmt::LexStore { name, .. }
                                                | Stmt::GlobalStore { name, .. }
                                                | Stmt::ModuleStore { name, .. },
                                            ) => {
                                                mentioned.insert(name.clone());
                                                disallowed.insert(name.clone());
                                                writes_map
                                                    .entry(name.clone())
                                                    .or_default()
                                                    .has_disallowed_write = true;
                                            }
                                            Leaf::Destructure { keys, rest, .. } => {
                                                mentioned.insert(rest.clone());
                                                disallowed.insert(rest.clone());
                                                writes_map
                                                    .entry(rest.clone())
                                                    .or_default()
                                                    .has_disallowed_write = true;
                                                for (_, t) in keys {
                                                    mentioned.insert(t.clone());
                                                    disallowed.insert(t.clone());
                                                    writes_map
                                                        .entry(t.clone())
                                                        .or_default()
                                                        .has_disallowed_write = true;
                                                }
                                            }
                                            Leaf::ObjDestructure { keys, .. } => {
                                                for (_, t) in keys {
                                                    mentioned.insert(t.clone());
                                                    disallowed.insert(t.clone());
                                                    writes_map
                                                        .entry(t.clone())
                                                        .or_default()
                                                        .has_disallowed_write = true;
                                                }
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
                                    record_expr_mentions(cond, &mut mentioned);
                                    scan_stack.push((otherwise, in_try_finally));
                                    scan_stack.push((then, in_try_finally));
                                }
                                SNode::While { cond, body: b, .. } => {
                                    if let Some(c) = cond {
                                        record_expr_mentions(c, &mut mentioned);
                                    }
                                    scan_stack.push((b, in_try_finally));
                                }
                                SNode::DoWhile { body: b, cond, .. } => {
                                    record_expr_mentions(cond, &mut mentioned);
                                    scan_stack.push((b, in_try_finally));
                                }
                                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                                    scan_stack.push((b, in_try_finally));
                                }
                                SNode::ForOf {
                                    binding: b,
                                    iter: hdr,
                                    body,
                                    ..
                                }
                                | SNode::ForIn {
                                    binding: b,
                                    obj: hdr,
                                    body,
                                } => {
                                    record_expr_mentions(hdr, &mut mentioned);
                                    mentioned.insert(b.clone());
                                    disallowed.insert(b.clone());
                                    writes_map
                                        .entry(b.clone())
                                        .or_default()
                                        .has_disallowed_write = true;
                                    scan_stack.push((body, in_try_finally));
                                }
                                SNode::Try {
                                    body,
                                    catches,
                                    finally,
                                    ..
                                } => {
                                    let try_ptr = std::ptr::from_ref(n) as usize;
                                    let mut try_catch_regs = Vec::with_capacity(catches.len());
                                    for c in catches {
                                        if let Some(b) = c.binding.as_deref()
                                            && !b.is_empty()
                                        {
                                            mentioned.insert(b.to_string());
                                            disallowed.insert(b.to_string());
                                            writes_map
                                                .entry(b.to_string())
                                                .or_default()
                                                .has_disallowed_write = true;
                                        }
                                        let c_reg = regions.len();
                                        regions.push(RethrowRegionEntry::new(
                                            &c.body,
                                            c.binding.as_deref(),
                                        ));
                                        catch_ptr_to_reg
                                            .insert(std::ptr::from_ref(c) as usize, c_reg);
                                        try_catch_regs.push(c_reg);
                                        direct_child_regs.push(c_reg);
                                    }
                                    if !try_catch_regs.is_empty() {
                                        child_trys.push((try_ptr, try_catch_regs));
                                    }
                                    if let Some(f) = finally {
                                        scan_stack.push((f, true));
                                    }
                                    scan_stack.push((body, in_try_finally));
                                }
                                SNode::Switch { disc, cases } => {
                                    record_expr_mentions(disc, &mut mentioned);
                                    for c in cases.iter().rev() {
                                        for t in &c.tests {
                                            record_expr_mentions(t, &mut mentioned);
                                        }
                                        scan_stack.push((&c.body, in_try_finally));
                                    }
                                }
                                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                                }
                            }
                        }
                    }

                    for nm in &disallowed {
                        global_disallowed_tins
                            .entry(nm.clone())
                            .or_default()
                            .push(tin);
                        global_write_tins.entry(nm.clone()).or_default().push(tin);
                    }
                    for nm in &phi_decls {
                        global_phi_decl_tins
                            .entry(nm.clone())
                            .or_default()
                            .push(tin);
                    }
                    for nm in writes_map.keys() {
                        if !disallowed.contains(nm) {
                            global_write_tins.entry(nm.clone()).or_default().push(tin);
                        }
                    }

                    regions[reg_id].local_mentioned = mentioned;
                    regions[reg_id].local_phi_decls = phi_decls;
                    regions[reg_id].local_disallowed = disallowed;
                    regions[reg_id].local_writes = writes_map;
                    regions[reg_id].child_trys = child_trys;

                    for c_reg in direct_child_regs.into_iter().rev() {
                        tasks.push(BuildTask::Enter(c_reg));
                    }
                }
            }
        }

        Self {
            regions,
            tin_to_reg,
            catch_ptr_to_reg,
            global_disallowed_tins,
            global_phi_decl_tins,
            global_write_tins,
        }
    }

    #[inline]
    pub(in crate::folds) fn catch_reg_id(
        &self,
        c: &crate::structure::CatchClause,
    ) -> Option<usize> {
        self.catch_ptr_to_reg
            .get(&(std::ptr::from_ref(c) as usize))
            .copied()
    }

    fn has_tin_in_range(
        map: &BTreeMap<String, Vec<usize>>,
        nm: &str,
        lo: usize,
        hi: usize,
    ) -> bool {
        map.get(nm).is_some_and(|tins| {
            let idx = tins.partition_point(|&t| t < lo);
            idx < tins.len() && tins[idx] < hi
        })
    }

    #[cfg(test)]
    fn resolve_region(
        &self,
        reg_id: usize,
        active_seeds: &BTreeSet<String>,
        active_catch_params: &BTreeSet<String>,
        explicit_root_seeds: Option<(&[String], &BTreeSet<String>)>,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        self.resolve_region_opts(
            reg_id,
            active_seeds,
            active_catch_params,
            explicit_root_seeds,
            true,
        )
    }

    fn resolve_region_opts(
        &self,
        reg_id: usize,
        active_seeds: &BTreeSet<String>,
        active_catch_params: &BTreeSet<String>,
        explicit_root_seeds: Option<(&[String], &BTreeSet<String>)>,
        include_own_catch_seed: bool,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        let reg = &self.regions[reg_id];
        let tin = reg.tin;
        let tout = reg.tout;
        let own_seed_opt = if include_own_catch_seed {
            reg.own_catch_binding.as_deref()
        } else {
            None
        };

        let is_unmutated_in_subtree = |nm: &str| -> bool {
            !nm.is_empty()
                && !Self::has_tin_in_range(&self.global_disallowed_tins, nm, tin, tout)
                && !Self::has_tin_in_range(&self.global_write_tins, nm, tin, tout)
        };

        let mut unshadowed_catch_params = BTreeSet::new();
        for nm in &reg.local_mentioned {
            if (active_catch_params.contains(nm) || own_seed_opt == Some(nm.as_str()))
                && is_unmutated_in_subtree(nm)
            {
                unshadowed_catch_params.insert(nm.clone());
            }
        }
        if let Some(own) = own_seed_opt
            && is_unmutated_in_subtree(own)
        {
            unshadowed_catch_params.insert(own.to_string());
        }
        if let Some((_, root_params)) = explicit_root_seeds {
            for p in root_params {
                if is_unmutated_in_subtree(p) {
                    unshadowed_catch_params.insert(p.clone());
                }
            }
        }

        let mut direct_seeds: Vec<String> = Vec::new();
        let mut candidates: BTreeSet<String> = BTreeSet::new();
        let mut try_add_seed = |s: &str| {
            if is_unmutated_in_subtree(s)
                && !Self::has_tin_in_range(&self.global_phi_decl_tins, s, tin, tout)
                && candidates.insert(s.to_string())
            {
                direct_seeds.push(s.to_string());
            }
        };
        for nm in &reg.local_mentioned {
            if active_seeds.contains(nm) || own_seed_opt == Some(nm.as_str()) {
                try_add_seed(nm);
            }
        }
        if let Some(own) = own_seed_opt {
            try_add_seed(own);
        }
        if let Some((root_seeds, _)) = explicit_root_seeds {
            for s in root_seeds {
                try_add_seed(s);
            }
        }
        if direct_seeds.is_empty() {
            return (BTreeSet::new(), unshadowed_catch_params);
        }

        let mut parsed_srcs: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut forward_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (nm, info) in &reg.local_writes {
            if reg.local_disallowed.contains(nm)
                || info.has_disallowed_write
                || info.non_exc_writes == 0
                || info.raw_values.is_empty()
                || Self::has_tin_in_range(&self.global_disallowed_tins, nm, tin, tout)
            {
                continue;
            }
            let was_seed = active_seeds.contains(nm)
                || own_seed_opt == Some(nm.as_str())
                || explicit_root_seeds.is_some_and(|(rs, _)| rs.iter().any(|s| s == nm));
            if was_seed && Self::has_tin_in_range(&self.global_phi_decl_tins, nm, tin, tout) {
                continue;
            }
            let mut srcs = Vec::with_capacity(info.raw_values.len());
            let mut all_valid = true;
            for v in &info.raw_values {
                if let Some(src) = temp_or_catch_param_name(v, &unshadowed_catch_params) {
                    srcs.push(src.to_string());
                } else {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                continue;
            }
            if let Some(tins) = self.global_write_tins.get(nm) {
                let lo = tins.partition_point(|&t| t < tin + 1);
                let hi = tins.partition_point(|&t| t < tout);
                let desc = &tins[lo..hi];
                if desc.len() > 16 {
                    continue;
                }
                for &dtin in desc {
                    let dreg = &self.regions[self.tin_to_reg[dtin]];
                    let Some(dinfo) = dreg.local_writes.get(nm) else {
                        all_valid = false;
                        break;
                    };
                    if dinfo.has_disallowed_write {
                        all_valid = false;
                        break;
                    }
                    for dv in &dinfo.raw_values {
                        if let Some(src) = temp_or_catch_param_name(dv, &unshadowed_catch_params) {
                            srcs.push(src.to_string());
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                    if !all_valid {
                        break;
                    }
                }
            }
            if !all_valid {
                continue;
            }
            candidates.insert(nm.clone());
            for src in &srcs {
                if src != nm {
                    forward_users
                        .entry(src.clone())
                        .or_default()
                        .push(nm.clone());
                }
            }
            parsed_srcs.insert(nm.clone(), srcs);
        }

        let mut bad_q: Vec<String> = Vec::new();
        for (nm, srcs) in &parsed_srcs {
            if candidates.contains(nm)
                && srcs
                    .iter()
                    .any(|src| src != nm && !candidates.contains(src))
            {
                bad_q.push(nm.clone());
            }
        }
        for b in &bad_q {
            candidates.remove(b);
        }
        while let Some(removed) = bad_q.pop() {
            if let Some(dsts) = forward_users.get(&removed) {
                for dst in dsts {
                    if candidates.remove(dst) {
                        bad_q.push(dst.clone());
                    }
                }
            }
        }

        let mut grounded: BTreeSet<String> = BTreeSet::new();
        let mut reach_q: Vec<String> = Vec::new();
        for s in direct_seeds {
            if candidates.contains(&s) && grounded.insert(s.clone()) {
                reach_q.push(s);
            }
        }
        while let Some(cur) = reach_q.pop() {
            if let Some(dsts) = forward_users.get(&cur) {
                for dst in dsts {
                    if candidates.contains(dst) && grounded.insert(dst.clone()) {
                        reach_q.push(dst.clone());
                    }
                }
            }
        }

        let mut ungrounded_q: Vec<String> = Vec::new();
        for nm in &grounded {
            if let Some(srcs) = parsed_srcs.get(nm)
                && srcs.iter().any(|src| src != nm && !grounded.contains(src))
            {
                ungrounded_q.push(nm.clone());
            }
        }
        for u in &ungrounded_q {
            grounded.remove(u);
        }
        while let Some(removed) = ungrounded_q.pop() {
            if let Some(dsts) = forward_users.get(&removed) {
                for dst in dsts {
                    if grounded.remove(dst) {
                        ungrounded_q.push(dst.clone());
                    }
                }
            }
        }

        (grounded, unshadowed_catch_params)
    }

    /// Resolve structural `(rethrow_aliases, unshadowed_catch_params)` for all
    /// regions `0..regions.len()` in a single `O(|AST| log |AST|)` top-down DFS pass
    /// with an undo trail (#147).
    pub(in crate::folds) fn resolve_all_structural(
        &self,
        root_seeds: &[String],
        root_catch_params: &BTreeSet<String>,
    ) -> Vec<(BTreeSet<String>, BTreeSet<String>)> {
        self.resolve_all_with_mode(root_seeds, root_catch_params, true)
    }

    fn resolve_all_with_mode(
        &self,
        root_seeds: &[String],
        root_catch_params: &BTreeSet<String>,
        include_nested_catch_seeds: bool,
    ) -> Vec<(BTreeSet<String>, BTreeSet<String>)> {
        enum Undo {
            InsertSeed(String),
            RemoveSeed(String),
            InsertParam(String),
            RemoveParam(String),
        }
        enum Task {
            Enter(usize),
            Leave(usize),
        }
        let mut results = vec![(BTreeSet::new(), BTreeSet::new()); self.regions.len()];
        let mut active_seeds: BTreeSet<String> = root_seeds
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let mut active_params: BTreeSet<String> = root_catch_params
            .iter()
            .filter(|p| !p.is_empty())
            .cloned()
            .collect();
        let mut undo_stack: Vec<Undo> = Vec::new();
        let mut tasks = vec![Task::Enter(0)];

        while let Some(task) = tasks.pop() {
            match task {
                Task::Leave(mark) => {
                    while undo_stack.len() > mark {
                        match undo_stack.pop() {
                            Some(Undo::InsertSeed(s)) => {
                                active_seeds.insert(s);
                            }
                            Some(Undo::RemoveSeed(s)) => {
                                active_seeds.remove(&s);
                            }
                            Some(Undo::InsertParam(p)) => {
                                active_params.insert(p);
                            }
                            Some(Undo::RemoveParam(p)) => {
                                active_params.remove(&p);
                            }
                            None => break,
                        }
                    }
                }
                Task::Enter(reg_id) => {
                    let mark = undo_stack.len();
                    tasks.push(Task::Leave(mark));
                    let explicit = (reg_id == 0).then_some((root_seeds, root_catch_params));
                    let include_own = reg_id == 0 || include_nested_catch_seeds;
                    let (aliases, params) = self.resolve_region_opts(
                        reg_id,
                        &active_seeds,
                        &active_params,
                        explicit,
                        include_own,
                    );
                    let reg = &self.regions[reg_id];
                    for nm in reg
                        .local_disallowed
                        .iter()
                        .chain(reg.local_phi_decls.iter())
                        .chain(reg.local_writes.keys())
                    {
                        if !aliases.contains(nm) && active_seeds.remove(nm) {
                            undo_stack.push(Undo::InsertSeed(nm.clone()));
                        }
                        if active_params.remove(nm) {
                            undo_stack.push(Undo::InsertParam(nm.clone()));
                        }
                    }
                    if include_own
                        && let Some(own) = reg.own_catch_binding.as_deref()
                        && params.contains(own)
                        && active_params.insert(own.to_string())
                    {
                        undo_stack.push(Undo::RemoveParam(own.to_string()));
                    }
                    for a in &aliases {
                        if active_seeds.insert(a.clone()) {
                            undo_stack.push(Undo::RemoveSeed(a.clone()));
                        }
                    }
                    for (_, child_regs) in reg.child_trys.iter().rev() {
                        for &c_reg in child_regs.iter().rev() {
                            tasks.push(Task::Enter(c_reg));
                        }
                    }
                    results[reg_id] = (aliases, params);
                }
            }
        }
        results
    }
}

/// Compute grounded all-writes-must-preserve-exception rethrow aliases in
/// `O((V + E) log V)` worklist time (#147).
///
/// A variable `nm` joins the returned `(aliases, unshadowed_catch_params)` alias set
/// iff either:
/// - `nm` is an entry `seed` with zero local writes or shadowing overwrites in `nodes`, or
/// - `nm` has `>= 1` non-exceptional write, zero local overwrites or non-copy writes,
///   **every** write to `nm` copies from `aliases` (or self `nm`) via `Expr::Temp`
///   (or `Expr::Ident` strictly for an unshadowed `CatchClause` parameter), and `nm`
///   is transitively grounded in an unmutated entry seed.
#[cfg(test)]
pub(in crate::folds) fn compute_rethrow_aliases(
    nodes: &[SNode],
    seeds: &[String],
    own_catch_binding: Option<&str>,
    outer_catch_params: &BTreeSet<String>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let idx = RethrowRegionIndex::build(nodes, own_catch_binding);
    let active_seeds: BTreeSet<String> = seeds.iter().filter(|s| !s.is_empty()).cloned().collect();
    idx.resolve_region(
        0,
        &active_seeds,
        outer_catch_params,
        Some((seeds, outer_catch_params)),
    )
}

/// Propagate `nullish_temps` and `return_res_temps` in `O((V + E) log V)` via
/// reverse-dependency adjacency + worklists (zero whole-map fixpoint scans, #147).
pub(in crate::folds) fn compute_nullish_and_return_res_temps(
    write_exprs_by_name: &BTreeMap<String, Vec<&Expr>>,
    disallowed_overwrites: &BTreeSet<String>,
    local_declared_names: &BTreeSet<String>,
    allow_await: bool,
    classify_return_call: &dyn Fn(&Expr) -> CloseCallKind,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let is_unshadowed_undef_ident = |e: &Expr| -> bool {
        matches!(e, Expr::Ident(id) if id == "undefined" && !local_declared_names.contains("undefined"))
    };
    let is_base_nullish =
        |e: &Expr| -> bool { crate::expr::is_nullish_lit(e) || is_unshadowed_undef_ident(e) };
    let is_direct_return_call = |mut e: &Expr| -> bool {
        if allow_await && let Expr::Await { value, .. } = e {
            e = value;
        }
        classify_return_call(e) != CloseCallKind::None
    };

    // Stage 1: `nullish_temps` least fixpoint via Kahn reverse-dependency worklist.
    let mut nullish_temps: BTreeSet<String> = BTreeSet::new();
    let mut null_rem: BTreeMap<String, usize> = BTreeMap::new();
    let mut null_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut null_work: Vec<String> = Vec::new();
    for (nm, vals) in write_exprs_by_name {
        if vals.is_empty() || disallowed_overwrites.contains(nm) {
            continue;
        }
        let mut has_base_nullish = false;
        let mut deps: BTreeSet<&str> = BTreeSet::new();
        let mut eligible = true;
        for v in vals {
            if is_base_nullish(v) {
                has_base_nullish = true;
                continue;
            }
            if let Some(src) = pure_temp_name(v) {
                if src != nm {
                    deps.insert(src);
                }
            } else {
                eligible = false;
                break;
            }
        }
        if !eligible || (!has_base_nullish && deps.is_empty()) {
            continue;
        }
        if deps.is_empty() {
            if nullish_temps.insert(nm.clone()) {
                null_work.push(nm.clone());
            }
        } else {
            null_rem.insert(nm.clone(), deps.len());
            for d in deps {
                null_users
                    .entry(d.to_string())
                    .or_default()
                    .push(nm.clone());
            }
        }
    }
    while let Some(ready) = null_work.pop() {
        if let Some(users) = null_users.get(&ready) {
            for u in users {
                if nullish_temps.contains(u) {
                    continue;
                }
                if let Some(rem) = null_rem.get_mut(u) {
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 && nullish_temps.insert(u.clone()) {
                        null_work.push(u.clone());
                    }
                }
            }
        }
    }

    // Stage 2: `return_res_temps` least fixpoint via Kahn reverse-dependency worklist
    // over the now-complete `nullish_temps` set. Every write to `nm` must be a direct
    // `.return()` call, a nullish literal/`nullish_temps` temp, or a pure `Expr::Temp`
    // (optionally wrapped in `Expr::Await` when `allow_await`) in `return_res_temps`,
    // AND `nm` must be transitively grounded in `>= 1` direct `.return()` call (#147).
    let mut return_res_temps: BTreeSet<String> = BTreeSet::new();
    let mut res_rem: BTreeMap<String, usize> = BTreeMap::new();
    let mut res_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut res_work: Vec<String> = Vec::new();
    for (nm, vals) in write_exprs_by_name {
        if vals.is_empty() || disallowed_overwrites.contains(nm) || nullish_temps.contains(nm) {
            continue;
        }
        let mut has_direct_call = false;
        let mut deps: BTreeSet<&str> = BTreeSet::new();
        let mut eligible = true;
        for v in vals {
            if is_direct_return_call(v) {
                has_direct_call = true;
                continue;
            }
            if is_base_nullish(v) || pure_temp_name(v).is_some_and(|s| nullish_temps.contains(s)) {
                continue;
            }
            match v {
                Expr::Await { value, .. } if allow_await => {
                    if let Some(src) = pure_temp_name(value)
                        && src != nm
                    {
                        deps.insert(src);
                    } else {
                        eligible = false;
                        break;
                    }
                }
                other => {
                    if let Some(src) = pure_temp_name(other) {
                        if src != nm {
                            deps.insert(src);
                        }
                    } else {
                        eligible = false;
                        break;
                    }
                }
            }
        }
        if !eligible || (!has_direct_call && deps.is_empty()) {
            continue;
        }
        if deps.is_empty() {
            if return_res_temps.insert(nm.clone()) {
                res_work.push(nm.clone());
            }
        } else {
            res_rem.insert(nm.clone(), deps.len());
            for d in deps {
                res_users.entry(d.to_string()).or_default().push(nm.clone());
            }
        }
    }
    while let Some(ready) = res_work.pop() {
        if let Some(users) = res_users.get(&ready) {
            for u in users {
                if return_res_temps.contains(u) {
                    continue;
                }
                if let Some(rem) = res_rem.get_mut(u) {
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 && return_res_temps.insert(u.clone()) {
                        res_work.push(u.clone());
                    }
                }
            }
        }
    }

    (nullish_temps, return_res_temps)
}

/// Pure `TypeError` constructor and constructed-instance SSA temp sets (#147).
#[derive(Default)]
pub(in crate::folds) struct TypeErrorTemps {
    pub(in crate::folds) ctor_temps: BTreeSet<String>,
    pub(in crate::folds) obj_temps: BTreeSet<String>,
}

pub(in crate::folds) fn is_unshadowed_type_error_ctor(
    e: &Expr,
    local_declared_names: &BTreeSet<String>,
    ctor_temps: &BTreeSet<String>,
) -> bool {
    match e {
        Expr::Ident(id) => id == "TypeError" && !local_declared_names.contains("TypeError"),
        Expr::PropName { object, name, .. } => {
            matches!(object.as_ref(), Expr::GlobalThis) && name == "TypeError"
        }
        Expr::Temp { name, .. } => ctor_temps.contains(name),
        _ => false,
    }
}

pub(in crate::folds) fn is_pure_type_error_call(
    e: &Expr,
    local_declared_names: &BTreeSet<String>,
    ctor_temps: &BTreeSet<String>,
) -> bool {
    matches!(
        e,
        Expr::Call {
            callee,
            this: None,
            args,
            kind: erek_ir::op::CallKind::New | erek_ir::op::CallKind::Dynamic,
        } if is_unshadowed_type_error_ctor(callee, local_declared_names, ctor_temps)
            && args.iter().all(|a| matches!(a, Expr::Lit(_)))
    )
}

pub(in crate::folds) fn is_pure_type_error_throw_expr(
    e: &Expr,
    local_declared_names: &BTreeSet<String>,
    te_temps: &TypeErrorTemps,
) -> bool {
    is_pure_type_error_call(e, local_declared_names, &te_temps.ctor_temps)
        || pure_temp_name(e).is_some_and(|nm| te_temps.obj_temps.contains(nm))
}

/// Precompute single-definition immutable SSA `Stmt::Declare` temps holding the
/// unshadowed `TypeError` constructor or a pure `new TypeError(<lit>...)` object
/// in `O(|AST|)` time (#147).
pub(in crate::folds) fn compute_type_error_temps<'a>(
    nodes: &'a [SNode],
    local_declared_names: &BTreeSet<String>,
) -> TypeErrorTemps {
    let mut single_decl_rhs: BTreeMap<&'a str, &'a Expr> = BTreeMap::new();
    let mut disqualified: BTreeSet<&'a str> = BTreeSet::new();
    let mark_other_write =
        |nm: &'a str, single: &mut BTreeMap<&'a str, &'a Expr>, bad: &mut BTreeSet<&'a str>| {
            single.remove(nm);
            bad.insert(nm);
        };
    let mut stack: Vec<&'a [SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                if disqualified.contains(name.as_str())
                                    || single_decl_rhs.contains_key(name.as_str())
                                {
                                    mark_other_write(name, &mut single_decl_rhs, &mut disqualified);
                                } else {
                                    single_decl_rhs.insert(name.as_str(), value);
                                }
                            }
                            Leaf::Raw(
                                Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::PhiAssign { target: name, .. }
                                | Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            )
                            | Leaf::Decl { name, .. }
                            | Leaf::Assign { target: name, .. } => {
                                mark_other_write(name, &mut single_decl_rhs, &mut disqualified);
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                mark_other_write(rest, &mut single_decl_rhs, &mut disqualified);
                                for (_, t) in keys {
                                    mark_other_write(t, &mut single_decl_rhs, &mut disqualified);
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    mark_other_write(t, &mut single_decl_rhs, &mut disqualified);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    mark_other_write(binding, &mut single_decl_rhs, &mut disqualified);
                    stack.push(body);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        if let Some(b) = c.binding.as_deref() {
                            mark_other_write(b, &mut single_decl_rhs, &mut disqualified);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    let empty_ctors = BTreeSet::new();
    let mut ctor_temps: BTreeSet<String> = BTreeSet::new();
    let mut ctor_users: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut work: Vec<&str> = Vec::new();
    for (&nm, &rhs) in &single_decl_rhs {
        if is_unshadowed_type_error_ctor(rhs, local_declared_names, &empty_ctors) {
            if ctor_temps.insert(nm.to_string()) {
                work.push(nm);
            }
        } else if let Some(src) = pure_temp_name(rhs)
            && src != nm
        {
            ctor_users.entry(src).or_default().push(nm);
        }
    }
    while let Some(ready) = work.pop() {
        if let Some(users) = ctor_users.get(ready) {
            for &u in users {
                if ctor_temps.insert(u.to_string()) {
                    work.push(u);
                }
            }
        }
    }

    let mut obj_temps: BTreeSet<String> = BTreeSet::new();
    let mut obj_users: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut obj_work: Vec<&str> = Vec::new();
    for (&nm, &rhs) in &single_decl_rhs {
        if ctor_temps.contains(nm) {
            continue;
        }
        if is_pure_type_error_call(rhs, local_declared_names, &ctor_temps) {
            if obj_temps.insert(nm.to_string()) {
                obj_work.push(nm);
            }
        } else if let Some(src) = pure_temp_name(rhs)
            && src != nm
        {
            obj_users.entry(src).or_default().push(nm);
        }
    }
    while let Some(ready) = obj_work.pop() {
        if let Some(users) = obj_users.get(ready) {
            for &u in users {
                if obj_temps.insert(u.to_string()) {
                    obj_work.push(u);
                }
            }
        }
    }

    TypeErrorTemps {
        ctor_temps,
        obj_temps,
    }
}

struct CleanupExprEnv<'a> {
    return_fn_temps: &'a BTreeSet<String>,
    return_res_temps: &'a BTreeSet<String>,
    local_declared_names: &'a BTreeSet<String>,
    nullish_temps: &'a BTreeSet<String>,
    type_error_temps: &'a TypeErrorTemps,
    allowed_iters: Option<&'a BTreeSet<String>>,
    allow_await: bool,
    classify_return_call: &'a dyn Fn(&Expr) -> CloseCallKind,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal cleanup walker threads iterator filters, done flags, await mode, and counters"
)]
fn walk_cleanup_for_iters(
    nodes: &[SNode],
    binding: &str,
    allowed_iters: Option<&BTreeSet<String>>,
    done_flags: &LoopDoneFlags,
    allow_await: bool,
    rethrow: &mut bool,
    counts: &mut CleanupCounts,
    bad: &mut bool,
) {
    let mut local_declared_names: BTreeSet<String> = BTreeSet::new();
    let mut catch_bind_names: Vec<String> = Vec::new();
    let mut nested_catch_bindings: BTreeSet<String> = BTreeSet::new();
    let mut closed_iters: BTreeSet<String> = BTreeSet::new();
    let mut write_exprs_by_name: BTreeMap<String, Vec<&Expr>> = BTreeMap::new();
    let mut raw_copy_pairs: Vec<(String, &Expr)> = Vec::new();
    let mut ret_writes: BTreeMap<String, RetVarWrites> = BTreeMap::new();
    let mut disallowed_overwrites: BTreeSet<String> = BTreeSet::new();
    let mut non_catch_overwrites: BTreeSet<String> = BTreeSet::new();

    let mut scan_stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = scan_stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            let (_, _, targets) = expr_check_return_loads(e, allowed_iters);
                            for t in targets {
                                closed_iters.insert(t);
                            }
                        }
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                local_declared_names.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::CatchBind { name }) => {
                                local_declared_names.insert(name.clone());
                                catch_bind_names.push(name.clone());
                                disallowed_overwrites.insert(name.clone());
                                ret_writes
                                    .entry(name.clone())
                                    .or_default()
                                    .record_disallowed_overwrite();
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                local_declared_names.insert(name.clone());
                                write_exprs_by_name
                                    .entry(name.clone())
                                    .or_default()
                                    .push(value);
                                ret_writes
                                    .entry(name.clone())
                                    .or_default()
                                    .record_value_write(value, true);
                                raw_copy_pairs.push((name.clone(), value));
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                target: name,
                                value,
                                exceptional,
                                ..
                            }) => {
                                write_exprs_by_name
                                    .entry(name.clone())
                                    .or_default()
                                    .push(value);
                                if !*exceptional {
                                    raw_copy_pairs.push((name.clone(), value));
                                }
                                ret_writes
                                    .entry(name.clone())
                                    .or_default()
                                    .record_value_write(value, !*exceptional);
                            }
                            Leaf::Decl { name, .. } => {
                                local_declared_names.insert(name.clone());
                                disallowed_overwrites.insert(name.clone());
                                non_catch_overwrites.insert(name.clone());
                                ret_writes
                                    .entry(name.clone())
                                    .or_default()
                                    .record_disallowed_overwrite();
                            }
                            Leaf::Assign { target: name, .. }
                            | Leaf::Raw(
                                Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            ) => {
                                disallowed_overwrites.insert(name.clone());
                                non_catch_overwrites.insert(name.clone());
                                ret_writes
                                    .entry(name.clone())
                                    .or_default()
                                    .record_disallowed_overwrite();
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                local_declared_names.insert(rest.clone());
                                disallowed_overwrites.insert(rest.clone());
                                non_catch_overwrites.insert(rest.clone());
                                ret_writes
                                    .entry(rest.clone())
                                    .or_default()
                                    .record_disallowed_overwrite();
                                for (_, t) in keys {
                                    local_declared_names.insert(t.clone());
                                    disallowed_overwrites.insert(t.clone());
                                    non_catch_overwrites.insert(t.clone());
                                    ret_writes
                                        .entry(t.clone())
                                        .or_default()
                                        .record_disallowed_overwrite();
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    disallowed_overwrites.insert(t.clone());
                                    non_catch_overwrites.insert(t.clone());
                                    ret_writes
                                        .entry(t.clone())
                                        .or_default()
                                        .record_disallowed_overwrite();
                                }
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
                    let (_, _, targets) = expr_check_return_loads(cond, allowed_iters);
                    for t in targets {
                        closed_iters.insert(t);
                    }
                    scan_stack.push(otherwise);
                    scan_stack.push(then);
                }
                SNode::While { cond, body: b, .. } => {
                    if let Some(c) = cond {
                        let (_, _, targets) = expr_check_return_loads(c, allowed_iters);
                        for t in targets {
                            closed_iters.insert(t);
                        }
                    }
                    scan_stack.push(b);
                }
                SNode::DoWhile { body: b, cond, .. } => {
                    let (_, _, targets) = expr_check_return_loads(cond, allowed_iters);
                    for t in targets {
                        closed_iters.insert(t);
                    }
                    scan_stack.push(b);
                }
                SNode::ForOf {
                    binding: b,
                    iter: hdr_e,
                    body,
                    ..
                }
                | SNode::ForIn {
                    binding: b,
                    obj: hdr_e,
                    body,
                } => {
                    let (_, _, targets) = expr_check_return_loads(hdr_e, allowed_iters);
                    for t in targets {
                        closed_iters.insert(t);
                    }
                    local_declared_names.insert(b.clone());
                    disallowed_overwrites.insert(b.clone());
                    non_catch_overwrites.insert(b.clone());
                    ret_writes
                        .entry(b.clone())
                        .or_default()
                        .record_disallowed_overwrite();
                    scan_stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => scan_stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        scan_stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        if let Some(b) = c.binding.as_deref() {
                            local_declared_names.insert(b.to_string());
                            nested_catch_bindings.insert(b.to_string());
                            disallowed_overwrites.insert(b.to_string());
                            ret_writes
                                .entry(b.to_string())
                                .or_default()
                                .record_disallowed_overwrite();
                        }
                        scan_stack.push(&c.body);
                    }
                    scan_stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    let (_, _, targets) = expr_check_return_loads(disc, allowed_iters);
                    for t in targets {
                        closed_iters.insert(t);
                    }
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            let (_, _, targets) = expr_check_return_loads(t, allowed_iters);
                            for it in targets {
                                closed_iters.insert(it);
                            }
                        }
                        scan_stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    if allowed_iters.is_none() && closed_iters.len() > 1 {
        *bad = true;
    }

    let own_catch_opt = (!binding.is_empty()).then_some(binding);
    let seed_vec: Vec<String> = own_catch_opt.iter().map(|s| (*s).to_string()).collect();
    let empty_catch_params: BTreeSet<String> = BTreeSet::new();
    let rethrow_index = RethrowRegionIndex::build(nodes, own_catch_opt);
    let region_rethrow_sets = rethrow_index.resolve_all_structural(&seed_vec, &empty_catch_params);
    let (aliases_set, reg0_catch_params) = region_rethrow_sets[0].clone();
    let aliases: Vec<String> = aliases_set.iter().cloned().collect();
    local_declared_names.extend(aliases_set.iter().cloned());

    let mut all_catch_param_names = reg0_catch_params.clone();
    for cb in nested_catch_bindings.iter().chain(catch_bind_names.iter()) {
        if !cb.is_empty() && !non_catch_overwrites.contains(cb) {
            all_catch_param_names.insert(cb.clone());
        }
    }
    let mut copy_edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (dst, val) in &raw_copy_pairs {
        if !non_catch_overwrites.contains(dst)
            && let Some(src) = temp_or_catch_param_name(val, &all_catch_param_names)
        {
            copy_edges
                .entry(src.to_string())
                .or_default()
                .push(dst.clone());
        }
    }
    let mut inner_catch_bindings = nested_catch_bindings;
    for cb in catch_bind_names {
        if cb != binding && !aliases_set.contains(&cb) {
            inner_catch_bindings.insert(cb);
        }
    }
    close_copy_set_in_memory(&copy_edges, &mut inner_catch_bindings);

    let effective_targets: BTreeSet<String> = match allowed_iters {
        Some(set) => set.clone(),
        None if closed_iters.len() == 1 => closed_iters.clone(),
        None => BTreeSet::new(),
    };
    let return_fn_temps = compute_return_fn_temps(&ret_writes, &effective_targets);

    let recv_ok = |recv: &Expr| -> bool {
        match allowed_iters {
            Some(set) => temp_name(recv).is_some_and(|nm| set.contains(nm)),
            None => temp_name(recv).is_some_and(|nm| closed_iters.contains(nm)),
        }
    };
    let classify_return_call = |e: &Expr| -> CloseCallKind {
        match e {
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } if recv_ok(obj) => CloseCallKind::VmIterReturnOp,
            Expr::Call {
                callee,
                this,
                args,
                kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            } => {
                let is_ret = match callee.as_ref() {
                    Expr::Temp { name, .. } => {
                        return_fn_temps.contains(name)
                            && this.as_deref().is_some_and(recv_ok)
                            && args.is_empty()
                    }
                    Expr::PropName { object, name, .. } => {
                        name == "return"
                            && recv_ok(object)
                            && this.as_deref().is_none_or(recv_ok)
                            && args.is_empty()
                    }
                    Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
                        matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
                            && recv_ok(object)
                            && this.as_deref().is_none_or(recv_ok)
                            && args.is_empty()
                    }
                    _ => false,
                };
                if is_ret {
                    CloseCallKind::ExplicitCall
                } else {
                    CloseCallKind::None
                }
            }
            _ => CloseCallKind::None,
        }
    };

    let (nullish_temps, return_res_temps) = compute_nullish_and_return_res_temps(
        &write_exprs_by_name,
        &disallowed_overwrites,
        &local_declared_names,
        allow_await,
        &classify_return_call,
    );

    let type_error_temps = compute_type_error_temps(nodes, &local_declared_names);

    let env = CleanupExprEnv {
        return_fn_temps: &return_fn_temps,
        return_res_temps: &return_res_temps,
        local_declared_names: &local_declared_names,
        nullish_temps: &nullish_temps,
        type_error_temps: &type_error_temps,
        allowed_iters,
        allow_await,
        classify_return_call: &classify_return_call,
    };

    let mut region_counts = vec![CleanupCounts::default(); region_rethrow_sets.len()];
    let mut stack: Vec<(&[SNode], usize)> = vec![(nodes, 0)];
    while let Some((seq, reg_id)) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::Throw(e)) => {
                                let (reg_aliases, reg_catch_params) = &region_rethrow_sets[reg_id];
                                let valid_throw = if reg_id == 0 {
                                    temp_or_catch_param_name(e, &all_catch_param_names).is_some_and(
                                        |nm| {
                                            reg_aliases.contains(nm)
                                                || inner_catch_bindings.contains(nm)
                                        },
                                    ) || is_pure_type_error_throw_expr(
                                        e,
                                        &local_declared_names,
                                        &type_error_temps,
                                    )
                                } else {
                                    temp_or_catch_param_name(e, reg_catch_params)
                                        .is_some_and(|nm| reg_aliases.contains(nm))
                                };
                                if valid_throw
                                    && cleanup_expr_ok(e, &env, &mut region_counts[reg_id], false)
                                {
                                    if reg_id == 0
                                        && temp_or_catch_param_name(e, reg_catch_params)
                                            .is_some_and(|nm| reg_aliases.contains(nm))
                                    {
                                        *rethrow = true;
                                    }
                                } else {
                                    *bad = true;
                                }
                            }
                            Leaf::Raw(Stmt::Return(_)) => {
                                *bad = true;
                            }
                            Leaf::Raw(Stmt::Declare { value, .. }) => {
                                let (_, foreign, _) = expr_check_return_loads(value, allowed_iters);
                                if foreign
                                    || !cleanup_expr_ok(
                                        value,
                                        &env,
                                        &mut region_counts[reg_id],
                                        true,
                                    )
                                {
                                    *bad = true;
                                }
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                value, exceptional, ..
                            }) => {
                                let (_, foreign, _) = expr_check_return_loads(value, allowed_iters);
                                if foreign
                                    || (*exceptional
                                        && !crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                            value,
                                        ))
                                    || !cleanup_expr_ok(
                                        value,
                                        &env,
                                        &mut region_counts[reg_id],
                                        !*exceptional,
                                    )
                                {
                                    *bad = true;
                                }
                            }
                            Leaf::Raw(Stmt::Expr(e)) => {
                                let (_, foreign, _) = expr_check_return_loads(e, allowed_iters);
                                if foreign
                                    || !cleanup_expr_ok(e, &env, &mut region_counts[reg_id], true)
                                {
                                    *bad = true;
                                }
                            }
                            Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) => {
                                let (_, foreign, _) = expr_check_return_loads(value, allowed_iters);
                                let valid_res = pure_temp_name(value).is_some_and(|nm| {
                                    return_res_temps.contains(nm) || effective_targets.contains(nm)
                                });
                                if foreign
                                    || !valid_res
                                    || !cleanup_expr_ok(
                                        value,
                                        &env,
                                        &mut region_counts[reg_id],
                                        false,
                                    )
                                {
                                    *bad = true;
                                }
                            }
                            Leaf::Assign { .. }
                            | Leaf::Decl { .. }
                            | Leaf::Destructure { .. }
                            | Leaf::ObjDestructure { .. }
                            | Leaf::Raw(
                                Stmt::StoreProp { .. }
                                | Stmt::StoreIndex { .. }
                                | Stmt::StoreDyn { .. }
                                | Stmt::DefineMethod { .. }
                                | Stmt::StorePrivate { .. }
                                | Stmt::StoreSuper { .. }
                                | Stmt::LexStore { .. }
                                | Stmt::GlobalStore { .. }
                                | Stmt::ModuleStore { .. }
                                | Stmt::Fallback { .. }
                                | Stmt::Debugger,
                            ) => *bad = true,
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    let (_, foreign, _) = expr_check_return_loads(cond, allowed_iters);
                    if foreign || !cleanup_expr_ok(cond, &env, &mut region_counts[reg_id], false) {
                        *bad = true;
                    }
                    stack.push((otherwise, reg_id));
                    stack.push((then, reg_id));
                }
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Continue { .. } => {
                    *bad = true;
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push((body, reg_id)),
                SNode::Switch { disc, cases } => {
                    let (_, foreign, _) = expr_check_return_loads(disc, allowed_iters);
                    if foreign || !cleanup_expr_ok(disc, &env, &mut region_counts[reg_id], false) {
                        *bad = true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests
                            .iter()
                            .any(|t| !cleanup_expr_ok(t, &env, &mut region_counts[reg_id], false))
                        {
                            *bad = true;
                        }
                        stack.push((&c.body, reg_id));
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        *bad = true;
                        stack.push((f, reg_id));
                    }
                    for c in catches.iter().rev() {
                        if let Some(catch_reg) = rethrow_index.catch_reg_id(c) {
                            stack.push((&c.body, catch_reg));
                        } else {
                            *bad = true;
                        }
                    }
                    stack.push((body, reg_id));
                }
                SNode::Break { .. } | SNode::Honest(_) => {}
            }
        }
    }
    let nested_catches_ok = region_counts[1..].iter().all(|c| {
        let c_await_ok = if allow_await {
            c.await_count <= c.return_call_count
        } else {
            c.await_count == 0
        };
        c_await_ok
            && c.return_call_count <= 1
            && c.return_load_count <= 1
            && c.iter_op_return_count <= 1
            && (c.return_load_count + c.iter_op_return_count == c.return_call_count)
    });
    if !nested_catches_ok {
        *bad = true;
    }
    *counts = region_counts.swap_remove(0);
    let main_await_ok = if allow_await {
        counts.await_count <= counts.return_call_count
    } else {
        counts.await_count == 0
    };
    let exact_cardinality = counts.return_call_count == 1
        && main_await_ok
        && ((counts.iter_op_return_count == 1 && counts.return_load_count == 0)
            || (counts.iter_op_return_count == 0 && counts.return_load_count == 1));
    let reg0_rethrow_seeds: BTreeSet<String> = seed_vec
        .into_iter()
        .filter(|s| aliases_set.contains(s))
        .collect();
    if !*bad
        && exact_cardinality
        && !verify_iterator_close_flow(
            nodes,
            &IteratorCloseFlowEnv {
                allowed_iters: &effective_targets,
                return_fn_temps: &return_fn_temps,
                return_res_temps: &return_res_temps,
                nullish_temps: &nullish_temps,
                inner_err_phis: &inner_catch_bindings,
                catch_param_names: &all_catch_param_names,
                done_flags,
                allow_await,
                classify_return_call: &classify_return_call,
                mode: CloseCompletionMode::OuterRethrow {
                    seeds: &reg0_rethrow_seeds,
                    aliases: &aliases,
                },
            },
        )
    {
        *bad = true;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::folds) enum CloseCallKind {
    None,
    VmIterReturnOp,
    ExplicitCall,
}

#[cfg(test)]
thread_local! {
    static LAST_SIM_NODE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::folds) fn last_verify_iterator_close_sim_node_visits() -> usize {
    LAST_SIM_NODE_VISITS.with(std::cell::Cell::get)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetState {
    Callable,
    CallableFnResult,
    CallablePrimResult,
    CallableNullResult,
    CallableUndefinedResult,
    NonCallable,
    Undefined,
    Null,
}

impl RetState {
    fn is_callable_return_fn(self) -> bool {
        matches!(
            self,
            RetState::Callable
                | RetState::CallableFnResult
                | RetState::CallablePrimResult
                | RetState::CallableNullResult
                | RetState::CallableUndefinedResult
        )
    }

    fn is_callable_or_non_callable(self) -> bool {
        self.is_callable_return_fn() || self == RetState::NonCallable
    }

    fn is_non_object_return_res(self) -> bool {
        matches!(
            self,
            RetState::CallablePrimResult
                | RetState::CallableNullResult
                | RetState::CallableUndefinedResult
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CloseVal<'a> {
    Bool(bool),
    RetCallable,
    RetNonCallable,
    TypeofRetNonCallable,
    PendingAsyncRes,
    ObjReturnRes,
    FnReturnRes,
    PrimReturnRes,
    TypeofPrimReturnRes,
    IterObj,
    Undefined,
    Null,
    Hole,
    ErrObj,
    Str(&'a str),
    TruthyUnknown,
    FalsyUnknown,
    Unknown,
}

impl CloseVal<'_> {
    fn is_unknown_like(self) -> bool {
        matches!(
            self,
            CloseVal::PendingAsyncRes
                | CloseVal::Unknown
                | CloseVal::TruthyUnknown
                | CloseVal::FalsyUnknown
        )
    }

    fn is_definitely_js_object(self) -> bool {
        matches!(
            self,
            CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
        )
    }

    fn is_definitely_non_object(self) -> bool {
        matches!(
            self,
            CloseVal::PrimReturnRes
                | CloseVal::Undefined
                | CloseVal::Null
                | CloseVal::Bool(_)
                | CloseVal::Str(_)
                | CloseVal::TypeofRetNonCallable
                | CloseVal::TypeofPrimReturnRes
        )
    }
}

pub(in crate::folds) enum CloseCompletionMode<'a> {
    OuterRethrow {
        seeds: &'a BTreeSet<String>,
        aliases: &'a [String],
    },
    NormalFallthrough,
}

pub(in crate::folds) struct IteratorCloseFlowEnv<'a> {
    pub(in crate::folds) allowed_iters: &'a BTreeSet<String>,
    pub(in crate::folds) return_fn_temps: &'a BTreeSet<String>,
    pub(in crate::folds) return_res_temps: &'a BTreeSet<String>,
    pub(in crate::folds) nullish_temps: &'a BTreeSet<String>,
    pub(in crate::folds) inner_err_phis: &'a BTreeSet<String>,
    pub(in crate::folds) catch_param_names: &'a BTreeSet<String>,
    pub(in crate::folds) done_flags: &'a LoopDoneFlags,
    pub(in crate::folds) allow_await: bool,
    pub(in crate::folds) classify_return_call: &'a dyn Fn(&Expr) -> CloseCallKind,
    pub(in crate::folds) mode: CloseCompletionMode<'a>,
}

pub(in crate::folds) fn verify_iterator_close_flow<'a>(
    nodes: &'a [SNode],
    flow_env: &IteratorCloseFlowEnv<'_>,
) -> bool {
    #[cfg(test)]
    LAST_SIM_NODE_VISITS.with(|c| c.set(0));

    let return_fn_temps = flow_env.return_fn_temps;
    let return_res_temps = flow_env.return_res_temps;
    let nullish_temps = flow_env.nullish_temps;
    let inner_err_phis = flow_env.inner_err_phis;
    let done_flags = flow_env.done_flags;
    let classify_return_call = flow_env.classify_return_call;
    let empty_seeds = BTreeSet::new();
    let (outer_seeds, outer_aliases): (&BTreeSet<String>, &[String]) = match flow_env.mode {
        CloseCompletionMode::OuterRethrow { seeds, aliases } => (seeds, aliases),
        CloseCompletionMode::NormalFallthrough => (&empty_seeds, &[]),
    };
    let outer_alias_set: BTreeSet<&str> = outer_aliases.iter().map(String::as_str).collect();
    if return_fn_temps
        .iter()
        .any(|nm| inner_err_phis.contains(nm) || outer_alias_set.contains(nm.as_str()))
    {
        return false;
    }

    // 1. Collect local declared/written names (to guard unshadowed `Ident("undefined")`
    //    and prevent seeding locally reassigned `known_false_flags`).
    let mut local_declared_names: BTreeSet<String> = BTreeSet::new();
    let mut locally_written_names: BTreeSet<String> = BTreeSet::new();
    let mut rw_stack: Vec<&'a [SNode]> = vec![nodes];
    while let Some(seq) = rw_stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name })
                            | Leaf::Decl { name, .. }
                            | Leaf::Raw(Stmt::Declare { name, .. }) => {
                                local_declared_names.insert(name.clone());
                                locally_written_names.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::PhiAssign { target: name, .. }) => {
                                locally_written_names.insert(name.clone());
                            }
                            Leaf::Raw(
                                Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            )
                            | Leaf::Assign { target: name, .. } => {
                                locally_written_names.insert(name.clone());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                local_declared_names.insert(rest.clone());
                                locally_written_names.insert(rest.clone());
                                for (_, t) in keys {
                                    local_declared_names.insert(t.clone());
                                    locally_written_names.insert(t.clone());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    locally_written_names.insert(t.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    rw_stack.push(otherwise);
                    rw_stack.push(then);
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    local_declared_names.insert(binding.clone());
                    locally_written_names.insert(binding.clone());
                    rw_stack.push(body);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => rw_stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        rw_stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        if let Some(b) = c.binding.as_deref() {
                            local_declared_names.insert(b.to_string());
                            locally_written_names.insert(b.to_string());
                        }
                        rw_stack.push(&c.body);
                    }
                    rw_stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        rw_stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    let _ = nullish_temps;
    let type_error_temps = compute_type_error_temps(nodes, &local_declared_names);

    // Unshadowed `Expr::Ident("undefined")` denotes the immutable global `undefined` (#147).
    let is_unshadowed_undef_ident = |e: &Expr| -> bool {
        matches!(e, Expr::Ident(id) if id == "undefined" && !local_declared_names.contains("undefined"))
    };
    let is_boolean_ctor = |callee: &Expr| -> bool {
        matches!(callee, Expr::Ident(id) if id == "Boolean")
            || matches!(
                callee,
                Expr::PropName { object: g, name: gn, .. }
                    if matches!(g.as_ref(), Expr::GlobalThis) && gn == "Boolean"
            )
    };
    let is_return_prop_load = |e: &Expr| -> bool {
        match e {
            Expr::PropDyn { key, .. } | Expr::PropIndex { index: key, .. } => {
                matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
            }
            Expr::PropName { name, .. } => name == "return",
            _ => false,
        }
    };
    let is_return_load_node = |e: &Expr| -> bool {
        is_return_prop_load(e)
            || matches!(
                e,
                Expr::Iter {
                    op: IterOp::Return,
                    ..
                }
            )
    };

    // 2. Exact 4-state JS abstract value operations
    //    (`RetState::{Callable, NonCallable, Undefined, Null}`, #147).
    //    - `CloseVal::RetNonCallable` is an abstract non-nullish non-callable value
    //      covering both falsy (`0`, `false`, `""`, `0n`) and truthy (`1`, `{}`)
    //      non-callables simultaneously, so truthiness is `None` (`Unknown`) and
    //      equality is definite `false` ONLY against `Undefined` / `Null` / `Hole`.
    //    - `CloseVal::TypeofRetNonCallable` is `typeof r` on `RetNonCallable`
    //      (non-empty string != `"function"` and != `"undefined"`).
    //    - A thrown JS value (`CloseVal::ErrObj`) may be falsy or nullish
    //      (`throw 0`, `throw null`, `throw undefined`), so its truthiness is `None`
    //      and equality is `Some(false)` ONLY against the VM `CloseVal::Hole` sentinel.
    fn val_to_truthy(v: CloseVal<'_>) -> Option<bool> {
        match v {
            CloseVal::Bool(b) => Some(b),
            CloseVal::RetCallable
            | CloseVal::ObjReturnRes
            | CloseVal::FnReturnRes
            | CloseVal::IterObj
            | CloseVal::TypeofRetNonCallable
            | CloseVal::TypeofPrimReturnRes
            | CloseVal::TruthyUnknown => Some(true),
            CloseVal::Undefined | CloseVal::Null | CloseVal::Hole | CloseVal::FalsyUnknown => {
                Some(false)
            }
            CloseVal::Str(s) => Some(!s.is_empty()),
            CloseVal::RetNonCallable
            | CloseVal::PendingAsyncRes
            | CloseVal::PrimReturnRes
            | CloseVal::ErrObj
            | CloseVal::Unknown => None,
        }
    }
    fn eval_typeof(v: CloseVal<'_>) -> CloseVal<'static> {
        match v {
            CloseVal::RetCallable | CloseVal::FnReturnRes => CloseVal::Str("function"),
            CloseVal::ObjReturnRes | CloseVal::IterObj | CloseVal::Null => CloseVal::Str("object"),
            CloseVal::RetNonCallable => CloseVal::TypeofRetNonCallable,
            CloseVal::PrimReturnRes => CloseVal::TypeofPrimReturnRes,
            CloseVal::TypeofRetNonCallable | CloseVal::TypeofPrimReturnRes | CloseVal::Str(_) => {
                CloseVal::Str("string")
            }
            CloseVal::Undefined => CloseVal::Str("undefined"),
            CloseVal::Bool(_) => CloseVal::Str("boolean"),
            CloseVal::PendingAsyncRes
            | CloseVal::Hole
            | CloseVal::ErrObj
            | CloseVal::TruthyUnknown
            | CloseVal::FalsyUnknown
            | CloseVal::Unknown => CloseVal::Unknown,
        }
    }
    fn eval_strict_eq(a: CloseVal<'_>, b: CloseVal<'_>) -> Option<bool> {
        if a.is_unknown_like() || b.is_unknown_like() {
            return None;
        }
        match (a, b) {
            (CloseVal::ErrObj, CloseVal::Hole) | (CloseVal::Hole, CloseVal::ErrObj) => Some(false),
            (CloseVal::ErrObj, _) | (_, CloseVal::ErrObj) => None,
            (CloseVal::TypeofRetNonCallable, CloseVal::Str("function" | "undefined"))
            | (CloseVal::Str("function" | "undefined"), CloseVal::TypeofRetNonCallable) => {
                Some(false)
            }
            (
                CloseVal::TypeofRetNonCallable,
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole | CloseVal::Bool(_),
            )
            | (
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole | CloseVal::Bool(_),
                CloseVal::TypeofRetNonCallable,
            ) => Some(false),
            (CloseVal::TypeofRetNonCallable, x) | (x, CloseVal::TypeofRetNonCallable)
                if x.is_definitely_js_object() =>
            {
                Some(false)
            }
            (CloseVal::TypeofRetNonCallable, _) | (_, CloseVal::TypeofRetNonCallable) => None,
            (CloseVal::TypeofPrimReturnRes, CloseVal::Str("object" | "function"))
            | (CloseVal::Str("object" | "function"), CloseVal::TypeofPrimReturnRes) => Some(false),
            (
                CloseVal::TypeofPrimReturnRes,
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole | CloseVal::Bool(_),
            )
            | (
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole | CloseVal::Bool(_),
                CloseVal::TypeofPrimReturnRes,
            ) => Some(false),
            (CloseVal::TypeofPrimReturnRes, x) | (x, CloseVal::TypeofPrimReturnRes)
                if x.is_definitely_js_object() =>
            {
                Some(false)
            }
            (CloseVal::TypeofPrimReturnRes, _) | (_, CloseVal::TypeofPrimReturnRes) => None,
            (
                CloseVal::RetNonCallable,
                CloseVal::Undefined
                | CloseVal::Null
                | CloseVal::Hole
                | CloseVal::RetCallable
                | CloseVal::FnReturnRes,
            )
            | (
                CloseVal::Undefined
                | CloseVal::Null
                | CloseVal::Hole
                | CloseVal::RetCallable
                | CloseVal::FnReturnRes,
                CloseVal::RetNonCallable,
            ) => Some(false),
            (CloseVal::RetNonCallable, _) | (_, CloseVal::RetNonCallable) => None,
            (CloseVal::PrimReturnRes, CloseVal::Undefined | CloseVal::Null | CloseVal::Hole)
            | (CloseVal::Undefined | CloseVal::Null | CloseVal::Hole, CloseVal::PrimReturnRes) => {
                Some(false)
            }
            (CloseVal::PrimReturnRes, x) | (x, CloseVal::PrimReturnRes)
                if x.is_definitely_js_object() =>
            {
                Some(false)
            }
            (CloseVal::PrimReturnRes, _) | (_, CloseVal::PrimReturnRes) => None,
            (CloseVal::Bool(x), CloseVal::Bool(y)) => Some(x == y),
            (CloseVal::Undefined, CloseVal::Undefined)
            | (CloseVal::Null, CloseVal::Null)
            | (CloseVal::Hole, CloseVal::Hole) => Some(true),
            (CloseVal::Str(x), CloseVal::Str(y)) => Some(x == y),
            (x, y) if x.is_definitely_js_object() && y.is_definitely_js_object() => None,
            (
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Undefined
                | CloseVal::Null
                | CloseVal::Hole
                | CloseVal::Bool(_)
                | CloseVal::Str(_),
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Undefined
                | CloseVal::Null
                | CloseVal::Hole
                | CloseVal::Bool(_)
                | CloseVal::Str(_),
            ) => Some(false),
            _ => None,
        }
    }
    fn eval_loose_eq(a: CloseVal<'_>, b: CloseVal<'_>) -> Option<bool> {
        if a.is_unknown_like() || b.is_unknown_like() {
            return None;
        }
        match (a, b) {
            (CloseVal::ErrObj, CloseVal::Hole) | (CloseVal::Hole, CloseVal::ErrObj) => Some(false),
            (CloseVal::ErrObj, _) | (_, CloseVal::ErrObj) => None,
            (CloseVal::TypeofRetNonCallable, CloseVal::Str("function" | "undefined"))
            | (CloseVal::Str("function" | "undefined"), CloseVal::TypeofRetNonCallable) => {
                Some(false)
            }
            (
                CloseVal::TypeofRetNonCallable | CloseVal::TypeofPrimReturnRes,
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole,
            )
            | (
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole,
                CloseVal::TypeofRetNonCallable | CloseVal::TypeofPrimReturnRes,
            ) => Some(false),
            (CloseVal::TypeofRetNonCallable, _) | (_, CloseVal::TypeofRetNonCallable) => None,
            (CloseVal::TypeofPrimReturnRes, CloseVal::Str("object" | "function"))
            | (CloseVal::Str("object" | "function"), CloseVal::TypeofPrimReturnRes) => Some(false),
            (CloseVal::TypeofPrimReturnRes, _) | (_, CloseVal::TypeofPrimReturnRes) => None,
            (
                CloseVal::RetNonCallable | CloseVal::PrimReturnRes,
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole,
            )
            | (
                CloseVal::Undefined | CloseVal::Null | CloseVal::Hole,
                CloseVal::RetNonCallable | CloseVal::PrimReturnRes,
            ) => Some(false),
            (CloseVal::RetNonCallable | CloseVal::PrimReturnRes, _)
            | (_, CloseVal::RetNonCallable | CloseVal::PrimReturnRes) => None,
            (CloseVal::Undefined | CloseVal::Null, CloseVal::Undefined | CloseVal::Null) => {
                Some(true)
            }
            (CloseVal::Hole, CloseVal::Hole) => Some(true),
            (
                CloseVal::Undefined | CloseVal::Null,
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Bool(_)
                | CloseVal::Str(_)
                | CloseVal::Hole,
            )
            | (
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Bool(_)
                | CloseVal::Str(_)
                | CloseVal::Hole,
                CloseVal::Undefined | CloseVal::Null,
            ) => Some(false),
            (
                CloseVal::Hole,
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Bool(_)
                | CloseVal::Str(_),
            )
            | (
                CloseVal::RetCallable
                | CloseVal::ObjReturnRes
                | CloseVal::FnReturnRes
                | CloseVal::IterObj
                | CloseVal::Bool(_)
                | CloseVal::Str(_),
                CloseVal::Hole,
            ) => Some(false),
            (CloseVal::Bool(x), CloseVal::Bool(y)) => Some(x == y),
            (CloseVal::Str(x), CloseVal::Str(y)) => Some(x == y),
            _ => None,
        }
    }
    fn eval_logical<'b>(
        op: crate::sugar::LogicalOp,
        l: CloseVal<'b>,
        r: CloseVal<'b>,
    ) -> CloseVal<'b> {
        match op {
            crate::sugar::LogicalOp::And => match val_to_truthy(l) {
                Some(false) => l,
                Some(true) => r,
                None => {
                    if val_to_truthy(r) == Some(false) {
                        CloseVal::FalsyUnknown
                    } else {
                        CloseVal::Unknown
                    }
                }
            },
            crate::sugar::LogicalOp::Or => match val_to_truthy(l) {
                Some(true) => l,
                Some(false) => r,
                None => {
                    if val_to_truthy(r) == Some(true) {
                        CloseVal::TruthyUnknown
                    } else {
                        CloseVal::Unknown
                    }
                }
            },
            crate::sugar::LogicalOp::Nullish => match l {
                CloseVal::Undefined | CloseVal::Null => r,
                CloseVal::ErrObj => CloseVal::Unknown,
                v if v.is_unknown_like() => CloseVal::Unknown,
                other => other,
            },
        }
    }

    let eval_expr = |root: &'a Expr,
                     ret_state: RetState,
                     base_env: &BTreeMap<String, CloseVal<'a>>,
                     local_var_idx: &BTreeMap<String, usize>,
                     vars: &[CloseVal<'a>]|
     -> CloseVal<'a> {
        let ret_val = match ret_state {
            RetState::Callable
            | RetState::CallableFnResult
            | RetState::CallablePrimResult
            | RetState::CallableNullResult
            | RetState::CallableUndefinedResult => CloseVal::RetCallable,
            RetState::NonCallable => CloseVal::RetNonCallable,
            RetState::Undefined => CloseVal::Undefined,
            RetState::Null => CloseVal::Null,
        };
        let unwrapped_call_res = match ret_state {
            RetState::Callable => CloseVal::ObjReturnRes,
            RetState::CallableFnResult => CloseVal::FnReturnRes,
            RetState::CallablePrimResult => CloseVal::PrimReturnRes,
            RetState::CallableNullResult => CloseVal::Null,
            RetState::CallableUndefinedResult => CloseVal::Undefined,
            RetState::NonCallable | RetState::Undefined | RetState::Null => CloseVal::Unknown,
        };
        enum EStep<'b> {
            Visit(&'b Expr),
            FinishTruthy(bool),
            FinishTypeOf,
            FinishAwait,
            FinishCmp(CmpOp),
            FinishLogical(crate::sugar::LogicalOp),
            FinishCond,
        }
        let mut steps = vec![EStep::Visit(root)];
        let mut vals: Vec<CloseVal<'a>> = Vec::new();
        while let Some(step) = steps.pop() {
            match step {
                EStep::FinishTruthy(negate) => {
                    let v = vals.pop().unwrap_or(CloseVal::Unknown);
                    vals.push(
                        val_to_truthy(v).map_or(CloseVal::Unknown, |b| CloseVal::Bool(b ^ negate)),
                    );
                }
                EStep::FinishTypeOf => {
                    let v = vals.pop().unwrap_or(CloseVal::Unknown);
                    vals.push(eval_typeof(v));
                }
                EStep::FinishAwait => {
                    let v = vals.pop().unwrap_or(CloseVal::Unknown);
                    let out = if v == CloseVal::PendingAsyncRes {
                        unwrapped_call_res
                    } else {
                        CloseVal::Unknown
                    };
                    vals.push(out);
                }
                EStep::FinishCmp(op) => {
                    let r = vals.pop().unwrap_or(CloseVal::Unknown);
                    let l = vals.pop().unwrap_or(CloseVal::Unknown);
                    let res = match op {
                        CmpOp::StrictEq => eval_strict_eq(l, r),
                        CmpOp::StrictNotEq => eval_strict_eq(l, r).map(|b| !b),
                        CmpOp::Eq => eval_loose_eq(l, r),
                        CmpOp::NotEq => eval_loose_eq(l, r).map(|b| !b),
                        _ => None,
                    };
                    vals.push(res.map_or(CloseVal::Unknown, CloseVal::Bool));
                }
                EStep::FinishLogical(op) => {
                    let r = vals.pop().unwrap_or(CloseVal::Unknown);
                    let l = vals.pop().unwrap_or(CloseVal::Unknown);
                    vals.push(eval_logical(op, l, r));
                }
                EStep::FinishCond => {
                    let el = vals.pop().unwrap_or(CloseVal::Unknown);
                    let th = vals.pop().unwrap_or(CloseVal::Unknown);
                    let c = vals.pop().unwrap_or(CloseVal::Unknown);
                    let out = match val_to_truthy(c) {
                        Some(true) => th,
                        Some(false) => el,
                        None => {
                            if th == el {
                                th
                            } else {
                                CloseVal::Unknown
                            }
                        }
                    };
                    vals.push(out);
                }
                EStep::Visit(e) => {
                    if is_return_prop_load(e) {
                        vals.push(ret_val);
                        continue;
                    }
                    let call_kind = classify_return_call(e);
                    if call_kind != CloseCallKind::None {
                        let call_val = if ret_state.is_callable_return_fn() {
                            if flow_env.allow_await && call_kind == CloseCallKind::ExplicitCall {
                                CloseVal::PendingAsyncRes
                            } else {
                                unwrapped_call_res
                            }
                        } else {
                            CloseVal::Unknown
                        };
                        vals.push(call_val);
                        continue;
                    }
                    match e {
                        Expr::Await { value, .. } if flow_env.allow_await => {
                            steps.push(EStep::FinishAwait);
                            steps.push(EStep::Visit(value));
                        }
                        Expr::Lit(Lit::Bool(b)) => vals.push(CloseVal::Bool(*b)),
                        Expr::Lit(Lit::Undefined) => vals.push(CloseVal::Undefined),
                        Expr::Lit(Lit::Null) => vals.push(CloseVal::Null),
                        Expr::Lit(Lit::Hole) => vals.push(CloseVal::Hole),
                        Expr::Lit(Lit::String(s)) => vals.push(CloseVal::Str(s.as_str())),
                        _ if is_unshadowed_undef_ident(e) => vals.push(CloseVal::Undefined),
                        Expr::Temp { name, .. } | Expr::Ident(name) => {
                            let val = if let Some(&slot) = local_var_idx.get(name.as_str()) {
                                vars.get(slot).copied().unwrap_or(CloseVal::Unknown)
                            } else {
                                base_env
                                    .get(name.as_str())
                                    .copied()
                                    .unwrap_or(CloseVal::Unknown)
                            };
                            vals.push(val);
                        }
                        Expr::Unary {
                            op: UnOp::IsTrue | UnOp::JumpNez,
                            operand,
                        } => {
                            steps.push(EStep::FinishTruthy(false));
                            steps.push(EStep::Visit(operand));
                        }
                        Expr::Unary {
                            op: UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                            operand,
                        } => {
                            steps.push(EStep::FinishTruthy(true));
                            steps.push(EStep::Visit(operand));
                        }
                        Expr::Unary {
                            op: UnOp::TypeOf,
                            operand,
                        } => {
                            steps.push(EStep::FinishTypeOf);
                            steps.push(EStep::Visit(operand));
                        }
                        Expr::Call {
                            callee,
                            this: None,
                            args,
                            kind,
                        } if !matches!(kind, erek_ir::op::CallKind::New)
                            && is_boolean_ctor(callee)
                            && args.len() == 1 =>
                        {
                            steps.push(EStep::FinishTruthy(false));
                            steps.push(EStep::Visit(&args[0]));
                        }
                        Expr::Compare { op, left, right } => {
                            steps.push(EStep::FinishCmp(*op));
                            steps.push(EStep::Visit(right));
                            steps.push(EStep::Visit(left));
                        }
                        Expr::Logical { op, left, right } => {
                            steps.push(EStep::FinishLogical(*op));
                            steps.push(EStep::Visit(right));
                            steps.push(EStep::Visit(left));
                        }
                        Expr::Conditional {
                            cond,
                            then_expr,
                            else_expr,
                        } => {
                            steps.push(EStep::FinishCond);
                            steps.push(EStep::Visit(else_expr));
                            steps.push(EStep::Visit(then_expr));
                            steps.push(EStep::Visit(cond));
                        }
                        _ => vals.push(CloseVal::Unknown),
                    }
                }
            }
        }
        vals.pop().unwrap_or(CloseVal::Unknown)
    };

    #[derive(Clone, Copy, Default)]
    struct ExprCloseMetrics {
        calls: usize,
        awaits: usize,
        saw_vm_op: bool,
    }

    // Single-pass expression verifier + `.return()` call / `await` counter:
    // - Disallows any `.return` property load or `.return()` call inside
    //   `Expr::Logical` (`&&`, `||`, `??`) or `Expr::Conditional` (`? :`).
    // - Requires `.return()` invocation (`CloseCallKind != None`) to appear ONLY
    //   at unconditionally evaluated top-level statement value position.
    // - Permits `Expr::Await` ONLY when `flow_env.allow_await` is true, at top-level
    //   statement value position outside short-circuit operators, and strictly wrapping
    //   a direct `.return()` call or a pure `Expr::Temp` in `return_res_temps` (#147).
    let check_and_count_expr = |root: &Expr, allow_top_call: bool| -> Option<ExprCloseMetrics> {
        let mut out = ExprCloseMetrics::default();
        let mut estack: Vec<(&Expr, bool, bool)> = vec![(root, allow_top_call, false)];
        while let Some((e, at_top_call_pos, in_short_circuit)) = estack.pop() {
            let call_kind = classify_return_call(e);
            if call_kind != CloseCallKind::None {
                if !at_top_call_pos || in_short_circuit {
                    return None;
                }
                out.calls += 1;
                if call_kind == CloseCallKind::VmIterReturnOp {
                    out.saw_vm_op = true;
                }
            }
            if in_short_circuit && is_return_load_node(e) {
                return None;
            }
            match e {
                Expr::Await { value, .. } => {
                    if !flow_env.allow_await
                        || !at_top_call_pos
                        || in_short_circuit
                        || call_kind != CloseCallKind::None
                    {
                        return None;
                    }
                    let is_ret_call = classify_return_call(value) != CloseCallKind::None;
                    let is_ret_res =
                        pure_temp_name(value).is_some_and(|nm| return_res_temps.contains(nm));
                    if !is_ret_call && !is_ret_res {
                        return None;
                    }
                    out.awaits += 1;
                    estack.push((value, is_ret_call, false));
                }
                Expr::Logical { left, right, .. } => {
                    estack.push((right, false, true));
                    estack.push((left, false, true));
                }
                Expr::Conditional {
                    cond,
                    then_expr,
                    else_expr,
                } => {
                    estack.push((else_expr, false, true));
                    estack.push((then_expr, false, true));
                    estack.push((cond, false, true));
                }
                _ => {
                    for ch in expr_children(e) {
                        estack.push((ch, false, in_short_circuit));
                    }
                }
            }
        }
        Some(out)
    };

    // Region-local bottom-up metric precomputation (do NOT sum `Try.catches`
    // into `Try` region metrics, while still precomputing every node inside
    // `Try.catches` so each AST node is visited `O(1)` times; #147).
    #[derive(Clone, Copy, Default)]
    struct RegionMetrics {
        calls: usize,
        awaits: usize,
        throws: usize,
        tinos: usize,
        saw_vm_op: bool,
    }
    impl RegionMetrics {
        fn add_assign(&mut self, rhs: Self) {
            self.calls += rhs.calls;
            self.awaits += rhs.awaits;
            self.throws += rhs.throws;
            self.tinos += rhs.tinos;
            self.saw_vm_op |= rhs.saw_vm_op;
        }
    }
    enum MetricTask<'b> {
        Enter(&'b SNode),
        Leave(&'b SNode, RegionMetrics),
    }
    let mut node_metrics: BTreeMap<usize, RegionMetrics> = BTreeMap::new();
    let mut mstack: Vec<MetricTask<'_>> = nodes.iter().rev().map(MetricTask::Enter).collect();
    while let Some(task) = mstack.pop() {
        match task {
            MetricTask::Enter(n) => match n {
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Continue { .. } => return false,
                SNode::Try {
                    finally: Some(_), ..
                } => return false,
                SNode::Break { .. } | SNode::Honest(_) => {
                    node_metrics.insert(std::ptr::from_ref(n) as usize, RegionMetrics::default());
                }
                SNode::Stmts(ls) => {
                    let mut m = RegionMetrics::default();
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::Declare { value, .. })
                            | Leaf::Raw(Stmt::PhiAssign {
                                value,
                                exceptional: false,
                                ..
                            })
                            | Leaf::Assign { value, .. }
                            | Leaf::Raw(Stmt::Expr(value)) => {
                                let Some(em) = check_and_count_expr(value, true) else {
                                    return false;
                                };
                                m.calls += em.calls;
                                m.awaits += em.awaits;
                                m.saw_vm_op |= em.saw_vm_op;
                            }
                            other => {
                                for e in leaf_exprs(other) {
                                    let Some(em) = check_and_count_expr(e, false) else {
                                        return false;
                                    };
                                    m.calls += em.calls;
                                    m.awaits += em.awaits;
                                    m.saw_vm_op |= em.saw_vm_op;
                                }
                            }
                        }
                        match l {
                            Leaf::Raw(Stmt::Throw(_)) => m.throws += 1,
                            Leaf::Raw(Stmt::ThrowIfNotObject { .. }) => m.tinos += 1,
                            _ => {}
                        }
                    }
                    node_metrics.insert(std::ptr::from_ref(n) as usize, m);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                    mstack.push(MetricTask::Leave(n, RegionMetrics::default()));
                    for ch in b.iter().rev() {
                        mstack.push(MetricTask::Enter(ch));
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally: None,
                    ..
                } => {
                    mstack.push(MetricTask::Leave(n, RegionMetrics::default()));
                    for c in catches.iter().rev() {
                        for ch in c.body.iter().rev() {
                            mstack.push(MetricTask::Enter(ch));
                        }
                    }
                    for ch in body.iter().rev() {
                        mstack.push(MetricTask::Enter(ch));
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    let Some(em) = check_and_count_expr(cond, false) else {
                        return false;
                    };
                    let head_m = RegionMetrics {
                        calls: em.calls,
                        awaits: em.awaits,
                        saw_vm_op: em.saw_vm_op,
                        ..RegionMetrics::default()
                    };
                    mstack.push(MetricTask::Leave(n, head_m));
                    for ch in otherwise.iter().rev() {
                        mstack.push(MetricTask::Enter(ch));
                    }
                    for ch in then.iter().rev() {
                        mstack.push(MetricTask::Enter(ch));
                    }
                }
                SNode::Switch { disc, cases } => {
                    let Some(dem) = check_and_count_expr(disc, false) else {
                        return false;
                    };
                    let mut head_m = RegionMetrics {
                        calls: dem.calls,
                        awaits: dem.awaits,
                        saw_vm_op: dem.saw_vm_op,
                        ..RegionMetrics::default()
                    };
                    for case in cases {
                        for t in &case.tests {
                            let Some(tem) = check_and_count_expr(t, false) else {
                                return false;
                            };
                            head_m.calls += tem.calls;
                            head_m.awaits += tem.awaits;
                            head_m.saw_vm_op |= tem.saw_vm_op;
                        }
                    }
                    mstack.push(MetricTask::Leave(n, head_m));
                    for case in cases.iter().rev() {
                        for ch in case.body.iter().rev() {
                            mstack.push(MetricTask::Enter(ch));
                        }
                    }
                }
            },
            MetricTask::Leave(n, mut m) => {
                let add_slice =
                    |sub: &[SNode],
                     acc: &mut RegionMetrics,
                     map: &BTreeMap<usize, RegionMetrics>| {
                        for ch in sub {
                            if let Some(&cm) = map.get(&(std::ptr::from_ref(ch) as usize)) {
                                acc.add_assign(cm);
                            }
                        }
                    };
                match n {
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                        add_slice(b, &mut m, &node_metrics);
                    }
                    SNode::Try { body, catches, .. } => {
                        for c in catches {
                            let mut cm = RegionMetrics::default();
                            add_slice(&c.body, &mut cm, &node_metrics);
                            if cm.calls > 1
                                || cm.awaits > cm.calls
                                || (!flow_env.allow_await && cm.awaits > 0)
                            {
                                return false;
                            }
                        }
                        add_slice(body, &mut m, &node_metrics);
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        add_slice(then, &mut m, &node_metrics);
                        add_slice(otherwise, &mut m, &node_metrics);
                    }
                    SNode::Switch { cases, .. } => {
                        for case in cases {
                            add_slice(&case.body, &mut m, &node_metrics);
                        }
                    }
                    _ => {}
                }
                node_metrics.insert(std::ptr::from_ref(n) as usize, m);
            }
        }
    }

    let node_metrics_of = |n: &SNode| -> RegionMetrics {
        node_metrics
            .get(&(std::ptr::from_ref(n) as usize))
            .copied()
            .unwrap_or_default()
    };
    let count_region_metrics = |sub: &[SNode]| -> RegionMetrics {
        let mut acc = RegionMetrics::default();
        for ch in sub {
            acc.add_assign(node_metrics_of(ch));
        }
        acc
    };

    let reg0_metrics = count_region_metrics(nodes);
    if reg0_metrics.awaits > reg0_metrics.calls
        || (!flow_env.allow_await && reg0_metrics.awaits > 0)
    {
        return false;
    }

    // 3. Structural loop ban and `Switch` nullishness check across Region 0 and
    //    all nested catches, plus `If` pointer collection in Region 0 for the
    //    flow-sensitive `HasCaughtErr` polarity check (#147).
    let mut reg0_ifs: Vec<(usize, &'a [SNode], &'a [SNode])> = Vec::new();
    let mut vstack: Vec<(&'a [SNode], bool, bool)> = vec![(nodes, true, false)];
    while let Some((seq, is_reg0, parent_later_call)) = vstack.pop() {
        let mut suffix_has_call = vec![false; seq.len() + 1];
        for i in (0..seq.len()).rev() {
            suffix_has_call[i] = suffix_has_call[i + 1] || node_metrics_of(&seq[i]).calls > 0;
        }
        for (idx, n) in seq.iter().enumerate() {
            let later_call = parent_later_call || suffix_has_call[idx + 1];
            match n {
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Continue { .. } => return false,
                SNode::Stmts(_) | SNode::Break { .. } | SNode::Honest(_) => {}
                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                    vstack.push((b, is_reg0, later_call));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if finally.is_some() {
                        return false;
                    }
                    for c in catches.iter().rev() {
                        vstack.push((&c.body, false, false));
                    }
                    vstack.push((body, is_reg0, later_call));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    if is_reg0 && !inner_err_phis.is_empty() {
                        reg0_ifs.push((
                            std::ptr::from_ref(n) as usize,
                            then.as_slice(),
                            otherwise.as_slice(),
                        ));
                    }
                    vstack.push((otherwise, is_reg0, later_call));
                    vstack.push((then, is_reg0, later_call));
                }
                SNode::Switch { cases, .. } => {
                    let mut default_count = 0usize;
                    for c in cases {
                        if c.tests.is_empty() {
                            default_count += 1;
                            if default_count > 1 {
                                return false;
                            }
                        }
                    }
                    for c in cases.iter().rev() {
                        vstack.push((&c.body, is_reg0, later_call));
                    }
                }
            }
        }
    }

    // 4. Flow-sensitive per-state abstract execution of Region 0 and EVERY nested
    //    catch region in `O(|AST|)` total time (#147).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum SimOutcome<'a> {
        Fallthrough,
        Break(Option<&'a str>),
        RethrowTarget,
        PropagatedInnerErr,
        NonCallableTypeError,
        NonCallableCallTypeError,
        ResultTypeError,
        CaughtByEnclosingTry,
        AbruptOther,
        Invalid,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SimState<'a> {
        calls: usize,
        awaits: usize,
        ret_loads: u8,
        outcome: SimOutcome<'a>,
        inner_err_caught: bool,
        explicit_type_error: bool,
        req_mask: u64,
        gen_mask: u64,
        res_assigned_mask: u64,
        ret_fn_assigned_mask: u64,
        inner_err_mask: u64,
        vars: Vec<CloseVal<'a>>,
    }

    let mut res_temp_idx: BTreeMap<&str, u64> = BTreeMap::new();
    for (idx, nm) in return_res_temps.iter().enumerate() {
        if idx >= 64 {
            break;
        }
        res_temp_idx.insert(nm.as_str(), 1u64 << idx);
    }

    let mut ret_fn_temp_idx: BTreeMap<&str, u64> = BTreeMap::new();
    for (idx, nm) in return_fn_temps.iter().enumerate() {
        if idx >= 64 {
            break;
        }
        ret_fn_temp_idx.insert(nm.as_str(), 1u64 << idx);
    }

    let mut inner_err_idx: BTreeMap<&str, u64> = BTreeMap::new();
    for (idx, nm) in inner_err_phis.iter().enumerate() {
        if idx >= 64 {
            break;
        }
        inner_err_idx.insert(nm.as_str(), 1u64 << idx);
    }

    let has_ret_fn_bit = |mask: u64, nm: &str| -> bool {
        return_fn_temps.len() <= 64
            && ret_fn_temp_idx
                .get(nm)
                .is_some_and(|&bit| (mask & bit) != 0)
    };

    let explicit_call_ret_fn_ok = |call_expr: &Expr, mask: u64| -> bool {
        let Expr::Call {
            callee,
            this,
            kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            ..
        } = call_expr
        else {
            return false;
        };
        match callee.as_ref() {
            Expr::Temp { name: fn_nm, .. } => this.is_some() && has_ret_fn_bit(mask, fn_nm),
            Expr::PropName { name, .. } if name == "return" => true,
            Expr::PropDyn { key, .. } | Expr::PropIndex { index: key, .. } => {
                matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
            }
            _ => false,
        }
    };

    let invalid_set = || -> Vec<SimState<'a>> {
        vec![SimState {
            calls: 0,
            awaits: 0,
            ret_loads: 0,
            outcome: SimOutcome::Invalid,
            inner_err_caught: false,
            explicit_type_error: false,
            req_mask: 0,
            gen_mask: 0,
            res_assigned_mask: 0,
            ret_fn_assigned_mask: 0,
            inner_err_mask: 0,
            vars: Vec::new(),
        }]
    };

    let collapse_sim_states = |raw: Vec<SimState<'a>>| -> Vec<SimState<'a>> {
        if raw.iter().any(|s| s.outcome == SimOutcome::Invalid) {
            return invalid_set();
        }
        struct CollapsedGroup<'b> {
            req_mask: u64,
            gen_mask: u64,
            res_assigned_mask: u64,
            ret_fn_assigned_mask: u64,
            inner_err_mask: u64,
            vars: Vec<CloseVal<'b>>,
        }
        let mut grouped: BTreeMap<
            (usize, usize, u8, SimOutcome<'a>, bool, bool),
            CollapsedGroup<'a>,
        > = BTreeMap::new();
        for s in raw {
            grouped
                .entry((
                    s.calls,
                    s.awaits,
                    s.ret_loads,
                    s.outcome,
                    s.inner_err_caught,
                    s.explicit_type_error,
                ))
                .and_modify(|g| {
                    g.req_mask |= s.req_mask;
                    g.gen_mask &= s.gen_mask;
                    g.res_assigned_mask &= s.res_assigned_mask;
                    g.ret_fn_assigned_mask &= s.ret_fn_assigned_mask;
                    g.inner_err_mask &= s.inner_err_mask;
                    for (dst, &src) in g.vars.iter_mut().zip(s.vars.iter()) {
                        if *dst != src {
                            *dst = CloseVal::Unknown;
                        }
                    }
                })
                .or_insert(CollapsedGroup {
                    req_mask: s.req_mask,
                    gen_mask: s.gen_mask,
                    res_assigned_mask: s.res_assigned_mask,
                    ret_fn_assigned_mask: s.ret_fn_assigned_mask,
                    inner_err_mask: s.inner_err_mask,
                    vars: s.vars,
                });
        }
        grouped
            .into_iter()
            .map(
                |(
                    (calls, awaits, ret_loads, outcome, inner_err_caught, explicit_type_error),
                    g,
                )| SimState {
                    calls,
                    awaits,
                    ret_loads,
                    outcome,
                    inner_err_caught,
                    explicit_type_error,
                    req_mask: g.req_mask,
                    gen_mask: g.gen_mask,
                    res_assigned_mask: g.res_assigned_mask,
                    ret_fn_assigned_mask: g.ret_fn_assigned_mask,
                    inner_err_mask: g.inner_err_mask,
                    vars: g.vars,
                },
            )
            .collect()
    };

    let count_expr_return_loads = |root: &Expr| -> u8 {
        let mut cnt = 0u8;
        let mut estack = vec![root];
        while let Some(ce) = estack.pop() {
            if is_return_load_node(ce) {
                cnt = cnt.saturating_add(1).min(2);
                if cnt > 1 {
                    return cnt;
                }
            }
            estack.extend(expr_children(ce));
        }
        cnt
    };

    struct PrecomputedRegionVarSlots<'a> {
        local_var_idx: BTreeMap<String, usize>,
        base_env_no_err: BTreeMap<String, CloseVal<'a>>,
        init_vars_no_err: Vec<CloseVal<'a>>,
        base_env_caught_err: BTreeMap<String, CloseVal<'a>>,
        init_vars_caught_err: Vec<CloseVal<'a>>,
    }

    // Precompute local declared and mutated variable slots for `nodes` once in
    // `O(|AST|)` (prioritizing own-region variables before nested `Try.catches`
    // variables whose `Try.body` is non-empty), keeping at most 64 dense slots
    // and falling back conservatively to `CloseVal::Unknown` beyond 64 (#147).
    let precompute_region_var_slots = |region_slice: &'a [SNode],
                                       region_err_binding: Option<&str>,
                                       rethrow_seeds: &BTreeSet<String>|
     -> PrecomputedRegionVarSlots<'a> {
        const MAX_TRACKED_REGION_VARS: usize = 64;
        let mut own_phi_decls: BTreeSet<String> = BTreeSet::new();
        let mut own_local_decls: BTreeSet<String> = BTreeSet::new();
        let mut own_written_vars: BTreeSet<String> = BTreeSet::new();
        let mut catch_phi_decls: BTreeSet<String> = BTreeSet::new();
        let mut catch_local_decls: BTreeSet<String> = BTreeSet::new();
        let mut catch_written_vars: BTreeSet<String> = BTreeSet::new();
        if let Some(eb) = region_err_binding
            && !eb.is_empty()
        {
            own_local_decls.insert(eb.to_string());
        }
        let collect_expr_var_reads = |root: &Expr, out: &mut BTreeSet<String>| {
            let mut estack = vec![root];
            while let Some(ce) = estack.pop() {
                if let Expr::Temp { name, .. } | Expr::Ident(name) = ce {
                    out.insert(name.clone());
                }
                estack.extend(expr_children(ce));
            }
        };
        let mut cond_read_vars: BTreeSet<String> = BTreeSet::new();
        let mut dstack: Vec<(&'a [SNode], bool)> = vec![(region_slice, false)];
        while let Some((seq, in_nested_catch)) = dstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(ls) => {
                        let (phi_decls, local_decls, written_vars) = if in_nested_catch {
                            (
                                &mut catch_phi_decls,
                                &mut catch_local_decls,
                                &mut catch_written_vars,
                            )
                        } else {
                            (
                                &mut own_phi_decls,
                                &mut own_local_decls,
                                &mut own_written_vars,
                            )
                        };
                        for l in ls {
                            match l {
                                Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                    phi_decls.insert(name.clone());
                                    local_decls.insert(name.clone());
                                }
                                Leaf::Raw(
                                    Stmt::Declare { name, .. } | Stmt::CatchBind { name },
                                )
                                | Leaf::Decl { name, .. } => {
                                    local_decls.insert(name.clone());
                                    written_vars.insert(name.clone());
                                }
                                Leaf::Raw(
                                    Stmt::PhiAssign { target: name, .. }
                                    | Stmt::LexStore { name, .. }
                                    | Stmt::GlobalStore { name, .. }
                                    | Stmt::ModuleStore { name, .. },
                                )
                                | Leaf::Assign { target: name, .. } => {
                                    written_vars.insert(name.clone());
                                }
                                Leaf::Destructure { keys, rest, .. } => {
                                    local_decls.insert(rest.clone());
                                    written_vars.insert(rest.clone());
                                    for (_, t) in keys {
                                        local_decls.insert(t.clone());
                                        written_vars.insert(t.clone());
                                    }
                                }
                                Leaf::ObjDestructure { keys, .. } => {
                                    for (_, t) in keys {
                                        local_decls.insert(t.clone());
                                        written_vars.insert(t.clone());
                                    }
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
                        collect_expr_var_reads(cond, &mut cond_read_vars);
                        dstack.push((otherwise, in_nested_catch));
                        dstack.push((then, in_nested_catch));
                    }
                    SNode::Block(b)
                    | SNode::Labeled { body: b, .. }
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. } => dstack.push((b, in_nested_catch)),
                    SNode::ForOf {
                        binding, body: b, ..
                    }
                    | SNode::ForIn {
                        binding, body: b, ..
                    } => {
                        if in_nested_catch {
                            catch_local_decls.insert(binding.clone());
                            catch_written_vars.insert(binding.clone());
                        } else {
                            own_local_decls.insert(binding.clone());
                            own_written_vars.insert(binding.clone());
                        }
                        dstack.push((b, in_nested_catch));
                    }
                    SNode::Try { body, catches, .. } => {
                        let body_non_empty = body.iter().any(|bn| match bn {
                            SNode::Stmts(ls) => !ls.is_empty(),
                            SNode::Honest(_) => false,
                            _ => true,
                        });
                        if body_non_empty {
                            for c in catches.iter().rev() {
                                if let Some(cb) = c.binding.as_deref()
                                    && !cb.is_empty()
                                {
                                    catch_local_decls.insert(cb.to_string());
                                    catch_written_vars.insert(cb.to_string());
                                }
                                dstack.push((&c.body, true));
                            }
                        }
                        dstack.push((body, in_nested_catch));
                    }
                    SNode::Switch { disc, cases } => {
                        collect_expr_var_reads(disc, &mut cond_read_vars);
                        for c in cases.iter().rev() {
                            for t in &c.tests {
                                collect_expr_var_reads(t, &mut cond_read_vars);
                            }
                            dstack.push((&c.body, in_nested_catch));
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }

        let own_all: BTreeSet<String> = own_local_decls.union(&own_written_vars).cloned().collect();
        let catch_all: BTreeSet<String> = catch_local_decls
            .union(&catch_written_vars)
            .cloned()
            .collect();
        let priority_vars: Vec<&String> = return_fn_temps
            .iter()
            .chain(return_res_temps.iter())
            .chain(cond_read_vars.iter())
            .filter(|nm| own_all.contains(*nm) || catch_all.contains(*nm))
            .collect();
        let mut local_var_idx: BTreeMap<String, usize> = BTreeMap::new();
        let mut init_vars_no_err: Vec<CloseVal<'a>> = Vec::new();
        let mut init_vars_caught_err: Vec<CloseVal<'a>> = Vec::new();
        for nm in priority_vars
            .into_iter()
            .chain(own_all.iter())
            .chain(catch_all.iter())
        {
            if init_vars_no_err.len() >= MAX_TRACKED_REGION_VARS {
                break;
            }
            if local_var_idx.contains_key(nm) {
                continue;
            }
            let is_local_decl = own_local_decls.contains(nm) || catch_local_decls.contains(nm);
            let is_phi_decl = own_phi_decls.contains(nm) || catch_phi_decls.contains(nm);
            let base_is_err = region_err_binding == Some(nm.as_str())
                || (!is_local_decl && rethrow_seeds.contains(nm));
            let fallback_val = if is_phi_decl {
                // JS `var` is hoisted to region entry with value `undefined` (#147).
                CloseVal::Undefined
            } else {
                CloseVal::Unknown
            };
            let val_no_err = if base_is_err {
                CloseVal::ErrObj
            } else {
                fallback_val
            };
            let val_caught_err = if base_is_err || inner_err_phis.contains(nm) {
                CloseVal::ErrObj
            } else {
                fallback_val
            };
            local_var_idx.insert(nm.clone(), init_vars_no_err.len());
            init_vars_no_err.push(val_no_err);
            init_vars_caught_err.push(val_caught_err);
        }

        let is_tracked_or_mutated = |nm: &str| own_all.contains(nm) || catch_all.contains(nm);
        let mut base_env_no_err: BTreeMap<String, CloseVal<'a>> = BTreeMap::new();
        for nm in flow_env.allowed_iters {
            if !locally_written_names.contains(nm) && !is_tracked_or_mutated(nm) {
                base_env_no_err.insert(nm.clone(), CloseVal::IterObj);
            }
        }
        for nm in &done_flags.exact_false {
            if !locally_written_names.contains(nm) && !is_tracked_or_mutated(nm) {
                base_env_no_err.insert(nm.clone(), CloseVal::Bool(false));
            }
        }
        for nm in &done_flags.falsy {
            if !locally_written_names.contains(nm) && !is_tracked_or_mutated(nm) {
                base_env_no_err
                    .entry(nm.clone())
                    .or_insert(CloseVal::FalsyUnknown);
            }
        }
        for s in rethrow_seeds {
            if !is_tracked_or_mutated(s) {
                base_env_no_err.insert(s.clone(), CloseVal::ErrObj);
            }
        }
        let mut base_env_caught_err = base_env_no_err.clone();
        for nm in inner_err_phis {
            if !is_tracked_or_mutated(nm) {
                base_env_caught_err.insert(nm.clone(), CloseVal::ErrObj);
            }
        }

        PrecomputedRegionVarSlots {
            local_var_idx,
            base_env_no_err,
            init_vars_no_err,
            base_env_caught_err,
            init_vars_caught_err,
        }
    };

    struct RegionSimParams<'p, 's> {
        region_slice: &'s [SNode],
        ret_state: RetState,
        caught_err: bool,
        region_err_binding: Option<&'p str>,
        rethrow_seeds: &'p BTreeSet<String>,
        non_seed_alias_bits: &'p BTreeMap<String, u64>,
        region_catch_params: &'p BTreeSet<String>,
        var_slots: &'p PrecomputedRegionVarSlots<'s>,
    }

    let simulate_region = |params: &RegionSimParams<'_, 'a>,
                           mut if_truthy_out: Option<&mut BTreeMap<usize, Option<bool>>>|
     -> Vec<SimState<'a>> {
        enum SimStep<'a> {
            Seq {
                slice: &'a [SNode],
                idx: usize,
                terminated: Vec<SimState<'a>>,
            },
            Node(&'a SNode),
            FinishLabeled(&'a str),
            LeaveNestedCatchBinding(&'a str),
            BeginIfElse {
                else_slice: &'a [SNode],
                else_live: Vec<SimState<'a>>,
            },
            JoinIfBranches {
                then_out: Vec<SimState<'a>>,
            },
            SwitchStep {
                cases: &'a [crate::structure::SwitchCase],
                entry_mask: Vec<bool>,
                can_skip_all: bool,
                idx: usize,
                entry_live: Vec<SimState<'a>>,
                exited_or_terminated: Vec<SimState<'a>>,
            },
            FinishTryBody {
                catches: &'a [crate::structure::CatchClause],
            },
            CatchStep {
                catches: &'a [crate::structure::CatchClause],
                idx: usize,
                exc_entry: Vec<SimState<'a>>,
                accumulated: Vec<SimState<'a>>,
            },
        }

        enum ExprSimTask<'e> {
            Enter(&'e Expr),
            Leave(&'e Expr),
        }

        let push_exc_snapshot = |try_frames: &mut [Vec<SimState<'a>>], st: &SimState<'a>| {
            if let Some(frame) = try_frames.last_mut() {
                let mut snap = st.clone();
                snap.outcome = SimOutcome::Fallthrough;
                snap.inner_err_caught = true;
                frame.push(snap);
            }
        };

        let region_slice = params.region_slice;
        let ret_state = params.ret_state;
        let caught_err = params.caught_err;
        let region_err_binding = params.region_err_binding;
        let rethrow_seeds = params.rethrow_seeds;
        let non_seed_alias_bits = params.non_seed_alias_bits;
        let region_catch_params = params.region_catch_params;
        let local_var_idx = &params.var_slots.local_var_idx;
        let (base_env, init_vars) = if caught_err {
            (
                &params.var_slots.base_env_caught_err,
                params.var_slots.init_vars_caught_err.clone(),
            )
        } else {
            (
                &params.var_slots.base_env_no_err,
                params.var_slots.init_vars_no_err.clone(),
            )
        };

        let mut nested_catch_shadow: BTreeMap<&'a str, usize> = BTreeMap::new();
        let mut try_frames: Vec<Vec<SimState<'a>>> = Vec::new();
        let mut steps = vec![SimStep::Seq {
            slice: region_slice,
            idx: 0,
            terminated: Vec::new(),
        }];
        let mut results: Vec<Vec<SimState<'a>>> = vec![vec![SimState {
            calls: 0,
            awaits: 0,
            ret_loads: 0,
            outcome: SimOutcome::Fallthrough,
            inner_err_caught: false,
            explicit_type_error: false,
            req_mask: 0,
            gen_mask: 0,
            res_assigned_mask: 0,
            ret_fn_assigned_mask: 0,
            inner_err_mask: 0,
            vars: init_vars,
        }]];
        while let Some(step) = steps.pop() {
            match step {
                SimStep::Seq {
                    slice,
                    idx,
                    mut terminated,
                } => {
                    let cur_set = results.pop().unwrap_or_else(invalid_set);
                    if cur_set.is_empty()
                        || cur_set.iter().any(|s| s.outcome == SimOutcome::Invalid)
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    let mut live_fallthrough: Vec<SimState<'a>> = Vec::new();
                    for s in cur_set {
                        if s.outcome == SimOutcome::Fallthrough {
                            live_fallthrough.push(s);
                        } else {
                            terminated.push(s);
                        }
                    }
                    if live_fallthrough.is_empty() || idx >= slice.len() {
                        terminated.extend(live_fallthrough);
                        results.push(collapse_sim_states(terminated));
                    } else {
                        results.push(collapse_sim_states(live_fallthrough));
                        steps.push(SimStep::Seq {
                            slice,
                            idx: idx + 1,
                            terminated,
                        });
                        steps.push(SimStep::Node(&slice[idx]));
                    }
                }
                SimStep::FinishLabeled(lbl) => {
                    let set = results.pop().unwrap_or_else(invalid_set);
                    if set.is_empty() || set.iter().any(|s| s.outcome == SimOutcome::Invalid) {
                        results.push(invalid_set());
                        continue;
                    }
                    let mapped: Vec<SimState<'a>> = set
                        .into_iter()
                        .map(|mut st| {
                            if st.outcome == SimOutcome::Break(Some(lbl)) {
                                st.outcome = SimOutcome::Fallthrough;
                            }
                            st
                        })
                        .collect();
                    results.push(collapse_sim_states(mapped));
                }
                SimStep::LeaveNestedCatchBinding(cb) => {
                    if let Some(cnt) = nested_catch_shadow.get_mut(cb) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            nested_catch_shadow.remove(cb);
                        }
                    }
                }
                SimStep::BeginIfElse {
                    else_slice,
                    else_live,
                } => {
                    let then_out = results.pop().unwrap_or_else(invalid_set);
                    if then_out.is_empty()
                        || then_out.iter().any(|s| s.outcome == SimOutcome::Invalid)
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    results.push(collapse_sim_states(else_live));
                    steps.push(SimStep::JoinIfBranches { then_out });
                    steps.push(SimStep::Seq {
                        slice: else_slice,
                        idx: 0,
                        terminated: Vec::new(),
                    });
                }
                SimStep::JoinIfBranches { then_out } => {
                    let else_out = results.pop().unwrap_or_else(invalid_set);
                    if else_out.is_empty()
                        || else_out.iter().any(|s| s.outcome == SimOutcome::Invalid)
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    let mut combined: Vec<SimState<'a>> =
                        Vec::with_capacity(then_out.len() + else_out.len());
                    combined.extend(then_out);
                    combined.extend(else_out);
                    results.push(collapse_sim_states(combined));
                }
                SimStep::SwitchStep {
                    cases,
                    entry_mask,
                    can_skip_all,
                    idx,
                    entry_live,
                    mut exited_or_terminated,
                } => {
                    let cur_set = results.pop().unwrap_or_default();
                    if cur_set.iter().any(|s| s.outcome == SimOutcome::Invalid) {
                        results.push(invalid_set());
                        continue;
                    }
                    let mut case_in_raw: Vec<SimState<'a>> = Vec::new();
                    for mut st in cur_set {
                        match st.outcome {
                            SimOutcome::Fallthrough => case_in_raw.push(st),
                            SimOutcome::Break(None) => {
                                st.outcome = SimOutcome::Fallthrough;
                                exited_or_terminated.push(st);
                            }
                            _ => exited_or_terminated.push(st),
                        }
                    }
                    if idx >= cases.len() {
                        exited_or_terminated.extend(case_in_raw);
                        if can_skip_all {
                            exited_or_terminated.extend(entry_live);
                        }
                        if exited_or_terminated.is_empty() {
                            results.push(invalid_set());
                        } else {
                            results.push(collapse_sim_states(exited_or_terminated));
                        }
                        continue;
                    }
                    if entry_mask[idx] {
                        case_in_raw.extend(entry_live.iter().cloned());
                    }
                    if case_in_raw.is_empty() {
                        results.push(Vec::new());
                        steps.push(SimStep::SwitchStep {
                            cases,
                            entry_mask,
                            can_skip_all,
                            idx: idx + 1,
                            entry_live,
                            exited_or_terminated,
                        });
                    } else {
                        results.push(collapse_sim_states(case_in_raw));
                        steps.push(SimStep::SwitchStep {
                            cases,
                            entry_mask,
                            can_skip_all,
                            idx: idx + 1,
                            entry_live,
                            exited_or_terminated,
                        });
                        steps.push(SimStep::Seq {
                            slice: &cases[idx].body,
                            idx: 0,
                            terminated: Vec::new(),
                        });
                    }
                }
                SimStep::FinishTryBody { catches } => {
                    let exc_raw = try_frames.pop().unwrap_or_default();
                    let mut body_out = results.pop().unwrap_or_else(invalid_set);
                    if body_out.iter().any(|s| s.outcome == SimOutcome::Invalid)
                        || exc_raw.iter().any(|s| s.outcome == SimOutcome::Invalid)
                        || (body_out.is_empty() && exc_raw.is_empty())
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    body_out.retain(|s| s.outcome != SimOutcome::CaughtByEnclosingTry);
                    if exc_raw.is_empty() {
                        if body_out.is_empty() {
                            results.push(invalid_set());
                        } else {
                            results.push(body_out);
                        }
                        continue;
                    }
                    let exc_entry = collapse_sim_states(exc_raw);
                    if exc_entry.iter().any(|s| s.outcome == SimOutcome::Invalid) {
                        results.push(invalid_set());
                        continue;
                    }
                    results.push(Vec::new());
                    steps.push(SimStep::CatchStep {
                        catches,
                        idx: 0,
                        exc_entry,
                        accumulated: body_out,
                    });
                }
                SimStep::CatchStep {
                    catches,
                    idx,
                    exc_entry,
                    mut accumulated,
                } => {
                    let prev_catch_out = results.pop().unwrap_or_default();
                    if prev_catch_out
                        .iter()
                        .any(|s| s.outcome == SimOutcome::Invalid)
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    accumulated.extend(prev_catch_out);
                    if idx >= catches.len() {
                        if accumulated.is_empty() {
                            results.push(invalid_set());
                        } else {
                            results.push(collapse_sim_states(accumulated));
                        }
                        continue;
                    }
                    let c = &catches[idx];
                    let mut c_in: Vec<SimState<'a>> = Vec::with_capacity(exc_entry.len());
                    for mut st in exc_entry.iter().cloned() {
                        st.outcome = SimOutcome::Fallthrough;
                        if let Some(cb) = c.binding.as_deref()
                            && !cb.is_empty()
                        {
                            if let Some(&dst_bit) = non_seed_alias_bits.get(cb) {
                                st.gen_mask &= !dst_bit;
                            }
                            if let Some(&dst_bit) = res_temp_idx.get(cb) {
                                st.res_assigned_mask &= !dst_bit;
                            }
                            if let Some(&dst_bit) = ret_fn_temp_idx.get(cb) {
                                st.ret_fn_assigned_mask &= !dst_bit;
                            }
                            if let Some(&ibit) = inner_err_idx.get(cb) {
                                if st.inner_err_caught {
                                    st.inner_err_mask |= ibit;
                                } else {
                                    st.inner_err_mask &= !ibit;
                                }
                            }
                            if let Some(&slot) = local_var_idx.get(cb) {
                                st.vars[slot] = CloseVal::ErrObj;
                            }
                        }
                        c_in.push(st);
                    }
                    results.push(collapse_sim_states(c_in));
                    steps.push(SimStep::CatchStep {
                        catches,
                        idx: idx + 1,
                        exc_entry,
                        accumulated,
                    });
                    if let Some(cb) = c.binding.as_deref()
                        && !cb.is_empty()
                    {
                        *nested_catch_shadow.entry(cb).or_insert(0) += 1;
                        steps.push(SimStep::LeaveNestedCatchBinding(cb));
                    }
                    steps.push(SimStep::Seq {
                        slice: &c.body,
                        idx: 0,
                        terminated: Vec::new(),
                    });
                }
                SimStep::Node(node) => {
                    #[cfg(test)]
                    LAST_SIM_NODE_VISITS.with(|c| c.set(c.get() + 1));

                    let in_live = results.pop().unwrap_or_else(invalid_set);
                    if in_live.is_empty()
                        || in_live.iter().any(|s| s.outcome == SimOutcome::Invalid)
                    {
                        results.push(invalid_set());
                        continue;
                    }
                    match node {
                        SNode::Honest(msg) => {
                            if msg.contains("body unavailable") || msg.contains("content dropped") {
                                results.push(invalid_set());
                            } else {
                                results.push(in_live);
                            }
                        }
                        SNode::Break { label } => {
                            let mapped: Vec<SimState<'a>> = in_live
                                .into_iter()
                                .map(|mut st| {
                                    st.outcome = SimOutcome::Break(label.as_deref());
                                    st
                                })
                                .collect();
                            results.push(collapse_sim_states(mapped));
                        }
                        SNode::Block(b) => {
                            results.push(in_live);
                            steps.push(SimStep::Seq {
                                slice: b,
                                idx: 0,
                                terminated: Vec::new(),
                            });
                        }
                        SNode::Labeled { label, body } => {
                            results.push(in_live);
                            steps.push(SimStep::FinishLabeled(label.as_str()));
                            steps.push(SimStep::Seq {
                                slice: body,
                                idx: 0,
                                terminated: Vec::new(),
                            });
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally: None,
                            ..
                        } => {
                            if !catches.is_empty() {
                                try_frames.push(Vec::new());
                                results.push(in_live);
                                steps.push(SimStep::FinishTryBody { catches });
                                steps.push(SimStep::Seq {
                                    slice: body,
                                    idx: 0,
                                    terminated: Vec::new(),
                                });
                            } else {
                                results.push(in_live);
                                steps.push(SimStep::Seq {
                                    slice: body,
                                    idx: 0,
                                    terminated: Vec::new(),
                                });
                            }
                        }
                        SNode::Stmts(ls) => {
                            let ordered_leaf_indices: Vec<usize> = {
                                let mut order = Vec::with_capacity(ls.len());
                                let mut pos = 0usize;
                                while pos < ls.len() {
                                    if !matches!(ls[pos], Leaf::Raw(Stmt::Declare { .. })) {
                                        order.push(pos);
                                        pos += 1;
                                        continue;
                                    }
                                    let start = pos;
                                    while pos < ls.len()
                                        && matches!(ls[pos], Leaf::Raw(Stmt::Declare { .. }))
                                    {
                                        pos += 1;
                                    }
                                    let end = pos;
                                    let len = end - start;
                                    if len <= 1 {
                                        order.push(start);
                                        continue;
                                    }
                                    let mut def_pos: BTreeMap<&str, usize> = BTreeMap::new();
                                    let mut unique_names = true;
                                    for rel in 0..len {
                                        if let Leaf::Raw(Stmt::Declare { name, .. }) =
                                            &ls[start + rel]
                                            && def_pos.insert(name.as_str(), rel).is_some()
                                        {
                                            unique_names = false;
                                            break;
                                        }
                                    }
                                    if !unique_names {
                                        order.extend(start..end);
                                        continue;
                                    }
                                    let mut indeg = vec![0usize; len];
                                    let mut users = vec![Vec::<usize>::new(); len];
                                    let mut saw_forward_dep = false;
                                    for (rel, slot_indeg) in indeg.iter_mut().enumerate() {
                                        if let Leaf::Raw(Stmt::Declare { value, .. }) =
                                            &ls[start + rel]
                                        {
                                            let mut deps = BTreeSet::new();
                                            let mut estack = vec![value];
                                            while let Some(ce) = estack.pop() {
                                                if let Expr::Temp { name, .. } | Expr::Ident(name) =
                                                    ce
                                                    && let Some(&dep_rel) =
                                                        def_pos.get(name.as_str())
                                                    && dep_rel != rel
                                                {
                                                    if dep_rel > rel {
                                                        saw_forward_dep = true;
                                                    }
                                                    deps.insert(dep_rel);
                                                }
                                                estack.extend(expr_children(ce));
                                            }
                                            *slot_indeg = deps.len();
                                            for d in deps {
                                                users[d].push(rel);
                                            }
                                        }
                                    }
                                    if !saw_forward_dep {
                                        order.extend(start..end);
                                        continue;
                                    }
                                    let mut ready: BTreeSet<usize> =
                                        (0..len).filter(|&r| indeg[r] == 0).collect();
                                    let mut scheduled = vec![false; len];
                                    while let Some(r) = ready.pop_first() {
                                        scheduled[r] = true;
                                        order.push(start + r);
                                        for &u in &users[r] {
                                            indeg[u] = indeg[u].saturating_sub(1);
                                            if indeg[u] == 0 && !scheduled[u] {
                                                ready.insert(u);
                                            }
                                        }
                                    }
                                    for (r, &done) in scheduled.iter().enumerate() {
                                        if !done {
                                            order.push(start + r);
                                        }
                                    }
                                }
                                order
                            };
                            let mut out_states: Vec<SimState<'a>> =
                                Vec::with_capacity(in_live.len());
                            for mut st in in_live {
                                for &leaf_idx in &ordered_leaf_indices {
                                    let l = &ls[leaf_idx];
                                    let is_exc_phi = matches!(
                                        l,
                                        Leaf::Raw(Stmt::PhiAssign {
                                            exceptional: true,
                                            ..
                                        })
                                    );
                                    for e in leaf_exprs(l) {
                                        let mut estack = vec![ExprSimTask::Enter(e)];
                                        while let Some(etask) = estack.pop() {
                                            match etask {
                                                ExprSimTask::Enter(ce) => {
                                                    estack.push(ExprSimTask::Leave(ce));
                                                    for ch in expr_children(ce).into_iter().rev() {
                                                        estack.push(ExprSimTask::Enter(ch));
                                                    }
                                                }
                                                ExprSimTask::Leave(ce) => {
                                                    if is_return_prop_load(ce) {
                                                        if is_exc_phi {
                                                            st.outcome = SimOutcome::Invalid;
                                                            break;
                                                        }
                                                        st.ret_loads =
                                                            st.ret_loads.saturating_add(1).min(2);
                                                        if st.ret_loads > 1 {
                                                            st.outcome = SimOutcome::Invalid;
                                                            break;
                                                        }
                                                        push_exc_snapshot(&mut try_frames, &st);
                                                    }
                                                    match classify_return_call(ce) {
                                                        CloseCallKind::VmIterReturnOp => {
                                                            if is_exc_phi {
                                                                st.outcome = SimOutcome::Invalid;
                                                                break;
                                                            }
                                                            st.ret_loads = st
                                                                .ret_loads
                                                                .saturating_add(1)
                                                                .min(2);
                                                            if st.ret_loads > 1 {
                                                                st.outcome = SimOutcome::Invalid;
                                                                break;
                                                            }
                                                            push_exc_snapshot(&mut try_frames, &st);
                                                            if ret_state
                                                                .is_callable_or_non_callable()
                                                            {
                                                                st.calls = (st.calls + 1).min(2);
                                                                push_exc_snapshot(
                                                                    &mut try_frames,
                                                                    &st,
                                                                );
                                                                if ret_state
                                                                    == RetState::NonCallable
                                                                {
                                                                    st.outcome = if try_frames
                                                                        .is_empty()
                                                                    {
                                                                        SimOutcome::NonCallableCallTypeError
                                                                    } else {
                                                                        SimOutcome::CaughtByEnclosingTry
                                                                    };
                                                                    break;
                                                                }
                                                                if ret_state
                                                                    .is_non_object_return_res()
                                                                {
                                                                    st.outcome = if try_frames
                                                                        .is_empty()
                                                                    {
                                                                        SimOutcome::ResultTypeError
                                                                    } else {
                                                                        SimOutcome::CaughtByEnclosingTry
                                                                    };
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                        CloseCallKind::ExplicitCall => {
                                                            if is_exc_phi
                                                                || !explicit_call_ret_fn_ok(
                                                                    ce,
                                                                    st.ret_fn_assigned_mask,
                                                                )
                                                            {
                                                                st.outcome = SimOutcome::Invalid;
                                                                break;
                                                            }
                                                            st.calls = (st.calls + 1).min(2);
                                                            push_exc_snapshot(&mut try_frames, &st);
                                                            if ret_state == RetState::NonCallable {
                                                                st.outcome = if try_frames
                                                                    .is_empty()
                                                                {
                                                                    SimOutcome::NonCallableCallTypeError
                                                                } else {
                                                                    SimOutcome::CaughtByEnclosingTry
                                                                };
                                                                break;
                                                            }
                                                        }
                                                        CloseCallKind::None => {}
                                                    }
                                                    if let Expr::Await { value: aw_val, .. } = ce {
                                                        if !flow_env.allow_await {
                                                            st.outcome = SimOutcome::Invalid;
                                                            break;
                                                        }
                                                        match classify_return_call(aw_val) {
                                                            CloseCallKind::ExplicitCall => {
                                                                st.awaits = (st.awaits + 1).min(2);
                                                            }
                                                            CloseCallKind::VmIterReturnOp => {
                                                                if ret_state
                                                                    .is_callable_or_non_callable()
                                                                {
                                                                    st.awaits =
                                                                        (st.awaits + 1).min(2);
                                                                }
                                                            }
                                                            CloseCallKind::None => {
                                                                if let Some(nm) =
                                                                    pure_temp_name(aw_val)
                                                                    && return_res_temps.contains(nm)
                                                                    && let Some(&bit) =
                                                                        res_temp_idx.get(nm)
                                                                    && (st.res_assigned_mask & bit)
                                                                        != 0
                                                                {
                                                                    st.awaits =
                                                                        (st.awaits + 1).min(2);
                                                                } else {
                                                                    st.outcome =
                                                                        SimOutcome::Invalid;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                        if !is_exc_phi {
                                                            push_exc_snapshot(&mut try_frames, &st);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if st.outcome != SimOutcome::Fallthrough {
                                            break;
                                        }
                                    }
                                    if st.outcome != SimOutcome::Fallthrough {
                                        break;
                                    }
                                    match l {
                                        Leaf::Raw(Stmt::PhiDecl { .. }) => {}
                                        Leaf::Raw(Stmt::Declare { name, value, .. })
                                        | Leaf::Raw(Stmt::PhiAssign {
                                            target: name,
                                            value,
                                            exceptional: false,
                                            ..
                                        })
                                        | Leaf::Assign {
                                            target: name,
                                            value,
                                        }
                                        | Leaf::Decl {
                                            name,
                                            value: Some(value),
                                            ..
                                        } => {
                                            let is_ssa_write = matches!(
                                                l,
                                                Leaf::Raw(
                                                    Stmt::Declare { .. }
                                                        | Stmt::PhiAssign {
                                                            exceptional: false,
                                                            ..
                                                        }
                                                )
                                            );
                                            let rhs_val = eval_expr(
                                                value,
                                                ret_state,
                                                base_env,
                                                local_var_idx,
                                                &st.vars,
                                            );
                                            if let Some(&dst_bit) =
                                                non_seed_alias_bits.get(name.as_str())
                                            {
                                                if let Some(src) = temp_or_catch_param_name(
                                                    value,
                                                    region_catch_params,
                                                ) {
                                                    if rethrow_seeds.contains(src)
                                                        && !nested_catch_shadow.contains_key(src)
                                                    {
                                                        st.gen_mask |= dst_bit;
                                                    } else if let Some(&src_bit) =
                                                        non_seed_alias_bits.get(src)
                                                    {
                                                        if (st.gen_mask & src_bit) == 0 {
                                                            st.req_mask |= src_bit;
                                                            st.gen_mask &= !dst_bit;
                                                        } else {
                                                            st.gen_mask |= dst_bit;
                                                        }
                                                    } else {
                                                        st.gen_mask &= !dst_bit;
                                                    }
                                                } else {
                                                    st.gen_mask &= !dst_bit;
                                                }
                                            }
                                            if let Some(&dst_bit) =
                                                ret_fn_temp_idx.get(name.as_str())
                                            {
                                                let valid_ret_fn_rhs = is_ssa_write
                                                    && (expr_direct_return_load_target(value)
                                                        .is_some_and(|it| {
                                                            flow_env.allowed_iters.contains(it)
                                                        })
                                                        || pure_temp_name(value).is_some_and(
                                                            |src| {
                                                                has_ret_fn_bit(
                                                                    st.ret_fn_assigned_mask,
                                                                    src,
                                                                )
                                                            },
                                                        ));
                                                if valid_ret_fn_rhs {
                                                    st.ret_fn_assigned_mask |= dst_bit;
                                                } else {
                                                    st.ret_fn_assigned_mask &= !dst_bit;
                                                }
                                            }
                                            if let Some(&ibit) = inner_err_idx.get(name.as_str()) {
                                                let from_inner_err = is_ssa_write
                                                    && temp_or_catch_param_name(
                                                        value,
                                                        flow_env.catch_param_names,
                                                    )
                                                    .is_some_and(|src| {
                                                        inner_err_idx.get(src).is_some_and(
                                                            |&sbit| (st.inner_err_mask & sbit) != 0,
                                                        )
                                                    });
                                                if from_inner_err {
                                                    st.inner_err_mask |= ibit;
                                                } else {
                                                    st.inner_err_mask &= !ibit;
                                                }
                                            }
                                            if let Some(&dst_bit) = res_temp_idx.get(name.as_str())
                                            {
                                                let inner = match value {
                                                    Expr::Await { value: v, .. }
                                                        if flow_env.allow_await =>
                                                    {
                                                        v.as_ref()
                                                    }
                                                    other => other,
                                                };
                                                match classify_return_call(inner) {
                                                    CloseCallKind::ExplicitCall => {
                                                        st.res_assigned_mask |= dst_bit;
                                                    }
                                                    CloseCallKind::VmIterReturnOp => {
                                                        if ret_state.is_callable_or_non_callable() {
                                                            st.res_assigned_mask |= dst_bit;
                                                        } else {
                                                            st.res_assigned_mask &= !dst_bit;
                                                        }
                                                    }
                                                    CloseCallKind::None => {
                                                        if let Some(src) = pure_temp_name(inner)
                                                            && let Some(&src_bit) =
                                                                res_temp_idx.get(src)
                                                            && (st.res_assigned_mask & src_bit) != 0
                                                        {
                                                            st.res_assigned_mask |= dst_bit;
                                                        } else {
                                                            st.res_assigned_mask &= !dst_bit;
                                                        }
                                                    }
                                                }
                                            }
                                            if let Some(&slot) = local_var_idx.get(name.as_str())
                                                && !(caught_err && inner_err_phis.contains(name))
                                                && region_err_binding != Some(name.as_str())
                                            {
                                                st.vars[slot] = rhs_val;
                                            }
                                        }
                                        Leaf::Decl {
                                            name, value: None, ..
                                        } => {
                                            if let Some(&dst_bit) =
                                                non_seed_alias_bits.get(name.as_str())
                                            {
                                                st.gen_mask &= !dst_bit;
                                            }
                                            if let Some(&dst_bit) = res_temp_idx.get(name.as_str())
                                            {
                                                st.res_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&dst_bit) =
                                                ret_fn_temp_idx.get(name.as_str())
                                            {
                                                st.ret_fn_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&ibit) = inner_err_idx.get(name.as_str()) {
                                                st.inner_err_mask &= !ibit;
                                            }
                                            if let Some(&slot) = local_var_idx.get(name.as_str())
                                                && !(caught_err && inner_err_phis.contains(name))
                                            {
                                                st.vars[slot] = CloseVal::Undefined;
                                            }
                                        }
                                        Leaf::Raw(Stmt::PhiAssign {
                                            target: name,
                                            value,
                                            exceptional: true,
                                            ..
                                        }) => {
                                            if let Some(&dst_bit) = res_temp_idx.get(name.as_str())
                                            {
                                                st.res_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&dst_bit) =
                                                ret_fn_temp_idx.get(name.as_str())
                                            {
                                                st.ret_fn_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&ibit) = inner_err_idx.get(name.as_str()) {
                                                let preserves_inner = temp_or_catch_param_name(
                                                    value,
                                                    flow_env.catch_param_names,
                                                )
                                                .is_some_and(|src| {
                                                    inner_err_idx.get(src).is_some_and(|&sbit| {
                                                        (st.inner_err_mask & sbit) != 0
                                                    })
                                                });
                                                if !preserves_inner {
                                                    st.inner_err_mask &= !ibit;
                                                }
                                            }
                                            if let Some(&dst_bit) =
                                                non_seed_alias_bits.get(name.as_str())
                                            {
                                                let preserves_rethrow = temp_or_catch_param_name(
                                                    value,
                                                    region_catch_params,
                                                )
                                                .is_some_and(|src| {
                                                    (rethrow_seeds.contains(src)
                                                        && !nested_catch_shadow.contains_key(src))
                                                        || non_seed_alias_bits.get(src).is_some_and(
                                                            |&src_bit| (st.gen_mask & src_bit) != 0,
                                                        )
                                                });
                                                if !preserves_rethrow {
                                                    st.gen_mask &= !dst_bit;
                                                }
                                            }
                                            if let Some(&slot) = local_var_idx.get(name.as_str())
                                                && !(caught_err && inner_err_phis.contains(name))
                                            {
                                                st.vars[slot] = CloseVal::Unknown;
                                            }
                                        }
                                        Leaf::Raw(Stmt::CatchBind { name }) => {
                                            if nested_catch_shadow.contains_key(name.as_str())
                                                || region_err_binding != Some(name.as_str())
                                            {
                                                if let Some(&dst_bit) =
                                                    non_seed_alias_bits.get(name.as_str())
                                                {
                                                    st.gen_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) =
                                                    res_temp_idx.get(name.as_str())
                                                {
                                                    st.res_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) =
                                                    ret_fn_temp_idx.get(name.as_str())
                                                {
                                                    st.ret_fn_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&ibit) =
                                                    inner_err_idx.get(name.as_str())
                                                {
                                                    if st.inner_err_caught {
                                                        st.inner_err_mask |= ibit;
                                                    } else {
                                                        st.inner_err_mask &= !ibit;
                                                    }
                                                }
                                                if let Some(&slot) =
                                                    local_var_idx.get(name.as_str())
                                                {
                                                    st.vars[slot] = CloseVal::ErrObj;
                                                }
                                            }
                                        }
                                        Leaf::Raw(
                                            Stmt::LexStore { name, .. }
                                            | Stmt::GlobalStore { name, .. }
                                            | Stmt::ModuleStore { name, .. },
                                        ) => {
                                            if let Some(&dst_bit) =
                                                non_seed_alias_bits.get(name.as_str())
                                            {
                                                st.gen_mask &= !dst_bit;
                                            }
                                            if let Some(&dst_bit) = res_temp_idx.get(name.as_str())
                                            {
                                                st.res_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&dst_bit) =
                                                ret_fn_temp_idx.get(name.as_str())
                                            {
                                                st.ret_fn_assigned_mask &= !dst_bit;
                                            }
                                            if let Some(&ibit) = inner_err_idx.get(name.as_str()) {
                                                st.inner_err_mask &= !ibit;
                                            }
                                            if let Some(&slot) = local_var_idx.get(name.as_str()) {
                                                st.vars[slot] = CloseVal::Unknown;
                                            }
                                        }
                                        Leaf::Destructure { keys, rest, .. } => {
                                            for target in std::iter::once(rest.as_str())
                                                .chain(keys.iter().map(|(_, t)| t.as_str()))
                                            {
                                                if let Some(&dst_bit) =
                                                    non_seed_alias_bits.get(target)
                                                {
                                                    st.gen_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) = res_temp_idx.get(target) {
                                                    st.res_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) = ret_fn_temp_idx.get(target)
                                                {
                                                    st.ret_fn_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&ibit) = inner_err_idx.get(target) {
                                                    st.inner_err_mask &= !ibit;
                                                }
                                                if let Some(&slot) = local_var_idx.get(target) {
                                                    st.vars[slot] = CloseVal::Unknown;
                                                }
                                            }
                                        }
                                        Leaf::ObjDestructure { keys, .. } => {
                                            for (_, t) in keys {
                                                if let Some(&dst_bit) =
                                                    non_seed_alias_bits.get(t.as_str())
                                                {
                                                    st.gen_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) = res_temp_idx.get(t.as_str())
                                                {
                                                    st.res_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&dst_bit) =
                                                    ret_fn_temp_idx.get(t.as_str())
                                                {
                                                    st.ret_fn_assigned_mask &= !dst_bit;
                                                }
                                                if let Some(&ibit) = inner_err_idx.get(t.as_str()) {
                                                    st.inner_err_mask &= !ibit;
                                                }
                                                if let Some(&slot) = local_var_idx.get(t.as_str()) {
                                                    st.vars[slot] = CloseVal::Unknown;
                                                }
                                            }
                                        }
                                        Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) => {
                                            let is_res_temp =
                                                pure_temp_name(value).is_some_and(|nm| {
                                                    return_res_temps.contains(nm)
                                                        && res_temp_idx.get(nm).is_some_and(
                                                            |&bit| {
                                                                (st.res_assigned_mask & bit) != 0
                                                            },
                                                        )
                                                });
                                            let is_iter_temp =
                                                pure_temp_name(value).is_some_and(|nm| {
                                                    flow_env.allowed_iters.contains(nm)
                                                });
                                            if !is_res_temp && !is_iter_temp {
                                                st.outcome = SimOutcome::Invalid;
                                                break;
                                            }
                                            if is_res_temp {
                                                let checked_val = eval_expr(
                                                    value,
                                                    ret_state,
                                                    base_env,
                                                    local_var_idx,
                                                    &st.vars,
                                                );
                                                if checked_val == CloseVal::PendingAsyncRes {
                                                    st.outcome = SimOutcome::Invalid;
                                                    break;
                                                }
                                                if checked_val.is_definitely_non_object() {
                                                    push_exc_snapshot(&mut try_frames, &st);
                                                    st.outcome = if !try_frames.is_empty() {
                                                        SimOutcome::CaughtByEnclosingTry
                                                    } else if ret_state.is_non_object_return_res()
                                                        && matches!(
                                                            flow_env.mode,
                                                            CloseCompletionMode::NormalFallthrough
                                                        )
                                                    {
                                                        SimOutcome::ResultTypeError
                                                    } else {
                                                        SimOutcome::AbruptOther
                                                    };
                                                    break;
                                                }
                                                if !checked_val.is_definitely_js_object() {
                                                    push_exc_snapshot(&mut try_frames, &st);
                                                }
                                            }
                                        }
                                        Leaf::Raw(Stmt::Throw(e)) => {
                                            if is_pure_type_error_throw_expr(
                                                e,
                                                &local_declared_names,
                                                &type_error_temps,
                                            ) {
                                                if ret_state == RetState::NonCallable
                                                    && !st.inner_err_caught
                                                    && st.ret_loads == 1
                                                    && st.calls == 0
                                                    && st.awaits == 0
                                                {
                                                    if let Some(frame) = try_frames.last_mut() {
                                                        let mut snap = st.clone();
                                                        snap.outcome = SimOutcome::Fallthrough;
                                                        snap.inner_err_caught = true;
                                                        snap.explicit_type_error = true;
                                                        frame.push(snap);
                                                        st.outcome =
                                                            SimOutcome::CaughtByEnclosingTry;
                                                    } else if matches!(
                                                        flow_env.mode,
                                                        CloseCompletionMode::NormalFallthrough
                                                    ) {
                                                        st.outcome =
                                                            SimOutcome::NonCallableTypeError;
                                                    } else {
                                                        st.outcome = SimOutcome::Invalid;
                                                    }
                                                } else if ret_state.is_non_object_return_res()
                                                    && !st.inner_err_caught
                                                    && st.ret_loads == 1
                                                    && st.calls == 1
                                                    && st.awaits
                                                        == usize::from(flow_env.allow_await)
                                                {
                                                    if let Some(frame) = try_frames.last_mut() {
                                                        let mut snap = st.clone();
                                                        snap.outcome = SimOutcome::Fallthrough;
                                                        snap.inner_err_caught = true;
                                                        frame.push(snap);
                                                        st.outcome =
                                                            SimOutcome::CaughtByEnclosingTry;
                                                    } else if matches!(
                                                        flow_env.mode,
                                                        CloseCompletionMode::NormalFallthrough
                                                    ) {
                                                        st.outcome = SimOutcome::ResultTypeError;
                                                    } else {
                                                        st.outcome = SimOutcome::Invalid;
                                                    }
                                                } else {
                                                    st.outcome = SimOutcome::Invalid;
                                                }
                                                break;
                                            }
                                            let throw_outcome = match temp_or_catch_param_name(
                                                e,
                                                region_catch_params,
                                            ) {
                                                Some(nm)
                                                    if rethrow_seeds.contains(nm)
                                                        && !nested_catch_shadow
                                                            .contains_key(nm) =>
                                                {
                                                    SimOutcome::RethrowTarget
                                                }
                                                Some(nm)
                                                    if non_seed_alias_bits.contains_key(nm)
                                                        && !nested_catch_shadow
                                                            .contains_key(nm) =>
                                                {
                                                    if let Some(&bit) = non_seed_alias_bits.get(nm)
                                                        && (st.gen_mask & bit) == 0
                                                    {
                                                        st.req_mask |= bit;
                                                    }
                                                    SimOutcome::RethrowTarget
                                                }
                                                _ => match temp_or_catch_param_name(
                                                    e,
                                                    flow_env.catch_param_names,
                                                ) {
                                                    Some(nm)
                                                        if inner_err_phis.contains(nm)
                                                            && inner_err_phis.len() <= 64
                                                            && inner_err_idx
                                                                .get(nm)
                                                                .is_some_and(|&ibit| {
                                                                    (st.inner_err_mask & ibit) != 0
                                                                }) =>
                                                    {
                                                        SimOutcome::PropagatedInnerErr
                                                    }
                                                    _ => SimOutcome::AbruptOther,
                                                },
                                            };
                                            if let Some(frame) = try_frames.last_mut() {
                                                if throw_outcome == SimOutcome::AbruptOther {
                                                    st.outcome = SimOutcome::Invalid;
                                                } else {
                                                    let mut snap = st.clone();
                                                    snap.outcome = SimOutcome::Fallthrough;
                                                    frame.push(snap);
                                                    st.outcome = SimOutcome::CaughtByEnclosingTry;
                                                }
                                            } else {
                                                st.outcome = throw_outcome;
                                            }
                                            break;
                                        }
                                        Leaf::Raw(Stmt::Return(_) | Stmt::Unreachable) => {
                                            st.outcome = SimOutcome::AbruptOther;
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                                out_states.push(st);
                            }
                            results.push(collapse_sim_states(out_states));
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            let if_ptr = std::ptr::from_ref(node) as usize;
                            let cond_ret_loads = count_expr_return_loads(cond);
                            if cond_ret_loads > 1 {
                                results.push(invalid_set());
                                continue;
                            }
                            let mut then_in: Vec<SimState<'a>> = Vec::new();
                            let mut else_in: Vec<SimState<'a>> = Vec::new();
                            let mut cond_invalid = false;
                            for mut st in in_live {
                                if cond_ret_loads > 0 {
                                    st.ret_loads =
                                        st.ret_loads.saturating_add(cond_ret_loads).min(2);
                                    if st.ret_loads > 1 {
                                        cond_invalid = true;
                                        break;
                                    }
                                    push_exc_snapshot(&mut try_frames, &st);
                                }
                                let t = val_to_truthy(eval_expr(
                                    cond,
                                    ret_state,
                                    base_env,
                                    local_var_idx,
                                    &st.vars,
                                ));
                                if (caught_err || !st.inner_err_caught)
                                    && let Some(if_map) = if_truthy_out.as_deref_mut()
                                {
                                    if_map
                                        .entry(if_ptr)
                                        .and_modify(|prev| {
                                            if *prev != t {
                                                *prev = None;
                                            }
                                        })
                                        .or_insert(t);
                                }
                                match t {
                                    Some(true) => then_in.push(st),
                                    Some(false) => else_in.push(st),
                                    None => {
                                        then_in.push(st.clone());
                                        else_in.push(st);
                                    }
                                }
                            }
                            if cond_invalid {
                                results.push(invalid_set());
                                continue;
                            }
                            match (then_in.is_empty(), else_in.is_empty()) {
                                (false, true) => {
                                    results.push(collapse_sim_states(then_in));
                                    steps.push(SimStep::Seq {
                                        slice: then,
                                        idx: 0,
                                        terminated: Vec::new(),
                                    });
                                }
                                (true, false) => {
                                    results.push(collapse_sim_states(else_in));
                                    steps.push(SimStep::Seq {
                                        slice: otherwise,
                                        idx: 0,
                                        terminated: Vec::new(),
                                    });
                                }
                                (false, false) => {
                                    results.push(collapse_sim_states(then_in));
                                    steps.push(SimStep::BeginIfElse {
                                        else_slice: otherwise,
                                        else_live: else_in,
                                    });
                                    steps.push(SimStep::Seq {
                                        slice: then,
                                        idx: 0,
                                        terminated: Vec::new(),
                                    });
                                }
                                (true, true) => results.push(invalid_set()),
                            }
                        }
                        SNode::Switch { disc, cases } => {
                            let disc_ret_loads = count_expr_return_loads(disc);
                            if disc_ret_loads > 1
                                || cases
                                    .iter()
                                    .any(|c| c.tests.iter().any(|t| count_expr_return_loads(t) > 0))
                            {
                                results.push(invalid_set());
                                continue;
                            }
                            let mut entry_in: Vec<SimState<'a>> = Vec::with_capacity(in_live.len());
                            let mut disc_invalid = false;
                            for mut st in in_live {
                                if disc_ret_loads > 0 {
                                    st.ret_loads =
                                        st.ret_loads.saturating_add(disc_ret_loads).min(2);
                                    if st.ret_loads > 1 {
                                        disc_invalid = true;
                                        break;
                                    }
                                    push_exc_snapshot(&mut try_frames, &st);
                                }
                                entry_in.push(st);
                            }
                            if disc_invalid {
                                results.push(invalid_set());
                                continue;
                            }
                            let default_idx = cases.iter().position(|c| c.tests.is_empty());
                            let mut entry_mask = vec![false; cases.len()];
                            let mut can_skip_all = false;
                            for st in &entry_in {
                                let dval =
                                    eval_expr(disc, ret_state, base_env, local_var_idx, &st.vars);
                                let mut definitely_matched = false;
                                for (c_idx, c) in cases.iter().enumerate() {
                                    if c.tests.is_empty() {
                                        continue;
                                    }
                                    for t in &c.tests {
                                        let tval = eval_expr(
                                            t,
                                            ret_state,
                                            base_env,
                                            local_var_idx,
                                            &st.vars,
                                        );
                                        match eval_strict_eq(dval, tval) {
                                            Some(true) => {
                                                entry_mask[c_idx] = true;
                                                definitely_matched = true;
                                                break;
                                            }
                                            Some(false) => {}
                                            None => {
                                                entry_mask[c_idx] = true;
                                            }
                                        }
                                    }
                                    if definitely_matched {
                                        break;
                                    }
                                }
                                if !definitely_matched {
                                    if let Some(d_idx) = default_idx {
                                        entry_mask[d_idx] = true;
                                    } else {
                                        can_skip_all = true;
                                    }
                                }
                            }
                            results.push(Vec::new());
                            steps.push(SimStep::SwitchStep {
                                cases,
                                entry_mask,
                                can_skip_all,
                                idx: 0,
                                entry_live: collapse_sim_states(entry_in),
                                exited_or_terminated: Vec::new(),
                            });
                        }
                        _ => results.push(invalid_set()),
                    }
                }
            }
        }
        results.pop().unwrap_or_else(invalid_set)
    };

    let build_non_seed_alias_bits =
        |rethrow_seeds: &BTreeSet<String>, rethrow_targets: &[String]| -> BTreeMap<String, u64> {
            let mut bits: BTreeMap<String, u64> = BTreeMap::new();
            for nm in rethrow_targets {
                if !rethrow_seeds.contains(nm) && bits.len() < 64 {
                    let bit = 1u64 << bits.len();
                    bits.insert(nm.clone(), bit);
                }
            }
            bits
        };

    let root_own_catch = (outer_seeds.len() == 1)
        .then(|| outer_seeds.iter().next().map(String::as_str))
        .flatten();
    let rethrow_index = RethrowRegionIndex::build(nodes, root_own_catch);

    let expected_outcome = match flow_env.mode {
        CloseCompletionMode::OuterRethrow { .. } => SimOutcome::RethrowTarget,
        CloseCompletionMode::NormalFallthrough => SimOutcome::Fallthrough,
    };
    let expected_exc_outcome = match flow_env.mode {
        CloseCompletionMode::OuterRethrow { .. } => SimOutcome::RethrowTarget,
        CloseCompletionMode::NormalFallthrough => SimOutcome::PropagatedInnerErr,
    };
    let expected_callable_awaits = usize::from(reg0_metrics.awaits > 0);
    let mut reg0_all_outer_aliases: Vec<String> = outer_aliases.to_vec();
    if !outer_seeds.is_empty() && rethrow_index.regions.len() > 1 {
        let mut seen_outer: BTreeSet<String> = reg0_all_outer_aliases.iter().cloned().collect();
        let outer_seeds_vec: Vec<String> = outer_seeds.iter().cloned().collect();
        let outer_only_per_reg = rethrow_index.resolve_all_with_mode(
            &outer_seeds_vec,
            flow_env.catch_param_names,
            false,
        );
        for (reg_aliases, _) in outer_only_per_reg.into_iter().skip(1) {
            for a in reg_aliases {
                if seen_outer.insert(a.clone()) {
                    reg0_all_outer_aliases.push(a);
                }
            }
        }
    }
    let reg0_non_seed_bits = build_non_seed_alias_bits(outer_seeds, &reg0_all_outer_aliases);
    let root_var_slots = precompute_region_var_slots(nodes, root_own_catch, outer_seeds);
    let mut reg0_no_err_if_truthy: BTreeMap<usize, Option<bool>> = BTreeMap::new();

    // Strict 1-call, 1-`.return`-load (and 1-await when `reg0_metrics.awaits > 0`)
    // requirement across ALL reachable normal paths when `ret_m` is `Callable` or
    // non-nullish `NonCallable` (so `typeof r === "function"` guards skipping the
    // `TypeError`-throwing call on non-callable `it.return` are rejected), exact
    // ECMA-262 §7.4.6 step 6/7 completion (with at most 1 `.return` lookup across all
    // nested catch continuations) on any exceptional `Try.body -> Try.catches` path,
    // and unconditional 0-call / 0-await / `<= 1`-load requirement across BOTH
    // `Undefined` and `Null` states in `O(|AST|)` total time (#147).
    let callable_states_ok = |states: &[SimState<'_>]| -> bool {
        !states.is_empty()
            && states.iter().any(|s| !s.inner_err_caught)
            && states.iter().all(|s| {
                !s.explicit_type_error
                    && s.req_mask == 0
                    && s.ret_loads <= 1
                    && if s.inner_err_caught {
                        s.outcome == expected_exc_outcome && s.calls <= 1 && s.awaits <= s.calls
                    } else {
                        s.outcome == expected_outcome
                            && s.calls == 1
                            && s.ret_loads == 1
                            && s.awaits == expected_callable_awaits
                    }
            })
    };
    let non_callable_states_ok = |states: &[SimState<'_>]| -> bool {
        if states.is_empty() {
            return false;
        }
        let mut saw_call_path = false;
        let mut saw_explicit_te_path = false;
        for s in states {
            if s.req_mask != 0 || s.ret_loads > 1 {
                return false;
            }
            if s.inner_err_caught {
                if s.explicit_type_error {
                    if s.outcome != expected_exc_outcome
                        || s.ret_loads != 1
                        || s.calls != 0
                        || s.awaits != 0
                    {
                        return false;
                    }
                    saw_explicit_te_path = true;
                } else if s.outcome != expected_exc_outcome || s.calls > 1 || s.awaits > s.calls {
                    return false;
                } else if s.calls == 1 && s.ret_loads == 1 && s.awaits == 0 {
                    saw_call_path = true;
                }
            } else if s.outcome == SimOutcome::NonCallableTypeError {
                if !matches!(flow_env.mode, CloseCompletionMode::NormalFallthrough)
                    || s.ret_loads != 1
                    || s.calls != 0
                    || s.awaits != 0
                {
                    return false;
                }
                saw_explicit_te_path = true;
            } else if s.outcome == SimOutcome::NonCallableCallTypeError
                && s.calls == 1
                && s.ret_loads == 1
                && s.awaits == 0
            {
                saw_call_path = true;
            } else {
                return false;
            }
        }
        (saw_call_path || saw_explicit_te_path) && !(saw_call_path && saw_explicit_te_path)
    };
    let callable_states = simulate_region(
        &RegionSimParams {
            region_slice: nodes,
            ret_state: RetState::Callable,
            caught_err: false,
            region_err_binding: root_own_catch,
            rethrow_seeds: outer_seeds,
            non_seed_alias_bits: &reg0_non_seed_bits,
            region_catch_params: flow_env.catch_param_names,
            var_slots: &root_var_slots,
        },
        (!reg0_ifs.is_empty()).then_some(&mut reg0_no_err_if_truthy),
    );
    if !callable_states_ok(&callable_states) {
        return false;
    }
    let non_callable_states = simulate_region(
        &RegionSimParams {
            region_slice: nodes,
            ret_state: RetState::NonCallable,
            caught_err: false,
            region_err_binding: root_own_catch,
            rethrow_seeds: outer_seeds,
            non_seed_alias_bits: &reg0_non_seed_bits,
            region_catch_params: flow_env.catch_param_names,
            var_slots: &root_var_slots,
        },
        None,
    );
    if !non_callable_states_ok(&non_callable_states) {
        return false;
    }
    if matches!(flow_env.mode, CloseCompletionMode::NormalFallthrough) {
        let fn_res_states = simulate_region(
            &RegionSimParams {
                region_slice: nodes,
                ret_state: RetState::CallableFnResult,
                caught_err: false,
                region_err_binding: root_own_catch,
                rethrow_seeds: outer_seeds,
                non_seed_alias_bits: &reg0_non_seed_bits,
                region_catch_params: flow_env.catch_param_names,
                var_slots: &root_var_slots,
            },
            None,
        );
        if !callable_states_ok(&fn_res_states) {
            return false;
        }
        let expected_res_te_awaits = if reg0_metrics.saw_vm_op {
            expected_callable_awaits
        } else {
            usize::from(flow_env.allow_await)
        };
        for rs in [
            RetState::CallablePrimResult,
            RetState::CallableNullResult,
            RetState::CallableUndefinedResult,
        ] {
            let bad_res_states = simulate_region(
                &RegionSimParams {
                    region_slice: nodes,
                    ret_state: rs,
                    caught_err: false,
                    region_err_binding: root_own_catch,
                    rethrow_seeds: outer_seeds,
                    non_seed_alias_bits: &reg0_non_seed_bits,
                    region_catch_params: flow_env.catch_param_names,
                    var_slots: &root_var_slots,
                },
                None,
            );
            let bad_res_ok = !bad_res_states.is_empty()
                && bad_res_states
                    .iter()
                    .any(|s| s.calls == 1 && s.awaits == expected_res_te_awaits)
                && bad_res_states.iter().all(|s| {
                    !s.explicit_type_error
                        && s.req_mask == 0
                        && s.ret_loads <= 1
                        && if s.inner_err_caught {
                            s.outcome == SimOutcome::PropagatedInnerErr
                                && s.calls <= 1
                                && s.awaits <= s.calls
                        } else {
                            s.outcome == SimOutcome::ResultTypeError
                                && s.calls == 1
                                && s.ret_loads == 1
                                && s.awaits == expected_res_te_awaits
                        }
                });
            if !bad_res_ok {
                return false;
            }
        }
    }
    for rs in [RetState::Undefined, RetState::Null] {
        let nullish_states = simulate_region(
            &RegionSimParams {
                region_slice: nodes,
                ret_state: rs,
                caught_err: false,
                region_err_binding: root_own_catch,
                rethrow_seeds: outer_seeds,
                non_seed_alias_bits: &reg0_non_seed_bits,
                region_catch_params: flow_env.catch_param_names,
                var_slots: &root_var_slots,
            },
            None,
        );
        let nullish_ok = !nullish_states.is_empty()
            && nullish_states.iter().any(|s| !s.inner_err_caught)
            && nullish_states.iter().all(|s| {
                let want = if s.inner_err_caught {
                    expected_exc_outcome
                } else {
                    expected_outcome
                };
                s.outcome == want
                    && s.calls == 0
                    && s.awaits == 0
                    && s.ret_loads <= 1
                    && s.req_mask == 0
            });
        if !nullish_ok {
            return false;
        }
    }

    if !reg0_ifs.is_empty() {
        let mut reg0_caught_err_if_truthy: BTreeMap<usize, Option<bool>> = BTreeMap::new();
        let _ = simulate_region(
            &RegionSimParams {
                region_slice: nodes,
                ret_state: RetState::Callable,
                caught_err: true,
                region_err_binding: root_own_catch,
                rethrow_seeds: outer_seeds,
                non_seed_alias_bits: &reg0_non_seed_bits,
                region_catch_params: flow_env.catch_param_names,
                var_slots: &root_var_slots,
            },
            Some(&mut reg0_caught_err_if_truthy),
        );
        for (if_ptr, then_arm, else_arm) in reg0_ifs {
            let b_no_err = reg0_no_err_if_truthy.get(&if_ptr).copied().flatten();
            let b_err = reg0_caught_err_if_truthy.get(&if_ptr).copied().flatten();
            if let (Some(pos_err), Some(pos_no_err)) = (b_err, b_no_err)
                && pos_err != pos_no_err
            {
                let (has_err_arm, no_err_arm) = if pos_err {
                    (then_arm, else_arm)
                } else {
                    (else_arm, then_arm)
                };
                let he_m = count_region_metrics(has_err_arm);
                let ne_m = count_region_metrics(no_err_arm);
                if he_m.calls != 0 || ne_m.calls != 0 || ne_m.throws != 0 || he_m.tinos != 0 {
                    return false;
                }
            }
        }
    }
    true
}

fn expr_check_return_loads(
    e: &Expr,
    allowed_iters: Option<&BTreeSet<String>>,
) -> (bool, bool, Vec<String>) {
    let mut saw_return = false;
    let mut saw_foreign = false;
    let mut targets = Vec::new();
    let mut stack: Vec<&Expr> = vec![e];
    while let Some(cur) = stack.pop() {
        let recv = match cur {
            Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } if matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return") => {
                Some(object.as_ref())
            }
            Expr::PropName { object, name, .. } if name == "return" => Some(object.as_ref()),
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } => Some(obj.as_ref()),
            _ => None,
        };
        if let Some(obj) = recv {
            saw_return = true;
            if let Some(nm) = temp_name(obj) {
                targets.push(nm.to_string());
                if let Some(allowed) = allowed_iters
                    && !allowed.contains(nm)
                {
                    saw_foreign = true;
                }
            } else if allowed_iters.is_some() {
                saw_foreign = true;
            }
        }
        stack.extend(expr_children(cur));
    }
    (saw_return, saw_foreign, targets)
}

fn cleanup_expr_ok(
    root: &Expr,
    env: &CleanupExprEnv<'_>,
    counts: &mut CleanupCounts,
    allow_top_return_call: bool,
) -> bool {
    let recv_ok = |recv: &Expr| -> bool {
        env.allowed_iters
            .is_none_or(|set| temp_name(recv).is_some_and(|nm| set.contains(nm)))
    };
    let is_nullish_side = |e: &Expr| -> bool {
        crate::expr::is_nullish_lit(e)
            || matches!(
                e,
                Expr::Ident(id)
                    if id == "undefined" && !env.local_declared_names.contains("undefined")
            )
            || temp_name(e).is_some_and(|nm| env.nullish_temps.contains(nm))
    };
    let mut stack: Vec<(&Expr, bool, bool)> = vec![(root, allow_top_return_call, false)];
    while let Some((cur, at_top_call_pos, in_short_circuit)) = stack.pop() {
        match cur {
            Expr::Lit(_) | Expr::Temp { .. } | Expr::GlobalThis => {}
            Expr::Ident(id) => {
                let allowed = matches!(id.as_str(), "undefined" | "Boolean" | "TypeError")
                    || env.local_declared_names.contains(id)
                    || env.allowed_iters.is_some_and(|set| set.contains(id));
                if !allowed {
                    return false;
                }
            }
            Expr::Unary {
                op:
                    UnOp::IsTrue
                    | UnOp::IsFalse
                    | UnOp::JumpNez
                    | UnOp::JumpEqz
                    | UnOp::LogicalNot
                    | UnOp::TypeOf,
                operand,
            } => stack.push((operand, false, in_short_circuit)),
            Expr::Compare {
                op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                left,
                right,
            } => {
                stack.push((right, false, in_short_circuit));
                stack.push((left, false, in_short_circuit));
            }
            Expr::Compare {
                op: CmpOp::Eq | CmpOp::NotEq,
                left,
                right,
            } => {
                if !is_nullish_side(left) && !is_nullish_side(right) {
                    return false;
                }
                stack.push((right, false, in_short_circuit));
                stack.push((left, false, in_short_circuit));
            }
            Expr::Logical { left, right, .. } => {
                stack.push((right, false, true));
                stack.push((left, false, true));
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push((else_expr, false, true));
                stack.push((then_expr, false, true));
                stack.push((cond, false, true));
            }
            Expr::Await { value, .. } => {
                if !env.allow_await || !at_top_call_pos || in_short_circuit {
                    return false;
                }
                let is_ret_call = (env.classify_return_call)(value) != CloseCallKind::None;
                let is_ret_res =
                    pure_temp_name(value).is_some_and(|nm| env.return_res_temps.contains(nm));
                if !is_ret_call && !is_ret_res {
                    return false;
                }
                counts.await_count += 1;
                stack.push((value, is_ret_call, false));
            }
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } => {
                if !at_top_call_pos || in_short_circuit || !recv_ok(obj) {
                    return false;
                }
                counts.iter_op_return_count += 1;
                counts.return_call_count += 1;
                stack.push((obj, false, false));
            }
            Expr::PropName { object, name, .. } => {
                if name == "return" && recv_ok(object) {
                    if in_short_circuit {
                        return false;
                    }
                    counts.return_load_count += 1;
                    stack.push((object, false, false));
                } else if name == "prototype"
                    && (matches!(object.as_ref(), Expr::Ident(id) if id == "TypeError")
                        || matches!(
                            object.as_ref(),
                            Expr::PropName { object: g, name: gn, .. }
                                if matches!(g.as_ref(), Expr::GlobalThis) && gn == "TypeError"
                        ))
                {
                    stack.push((object, false, in_short_circuit));
                } else if matches!(object.as_ref(), Expr::GlobalThis)
                    && matches!(name.as_str(), "Boolean" | "TypeError")
                {
                } else {
                    return false;
                }
            }
            Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
                let is_ret = matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
                    && recv_ok(object);
                if !is_ret || in_short_circuit {
                    return false;
                }
                counts.return_load_count += 1;
                stack.push((object, false, false));
            }
            Expr::Call {
                callee,
                this,
                args,
                kind,
            } => {
                if !in_short_circuit
                    && is_pure_type_error_call(
                        cur,
                        env.local_declared_names,
                        &env.type_error_temps.ctor_temps,
                    )
                {
                    continue;
                }
                if !matches!(
                    kind,
                    erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic
                ) {
                    return false;
                }
                let is_boolean_ctor = matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
                    || matches!(
                        callee.as_ref(),
                        Expr::PropName { object: g, name: gn, .. }
                            if matches!(g.as_ref(), Expr::GlobalThis) && gn == "Boolean"
                    );
                if is_boolean_ctor && this.is_none() && args.len() == 1 {
                    stack.push((&args[0], false, in_short_circuit));
                    continue;
                }
                if !at_top_call_pos || in_short_circuit {
                    return false;
                }
                match callee.as_ref() {
                    Expr::Temp { name, .. } => {
                        if !env.return_fn_temps.contains(name)
                            || !this.as_deref().is_some_and(recv_ok)
                            || !args.is_empty()
                        {
                            return false;
                        }
                        counts.return_call_count += 1;
                        if let Some(t) = this.as_deref() {
                            stack.push((t, false, false));
                        }
                        stack.push((callee, false, false));
                    }
                    Expr::PropName { object, name, .. } if name == "return" => {
                        if !recv_ok(object)
                            || !this.as_deref().is_none_or(recv_ok)
                            || !args.is_empty()
                        {
                            return false;
                        }
                        counts.return_call_count += 1;
                        if let Some(t) = this.as_deref() {
                            stack.push((t, false, false));
                        }
                        stack.push((callee, false, false));
                    }
                    Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
                        if !matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
                            || !recv_ok(object)
                            || !this.as_deref().is_none_or(recv_ok)
                            || !args.is_empty()
                        {
                            return false;
                        }
                        counts.return_call_count += 1;
                        if let Some(t) = this.as_deref() {
                            stack.push((t, false, false));
                        }
                        stack.push((callee, false, false));
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    true
}

/// Grow the rethrow-alias set through grounded all-writes phi/declare temp copies (#147).
#[cfg(test)]
pub(in crate::folds) fn collect_aliases(
    nodes: &[SNode],
    aliases: &mut Vec<String>,
    grew: &mut bool,
) {
    let seed_params: BTreeSet<String> = aliases.iter().cloned().collect();
    let (grounded, _) = compute_rethrow_aliases(nodes, aliases, None, &seed_params);
    for nm in grounded {
        if !aliases.contains(&nm) {
            aliases.push(nm);
            *grew = true;
        }
    }
}

/// Whether the expression contains a `"return"`-keyed load.
#[cfg(test)]
pub(in crate::folds) fn expr_has_return_load(e: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::PropDyn { key, .. } | Expr::PropIndex { index: key, .. } if matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return") =>
            {
                return true;
            }
            Expr::PropName { name, .. } if name == "return" => return true,
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn take_unused_value_expr_load(leaves: &mut Vec<Leaf>, res_name: &str) -> bool {
    let matches_load = matches!(
        leaves.first(),
        Some(Leaf::Raw(Stmt::Expr(Expr::PropName {
            object,
            name: prop,
            ..
        }))) if prop == "value" && temp_name(object) == Some(res_name)
    );
    if matches_load {
        leaves.remove(0);
        true
    } else {
        false
    }
}

fn mint_unused_for_of_binding(body: &[SNode], head_expr: &Expr) -> String {
    let mut taken = BTreeSet::new();
    collect_all_names_in_nodes(body, &mut taken);
    collect_all_names_in_expr(head_expr, &mut taken);
    if !taken.contains("_unused") {
        return "_unused".to_string();
    }
    let mut idx = 1usize;
    loop {
        let cand = format!("_unused${idx}");
        if !taken.contains(&cand) && crate::legalize::is_legal_ident(&cand) {
            return cand;
        }
        idx += 1;
    }
}

pub(in crate::folds) fn retain_live_unwrapped_phi_decls(
    out: &mut Vec<SNode>,
    candidates: Vec<Leaf>,
) {
    if candidates.is_empty() {
        return;
    }
    let mut keep = Vec::new();
    for l in candidates {
        if let Leaf::Raw(Stmt::PhiDecl { ref name, .. }) = l {
            let mut used_or_written = nodes_use_any(out, std::slice::from_ref(name));
            if !used_or_written {
                walk_leaves(out, &mut |leaf| {
                    if let Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. } =
                        leaf
                        && target == name
                    {
                        used_or_written = true;
                    }
                });
            }
            if used_or_written {
                keep.push(l);
            }
        }
    }
    if !keep.is_empty() {
        out.insert(0, SNode::Stmts(keep));
    }
}

fn unwrap_top_level_cleanup_trys_with_flags(
    out: &mut Vec<SNode>,
    allowed_iters: Option<&BTreeSet<String>>,
    done_flags: &LoopDoneFlags,
    allow_await: bool,
) {
    let mut extra_phis = Vec::new();
    let mut idx = 0;
    while idx < out.len() {
        let is_cleanup = matches!(
            &out[idx],
            SNode::Try {
                catches,
                finally: None,
                ..
            } if cleanup_handlers_ok_for_iters_with_flags(
                catches,
                allowed_iters,
                done_flags,
                allow_await,
            )
        );
        if is_cleanup {
            let mut removed = out.remove(idx);
            let SNode::Try { body, catches, .. } = &mut removed else {
                continue;
            };
            extra_phis.extend(crate::folds::control::extract_phi_decls_from_catches(
                catches,
            ));
            let inner = std::mem::take(body);
            let mut replacement = vec![SNode::Honest(
                "iterator-cleanup try/catch folded into for-of's implicit cleanup (ECMA-262 §14.7.5)"
                    .to_string(),
            )];
            replacement.extend(inner);
            out.splice(idx..idx, replacement);
            continue;
        }
        idx += 1;
    }
    retain_live_unwrapped_phi_decls(out, extra_phis);
}

fn strip_cond_with_polarity(cond: &Expr) -> (&Expr, bool) {
    let mut e = cond;
    let mut positive = true;
    loop {
        match e {
            Expr::Unary {
                op: UnOp::IsTrue | UnOp::JumpNez,
                operand,
            } => e = operand,
            Expr::Unary {
                op: UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                operand,
            } => {
                positive = !positive;
                e = operand;
            }
            _ => break,
        }
    }
    (e, positive)
}

fn slice_has_free_unlabeled_loop_jump(nodes: &[SNode]) -> bool {
    let mut stack: Vec<(&[SNode], bool)> = vec![(nodes, false)];
    while let Some((slice, in_switch)) = stack.pop() {
        for n in slice {
            match n {
                SNode::Continue { label: None } => return true,
                SNode::Break { label: None } if !in_switch => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, in_switch));
                    stack.push((then, in_switch));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push((b, in_switch)),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push((f, in_switch));
                    }
                    for c in catches.iter().rev() {
                        stack.push((&c.body, in_switch));
                    }
                    stack.push((body, in_switch));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push((&c.body, true));
                    }
                }
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn slice_has_free_unlabeled_break(nodes: &[SNode]) -> bool {
    let mut stack: Vec<(&[SNode], bool)> = vec![(nodes, false)];
    while let Some((slice, in_switch)) = stack.pop() {
        for n in slice {
            match n {
                SNode::Break { label: None } if !in_switch => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, in_switch));
                    stack.push((then, in_switch));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push((b, in_switch)),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push((f, in_switch));
                    }
                    for c in catches.iter().rev() {
                        stack.push((&c.body, in_switch));
                    }
                    stack.push((body, in_switch));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push((&c.body, true));
                    }
                }
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn slice_has_free_labeled_break(nodes: &[SNode], target_lbl: &str) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Break { label: Some(l) } if l == target_lbl => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) | SNode::ForOf { body: b, .. } | SNode::ForIn { body: b, .. } => {
                    stack.push(b);
                }
                SNode::Labeled { label: l, body: b } => {
                    if l != target_lbl {
                        stack.push(b);
                    }
                }
                SNode::While {
                    label: l, body: b, ..
                }
                | SNode::DoWhile {
                    label: l, body: b, ..
                } => {
                    if l.as_deref() != Some(target_lbl) {
                        stack.push(b);
                    }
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
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// Zero-allocation structural pre-filter for `try_fold_hermes_for_of` (#147)
/// so non-matching `while (true)` loops never clone `body`.
fn hermes_for_of_quick_precheck(nodes: &[SNode], i: usize, body: &[SNode]) -> bool {
    let mut pj = i;
    while pj > 0 && is_non_marker_honest(&nodes[pj - 1]) {
        pj -= 1;
    }
    let Some(SNode::Stmts(pre_last)) = pj.checked_sub(1).and_then(|k| nodes.get(k)) else {
        return false;
    };
    if !matches!(pre_last.last(), Some(Leaf::Raw(Stmt::PhiAssign { .. }))) {
        return false;
    }
    // Verify `body` begins with `[Stmts(PhiDecl...), If, Stmts, If|Switch, ...]` without cloning.
    let mut idx = 0usize;
    let mut saw_hdr = false;
    let mut hdr_starts_phi = false;
    while idx < body.len() {
        match &body[idx] {
            n if is_non_marker_honest(n) => idx += 1,
            SNode::Stmts(r) if r.is_empty() => idx += 1,
            SNode::Stmts(r) => {
                if !saw_hdr {
                    saw_hdr = true;
                    hdr_starts_phi = matches!(r.first(), Some(Leaf::Raw(Stmt::PhiDecl { .. })));
                }
                idx += 1;
            }
            _ => break,
        }
    }
    if !saw_hdr || !hdr_starts_phi || !matches!(body.get(idx), Some(SNode::If { .. })) {
        return false;
    }
    idx += 1;
    let mut saw_join = false;
    while idx < body.len() {
        match &body[idx] {
            n if is_non_marker_honest(n) => idx += 1,
            SNode::Stmts(r) if r.is_empty() => idx += 1,
            SNode::Stmts(_) => {
                saw_join = true;
                idx += 1;
            }
            _ => break,
        }
    }
    saw_join && matches!(body.get(idx), Some(SNode::If { .. } | SNode::Switch { .. }))
}

/// Recover Hermes `IteratorBegin` + `IteratorNext` + `IteratorClose` loops into
/// `SNode::ForOf`, re-homing the absorbed post-loop tail (`next_it === undefined`)
/// right after the folded `ForOf`.
fn try_fold_hermes_for_of(
    nodes: &mut Vec<SNode>,
    i: usize,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) -> Option<usize> {
    let SNode::While {
        label: while_label_opt,
        cond: None,
        body,
    } = &nodes[i]
    else {
        return None;
    };
    if while_label_opt
        .as_deref()
        .is_some_and(|l| !l.starts_with("L$"))
        || !hermes_for_of_quick_precheck(nodes, i, body)
    {
        return None;
    }
    let while_label = while_label_opt.clone();
    let mut sig: Vec<SNode> = Vec::new();
    for n in body {
        if is_non_marker_honest(n) || matches!(n, SNode::Stmts(r) if r.is_empty()) {
            continue;
        }
        if let (Some(SNode::Stmts(prev)), SNode::Stmts(cur)) = (sig.last_mut(), n) {
            prev.extend_from_slice(cur);
        } else {
            sig.push(n.clone());
        }
    }
    let [
        SNode::Stmts(hdr),
        SNode::If {
            cond: done_cond,
            then: d_then,
            otherwise: d_else,
        },
        SNode::Stmts(join_run),
        exit_dispatch,
        trailing_iter_sibs @ ..,
    ] = sig.as_slice()
    else {
        return None;
    };

    // 1. Pre-loop: `[..., const it = GetIterator(src), (const next = it.next)?, it_phi = it]`.
    let pre = merged_pre_leaves(nodes, i);
    let mut tail = pre.len();
    let mut pre_assigns: Vec<(String, Expr)> = Vec::new();
    while tail > 0 {
        match &pre[tail - 1] {
            Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                pre_assigns.push((target.clone(), value.clone()));
                tail -= 1;
            }
            _ => break,
        }
    }
    if tail == 0 {
        return None;
    }
    let mut pre_next_name: Option<String> = None;
    if tail >= 2
        && let Leaf::Raw(Stmt::Declare {
            name: nname,
            value: Expr::PropName { object, name, .. },
            ..
        }) = &pre[tail - 1]
        && name == "next"
        && let Leaf::Raw(Stmt::Declare {
            name: iname,
            value:
                Expr::Iter {
                    op: IterOp::GetIterator,
                    ..
                },
            ..
        }) = &pre[tail - 2]
        && temp_name(object) == Some(iname.as_str())
    {
        pre_next_name = Some(nname.clone());
        tail -= 1;
    }
    let (it_name, it_vid, src_expr) = match &pre[tail - 1] {
        Leaf::Raw(Stmt::Declare {
            name: it_name,
            value:
                Expr::Iter {
                    op: IterOp::GetIterator,
                    obj,
                    ..
                },
            value_id,
            ..
        }) => (it_name.clone(), *value_id, (**obj).clone()),
        _ => return None,
    };
    let pre_cut = pre.len() - (tail - 1);

    // 2. Header: `[var it_phi; (const next = it_phi.next)?; const res = next.call(it_phi); const done = res.done;]`.
    let mut k = 0;
    let mut hdr_phis: Vec<(String, ValueId)> = Vec::new();
    while let Some(Leaf::Raw(Stmt::PhiDecl { name, value_id })) = hdr.get(k) {
        hdr_phis.push((name.clone(), *value_id));
        k += 1;
    }
    if hdr_phis.len() != 1 || pre_assigns.len() != 1 {
        return None;
    }
    let (it_phi_name, it_phi_vid) = hdr_phis[0].clone();
    if pre_assigns[0].0 != it_phi_name || temp_name(&pre_assigns[0].1) != Some(it_name.as_str()) {
        return None;
    }
    let mut next_name = pre_next_name;
    if next_name.is_none()
        && let Some(Leaf::Raw(Stmt::Declare {
            name: nname,
            value: Expr::PropName { object, name, .. },
            ..
        })) = hdr.get(k)
        && name == "next"
        && temp_name(object) == Some(it_phi_name.as_str())
    {
        next_name = Some(nname.clone());
        k += 1;
    }
    let next_name = next_name?;
    let res_name = match hdr.get(k) {
        Some(Leaf::Raw(Stmt::Declare {
            name: rname,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            ..
        })) => {
            let direct_this_ok = temp_name(callee) == Some(next_name.as_str())
                && this.as_deref().and_then(temp_name) == Some(it_phi_name.as_str())
                && args.is_empty();
            if !direct_this_ok {
                return None;
            }
            rname.clone()
        }
        _ => return None,
    };
    k += 1;
    while matches!(
        hdr.get(k),
        Some(Leaf::Raw(
            Stmt::Elided { .. } | Stmt::ThrowIfNotObject { .. }
        ))
    ) {
        k += 1;
    }
    let mut done_names: Vec<String> = Vec::new();
    match hdr.get(k) {
        Some(Leaf::Raw(Stmt::Declare {
            name: dname,
            value: Expr::PropName { object, name, .. },
            ..
        })) if name == "done" && temp_name(object) == Some(res_name.as_str()) => {
            done_names.push(dname.clone());
            k += 1;
        }
        _ => return None,
    }
    // Optional `const done_bool = Boolean(done)` / unary truthiness coercion.
    if let Some(Leaf::Raw(Stmt::Declare {
        name: bname,
        value:
            Expr::Call {
                callee,
                this: None,
                args,
                ..
            },
        ..
    })) = hdr.get(k)
        && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
        && args.len() == 1
        && temp_name(&args[0]).is_some_and(|n| done_names.iter().any(|dn| dn == n))
    {
        done_names.push(bname.clone());
        k += 1;
    }
    if k != hdr.len() {
        return None;
    }

    // 3. `if (done)`:
    let (done_inner, done_pos) = strip_cond_with_polarity(done_cond);
    let cond_temp = temp_name(done_inner)?;
    if !done_names.iter().any(|dn| dn == cond_temp) {
        return None;
    }
    let (done_arm, next_arm) = if done_pos {
        (d_then, d_else)
    } else {
        (d_else, d_then)
    };
    // `join_run` declares `var val_phi; var next_it;`.
    let mut join_phis: BTreeMap<String, ValueId> = BTreeMap::new();
    for l in join_run {
        match l {
            Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
                join_phis.insert(name.clone(), *value_id);
            }
            Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState" => {}
            _ => return None,
        }
    }
    if join_phis.len() != 2 {
        return None;
    }

    // Parse `done_arm`: sets both join phis to `undefined` (directly or via a local temp).
    let mut done_undef_temps: BTreeSet<String> = BTreeSet::new();
    let mut done_assigned: BTreeSet<String> = BTreeSet::new();
    for n in done_arm {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    match l {
                        Leaf::Raw(Stmt::Declare {
                            name,
                            value: Expr::Lit(Lit::Undefined),
                            ..
                        }) => {
                            done_undef_temps.insert(name.clone());
                        }
                        Leaf::Raw(Stmt::PhiAssign {
                            target,
                            value,
                            exceptional: false,
                            ..
                        }) if join_phis.contains_key(target) => {
                            let is_undef = matches!(value, Expr::Lit(Lit::Undefined))
                                || temp_name(value).is_some_and(|nm| done_undef_temps.contains(nm));
                            if !is_undef {
                                return None;
                            }
                            done_assigned.insert(target.clone());
                        }
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
    }
    if done_assigned.len() != 2 {
        return None;
    }

    // Parse `next_arm`: sets `val_phi = res.value` and `next_it = it_phi`.
    let mut val_load_temps: BTreeSet<String> = BTreeSet::new();
    let mut val_phi_name: Option<String> = None;
    let mut next_it_name: Option<String> = None;
    for n in next_arm {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    match l {
                        Leaf::Raw(Stmt::Declare {
                            name,
                            value:
                                Expr::PropName {
                                    object, name: prop, ..
                                },
                            ..
                        }) if prop == "value" && temp_name(object) == Some(res_name.as_str()) => {
                            val_load_temps.insert(name.clone());
                        }
                        Leaf::Raw(Stmt::PhiAssign {
                            target,
                            value,
                            exceptional: false,
                            ..
                        }) if join_phis.contains_key(target) => {
                            let is_val = matches!(
                                value,
                                Expr::PropName { object, name: prop, .. }
                                    if prop == "value" && temp_name(object) == Some(res_name.as_str())
                            ) || temp_name(value)
                                .is_some_and(|nm| val_load_temps.contains(nm));
                            if is_val && val_phi_name.is_none() {
                                val_phi_name = Some(target.clone());
                            } else if temp_name(value) == Some(it_phi_name.as_str())
                                && next_it_name.is_none()
                            {
                                next_it_name = Some(target.clone());
                            } else {
                                return None;
                            }
                        }
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
    }
    let val_phi_name = val_phi_name?;
    let next_it_name = next_it_name?;
    if val_phi_name == next_it_name {
        return None;
    }
    let val_phi_vid = *join_phis.get(&val_phi_name)?;

    // 4. `if (next_it === undefined) { <POST_LOOP_TAIL> } else { <BODY> }`
    //    (or post-order `switch (next_it) { case undefined: <POST_LOOP_TAIL> default: <BODY> }`):
    let mut from_switch = false;
    let (exit_arm, inline_iter_arm): (&[SNode], &[SNode]) = match exit_dispatch {
        SNode::If {
            cond: exit_cond,
            then: e_then,
            otherwise: e_else,
        } => {
            let (ec_inner, mut is_undef_pos) = strip_cond_with_polarity(exit_cond);
            let Expr::Compare { op, left, right } = ec_inner else {
                return None;
            };
            let cmp_eq = match op {
                CmpOp::StrictEq | CmpOp::Eq => true,
                CmpOp::StrictNotEq | CmpOp::NotEq => false,
                _ => return None,
            };
            if !cmp_eq {
                is_undef_pos = !is_undef_pos;
            }
            let tested = if matches!(left.as_ref(), Expr::Lit(Lit::Undefined)) {
                temp_name(right)?
            } else if matches!(right.as_ref(), Expr::Lit(Lit::Undefined)) {
                temp_name(left)?
            } else {
                return None;
            };
            if tested != next_it_name {
                return None;
            }
            if is_undef_pos {
                (e_then.as_slice(), e_else.as_slice())
            } else {
                (e_else.as_slice(), e_then.as_slice())
            }
        }
        SNode::Switch { disc, cases }
            if trailing_iter_sibs.is_empty()
                && temp_name(disc) == Some(next_it_name.as_str())
                && cases.len() == 2 =>
        {
            from_switch = true;
            let undef_case = cases
                .iter()
                .find(|c| c.tests.len() == 1 && matches!(c.tests[0], Expr::Lit(Lit::Undefined)))?;
            let def_case = cases.iter().find(|c| c.tests.is_empty())?;
            (undef_case.body.as_slice(), def_case.body.as_slice())
        }
        _ => return None,
    };
    let iter_arm: &[SNode] = if trailing_iter_sibs.is_empty() {
        inline_iter_arm
    } else if inline_iter_arm.is_empty() {
        trailing_iter_sibs
    } else {
        return None;
    };

    let mut post_tail = exit_arm.to_vec();
    let can_pop_loop_break = (!from_switch
        && matches!(
            post_tail.last(),
            Some(SNode::Break { label }) if label.is_none() || *label == while_label
        ))
        || (from_switch
            && while_label.is_some()
            && matches!(post_tail.last(), Some(SNode::Break { label }) if *label == while_label));
    if can_pop_loop_break {
        post_tail.pop();
    } else if !crate::folds::machines::async_fn::seq_ends_abruptly(&post_tail) {
        return None;
    }
    if slice_has_free_unlabeled_loop_jump(&post_tail)
        || (while_label
            .as_deref()
            .is_some_and(|wl| slice_references_label(&post_tail, wl)))
    {
        return None;
    }

    // 5. Rebuild `iter_body`: guard against early `break` falling into a non-empty
    //    `post_tail`, unwrap `IteratorClose` `Try` wrappers targeting
    //    THIS loop's iterator (#147), substitute `next_it` -> `it_phi` copy
    //    plumbing, and strip back-edge `it_phi = next_it;`.
    let mut iter_body = iter_arm.to_vec();
    if from_switch {
        if matches!(iter_body.last(), Some(SNode::Break { label: None })) {
            iter_body.pop();
        }
        // Any remaining unlabeled `break;` inside `Switch`'s `default:` arm exited
        // the `Switch` (continuing the `While`), NOT the `While` loop!
        if slice_has_free_unlabeled_break(&iter_body) {
            return None;
        }
    }
    if !post_tail.is_empty() {
        let has_early_loop_break = (!from_switch && slice_has_free_unlabeled_break(&iter_body))
            || while_label
                .as_deref()
                .is_some_and(|wl| slice_has_free_labeled_break(&iter_body, wl));
        if has_early_loop_break {
            return None;
        }
    }
    let seed_iters = vec![it_name.clone(), it_phi_name.clone(), next_it_name.clone()];
    let loop_iter_aliases = collect_pure_iter_aliases(&iter_body, &seed_iters);
    let falsy_done_seeds: Vec<String> = done_names
        .iter()
        .filter(|dn| !nodes_have_any_write_to(dn, &iter_body))
        .cloned()
        .collect();
    let loop_done_flags = LoopDoneFlags {
        exact_false: BTreeSet::new(),
        falsy: collect_pure_iter_aliases(&iter_body, &falsy_done_seeds),
    };
    unwrap_top_level_cleanup_trys_with_flags(
        &mut iter_body,
        Some(&loop_iter_aliases),
        &loop_done_flags,
        false,
    );
    if let Some(wl) = while_label.as_deref() {
        unlabel_direct_jumps_in_slice(&mut iter_body, wl);
        if slice_references_label(&iter_body, wl) {
            return None;
        }
    }
    let mut roots = BTreeMap::new();
    roots.insert(
        it_phi_name.clone(),
        Expr::Temp {
            name: it_phi_name.clone(),
            value: it_phi_vid,
        },
    );
    // Strip `it_phi = next_it` back-edge assigns anywhere in `iter_body`.
    walk_stmts_runs_mut(&mut iter_body, |run| {
        run.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                    if target == &it_phi_name
                        && (temp_name(value) == Some(next_it_name.as_str())
                            || temp_name(value) == Some(it_phi_name.as_str()))
            )
        });
    });
    elim_internal_copy_phis(&mut iter_body, &roots);
    drop_self_assign_tail(&mut iter_body);
    if matches!(iter_body.last(), Some(SNode::Continue { label: None })) {
        iter_body.pop();
    }

    let mut internals = vec![
        it_name.clone(),
        next_name,
        it_phi_name.clone(),
        res_name,
        next_it_name.clone(),
    ];
    internals.extend(done_names);
    internals.extend(done_undef_temps);
    internals.extend(val_load_temps);
    if internals.contains(&val_phi_name)
        || nodes_use_any(&iter_body, &internals)
        || nodes_use_any(&post_tail, &internals)
        || nodes_use_any(&post_tail, std::slice::from_ref(&val_phi_name))
        || nodes_use_any(&nodes[i + 1..], &internals)
        || nodes_use_any(&nodes[i + 1..], std::slice::from_ref(&val_phi_name))
    {
        return None;
    }

    let binding = if nodes_use_any(&iter_body, std::slice::from_ref(&val_phi_name)) {
        disambiguate_loop_const_binding(val_phi_name, val_phi_vid, &src_expr, &mut iter_body)
    } else {
        mint_unused_for_of_binding(&iter_body, &src_expr)
    };

    let mut per_loop_iters = loop_iter_aliases;
    per_loop_iters.insert(it_name);
    per_loop_iters.insert(it_phi_name);
    per_loop_iters.insert(next_it_name);
    let for_of_marker =
        meta.register_for_of_with_flags(false, Some(it_vid), per_loop_iters, loop_done_flags);
    iter_body.insert(0, for_of_marker);
    stats.for_of += 1;

    let mut replacement = Vec::with_capacity(1 + post_tail.len());
    replacement.push(SNode::ForOf {
        is_await: false,
        binding,
        iter: src_expr,
        body: iter_body,
    });
    replacement.extend(post_tail);
    let adv = replacement.len();
    nodes.splice(i..i + 1, replacement);
    let removed = trim_pre_leaves(nodes, i, pre_cut);
    Some(i + adv - removed)
}

fn unlabel_direct_jumps_in_slice(nodes: &mut [SNode], target_lbl: &str) {
    let mut stack: Vec<(&mut [SNode], bool)> = vec![(nodes, false)];
    while let Some((slice, in_switch)) = stack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push((rest, in_switch));
        }
        match first {
            SNode::Continue { label } => {
                if label.as_deref() == Some(target_lbl) {
                    *label = None;
                }
            }
            SNode::Break { label } if !in_switch => {
                if label.as_deref() == Some(target_lbl) {
                    *label = None;
                }
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push((otherwise, in_switch));
                stack.push((then, in_switch));
            }
            SNode::Block(b) => stack.push((b, in_switch)),
            SNode::Labeled { label: l, body: b } => {
                if l != target_lbl {
                    stack.push((b, in_switch));
                }
            }
            SNode::Try {
                body: tb,
                catches,
                finally,
                ..
            } => {
                if let Some(f) = finally {
                    stack.push((f, in_switch));
                }
                for c in catches.iter_mut().rev() {
                    stack.push((&mut c.body, in_switch));
                }
                stack.push((tb, in_switch));
            }
            SNode::Switch { cases, .. } => {
                for c in cases.iter_mut().rev() {
                    stack.push((&mut c.body, true));
                }
            }
            SNode::While { .. }
            | SNode::DoWhile { .. }
            | SNode::ForOf { .. }
            | SNode::ForIn { .. }
            | SNode::Stmts(_)
            | SNode::Break { .. }
            | SNode::Honest(_) => {}
        }
    }
}

fn slice_references_label(nodes: &[SNode], target_lbl: &str) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Break { label: Some(l) } | SNode::Continue { label: Some(l) }
                    if l == target_lbl =>
                {
                    return true;
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) | SNode::ForOf { body: b, .. } | SNode::ForIn { body: b, .. } => {
                    stack.push(b)
                }
                SNode::Labeled { label: l, body: b } => {
                    if l != target_lbl {
                        stack.push(b);
                    }
                }
                SNode::While {
                    label: l, body: b, ..
                }
                | SNode::DoWhile {
                    label: l, body: b, ..
                } => {
                    if l.as_deref() != Some(target_lbl) {
                        stack.push(b);
                    }
                }
                SNode::Try {
                    body: tb,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(tb);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                _ => {}
            }
        }
    }
    false
}
