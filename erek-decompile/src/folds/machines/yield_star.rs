//! `yield*` iterator delegation driver fold (sync and async).

use crate::folds::*;

// ── YieldStar delegation fold (d-P15, R4) ──────────────────────────
//
// VENDOR LOWERING MODEL (es2panda
// `compiler/function/functionBuilder.cpp` `FunctionBuilder::YieldStar`
// :177-342 + the `Iterator` helper (`GetMethod`/`Close`/
// `CallMethodWithValue`/`Complete`/`Value`); `enum class ResumeMode {
// RETURN=0, THROW=1, NEXT=2 }` in `functionBuilder.h`; probe-verified
// on the d-P15 fixtures (now corpus-exported:
// `24.0.0.0/local/yield-star/*/baseline/reference.pa`):
//
//   iter = GetIterator(expr)        // async kind: GetAsyncIterator
//   next = iter.next
//   received = undefined; mode = NEXT(2)
//   loop:
//     exitReturn = false
//     if mode === NEXT(2):  method = next; goto call
//     if mode === THROW(1): method = iter.throw
//                           if method === undefined:
//                             IteratorClose()  // try iter.return() + rethrow
//                             throw.notexists  // TypeError
//     /* RETURN(0) */       exitReturn = true
//                           method = iter.return
//                           if method === undefined: return received
//                           // (async: Await(received) first)
//     call: inner = method.call(iter, received)   // async: Await(inner)
//           ThrowIfNotObject(inner)
//           if inner.done: goto complete
//           sync:  GeneratorYield(inner) — the delegate's result object
//                  passes through AS-IS (no CreateIterResultObj wrap);
//                  received/mode = ResumeGenerator/GetResumeMode(gen)
//           async: value = Await(inner.value); AsyncGeneratorYield(value)
//                  → received/mode; a RETURN resumption awaits the resume
//                  value and re-enters the loop with mode RETURN
//           goto loop
//     complete:
//       if !exitReturn: <yield* value> = inner.value
//       else:           return inner.value   // .return() propagation
//
// The fold eliminates the WHOLE driver loop back to `yield* <expr>`
// (or `const ret = yield* <expr>` when the completion value is used):
// the delegated yields pass through natively, the delegate's
// completion value is the expression's value, and the .return() /
// .throw() protocol plumbing (incl. IteratorClose + the not-exists
// TypeError) is exactly what the source-level operator specifies —
// every piece dissolves.
//
// SOUNDNESS / HONESTY (R4 budget, mirroring d-P11/13/14):
// per-site all-or-nothing. The site matches ONLY the vendor shape,
// anchored on: the GetIterator/GetAsyncIterator setup, the phi-init
// (mode=NEXT, received=undefined, flag=false), the loop-header mode
// dispatch (NEXT/THROW stricteq tests), the method call
// (`method.call(iter, received)`), the ThrowIfNotObject elision, the
// done test, the pass-through suspend + resumption pair, the
// loop-back mode/value assigns, and the completion dispatch
// (exitReturn test with the `inner.value` normal arm and the
// `return inner.value` propagation arm). Any deviation leaves the
// whole site LOUD (today's fallbacks, counted).

/// What the driver-loop match extracted.
pub(in crate::folds) use super::yield_star_async::*;

pub(in crate::folds) struct YsLoop {
    /// Loop phi: the resumption mode (`receivedType`).
    pub(in crate::folds) rt: (ValueId, String),
    /// Loop phi: the resumption value (`received`).
    pub(in crate::folds) rv: (ValueId, String),
    /// Delegate iterator temp (header phi or outer declare).
    pub(in crate::folds) it: (ValueId, String),
    /// Whether `it` is a loop-header phi (`false` when Braun eliminated its self-phi).
    pub(in crate::folds) it_in_phis: bool,
    /// Generator object temp (header phi or outer declare).
    pub(in crate::folds) g: (ValueId, String),
    /// Whether `g` is a loop-header phi.
    pub(in crate::folds) g_in_phis: bool,
    /// Close-attempt flag temp (header phi or outer `false` declare).
    pub(in crate::folds) flag: (ValueId, String),
    /// Whether `flag` is a loop-header phi.
    pub(in crate::folds) flag_in_phis: bool,
    /// The temp assigned to the method phi in the `NEXT(2.0)` arm.
    pub(in crate::folds) next_method_val: Option<ValueId>,
    /// The `exitReturn` phi tested by the completion dispatch.
    pub(in crate::folds) exit_phi: (ValueId, String),
    /// The completion-value binding + continuation (async: extracted
    /// from the done arm inside the loop; sync: from the sibling
    /// completion dispatch — filled by [`ys_match_exit`]).
    pub(in crate::folds) bind: Option<(String, ValueId)>,
    /// The post-delegation continuation (async or in-loop-exit sync: done-arm content).
    pub(in crate::folds) continuation: Vec<SNode>,
    /// Whether `bind` and `continuation` were extracted from an in-loop
    /// completion dispatch inside the `done` arm (always true for async;
    /// true for sync `es2abc` shapes where `ThrowNotExists` has no fallthrough edge).
    pub(in crate::folds) in_loop_exit: bool,
    /// Optional identical `.return()` propagation cleanup `<C>` extracted from
    /// both `.return()` propagation exits (`retM == undefined` and `done && exitReturn`).
    pub(in crate::folds) ret_cleanup: Vec<SNode>,
    /// Pure numeric-constant temps consumed by mode comparisons / loop init.
    pub(in crate::folds) consumed_consts: BTreeSet<ValueId>,
}

/// Collect single-def immutable numeric-constant temps (`const c = <num>;`) with
/// zero `PhiAssign`/`Assign`/`PhiDecl` mutations anywhere in `nodes`.
fn ys_collect_const_env(nodes: &[SNode]) -> BTreeMap<ValueId, f64> {
    let mut mutated_names: BTreeSet<String> = BTreeSet::new();
    let mut name_decl_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut candidates: Vec<(ValueId, String, f64)> = Vec::new();
    walk_leaves(nodes, &mut |l| match l {
        Leaf::Raw(Stmt::Declare {
            name,
            value,
            value_id,
            ..
        }) => {
            *name_decl_counts.entry(name.clone()).or_insert(0) += 1;
            if let Expr::Lit(Lit::Number(bits)) = value {
                candidates.push((*value_id, name.clone(), f64::from_bits(*bits)));
            }
        }
        Leaf::Decl { name, .. } => {
            *name_decl_counts.entry(name.clone()).or_insert(0) += 1;
        }
        Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
            mutated_names.insert(name.clone());
        }
        Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. } => {
            mutated_names.insert(target.clone());
        }
        _ => {}
    });
    let mut env = BTreeMap::new();
    for (vid, name, num) in candidates {
        if !mutated_names.contains(&name) && name_decl_counts.get(&name).copied() == Some(1) {
            env.insert(vid, num);
        }
    }
    env
}

pub(in crate::folds) fn ys_count_yield_exprs_in_node(node: &SNode) -> usize {
    let mut count = 0usize;
    walk_leaves(std::slice::from_ref(node), &mut |l| {
        for root in leaf_exprs(l) {
            let mut stack = vec![root];
            while let Some(e) = stack.pop() {
                if matches!(e, Expr::Yield { .. }) {
                    count += 1;
                }
                for c in expr_children(e) {
                    stack.push(c);
                }
            }
        }
    });
    count
}

fn ys_resolve_num_expr(
    e: &Expr,
    const_env: &BTreeMap<ValueId, f64>,
    consumed: &mut BTreeSet<ValueId>,
) -> Option<f64> {
    match e {
        Expr::Lit(Lit::Number(bits)) => Some(f64::from_bits(*bits)),
        Expr::Temp { value, .. } => {
            let num = *const_env.get(value)?;
            consumed.insert(*value);
            Some(num)
        }
        _ => None,
    }
}

/// Fold the es2panda YieldStar driver loop back to `yield* <expr>`.
/// Runs after the generator/async-generator machine folds (their
/// entry gates already vetted the function's genobj plumbing; the
/// YieldStar suspend sites are not theirs and stay for this fold).
#[cfg(test)]
pub fn yield_star_fold(nodes: &mut Vec<SNode>, kind: FunctionKind, stats: &mut FoldStats) {
    let mut meta = CoroFoldMeta::default();
    yield_star_fold_with_meta(nodes, kind, stats, &mut meta);
    if !meta.pending_ys_cleanups.is_empty() {
        crate::folds::control::reconcile_ys_return_cleanups(nodes, &mut meta);
    }
    crate::folds::finalize_coro_provenance_in_emission_order(nodes, stats, &mut meta);
}

pub(crate) fn yield_star_fold_with_meta(
    nodes: &mut Vec<SNode>,
    kind: FunctionKind,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    let async_ = match kind {
        FunctionKind::Generator => false,
        FunctionKind::AsyncGenerator => true,
        _ => return,
    };
    fold_snode_vecs_postorder(nodes, |seq| {
        seq.retain(|n| !matches!(n, SNode::Stmts(r) if r.is_empty()));
    });
    let const_env = ys_collect_const_env(nodes);
    let hoisted_phis = ys_collect_hoisted_phi_decls(nodes);
    let mut uses = BTreeMap::new();
    count_temp_uses(nodes, &mut uses);
    let before_sites = stats.yield_star_sites;
    let mut all_consumed_consts = BTreeSet::new();
    ys_fold_seq_with_env(
        nodes,
        async_,
        &uses,
        &const_env,
        &hoisted_phis,
        &mut all_consumed_consts,
        stats,
        meta,
    );
    if stats.yield_star_sites > before_sites {
        ys_sweep_dead_genobj_and_consts(
            nodes,
            async_,
            &all_consumed_consts,
            &hoisted_phis,
            &meta.pending_ys_cleanups,
        );
    }
}

fn ys_collect_hoisted_phi_decls(nodes: &[SNode]) -> BTreeMap<String, ValueId> {
    let mut out = BTreeMap::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
            out.entry(name.clone()).or_insert(*value_id);
        }
    });
    out
}

fn collect_live_non_phi_decl_names<'a>(roots: &'a [SNode], out: &mut BTreeSet<&'a str>) {
    let collect_expr_names = |root: &'a Expr, set: &mut BTreeSet<&'a str>| {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) => {
                    set.insert(name.as_str());
                }
                _ => estack.extend(expr_children(cur)),
            }
        }
    };
    let mut stack: Vec<&'a [SNode]> = vec![roots];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        if matches!(l, Leaf::Raw(Stmt::PhiDecl { .. })) {
                            continue;
                        }
                        match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::PhiAssign { target: name, .. }
                                | Stmt::LexStore { name, .. },
                            )
                            | Leaf::Decl { name, .. }
                            | Leaf::Assign { target: name, .. } => {
                                out.insert(name.as_str());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                out.insert(rest.as_str());
                                for (_, target) in keys {
                                    out.insert(target.as_str());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    out.insert(target.as_str());
                                }
                            }
                            _ => {}
                        }
                        for e in leaf_exprs(l) {
                            collect_expr_names(e, out);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_expr_names(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr_names(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr_names(cond, out);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    out.insert(binding.as_str());
                    collect_expr_names(iter, out);
                    stack.push(body);
                }
                SNode::ForIn { binding, obj, body } => {
                    out.insert(binding.as_str());
                    collect_expr_names(obj, out);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr_names(disc, out);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_expr_names(t, out);
                        }
                        stack.push(&c.body);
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
                        if let Some(b) = &c.binding {
                            out.insert(b.as_str());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn ys_sweep_dead_genobj_and_consts(
    nodes: &mut Vec<SNode>,
    async_: bool,
    consumed_consts: &BTreeSet<ValueId>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    pending_cleanups: &BTreeMap<u32, Vec<SNode>>,
) {
    let mut genobjs = Vec::new();
    walk_leaves(nodes, &mut |l| match l {
        Leaf::Raw(Stmt::Declare {
            value: Expr::CreateGenerator { .. },
            value_id,
            ..
        }) if !async_ => genobjs.push(*value_id),
        Leaf::Raw(Stmt::Declare {
            value: Expr::Fallback { op, .. },
            value_id,
            ..
        }) if async_ && *op == "CreateAsyncGeneratorObj" => genobjs.push(*value_id),
        _ => {}
    });
    let extra_live_seqs: Vec<&[SNode]> = pending_cleanups.values().map(Vec::as_slice).collect();
    if let [genobj] = genobjs[..] {
        let aliases = crate::folds::machines::async_fn::funcobj_aliases_with_extra_live(
            nodes,
            &extra_live_seqs,
            genobj,
        );
        crate::folds::machines::async_fn::sweep_async_machinery_with_extra_live(
            nodes,
            &extra_live_seqs,
            genobj,
            &aliases,
            consumed_consts,
        );
    } else if !consumed_consts.is_empty() {
        let mut post_uses = BTreeMap::new();
        count_temp_uses(nodes, &mut post_uses);
        for clean_seq in pending_cleanups.values() {
            count_temp_uses(clean_seq, &mut post_uses);
        }
        let dead: BTreeSet<ValueId> = consumed_consts
            .iter()
            .copied()
            .filter(|v| post_uses.get(v).copied().unwrap_or(0) == 0)
            .collect();
        if !dead.is_empty() {
            sweep_dead_decls(nodes, &dead);
        }
    }
    if !hoisted_phis.is_empty() {
        // Single iterative `O(|AST| log |AST|)` live-name pass across `nodes` and
        // stashed `pending_cleanups` (`#147`), eliminating per-phi AST scans.
        let dead_phi_names: BTreeSet<&str> = {
            let mut live_names: BTreeSet<&str> = BTreeSet::new();
            collect_live_non_phi_decl_names(nodes, &mut live_names);
            for clean_seq in pending_cleanups.values() {
                collect_live_non_phi_decl_names(clean_seq, &mut live_names);
            }
            hoisted_phis
                .keys()
                .map(String::as_str)
                .filter(|k| !live_names.contains(*k))
                .collect()
        };
        if !dead_phi_names.is_empty() {
            fold_snode_vecs_postorder(nodes, |seq| {
                seq.retain_mut(|n| match n {
                    SNode::Stmts(run) => {
                        run.retain(|l| {
                            !matches!(
                                l,
                                Leaf::Raw(Stmt::PhiDecl { name, .. })
                                    if dead_phi_names.contains(name.as_str())
                            )
                        });
                        !run.is_empty()
                    }
                    _ => true,
                });
            });
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal yield* walker threads shared pre-computed temp/const/phi environments"
)]
fn ys_fold_seq_with_env(
    nodes: &mut Vec<SNode>,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    const_env: &BTreeMap<ValueId, f64>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    consumed_consts: &mut BTreeSet<ValueId>,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    let mut fold_one_seq =
        |seq: &mut Vec<SNode>, anc_catches: &[Vec<crate::structure::CatchClause>]| {
            let mut i = 0;
            while i < seq.len() {
                if matches!(&seq[i], SNode::While { cond: None, .. })
                    && let Some(next_i) = ys_apply_bare_env(
                        seq,
                        i,
                        async_,
                        uses,
                        const_env,
                        hoisted_phis,
                        anc_catches,
                        consumed_consts,
                        stats,
                        meta,
                    )
                {
                    i = next_i;
                    continue;
                }
                if matches!(&seq[i], SNode::Try { .. })
                    && let Some(next_i) = ys_apply_fragments_env(
                        seq,
                        i,
                        async_,
                        uses,
                        const_env,
                        hoisted_phis,
                        anc_catches,
                        consumed_consts,
                        stats,
                        meta,
                    )
                {
                    i = next_i;
                    continue;
                }
                i += 1;
            }
        };

    enum PostTask {
        EnterSeq(Vec<SNode>),
        PushAncCatch(Vec<crate::structure::CatchClause>),
        PopAncCatch,
        FinishNode { shell: SNode, child_count: usize },
        FinishSeq(usize),
    }

    let mut anc_catches: Vec<Vec<crate::structure::CatchClause>> = Vec::new();
    let mut tasks = vec![PostTask::EnterSeq(std::mem::take(nodes))];
    let mut done_seqs: Vec<Vec<SNode>> = Vec::new();
    let mut done_nodes: Vec<SNode> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            PostTask::PushAncCatch(c) => anc_catches.push(c),
            PostTask::PopAncCatch => {
                anc_catches.pop();
            }
            PostTask::EnterSeq(mut seq) => {
                let has_compound = seq.iter().any(|n| {
                    !matches!(
                        n,
                        SNode::Stmts(_)
                            | SNode::Break { .. }
                            | SNode::Continue { .. }
                            | SNode::Honest(_)
                    )
                });
                if !has_compound {
                    fold_one_seq(&mut seq, &anc_catches);
                    done_seqs.push(seq);
                    continue;
                }
                tasks.push(PostTask::FinishSeq(seq.len()));
                for mut node in seq.into_iter().rev() {
                    match &mut node {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            let t = std::mem::take(then);
                            let o = std::mem::take(otherwise);
                            tasks.push(PostTask::FinishNode {
                                shell: node,
                                child_count: 2,
                            });
                            tasks.push(PostTask::EnterSeq(o));
                            tasks.push(PostTask::EnterSeq(t));
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            let b = std::mem::take(body);
                            tasks.push(PostTask::FinishNode {
                                shell: node,
                                child_count: 1,
                            });
                            tasks.push(PostTask::EnterSeq(b));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let pushed_anc = (!catches.is_empty())
                                .then(|| crate::folds::control::canon_catches_deep(catches));
                            let b = std::mem::take(body);
                            let cs: Vec<Vec<SNode>> = catches
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let fin = finally.as_mut().map(std::mem::take);
                            let child_count = 1 + cs.len() + usize::from(fin.is_some());
                            tasks.push(PostTask::FinishNode {
                                shell: node,
                                child_count,
                            });
                            if let Some(f) = fin {
                                tasks.push(PostTask::EnterSeq(f));
                            }
                            for cb in cs.into_iter().rev() {
                                tasks.push(PostTask::EnterSeq(cb));
                            }
                            if let Some(canon_c) = pushed_anc {
                                tasks.push(PostTask::PopAncCatch);
                                tasks.push(PostTask::EnterSeq(b));
                                tasks.push(PostTask::PushAncCatch(canon_c));
                            } else {
                                tasks.push(PostTask::EnterSeq(b));
                            }
                        }
                        SNode::Switch { cases, .. } => {
                            let cbs: Vec<Vec<SNode>> = cases
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let child_count = cbs.len();
                            tasks.push(PostTask::FinishNode {
                                shell: node,
                                child_count,
                            });
                            for cb in cbs.into_iter().rev() {
                                tasks.push(PostTask::EnterSeq(cb));
                            }
                        }
                        SNode::Stmts(_)
                        | SNode::Break { .. }
                        | SNode::Continue { .. }
                        | SNode::Honest(_) => {
                            tasks.push(PostTask::FinishNode {
                                shell: node,
                                child_count: 0,
                            });
                        }
                    }
                }
            }
            PostTask::FinishNode {
                mut shell,
                child_count,
            } => {
                if child_count > 0 {
                    let mut children = done_seqs.split_off(done_seqs.len() - child_count);
                    let mut it = children.drain(..);
                    match &mut shell {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            *then = it.next().unwrap_or_default();
                            *otherwise = it.next().unwrap_or_default();
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            *body = it.next().unwrap_or_default();
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            *body = it.next().unwrap_or_default();
                            for c in catches.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                            if let Some(fin) = finally.as_mut() {
                                *fin = it.next().unwrap_or_default();
                            }
                        }
                        SNode::Switch { cases, .. } => {
                            for c in cases.iter_mut() {
                                c.body = it.next().unwrap_or_default();
                            }
                        }
                        _ => {}
                    }
                }
                done_nodes.push(shell);
            }
            PostTask::FinishSeq(len) => {
                let mut seq = done_nodes.split_off(done_nodes.len() - len);
                fold_one_seq(&mut seq, &anc_catches);
                done_seqs.push(seq);
            }
        }
    }
    *nodes = done_seqs.pop().unwrap_or_default();
}

// ── small matchers ─────────────────────────────────────────────────

/// Whether `value` is a non-throwing pure RHS for an exceptional `PhiAssign`
/// (`#147`), ensuring side-effecting or throwing expressions inside standalone
/// `PhiAssign { exceptional: true }` runs can never be silently skipped.
pub(in crate::folds) fn ys_is_pure_exc_value(value: &Expr) -> bool {
    crate::expr::is_primitive_lit(value)
        || matches!(value, Expr::Temp { .. })
        || matches!(value, Expr::Ident(id) if id == "undefined")
}

/// A `Stmts` run consisting solely of pure non-throwing exceptional phi assigns (`#147`).
pub(in crate::folds) fn ys_is_exc_run(n: &SNode) -> bool {
    let SNode::Stmts(run) = n else {
        return false;
    };
    !run.is_empty()
        && run.iter().all(|l| {
            matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if ys_is_pure_exc_value(value)
            )
        })
}

/// The sequence's significant nodes (pure exceptional-assign runs dropped, `#147`).
pub(in crate::folds) fn ys_sig(nodes: &[SNode]) -> Vec<&SNode> {
    nodes.iter().filter(|n| !ys_is_exc_run(n)).collect()
}

/// A run of phi assigns whose NON-exceptional members all target one
/// block (pure exceptional catch-context assigns may be interspersed —
/// they are machinery plumbing, `#147`); returns that block.
pub(in crate::folds) fn ys_assign_run(n: &SNode) -> Option<erek_ir::BlockId> {
    let SNode::Stmts(run) = n else {
        return None;
    };
    if run.is_empty() {
        return None;
    }
    let mut to = None;
    for l in run {
        let Leaf::Raw(Stmt::PhiAssign {
            value,
            to: t,
            exceptional,
            ..
        }) = l
        else {
            return None;
        };
        if *exceptional {
            if !ys_is_pure_exc_value(value) {
                return None;
            }
            continue;
        }
        if let Some(prev) = to {
            if prev != *t {
                return None;
            }
        } else {
            to = Some(*t);
        }
    }
    to
}

/// A `Stmts` run's LEADING phi decls as name → id (stops at the first
/// non-phi leaf).
pub(in crate::folds) fn ys_phi_decls(n: &SNode) -> Option<BTreeMap<String, ValueId>> {
    let SNode::Stmts(run) = n else {
        return None;
    };
    let mut out = BTreeMap::new();
    for l in run {
        match l {
            Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
                out.insert(name.clone(), *value_id);
            }
            _ => break,
        }
    }
    Some(out)
}

/// A mode test: `IsFalse(StrictEq(Temp(phi), <num>))` in either
/// operand order; returns the phi and the immediate.
#[cfg(test)]
pub(in crate::folds) fn ys_mode_test(cond: &Expr, want: f64) -> Option<ValueId> {
    let Expr::Unary {
        op: UnOp::IsFalse | UnOp::JumpEqz,
        operand,
    } = cond
    else {
        return None;
    };
    let Expr::Compare {
        op: CmpOp::StrictEq,
        left,
        right,
    } = operand.as_ref()
    else {
        return None;
    };
    let (t, n) = if let Expr::Lit(Lit::Number(bits)) = right.as_ref() {
        (temp_value(left)?, f64::from_bits(*bits))
    } else if let Expr::Lit(Lit::Number(bits)) = left.as_ref() {
        (temp_value(right)?, f64::from_bits(*bits))
    } else {
        return None;
    };
    (n == want).then_some(t)
}

/// Strip unary polarity wrappers (`istrue`/`isfalse`/`jnez`/`jeqz`/`!`) iteratively,
/// returning `(inner_expr, positive)`.
pub(in crate::folds) fn ys_strip_polarity_wrappers(cond: &Expr) -> (&Expr, bool) {
    let mut e = cond;
    let mut positive = true;
    loop {
        match e {
            Expr::Unary {
                op: UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                operand,
            } => {
                positive = !positive;
                e = operand;
            }
            Expr::Unary {
                op: UnOp::IsTrue | UnOp::JumpNez,
                operand,
            } => e = operand,
            _ => break,
        }
    }
    (e, positive)
}

/// An `istrue`/`isfalse`/`jnez`/`jeqz`/`!`-wrapped temp test: strips the
/// wrappers and returns (temp, positive).
pub(in crate::folds) fn ys_flag_test(cond: &Expr) -> Option<(ValueId, bool)> {
    let (e, positive) = ys_strip_polarity_wrappers(cond);
    Some((temp_value(e)?, positive))
}

/// Polarity-aware mode test: `(IsFalse|JumpEqz|LogicalNot|IsTrue|JumpNez)* (StrictEq|StrictNotEq)(Temp(phi), <num>)`.
/// Returns `(phi, positive)` where `positive == true` means the `then` arm is `phi === want`.
#[cfg(test)]
pub(in crate::folds) fn ys_mode_test_pol(cond: &Expr, want: f64) -> Option<(ValueId, bool)> {
    let empty_env = BTreeMap::new();
    let mut dummy = BTreeSet::new();
    ys_mode_test_pol_env(cond, want, &empty_env, &mut dummy)
}

pub(in crate::folds) fn ys_mode_test_pol_env(
    cond: &Expr,
    want: f64,
    const_env: &BTreeMap<ValueId, f64>,
    consumed: &mut BTreeSet<ValueId>,
) -> Option<(ValueId, bool)> {
    let (cmp_expr, mut positive) = ys_strip_polarity_wrappers(cond);
    let Expr::Compare { op, left, right } = cmp_expr else {
        return None;
    };
    match op {
        CmpOp::StrictEq => {}
        CmpOp::StrictNotEq => positive = !positive,
        _ => return None,
    }
    let mut spec = BTreeSet::new();
    if let Some(n) = ys_resolve_num_expr(right, const_env, &mut spec)
        && n == want
        && let Some(t) = temp_value(left)
    {
        consumed.extend(spec);
        return Some((t, positive));
    }
    spec.clear();
    if let Some(n) = ys_resolve_num_expr(left, const_env, &mut spec)
        && n == want
        && let Some(t) = temp_value(right)
    {
        consumed.extend(spec);
        return Some((t, positive));
    }
    None
}

/// `<temp> == undefined` / `<temp> != undefined` (either order, `Eq` / `NotEq`):
/// - negated `Eq(t, undefined)` or positive `NotEq(t, undefined)` → `(t, true)` ("t is defined")
/// - positive `Eq(t, undefined)` or negated `NotEq(t, undefined)` → `(t, false)` ("t is undefined")
pub(in crate::folds) fn ys_undefined_test(cond: &Expr) -> Option<(ValueId, bool)> {
    let (cmp_expr, positive) = ys_strip_polarity_wrappers(cond);
    let Expr::Compare { op, left, right } = cmp_expr else {
        return None;
    };
    let defined = match op {
        CmpOp::Eq => !positive,
        CmpOp::NotEq => positive,
        _ => return None,
    };
    if matches!(right.as_ref(), Expr::Lit(Lit::Undefined)) {
        temp_value(left).map(|t| (t, defined))
    } else if matches!(left.as_ref(), Expr::Lit(Lit::Undefined)) {
        temp_value(right).map(|t| (t, defined))
    } else {
        None
    }
}

/// No-op stage marker (retained for matcher readability; library code must not
/// read environment variables or write to stderr).
pub(in crate::folds) fn ys_trace(stage: &str) {
    let _ = stage;
}

/// A `GeneratorDriver` expr with the given resume flag and genobj temp.
pub(in crate::folds) fn ys_driver(e: &Expr, resume: bool, g: ValueId) -> bool {
    matches!(
        e,
        Expr::GeneratorDriver { resume: r, genobj }
            if *r == resume && temp_value(genobj) == Some(g)
    )
}

/// A `PropName` load `<base>.<name>`; returns the base temp.
pub(in crate::folds) fn ys_prop(e: &Expr, name: &str) -> Option<ValueId> {
    let Expr::PropName {
        object, name: n, ..
    } = e
    else {
        return None;
    };
    (n == name).then(|| temp_value(object))?
}

pub(in crate::folds) fn ys_temp_pair(e: &Expr) -> Option<(ValueId, String)> {
    match e {
        Expr::Temp { value, name } => Some((*value, name.clone())),
        _ => None,
    }
}

pub(in crate::folds) fn ys_prop_temp(e: &Expr, name: &str) -> Option<(ValueId, String)> {
    let Expr::PropName {
        object, name: n, ..
    } = e
    else {
        return None;
    };
    (n == name).then(|| ys_temp_pair(object))?
}

pub(in crate::folds) fn ys_flag_test_pair(cond: &Expr) -> Option<((ValueId, String), bool)> {
    let (e, positive) = ys_strip_polarity_wrappers(cond);
    Some((ys_temp_pair(e)?, positive))
}

pub(in crate::folds) fn ys_unwrap_labeled_arm<'a>(
    arm: &[&'a SNode],
) -> (Option<&'a str>, Vec<&'a SNode>) {
    if let [SNode::Labeled { label, body }] = arm {
        (Some(label.as_str()), ys_sig(body))
    } else {
        (None, arm.to_vec())
    }
}

pub(in crate::folds) fn ys_assign_arm_node<'a>(
    tsig: &[&'a SNode],
    arm_label: Option<&str>,
) -> Option<&'a SNode> {
    match tsig {
        [assigns] => Some(*assigns),
        [assigns, SNode::Break { label: Some(lbl) }] if arm_label == Some(lbl.as_str()) => {
            Some(*assigns)
        }
        _ => None,
    }
}

/// A Declare leaf with the given value shape; returns (name, id).
pub(in crate::folds) fn ys_declare_of(l: &Leaf) -> Option<(&str, ValueId, &Expr)> {
    let Leaf::Raw(Stmt::Declare {
        name,
        value,
        value_id,
        ..
    }) = l
    else {
        return None;
    };
    Some((name, *value_id, value))
}

/// Does the subtree contain an `Elided` (or `Stmt::ThrowIfNotObject`) with this op name?
pub(in crate::folds) fn ys_contains_elided(nodes: &[SNode], op: &str) -> bool {
    let mut found = false;
    walk_leaves(nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::Elided { op: o, .. }) if *o == op)
            || (op == "ThrowIfNotObject" && matches!(l, Leaf::Raw(Stmt::ThrowIfNotObject { .. })))
        {
            found = true;
        }
    });
    found
}

// ── the driver-loop match ──────────────────────────────────────────

/// Match the YieldStar driver loop. `async_` selects the async
/// (AsyncGenerator) tail shape.
#[cfg(test)]
pub(in crate::folds) fn ys_match_loop(w: &SNode, async_: bool) -> Option<YsLoop> {
    ys_match_loop_env(w, async_, &BTreeMap::new(), &BTreeMap::new(), &[])
}

pub(in crate::folds) fn ys_match_loop_env(
    w: &SNode,
    async_: bool,
    const_env: &BTreeMap<ValueId, f64>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    enclosing_catches: &[Vec<crate::structure::CatchClause>],
) -> Option<YsLoop> {
    let SNode::While {
        label: loop_label,
        cond: None,
        body,
    } = w
    else {
        return None;
    };
    let mut consumed_consts = BTreeSet::new();
    let sig = ys_sig(body);
    if sig.len() < 4 {
        return None;
    }
    let SNode::Stmts(header) = sig[0] else {
        return None;
    };
    let header_sig: Vec<&Leaf> = header
        .iter()
        .filter(|l| !ys_skip_plumbing_leaf(l))
        .collect();
    if header_sig.is_empty() {
        return None;
    }
    let (phis, exit_decl) = {
        let mut phis = BTreeMap::new();
        for &l in &header_sig[..header_sig.len() - 1] {
            let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l else {
                return None;
            };
            phis.insert(name.clone(), *value_id);
        }
        let (_, id, value) = ys_declare_of(header_sig[header_sig.len() - 1])?;
        if !matches!(value, Expr::Lit(Lit::Bool(false))) {
            return None;
        }
        (phis, id)
    };
    let in_phis = |id: &ValueId| phis.values().any(|v| v == id);

    let SNode::If {
        cond,
        then,
        otherwise,
    } = sig[1]
    else {
        ys_trace("loop:sig1-not-if");
        return None;
    };
    let Some((rt_id, pos_next)) = ys_mode_test_pol_env(cond, 2.0, const_env, &mut consumed_consts)
        .filter(|(id, _)| in_phis(id))
    else {
        ys_trace("loop:mode-test");
        return None;
    };
    let rt_name = phis
        .iter()
        .find(|(_, v)| **v == rt_id)
        .map(|(n, _)| n.clone())?;
    let (next_arm_nodes, rest_arm_nodes) = if pos_next {
        (then, otherwise)
    } else {
        (otherwise, then)
    };
    let Some(first) = ys_sig(next_arm_nodes).into_iter().next().cloned() else {
        ys_trace("loop:next-arm");
        return None;
    };
    let Some(call_block) = ys_assign_run(&first) else {
        ys_trace("loop:next-arm-assigns");
        return None;
    };
    let dsig = ys_sig(rest_arm_nodes);
    let [
        SNode::If {
            cond: cond2,
            then: arm_a,
            otherwise: arm_b,
        },
    ] = dsig.as_slice()
    else {
        return None;
    };
    let (rt_id2, pos_throw) = ys_mode_test_pol_env(cond2, 1.0, const_env, &mut consumed_consts)?;
    if rt_id2 != rt_id {
        return None;
    }
    let (throw_arm, ret_arm) = if pos_throw {
        (arm_a, arm_b)
    } else {
        (arm_b, arm_a)
    };

    let rasig = ys_sig(ret_arm);
    let Some(((it_id, it_name), exit_phi, opt_rv_id, ret_cleanup)) =
        ys_match_return_arm_with_cleanup(&rasig, &phis, call_block, Some(rt_id), async_)
    else {
        ys_trace("loop:return-arm");
        return None;
    };
    let sync_rv_id = if async_ {
        None
    } else {
        let r = opt_rv_id?;
        if r == rt_id || r == it_id {
            return None;
        }
        Some(r)
    };
    // Async: the received-value phi comes from the call's argument in
    // the tail (the RETURN arm's DirectReturn is the awaited
    // completion machinery, not a plain `return received`).
    let rv_name = if let Some(rv_id) = sync_rv_id {
        phis.iter()
            .find(|(_, v)| **v == rv_id)
            .map(|(n, _)| n.clone())?
    } else {
        String::new()
    };
    let exit_name = exit_phi.1.clone();
    let next_method_val = {
        let SNode::Stmts(nrun) = &first else {
            return None;
        };
        let mut mv = None;
        for l in nrun {
            if let Leaf::Raw(Stmt::PhiAssign {
                target,
                value,
                exceptional: false,
                ..
            }) = l
                && *target != exit_name
            {
                mv = temp_value(value);
            }
        }
        mv
    };

    // ── THROW arm: `throw` method lookup + the close machinery ──
    let extra_phis: BTreeMap<String, ValueId> = if async_ && phis.len() <= 2 {
        BTreeMap::new()
    } else {
        phis.iter()
            .filter(|(_, v)| **v != rt_id && (async_ || Some(**v) != sync_rv_id))
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    };
    let Some((flag_id, flag_name)) = ys_match_throw_arm_pair(
        &ys_sig(throw_arm),
        (it_id, &it_name),
        &exit_name,
        exit_decl,
        call_block,
        &extra_phis,
        async_,
        hoisted_phis,
        enclosing_catches,
    ) else {
        ys_trace("loop:throw-arm");
        return None;
    };

    let mut out = if async_ {
        ys_match_loop_tail_async(
            &sig, &phis, rt_id, it_id, exit_decl, flag_id, exit_phi, rt_name, rv_name, it_name,
            flag_name,
        )
    } else {
        let rv_id = sync_rv_id?;
        ys_match_loop_tail_sync_ext(
            &sig,
            &phis,
            rt_id,
            it_id,
            rv_id,
            exit_decl,
            flag_id,
            exit_phi,
            rt_name,
            rv_name,
            it_name,
            flag_name,
            loop_label.as_deref(),
            ret_cleanup,
        )
    };
    if let Some(lp) = &mut out {
        if async_
            && let Some(used_rv) = opt_rv_id
            && (used_rv != lp.rv.0 || used_rv == flag_id || used_rv == lp.g.0)
        {
            ys_trace("loop:async-ret-rv-mismatch");
            return None;
        }
        lp.next_method_val = next_method_val;
        lp.consumed_consts = consumed_consts;
        let roles = [lp.rt.0, lp.rv.0, lp.it.0, lp.g.0, lp.flag.0];
        if !phis.values().all(|v| roles.contains(v)) {
            ys_trace("loop:unaccounted-phi");
            return None;
        }
    } else {
        ys_trace("loop:tail");
    }
    out
}

#[cfg(test)]
pub(in crate::folds) type YsReturnArmMatch = ((ValueId, String), (ValueId, String), ValueId);
type YsReturnArmWithCleanup = (
    (ValueId, String),
    (ValueId, String),
    Option<ValueId>,
    Vec<SNode>,
);

/// Iteratively split `[<cleanup...>, return <ret_expr>;]` from `nodes`
/// (including when wrapped inside one or more Ramsey `A$k: { <cleanup...>, return <ret_expr>; }`
/// labeled blocks, preserving `A$k: { <cleanup...> }` whenever `<cleanup...>` breaks to `A$k`).
pub(in crate::folds) fn ys_split_trailing_return_with_cleanup(
    nodes: &[SNode],
) -> Option<(Expr, Vec<SNode>)> {
    let mut cur_labels: Vec<String> = Vec::new();
    let mut cur_prefixes: Vec<Vec<SNode>> = Vec::new();
    let mut cur_slice: &[SNode] = nodes;
    loop {
        let sig_pos: Vec<usize> = cur_slice
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (!ys_is_exc_run(n) && !is_non_marker_honest(n)).then_some(idx))
            .collect();
        let &last_idx = sig_pos.last()?;
        let mut pref: Vec<SNode> = cur_slice[..last_idx]
            .iter()
            .filter(|n| !ys_is_exc_run(n) && !is_non_marker_honest(n))
            .cloned()
            .collect();
        match &cur_slice[last_idx] {
            SNode::Labeled { label, body } => {
                cur_labels.push(label.clone());
                cur_prefixes.push(pref);
                cur_slice = body;
            }
            SNode::Stmts(run) => {
                let is_pure_trailing_plumb = |l: &Leaf| -> bool {
                    ys_skip_plumbing_leaf(l)
                        || matches!(l, Leaf::Raw(Stmt::Unreachable))
                        || matches!(
                            l,
                            Leaf::Raw(Stmt::PhiAssign { value, .. }) if ys_is_pure_exc_value(value)
                        )
                };
                let mut non_plumb: Vec<usize> = run
                    .iter()
                    .enumerate()
                    .filter_map(|(li, l)| (!is_pure_trailing_plumb(l)).then_some(li))
                    .collect();
                let ret_li = non_plumb.pop()?;
                let Leaf::Raw(Stmt::Return(Some(ret_e))) = &run[ret_li] else {
                    return None;
                };
                if !run[ret_li + 1..].iter().all(is_pure_trailing_plumb) {
                    return None;
                }
                let head_leaves: Vec<Leaf> = run[..ret_li]
                    .iter()
                    .filter(|l| !ys_skip_plumbing_leaf(l))
                    .cloned()
                    .collect();
                if !head_leaves.is_empty() {
                    pref.push(SNode::Stmts(head_leaves));
                }
                let mut acc = pref;
                while let (Some(lbl), Some(mut outer_pref)) = (cur_labels.pop(), cur_prefixes.pop())
                {
                    if !acc.is_empty() {
                        if ys_slice_breaks_to_label(&acc, &lbl) {
                            outer_pref.push(SNode::Labeled {
                                label: lbl,
                                body: acc,
                            });
                        } else {
                            outer_pref.extend(acc);
                        }
                    }
                    acc = outer_pref;
                }
                return Some((ret_e.clone(), acc));
            }
            _ => return None,
        }
    }
}

fn ys_sync_propagation_return(run: &[Leaf], in_phis: impl Fn(&ValueId) -> bool) -> Option<ValueId> {
    let ret_sig: Vec<&Leaf> = run.iter().filter(|l| !ys_skip_plumbing_leaf(l)).collect();
    if let [Leaf::Raw(Stmt::Return(Some(e)))] = ret_sig.as_slice() {
        temp_value(e).filter(in_phis)
    } else {
        None
    }
}

/// The RETURN completion arm (sync shape; async shares the head):
///
/// `[assigns → B_ret, [phis…, T = true, retM = it.return],
///   if (retM !== undefined) { assigns → B_call incl. exitPhi ← T }
///   else { break | return received }, (return received)?]`
///
/// Returns ((it, itName), exitPhi, received).
#[cfg(test)]
pub(in crate::folds) fn ys_match_return_arm(
    arm: &[&SNode],
    phis: &BTreeMap<String, ValueId>,
    call_block: erek_ir::BlockId,
    async_: bool,
) -> Option<YsReturnArmMatch> {
    let (it, exit_phi, opt_rv, cleanup) =
        ys_match_return_arm_with_cleanup(arm, phis, call_block, None, async_)?;
    let rv = if async_ {
        opt_rv.unwrap_or(ValueId::new(u32::MAX))
    } else {
        opt_rv?
    };
    cleanup.is_empty().then_some((it, exit_phi, rv))
}

fn ys_match_return_arm_with_cleanup(
    arm: &[&SNode],
    phis: &BTreeMap<String, ValueId>,
    call_block: erek_ir::BlockId,
    rt_id: Option<ValueId>,
    async_: bool,
) -> Option<YsReturnArmWithCleanup> {
    let in_phis = |id: &ValueId| phis.values().any(|v| v == id);
    let (arm_label, arm_nodes) = ys_unwrap_labeled_arm(arm);
    let mut it_info: Option<((ValueId, String), ValueId)> = None;
    let mut true_decl = None;
    let mut exit_phi = None;
    let mut rv_id = None;
    let mut ret_cleanup: Vec<SNode> = Vec::new();
    let mut saw_break_if = false;
    let mut idx = 0;
    while idx < arm_nodes.len() {
        let n = arm_nodes[idx];
        match n {
            n if is_non_marker_honest(n) => {
                idx += 1;
            }
            SNode::Stmts(run) if !saw_break_if => {
                if !async_ && let Some(t) = ys_sync_propagation_return(run, in_phis) {
                    rv_id = Some(t);
                    idx += 1;
                    continue;
                }
                for l in run {
                    match l {
                        Leaf::Raw(
                            Stmt::PhiDecl { .. } | Stmt::Elided { .. } | Stmt::Unreachable,
                        ) => {}
                        Leaf::Raw(Stmt::PhiAssign { value, .. }) => {
                            if !ys_is_pure_exc_value(value) {
                                return None;
                            }
                        }
                        Leaf::Raw(Stmt::Declare {
                            value_id, value, ..
                        }) => {
                            let id = *value_id;
                            if matches!(value, Expr::Lit(Lit::Bool(true))) {
                                true_decl = Some(id);
                            } else if let Some(base) = ys_prop_temp(value, "return") {
                                it_info = Some((base, id));
                            } else if matches!(
                                value,
                                Expr::Lit(
                                    Lit::Bool(false) | Lit::Undefined | Lit::Null | Lit::Number(_)
                                ) | Expr::GeneratorDriver { .. }
                                    | Expr::Temp { .. }
                            ) {
                            } else if let Expr::Compare {
                                op: CmpOp::Eq | CmpOp::NotEq | CmpOp::StrictEq | CmpOp::StrictNotEq,
                                left,
                                right,
                            } = value
                            {
                                let expected_m = it_info.as_ref().map(|(_, m)| *m);
                                let ok_cmp = (temp_value(left) == expected_m
                                    && matches!(right.as_ref(), Expr::Lit(Lit::Undefined)))
                                    || (temp_value(right) == expected_m
                                        && matches!(left.as_ref(), Expr::Lit(Lit::Undefined)));
                                if !ok_cmp || expected_m.is_none() {
                                    return None;
                                }
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                idx += 1;
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } if !saw_break_if => {
                let Some((t, defined)) = ys_undefined_test(cond) else {
                    ys_trace("ret-arm:undefined-test");
                    return None;
                };
                if Some(t) != it_info.as_ref().map(|(_, m)| *m) {
                    ys_trace("ret-arm:method-id");
                    return None;
                }
                let (assign_arm, break_arm) = if defined {
                    (then, otherwise)
                } else {
                    (otherwise, then)
                };
                let tsig = ys_sig(assign_arm);
                let Some(assigns) = ys_assign_arm_node(&tsig, arm_label) else {
                    ys_trace("ret-arm:then-shape");
                    return None;
                };
                if ys_assign_run(assigns) != Some(call_block) {
                    ys_trace("ret-arm:call-block");
                    return None;
                }
                let SNode::Stmts(arun) = assigns else {
                    return None;
                };
                for l in arun {
                    if let Leaf::Raw(Stmt::PhiAssign { target, value, .. }) = l
                        && temp_value(value) == true_decl
                    {
                        exit_phi = Some((ValueId::new(u32::MAX), target.clone()));
                    }
                }
                if exit_phi.is_none() {
                    ys_trace("ret-arm:exit-phi");
                    return None;
                }
                let bsig = ys_sig(break_arm);
                if async_ {
                    let cur_it_id = it_info.as_ref().map(|(base, _)| base.0)?;
                    let rem_after_if = &arm_nodes[idx + 1..];
                    let Some(async_rv_phi) = ys_verify_async_return_undef_completion(
                        &bsig,
                        rem_after_if,
                        phis,
                        cur_it_id,
                        rt_id,
                    ) else {
                        ys_trace("ret-arm:async-break");
                        return None;
                    };
                    rv_id = async_rv_phi;
                    saw_break_if = true;
                    break;
                }
                match bsig.as_slice() {
                    [SNode::Break { .. }] => {
                        idx += 1;
                    }
                    [] if arm_label.is_some() && idx + 1 < arm_nodes.len() => {
                        idx += 1;
                    }
                    [SNode::Stmts(run)]
                        if idx + 1 == arm_nodes.len()
                            && ys_sync_propagation_return(run, in_phis).is_some() =>
                    {
                        rv_id = ys_sync_propagation_return(run, in_phis);
                        idx += 1;
                    }
                    _ if idx + 1 == arm_nodes.len() => {
                        let owned_break: Vec<SNode> = bsig.iter().map(|sn| (*sn).clone()).collect();
                        let (ret_e, cleanup) = ys_split_trailing_return_with_cleanup(&owned_break)?;
                        rv_id = Some(temp_value(&ret_e).filter(&in_phis)?);
                        ret_cleanup = cleanup;
                        idx += 1;
                    }
                    _ => {
                        ys_trace("ret-arm:break");
                        return None;
                    }
                }
                saw_break_if = true;
            }
            _ if saw_break_if && !async_ && rv_id.is_none() => {
                let rem_owned: Vec<SNode> =
                    arm_nodes[idx..].iter().map(|sn| (*sn).clone()).collect();
                if let [SNode::Stmts(run)] = rem_owned.as_slice()
                    && let Some(t) = ys_sync_propagation_return(run, in_phis)
                {
                    rv_id = Some(t);
                } else {
                    let (ret_e, cleanup) = ys_split_trailing_return_with_cleanup(&rem_owned)?;
                    rv_id = Some(temp_value(&ret_e).filter(&in_phis)?);
                    ret_cleanup = cleanup;
                }
                break;
            }
            _ => return None,
        }
    }
    if !saw_break_if {
        ys_trace("ret-arm:no-if");
        return None;
    }
    if async_ {
        Some((it_info?.0, exit_phi?, rv_id, Vec::new()))
    } else {
        let sync_rv = rv_id?;
        let it_pair = it_info?.0;
        if sync_rv == it_pair.0 || Some(sync_rv) == rt_id {
            return None;
        }
        Some((it_pair, exit_phi?, Some(sync_rv), ret_cleanup))
    }
}

/// Exhaustively verify the async-generator `.return()` `retM == undefined`
/// completion (`bsig` + trailing `rem_after_if`, #147), enforcing strict
/// role-separated dataflow between `received` (`val_payloads`), resume mode
/// (`mode_temps`), rejection payload (`err_payloads`), and resolved completion
/// records (`completion_objs`), with zero arbitrary user calls or stores.
///
/// Returns `Some(None)` when the arm simply breaks out to the loop tail
/// (`[Break]` with empty `rem_after_if`), or `Some(Some(used_rv_phi))` when the
/// inlined async return completion awaits/resolves the single header phi `used_rv_phi`.
fn ys_verify_async_return_undef_completion(
    bsig: &[&SNode],
    rem_after_if: &[&SNode],
    phis: &BTreeMap<String, ValueId>,
    it_id: ValueId,
    rt_id: Option<ValueId>,
) -> Option<Option<ValueId>> {
    let rem_sig: Vec<&SNode> = rem_after_if
        .iter()
        .copied()
        .filter(|n| !is_non_marker_honest(n) && !ys_is_exc_run(n))
        .collect();
    if matches!(bsig, [SNode::Break { .. }]) && rem_sig.is_empty() {
        return Some(None);
    }
    let mut comp_nodes: Vec<&SNode> = Vec::new();
    match bsig {
        [SNode::Break { .. }] | [] => {
            if rem_sig.is_empty() {
                return None;
            }
            comp_nodes.extend(rem_sig);
        }
        _ => {
            if !rem_sig.is_empty() {
                return None;
            }
            comp_nodes.extend(
                bsig.iter()
                    .copied()
                    .filter(|n| !is_non_marker_honest(n) && !ys_is_exc_run(n)),
            );
        }
    }

    let rv_phi_candidates: BTreeSet<ValueId> = phis
        .values()
        .copied()
        .filter(|&v| v != it_id && Some(v) != rt_id)
        .collect();
    let mut used_rv_phi: Option<ValueId> = None;
    let mut val_payloads: BTreeSet<ValueId> = BTreeSet::new();
    let mut mode_temps: BTreeSet<ValueId> = rt_id.into_iter().collect();
    let mut err_payloads: BTreeSet<ValueId> = BTreeSet::new();
    let mut completion_objs: BTreeSet<ValueId> = BTreeSet::new();
    let mut true_lits: BTreeSet<ValueId> = BTreeSet::new();
    let mut other_lits: BTreeSet<ValueId> = BTreeSet::new();
    let mut num_lits: BTreeSet<ValueId> = BTreeSet::new();
    let mut bool_cmp_temps: BTreeSet<ValueId> = BTreeSet::new();
    let mut local_phi_ids: BTreeMap<String, ValueId> = BTreeMap::new();

    let claim_val_payload =
        |v: ValueId, val_set: &mut BTreeSet<ValueId>, used_rv: &mut Option<ValueId>| -> bool {
            if val_set.contains(&v) {
                return true;
            }
            if !rv_phi_candidates.contains(&v) {
                return false;
            }
            if let Some(prev) = *used_rv
                && prev != v
            {
                return false;
            }
            *used_rv = Some(v);
            val_set.insert(v);
            true
        };

    let check_strict_mode_cmp = |cond: &Expr,
                                 modes: &BTreeSet<ValueId>,
                                 nums: &BTreeSet<ValueId>,
                                 cmps: &BTreeSet<ValueId>|
     -> bool {
        let (inner, _) = ys_strip_polarity_wrappers(cond);
        match inner {
            Expr::Temp { value, .. } => cmps.contains(value),
            Expr::Compare {
                op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                left,
                right,
            } => {
                let side_mode = |e: &Expr| {
                    matches!(e, Expr::GeneratorDriver { resume: false, .. })
                        || temp_value(e).is_some_and(|v| modes.contains(&v))
                };
                let side_num = |e: &Expr| {
                    matches!(e, Expr::Lit(Lit::Number(b)) if matches!(f64::from_bits(*b), 0.0 | 1.0 | 2.0))
                        || temp_value(e).is_some_and(|v| nums.contains(&v))
                };
                (side_mode(left) && side_num(right)) || (side_num(left) && side_mode(right))
            }
            _ => false,
        }
    };

    let check_true_done = |e: &Expr, trues: &BTreeSet<ValueId>| -> bool {
        matches!(e, Expr::Lit(Lit::Bool(true))) || temp_value(e).is_some_and(|v| trues.contains(&v))
    };

    // Pass 1: fixed-point role classification over `Declare` and local `PhiDecl`/`PhiAssign`.
    let mut collect_stack: Vec<Vec<&SNode>> = vec![comp_nodes.clone()];
    while let Some(seq) = collect_stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
                            local_phi_ids.insert(name.clone(), *value_id);
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    collect_stack.push(otherwise.iter().collect());
                    collect_stack.push(then.iter().collect());
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => {
                    collect_stack.push(body.iter().collect());
                }
                _ => {}
            }
        }
    }

    loop {
        let mut grew = false;
        let mut phi_writes: BTreeMap<ValueId, Vec<&Expr>> = BTreeMap::new();
        let mut pstack: Vec<Vec<&SNode>> = vec![comp_nodes.clone()];
        while let Some(seq) = pstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(run) => {
                        for l in run {
                            match l {
                                Leaf::Raw(Stmt::Declare {
                                    value_id, value, ..
                                }) => {
                                    let vid = *value_id;
                                    match value {
                                        Expr::Lit(Lit::Bool(true)) => {
                                            grew |= true_lits.insert(vid);
                                        }
                                        Expr::Lit(
                                            Lit::Bool(false)
                                            | Lit::Undefined
                                            | Lit::Null
                                            | Lit::Hole,
                                        ) => {
                                            grew |= other_lits.insert(vid);
                                        }
                                        Expr::Lit(Lit::Number(b))
                                            if matches!(f64::from_bits(*b), 0.0 | 1.0 | 2.0) =>
                                        {
                                            grew |= num_lits.insert(vid);
                                        }
                                        Expr::GeneratorDriver { resume: true, .. } => {
                                            grew |= val_payloads.insert(vid);
                                            grew |= err_payloads.insert(vid);
                                        }
                                        Expr::GeneratorDriver { resume: false, .. } => {
                                            grew |= mode_temps.insert(vid);
                                        }
                                        Expr::Await { value: aw, .. } => {
                                            if let Some(sv) = temp_value(aw)
                                                && claim_val_payload(
                                                    sv,
                                                    &mut val_payloads,
                                                    &mut used_rv_phi,
                                                )
                                            {
                                                grew |= val_payloads.insert(vid);
                                            }
                                        }
                                        Expr::AsyncGeneratorResolve { value: v, done, .. }
                                        | Expr::IterResultObj { value: v, done } => {
                                            if check_true_done(done, &true_lits)
                                                && let Some(sv) = temp_value(v)
                                                && claim_val_payload(
                                                    sv,
                                                    &mut val_payloads,
                                                    &mut used_rv_phi,
                                                )
                                            {
                                                grew |= completion_objs.insert(vid);
                                            }
                                        }
                                        Expr::AsyncDriver {
                                            resolve: true,
                                            value: v,
                                        } => {
                                            if let Some(sv) = temp_value(v)
                                                && claim_val_payload(
                                                    sv,
                                                    &mut val_payloads,
                                                    &mut used_rv_phi,
                                                )
                                            {
                                                grew |= completion_objs.insert(vid);
                                            }
                                        }
                                        Expr::Temp { value: src, .. } => {
                                            let sv = *src;
                                            if val_payloads.contains(&sv) {
                                                grew |= val_payloads.insert(vid);
                                            }
                                            if mode_temps.contains(&sv) {
                                                grew |= mode_temps.insert(vid);
                                            }
                                            if err_payloads.contains(&sv) {
                                                grew |= err_payloads.insert(vid);
                                            }
                                            if completion_objs.contains(&sv) {
                                                grew |= completion_objs.insert(vid);
                                            }
                                            if true_lits.contains(&sv) {
                                                grew |= true_lits.insert(vid);
                                            }
                                            if other_lits.contains(&sv) {
                                                grew |= other_lits.insert(vid);
                                            }
                                            if num_lits.contains(&sv) {
                                                grew |= num_lits.insert(vid);
                                            }
                                            if bool_cmp_temps.contains(&sv) {
                                                grew |= bool_cmp_temps.insert(vid);
                                            }
                                            if rv_phi_candidates.contains(&sv)
                                                && claim_val_payload(
                                                    sv,
                                                    &mut val_payloads,
                                                    &mut used_rv_phi,
                                                )
                                            {
                                                grew |= val_payloads.insert(vid);
                                            }
                                        }
                                        other => {
                                            if check_strict_mode_cmp(
                                                other,
                                                &mode_temps,
                                                &num_lits,
                                                &bool_cmp_temps,
                                            ) {
                                                grew |= bool_cmp_temps.insert(vid);
                                            }
                                        }
                                    }
                                }
                                Leaf::Raw(Stmt::PhiAssign {
                                    target,
                                    value,
                                    exceptional: false,
                                    ..
                                }) => {
                                    if let Some(&pvid) = local_phi_ids.get(target) {
                                        phi_writes.entry(pvid).or_default().push(value);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        pstack.push(otherwise.iter().collect());
                        pstack.push(then.iter().collect());
                    }
                    SNode::Labeled { body, .. } | SNode::Block(body) => {
                        pstack.push(body.iter().collect());
                    }
                    _ => {}
                }
            }
        }
        for (pvid, writes) in phi_writes {
            if writes.is_empty() {
                continue;
            }
            if writes.iter().all(|w| {
                matches!(w, Expr::GeneratorDriver { resume: false, .. })
                    || temp_value(w).is_some_and(|v| mode_temps.contains(&v))
            }) {
                grew |= mode_temps.insert(pvid);
            } else if writes.iter().all(|w| {
                matches!(w, Expr::GeneratorDriver { resume: true, .. })
                    || temp_value(w).is_some_and(|v| val_payloads.contains(&v))
            }) {
                grew |= val_payloads.insert(pvid);
            } else if writes
                .iter()
                .all(|w| temp_value(w).is_some_and(|v| completion_objs.contains(&v)))
            {
                grew |= completion_objs.insert(pvid);
            }
        }
        if !grew {
            break;
        }
    }

    let is_any_known_internal_temp = |v: ValueId,
                                      vals: &BTreeSet<ValueId>,
                                      modes: &BTreeSet<ValueId>,
                                      errs: &BTreeSet<ValueId>,
                                      cobjs: &BTreeSet<ValueId>,
                                      trues: &BTreeSet<ValueId>,
                                      others: &BTreeSet<ValueId>,
                                      nums: &BTreeSet<ValueId>,
                                      cmps: &BTreeSet<ValueId>|
     -> bool {
        vals.contains(&v)
            || modes.contains(&v)
            || errs.contains(&v)
            || cobjs.contains(&v)
            || trues.contains(&v)
            || others.contains(&v)
            || nums.contains(&v)
            || cmps.contains(&v)
    };

    let genobj_ok = |g: &Expr, used_rv: Option<ValueId>| -> bool {
        let Some(gv) = temp_value(g) else {
            return false;
        };
        gv != it_id && Some(gv) != rt_id && Some(gv) != used_rv
    };

    // Pass 2: validate every `SNode`, `Leaf`, and `Expr` in `comp_nodes` against role sets.
    let mut saw_terminal = false;
    let mut vstack: Vec<Vec<&SNode>> = vec![comp_nodes];
    while let Some(seq) = vstack.pop() {
        for n in seq {
            if is_non_marker_honest(n) || ys_is_exc_run(n) {
                continue;
            }
            match n {
                SNode::Break { .. } => {
                    saw_terminal = true;
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => {
                    vstack.push(body.iter().collect());
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if !check_strict_mode_cmp(cond, &mode_temps, &num_lits, &bool_cmp_temps) {
                        return None;
                    }
                    vstack.push(otherwise.iter().collect());
                    vstack.push(then.iter().collect());
                }
                SNode::Stmts(run) => {
                    for l in run {
                        if ys_is_pure_plumbing_leaf(l) {
                            continue;
                        }
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. } | Stmt::Elided { .. } | Stmt::Unreachable,
                            ) => {}
                            Leaf::Raw(Stmt::PhiAssign {
                                value,
                                exceptional: false,
                                ..
                            }) => {
                                let ok = match value {
                                    Expr::Lit(
                                        Lit::Bool(_) | Lit::Undefined | Lit::Null | Lit::Hole,
                                    ) => true,
                                    Expr::Lit(Lit::Number(b)) => {
                                        matches!(f64::from_bits(*b), 0.0 | 1.0 | 2.0)
                                    }
                                    Expr::GeneratorDriver { genobj, .. } => {
                                        genobj_ok(genobj, used_rv_phi)
                                    }
                                    Expr::Temp { value: v, .. } => is_any_known_internal_temp(
                                        *v,
                                        &val_payloads,
                                        &mode_temps,
                                        &err_payloads,
                                        &completion_objs,
                                        &true_lits,
                                        &other_lits,
                                        &num_lits,
                                        &bool_cmp_temps,
                                    ),
                                    _ => false,
                                };
                                if !ok {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Declare {
                                value_id, value, ..
                            }) => {
                                let vid = *value_id;
                                let ok = match value {
                                    Expr::Lit(
                                        Lit::Bool(_) | Lit::Undefined | Lit::Null | Lit::Hole,
                                    ) => true,
                                    Expr::Lit(Lit::Number(b)) => {
                                        matches!(f64::from_bits(*b), 0.0 | 1.0 | 2.0)
                                    }
                                    Expr::Temp { .. } => is_any_known_internal_temp(
                                        vid,
                                        &val_payloads,
                                        &mode_temps,
                                        &err_payloads,
                                        &completion_objs,
                                        &true_lits,
                                        &other_lits,
                                        &num_lits,
                                        &bool_cmp_temps,
                                    ),
                                    Expr::Await { value: aw, .. } => {
                                        temp_value(aw).is_some_and(|v| val_payloads.contains(&v))
                                            && val_payloads.contains(&vid)
                                    }
                                    Expr::GeneratorDriver { genobj, .. } => {
                                        genobj_ok(genobj, used_rv_phi)
                                    }
                                    Expr::AsyncGeneratorResolve {
                                        genobj,
                                        value: v,
                                        done,
                                    } => {
                                        genobj_ok(genobj, used_rv_phi)
                                            && temp_value(v)
                                                .is_some_and(|sv| val_payloads.contains(&sv))
                                            && check_true_done(done, &true_lits)
                                            && completion_objs.contains(&vid)
                                    }
                                    Expr::IterResultObj { value: v, done } => {
                                        temp_value(v).is_some_and(|sv| val_payloads.contains(&sv))
                                            && check_true_done(done, &true_lits)
                                            && completion_objs.contains(&vid)
                                    }
                                    Expr::AsyncDriver {
                                        resolve: true,
                                        value: v,
                                    } => {
                                        temp_value(v).is_some_and(|sv| val_payloads.contains(&sv))
                                            && completion_objs.contains(&vid)
                                    }
                                    other => {
                                        check_strict_mode_cmp(
                                            other,
                                            &mode_temps,
                                            &num_lits,
                                            &bool_cmp_temps,
                                        ) && bool_cmp_temps.contains(&vid)
                                    }
                                };
                                if !ok {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Expr(Expr::Yield { value })) => {
                                if !temp_value(value).is_some_and(|v| {
                                    val_payloads.contains(&v) || completion_objs.contains(&v)
                                }) {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Expr(Expr::Await { value, .. })) => {
                                if !temp_value(value).is_some_and(|v| {
                                    claim_val_payload(v, &mut val_payloads, &mut used_rv_phi)
                                }) {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Return(Some(ret_e))) => {
                                let ok = match ret_e {
                                    Expr::Temp { value: v, .. } => {
                                        completion_objs.contains(v)
                                            || claim_val_payload(
                                                *v,
                                                &mut val_payloads,
                                                &mut used_rv_phi,
                                            )
                                    }
                                    Expr::AsyncGeneratorResolve {
                                        genobj,
                                        value: v,
                                        done,
                                    } => {
                                        genobj_ok(genobj, used_rv_phi)
                                            && temp_value(v).is_some_and(|sv| {
                                                claim_val_payload(
                                                    sv,
                                                    &mut val_payloads,
                                                    &mut used_rv_phi,
                                                )
                                            })
                                            && check_true_done(done, &true_lits)
                                    }
                                    Expr::IterResultObj { value: v, done } => {
                                        temp_value(v).is_some_and(|sv| {
                                            claim_val_payload(
                                                sv,
                                                &mut val_payloads,
                                                &mut used_rv_phi,
                                            )
                                        }) && check_true_done(done, &true_lits)
                                    }
                                    Expr::AsyncDriver {
                                        resolve: true,
                                        value: v,
                                    } => temp_value(v).is_some_and(|sv| {
                                        claim_val_payload(sv, &mut val_payloads, &mut used_rv_phi)
                                    }),
                                    _ => false,
                                };
                                if !ok {
                                    return None;
                                }
                                saw_terminal = true;
                            }
                            Leaf::Raw(Stmt::Throw(thr_e)) => {
                                if !temp_value(thr_e).is_some_and(|v| err_payloads.contains(&v)) {
                                    return None;
                                }
                                saw_terminal = true;
                            }
                            _ => return None,
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    (saw_terminal && used_rv_phi.is_some()).then_some(used_rv_phi)
}

fn ys_is_throw_not_exists_leaf(l: &Leaf) -> bool {
    match l {
        Leaf::Raw(Stmt::Elided { op, .. }) if *op == "ThrowNotExists" => true,
        Leaf::Raw(Stmt::Throw(Expr::Call {
            callee,
            args,
            kind: erek_ir::op::CallKind::New,
            ..
        })) => {
            matches!(callee.as_ref(), Expr::Ident(k) if k == "ReferenceError")
                && matches!(
                    args.as_slice(),
                    [Expr::Lit(Lit::String(msg))] if msg == "Variable does not exist"
                )
        }
        _ => false,
    }
}

/// Iteratively check whether `nodes` contains any `SNode::Try` node.
fn ys_nodes_contain_try(nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Try { .. } => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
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

/// Exhaustively verify every `SNode`, `Leaf`, and `Expr` in the `.throw()` close
/// subtree (`A$k` / `L$m` / `if (!flag)`, #147), allowing ONLY pure
/// `IteratorClose(it_id)` + `ThrowNotExists` machinery (plus unreachable
/// enclosing `Try` wrappers in `enclosing_catches` around a non-throwing
/// catch-all inner `IteratorClose` `Try`) with at most 1 `.return` lookup and
/// at most 1 `.return` call on `it_id` — zero user side effects.
#[allow(
    clippy::too_many_arguments,
    reason = "throw-close verifier checks delegate iterator/flag bindings against hoisted phis and enclosing Try handlers"
)]
fn ys_verify_throw_close_subtree(
    nodes: &[SNode],
    it_id: ValueId,
    it_name: &str,
    flag_id: ValueId,
    flag_name: &str,
    async_: bool,
    hoisted_phis: &BTreeMap<String, ValueId>,
    enclosing_catches: &[Vec<crate::structure::CatchClause>],
) -> bool {
    let matches_it = |e: &Expr| -> bool {
        temp_value(e) == Some(it_id) || (!it_name.is_empty() && temp_name(e) == Some(it_name))
    };
    let matches_flag = |e: &Expr| -> bool {
        temp_value(e) == Some(flag_id) || (!flag_name.is_empty() && temp_name(e) == Some(flag_name))
    };

    // Pre-collect `PhiDecl` names declared in `nodes` outside `CatchClause` bodies,
    // unioned with function-wide `hoisted_phis`.
    let mut allowed_phi_targets: BTreeSet<String> = hoisted_phis.keys().cloned().collect();
    {
        let mut ph_stack: Vec<&[SNode]> = vec![nodes];
        while let Some(seq) = ph_stack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(run) => {
                        for l in run {
                            if let Leaf::Raw(Stmt::PhiDecl { name, .. }) = l {
                                allowed_phi_targets.insert(name.clone());
                            }
                        }
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        ph_stack.push(otherwise);
                        ph_stack.push(then);
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => ph_stack.push(b),
                    SNode::Try {
                        body,
                        finally: None,
                        ..
                    } => ph_stack.push(body),
                    _ => {}
                }
            }
        }
    }

    let is_unreachable_enclosing_handler_wrapper =
        |outer_body: &[SNode], outer_catches: &[crate::structure::CatchClause]| -> bool {
            if outer_catches.is_empty() || enclosing_catches.is_empty() {
                return false;
            }
            if !enclosing_catches
                .contains(&crate::folds::control::canon_catches_deep(outer_catches))
            {
                return false;
            }
            fn single_try_child(seq: &[SNode]) -> Option<&SNode> {
                let mut sole = None;
                for n in seq {
                    if is_non_marker_honest(n) || ys_is_exc_run(n) {
                        continue;
                    }
                    if sole.is_some() || !matches!(n, SNode::Try { finally: None, .. }) {
                        return None;
                    }
                    sole = Some(n);
                }
                sole
            }
            let mut cur_try = match single_try_child(outer_body) {
                Some(t) => t,
                None => return false,
            };
            loop {
                let SNode::Try {
                    body: child_body,
                    catches: child_catches,
                    finally: None,
                    ..
                } = cur_try
                else {
                    return false;
                };
                if let Some(next_try) = single_try_child(child_body) {
                    let mid_ok = !child_catches.is_empty()
                        && enclosing_catches
                            .contains(&crate::folds::control::canon_catches_deep(child_catches));
                    if !mid_ok {
                        return false;
                    }
                    cur_try = next_try;
                    continue;
                }
                // Reached innermost `IteratorClose` `Try`: verify its body has no
                // nested `Try`s and its catch is a single unguarded catch-all whose
                // body cannot throw.
                if ys_nodes_contain_try(child_body) || child_catches.len() != 1 {
                    return false;
                }
                let inner_c = &child_catches[0];
                if !inner_c.type_classes.is_empty() {
                    return false;
                }
                let inner_binding = inner_c.binding.as_deref();
                let mut inner_local_phis: BTreeSet<&str> = BTreeSet::new();
                {
                    let mut pstack: Vec<&[SNode]> = vec![&inner_c.body];
                    while let Some(seq) = pstack.pop() {
                        for n in seq {
                            match n {
                                SNode::Block(b) => pstack.push(b),
                                SNode::Stmts(ls) => {
                                    for l in ls {
                                        if let Leaf::Raw(Stmt::PhiDecl { name, .. }) = l {
                                            inner_local_phis.insert(name.as_str());
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                let mut inner_local_decls: BTreeSet<&str> = BTreeSet::new();
                let mut istack: Vec<&[SNode]> = vec![&inner_c.body];
                while let Some(seq) = istack.pop() {
                    for n in seq {
                        if is_non_marker_honest(n) {
                            continue;
                        }
                        match n {
                            SNode::Block(b) => istack.push(b),
                            SNode::Stmts(ls) => {
                                for l in ls {
                                    match l {
                                        Leaf::Raw(
                                            Stmt::CatchBind { .. }
                                            | Stmt::PhiDecl { .. }
                                            | Stmt::Unreachable
                                            | Stmt::Elided { .. },
                                        ) => {}
                                        Leaf::Raw(Stmt::PhiAssign {
                                            exceptional: true,
                                            value,
                                            ..
                                        }) => {
                                            let rhs_ok = crate::expr::is_primitive_lit(value)
                                                || matches!(value, Expr::Temp { .. })
                                                || matches!(
                                                    value,
                                                    Expr::Ident(id)
                                                        if id == "undefined"
                                                            || inner_binding == Some(id.as_str())
                                                            || inner_local_decls
                                                                .contains(id.as_str())
                                                );
                                            if !rhs_ok {
                                                return false;
                                            }
                                        }
                                        Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                            let rhs_ok = crate::expr::is_primitive_lit(value)
                                                || matches!(value, Expr::Temp { .. })
                                                || matches!(
                                                    value,
                                                    Expr::Ident(id)
                                                        if id == "undefined"
                                                            || inner_binding == Some(id.as_str())
                                                            || inner_local_decls
                                                                .contains(id.as_str())
                                                );
                                            if !rhs_ok {
                                                return false;
                                            }
                                            inner_local_decls.insert(name.as_str());
                                        }
                                        Leaf::Raw(Stmt::PhiAssign {
                                            target,
                                            value,
                                            exceptional: false,
                                            ..
                                        }) => {
                                            let target_ok = allowed_phi_targets.contains(target)
                                                || inner_local_phis.contains(target.as_str());
                                            let rhs_ok = crate::expr::is_primitive_lit(value)
                                                || matches!(value, Expr::Temp { .. })
                                                || matches!(
                                                    value,
                                                    Expr::Ident(id)
                                                        if id == "undefined"
                                                            || inner_binding == Some(id.as_str())
                                                            || inner_local_decls
                                                                .contains(id.as_str())
                                                );
                                            if !target_ok || !rhs_ok {
                                                return false;
                                            }
                                        }
                                        _ => return false,
                                    }
                                }
                            }
                            _ => return false,
                        }
                    }
                }
                return true;
            }
        };
    let is_skipped_outer_try =
        |body: &[SNode], catches: &[crate::structure::CatchClause]| -> bool {
            is_unreachable_enclosing_handler_wrapper(body, catches)
        };

    let mut local_temps: BTreeSet<String> = BTreeSet::new();
    if !it_name.is_empty() {
        local_temps.insert(it_name.to_string());
    }
    if !flag_name.is_empty() {
        local_temps.insert(flag_name.to_string());
    }
    let mut ret_fn_temps: BTreeSet<String> = BTreeSet::new();
    let mut close_res_temps: BTreeSet<String> = BTreeSet::new();
    let mut err_temps: BTreeSet<String> = BTreeSet::new();
    let mut nullish_temps: BTreeSet<String> = BTreeSet::new();
    let mut bool_cmp_temps: BTreeSet<String> = BTreeSet::new();
    let mut async_await_temps: BTreeSet<String> = BTreeSet::new();

    // Pass 1: collect local protocol temps (skipping outer `ForOf` rethrow catch bodies).
    let mut cstack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = cstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                local_temps.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::CatchBind { name }) => {
                                local_temps.insert(name.clone());
                                err_temps.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                local_temps.insert(name.clone());
                                if matches!(
                                    value,
                                    Expr::PropName { object, name: pn, .. }
                                        if pn == "return" && matches_it(object)
                                ) {
                                    ret_fn_temps.insert(name.clone());
                                } else if crate::expr::is_nullish_lit(value) {
                                    nullish_temps.insert(name.clone());
                                } else if matches!(value, Expr::Compare { .. }) {
                                    bool_cmp_temps.insert(name.clone());
                                } else if async_ {
                                    if matches!(value, Expr::Await { .. }) {
                                        async_await_temps.insert(name.clone());
                                        close_res_temps.insert(name.clone());
                                    } else if matches!(
                                        value,
                                        Expr::GeneratorDriver { resume: true, .. }
                                    ) {
                                        close_res_temps.insert(name.clone());
                                        err_temps.insert(name.clone());
                                    }
                                }
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                target,
                                value,
                                exceptional: false,
                                ..
                            }) => {
                                local_temps.insert(target.clone());
                                if matches!(
                                    value,
                                    Expr::PropName { object, name: pn, .. }
                                        if pn == "return" && matches_it(object)
                                ) {
                                    ret_fn_temps.insert(target.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    cstack.push(otherwise);
                    cstack.push(then);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => cstack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally: None,
                    ..
                } => {
                    if !is_skipped_outer_try(body, catches) {
                        for c in catches.iter().rev() {
                            if let Some(b) = c.binding.as_deref() {
                                local_temps.insert(b.to_string());
                                err_temps.insert(b.to_string());
                            }
                            cstack.push(&c.body);
                        }
                    }
                    cstack.push(body);
                }
                _ => {}
            }
        }
    }

    let is_delegate_ret_call = |e: &Expr, ret_fns: &BTreeSet<String>| -> bool {
        match e {
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } => matches_it(obj),
            Expr::Call {
                callee,
                this,
                args,
                kind,
            } if !matches!(kind, erek_ir::op::CallKind::New) => {
                match (callee.as_ref(), this.as_deref()) {
                    (Expr::PropName { object, name, .. }, this_opt) if name == "return" => {
                        matches_it(object) && this_opt.is_none_or(&matches_it) && args.is_empty()
                    }
                    (callee_e, Some(this_e)) => {
                        temp_name(callee_e).is_some_and(|f| ret_fns.contains(f))
                            && matches_it(this_e)
                            && args.is_empty()
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    };

    // Fixed-point propagation of `ret_fn_temps`, `close_res_temps`, `err_temps`, `nullish_temps`.
    loop {
        let mut grew = false;
        let mut pstack: Vec<&[SNode]> = vec![nodes];
        while let Some(seq) = pstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(run) => {
                        for l in run {
                            let (dst, val) = match l {
                                Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                    (name.as_str(), value)
                                }
                                Leaf::Raw(Stmt::PhiAssign {
                                    target,
                                    value,
                                    exceptional: false,
                                    ..
                                }) => (target.as_str(), value),
                                _ => continue,
                            };
                            if is_delegate_ret_call(val, &ret_fn_temps)
                                && close_res_temps.insert(dst.to_string())
                            {
                                grew = true;
                            }
                            if async_
                                && let Expr::Await { value: aw, .. } = val
                                && (is_delegate_ret_call(aw, &ret_fn_temps)
                                    || temp_name(aw).is_some_and(|s| close_res_temps.contains(s)))
                                && close_res_temps.insert(dst.to_string())
                            {
                                grew = true;
                            }
                            if let Some(src) = temp_name(val) {
                                if ret_fn_temps.contains(src)
                                    && ret_fn_temps.insert(dst.to_string())
                                {
                                    grew = true;
                                }
                                if close_res_temps.contains(src)
                                    && close_res_temps.insert(dst.to_string())
                                {
                                    grew = true;
                                }
                                if err_temps.contains(src) && err_temps.insert(dst.to_string()) {
                                    grew = true;
                                }
                                if nullish_temps.contains(src)
                                    && nullish_temps.insert(dst.to_string())
                                {
                                    grew = true;
                                }
                            }
                        }
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        pstack.push(otherwise);
                        pstack.push(then);
                    }
                    SNode::Labeled { body, .. } | SNode::Block(body) => pstack.push(body),
                    SNode::Try {
                        body,
                        catches,
                        finally: None,
                        ..
                    } => {
                        if !is_skipped_outer_try(body, catches) {
                            for c in catches.iter().rev() {
                                pstack.push(&c.body);
                            }
                        }
                        pstack.push(body);
                    }
                    _ => {}
                }
            }
        }
        if !grew {
            break;
        }
    }

    let is_close_cond_expr = |cond: &Expr| -> bool {
        let (inner, _) = ys_strip_polarity_wrappers(cond);
        if matches_flag(inner)
            || temp_name(inner).is_some_and(|nm| {
                bool_cmp_temps.contains(nm)
                    || ret_fn_temps.contains(nm)
                    || close_res_temps.contains(nm)
            })
        {
            return true;
        }
        let Expr::Compare { op, left, right } = inner else {
            return false;
        };
        if !matches!(
            op,
            CmpOp::Eq | CmpOp::NotEq | CmpOp::StrictEq | CmpOp::StrictNotEq
        ) {
            return false;
        }
        let is_nullish = |e: &Expr| {
            crate::expr::is_nullish_lit(e)
                || matches!(e, Expr::Ident(id) if id == "undefined")
                || temp_name(e).is_some_and(|nm| nullish_temps.contains(nm))
        };
        let is_proto_subj = |e: &Expr| {
            matches_flag(e)
                || temp_name(e).is_some_and(|nm| {
                    ret_fn_temps.contains(nm)
                        || err_temps.contains(nm)
                        || close_res_temps.contains(nm)
                        || local_temps.contains(nm)
                })
        };
        if (is_nullish(left) && is_proto_subj(right)) || (is_proto_subj(left) && is_nullish(right))
        {
            return true;
        }
        if async_ {
            let is_mode = |e: &Expr| {
                matches!(e, Expr::GeneratorDriver { resume: false, .. })
                    || temp_name(e).is_some_and(|nm| local_temps.contains(nm))
            };
            let is_one =
                |e: &Expr| matches!(e, Expr::Lit(Lit::Number(b)) if f64::from_bits(*b) == 1.0);
            if (is_mode(left) && is_one(right)) || (is_one(left) && is_mode(right)) {
                return true;
            }
        }
        false
    };

    // Pass 2: exhaustively check every `SNode`, `Leaf`, and `Expr`.
    let mut saw_throw_not_exists = 0usize;
    let mut ret_load_count = 0usize;
    let mut ret_call_count = 0usize;

    let check_rhs_expr = |val: &Expr,
                          ret_load_count: &mut usize,
                          ret_call_count: &mut usize|
     -> bool {
        match val {
            Expr::Lit(
                Lit::Bool(_)
                | Lit::Undefined
                | Lit::Null
                | Lit::Hole
                | Lit::AccessorPlaceholder
                | Lit::Number(_),
            ) => true,
            Expr::Ident(id) => {
                id == "undefined" || err_temps.contains(id) || local_temps.contains(id)
            }
            Expr::Temp { name, .. } => {
                matches_it(val) || matches_flag(val) || local_temps.contains(name)
            }
            Expr::PropName { object, name, .. } if name == "return" && matches_it(object) => {
                *ret_load_count += 1;
                true
            }
            other if is_delegate_ret_call(other, &ret_fn_temps) => {
                if matches!(
                    other,
                    Expr::Call {
                        callee,
                        ..
                    } if matches!(callee.as_ref(), Expr::PropName { name, .. } if name == "return")
                ) {
                    *ret_load_count += 1;
                }
                *ret_call_count += 1;
                true
            }
            Expr::Await { value: aw, .. } if async_ => {
                if is_delegate_ret_call(aw, &ret_fn_temps) {
                    if matches!(
                        aw.as_ref(),
                        Expr::Call {
                            callee,
                            ..
                        } if matches!(callee.as_ref(), Expr::PropName { name, .. } if name == "return")
                    ) {
                        *ret_load_count += 1;
                    }
                    *ret_call_count += 1;
                    true
                } else {
                    temp_name(aw)
                        .is_some_and(|nm| close_res_temps.contains(nm) || local_temps.contains(nm))
                }
            }
            Expr::GeneratorDriver { .. } if async_ => true,
            other => is_close_cond_expr(other),
        }
    };

    let mut vstack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = vstack.pop() {
        for n in seq {
            if is_non_marker_honest(n) || ys_is_exc_run(n) {
                continue;
            }
            match n {
                SNode::Labeled { body, .. } | SNode::Block(body) => vstack.push(body),
                SNode::Break { .. } => {}
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if !is_close_cond_expr(cond) {
                        return false;
                    }
                    vstack.push(otherwise);
                    vstack.push(then);
                }
                SNode::Try {
                    body,
                    catches,
                    finally: None,
                    ..
                } => {
                    if !is_skipped_outer_try(body, catches) {
                        if catches.len() > 1 || ys_nodes_contain_try(body) {
                            return false;
                        }
                        for c in catches.iter().rev() {
                            vstack.push(&c.body);
                        }
                    }
                    vstack.push(body);
                }
                SNode::Stmts(run) => {
                    for l in run {
                        if ys_is_throw_not_exists_leaf(l) {
                            saw_throw_not_exists += 1;
                            continue;
                        }
                        if ys_is_pure_plumbing_leaf(l) {
                            continue;
                        }
                        if let Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) = l
                        {
                            let exc_ok = ys_is_pure_exc_value(value)
                                || matches!(
                                    value,
                                    Expr::Ident(id)
                                        if err_temps.contains(id) || local_temps.contains(id)
                                );
                            if !exc_ok {
                                return false;
                            }
                            continue;
                        }
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. }
                                | Stmt::CatchBind { .. }
                                | Stmt::Unreachable
                                | Stmt::Elided { .. },
                            ) => {}
                            Leaf::Raw(Stmt::Declare { value, .. }) => {
                                if !check_rhs_expr(value, &mut ret_load_count, &mut ret_call_count)
                                {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                target,
                                value,
                                exceptional: false,
                                ..
                            })
                            | Leaf::Assign { target, value } => {
                                if target != flag_name && !local_temps.contains(target) {
                                    return false;
                                }
                                if !check_rhs_expr(value, &mut ret_load_count, &mut ret_call_count)
                                {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::Expr(e)) => {
                                if is_delegate_ret_call(e, &ret_fn_temps) {
                                    if matches!(
                                        e,
                                        Expr::Call {
                                            callee,
                                            ..
                                        } if matches!(callee.as_ref(), Expr::PropName { name, .. } if name == "return")
                                    ) {
                                        ret_load_count += 1;
                                    }
                                    ret_call_count += 1;
                                } else if async_ {
                                    let ok_async_expr = match e {
                                        Expr::Await { value: aw, .. } => {
                                            if is_delegate_ret_call(aw, &ret_fn_temps) {
                                                if matches!(
                                                    aw.as_ref(),
                                                    Expr::Call {
                                                        callee,
                                                        ..
                                                    } if matches!(callee.as_ref(), Expr::PropName { name, .. } if name == "return")
                                                ) {
                                                    ret_load_count += 1;
                                                }
                                                ret_call_count += 1;
                                                true
                                            } else {
                                                temp_name(aw).is_some_and(|nm| {
                                                    close_res_temps.contains(nm)
                                                        || local_temps.contains(nm)
                                                })
                                            }
                                        }
                                        Expr::Yield { value: yv } => temp_name(yv)
                                            .is_some_and(|nm| async_await_temps.contains(nm)),
                                        _ => false,
                                    };
                                    if !ok_async_expr {
                                        return false;
                                    }
                                } else {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) => {
                                let ok = matches_it(value)
                                    || temp_name(value)
                                        .is_some_and(|nm| close_res_temps.contains(nm));
                                if !ok {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::Throw(e)) => {
                                if !temp_name(e).is_some_and(|nm| err_temps.contains(nm)) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    saw_throw_not_exists >= 1 && ret_load_count <= 1 && ret_call_count <= 1
}

/// Extract the close-attempt flag `(id, name)` from a labeled close wrapper
/// (`A$k: { L$m: { if (!flag) { … } } throw ReferenceError(…); }`).
pub(in crate::folds) fn ys_labeled_close_flag(n: &SNode) -> Option<(ValueId, String)> {
    if !ys_contains_throw_not_exists(std::slice::from_ref(n)) {
        return None;
    }
    let mut cur = n;
    loop {
        match cur {
            SNode::Labeled { body, .. } => {
                cur = *ys_sig(body).first()?;
            }
            SNode::If { cond, .. } => {
                let (pair, _) = ys_flag_test_pair(cond)?;
                return Some(pair);
            }
            _ => return None,
        }
    }
}

#[cfg(test)]
pub(in crate::folds) fn ys_match_throw_arm(
    arm: &[&SNode],
    it: ValueId,
    exit_name: &str,
    exit_decl: ValueId,
    call_block: erek_ir::BlockId,
    phis: &BTreeMap<String, ValueId>,
) -> Option<ValueId> {
    ys_match_throw_arm_pair(
        arm,
        (it, ""),
        exit_name,
        exit_decl,
        call_block,
        phis,
        false,
        &BTreeMap::new(),
        &[],
    )
    .map(|(id, _)| id)
}

/// The THROW completion arm:
///
/// `[throwM = it.throw; (eqM = throwM == undefined)?],
///  if (!eqM | throwM == undefined) { … } ,
///  if (flag | !flag) { close machinery }` (possibly wrapped in Ramsey `A$k` / `L$m`)
///
/// Returns `(flag_id, flag_name)`.
#[allow(
    clippy::too_many_arguments,
    reason = "throw-arm matcher validates delegate iterator id/name, exit phi, call block, header phis, async mode, and enclosing handlers"
)]
pub(in crate::folds) fn ys_match_throw_arm_pair(
    arm: &[&SNode],
    (it, it_name): (ValueId, &str),
    exit_name: &str,
    exit_decl: ValueId,
    call_block: erek_ir::BlockId,
    phis: &BTreeMap<String, ValueId>,
    async_: bool,
    hoisted_phis: &BTreeMap<String, ValueId>,
    enclosing_catches: &[Vec<crate::structure::CatchClause>],
) -> Option<(ValueId, String)> {
    let flag_ok = |t: ValueId| phis.is_empty() || phis.values().any(|v| *v == t);
    let (arm_label, arm_nodes) = ys_unwrap_labeled_arm(arm);
    let mut throw_m = None;
    let mut eq_m = None;
    let mut saw_method_if = false;
    let mut flag = None;
    let mut saw_close_if = false;
    let check_assign_arm = |assign_arm: &[SNode]| -> Option<()> {
        let tsig = ys_sig(assign_arm);
        let assigns = ys_assign_arm_node(&tsig, arm_label)?;
        if ys_assign_run(assigns) != Some(call_block) {
            return None;
        }
        let SNode::Stmts(arun) = assigns else {
            return None;
        };
        arun.iter()
            .any(|l| {
                matches!(
                    l,
                    Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                        if target == exit_name && temp_value(value) == Some(exit_decl)
                )
            })
            .then_some(())
    };
    for n in arm_nodes {
        match n {
            SNode::Stmts(run) => {
                for l in run {
                    match l {
                        Leaf::Raw(
                            Stmt::PhiDecl { .. } | Stmt::Elided { .. } | Stmt::Unreachable,
                        ) => {}
                        Leaf::Raw(Stmt::PhiAssign { value, .. }) => {
                            if !ys_is_pure_exc_value(value) {
                                return None;
                            }
                        }
                        Leaf::Raw(Stmt::Declare {
                            value_id, value, ..
                        }) => {
                            let id = *value_id;
                            if ys_prop(value, "throw") == Some(it) {
                                throw_m = Some(id);
                            } else if let Expr::Compare {
                                op: CmpOp::Eq | CmpOp::NotEq | CmpOp::StrictEq | CmpOp::StrictNotEq,
                                left,
                                right,
                            } = value
                            {
                                let is_undef_pair = |a: &Expr, b: &Expr| {
                                    throw_m.is_some()
                                        && temp_value(a) == throw_m
                                        && matches!(b, Expr::Lit(Lit::Undefined))
                                };
                                if is_undef_pair(left, right) || is_undef_pair(right, left) {
                                    if matches!(value, Expr::Compare { op: CmpOp::Eq, .. }) {
                                        eq_m = Some(id);
                                    }
                                } else {
                                    return None;
                                }
                            } else if matches!(
                                value,
                                Expr::Lit(
                                    Lit::Bool(_) | Lit::Undefined | Lit::Null | Lit::Number(_)
                                ) | Expr::GeneratorDriver { .. }
                                    | Expr::Temp { .. }
                            ) {
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                if let Some((t, defined)) = ys_undefined_test(cond)
                    && Some(t) == throw_m
                {
                    let (assign_arm, other_arm) = if defined {
                        (then, otherwise)
                    } else {
                        (otherwise, then)
                    };
                    check_assign_arm(assign_arm)?;
                    let osig = ys_sig(other_arm);
                    let other_empty = if defined {
                        osig.is_empty()
                    } else {
                        matches!(osig.as_slice(), [] | [SNode::Break { .. }])
                    };
                    if !other_empty {
                        if saw_close_if {
                            return None;
                        }
                        match osig.as_slice() {
                            [close_lbl @ SNode::Labeled { .. }] => {
                                let pair = ys_labeled_close_flag(close_lbl)?;
                                if !flag_ok(pair.0)
                                    || !ys_verify_throw_close_subtree(
                                        std::slice::from_ref(*close_lbl),
                                        it,
                                        it_name,
                                        pair.0,
                                        &pair.1,
                                        async_,
                                        hoisted_phis,
                                        enclosing_catches,
                                    )
                                {
                                    return None;
                                }
                                flag = Some(pair);
                                saw_close_if = true;
                            }
                            [close_if @ SNode::If { cond: c_cond, .. }] => {
                                let (pair, _) = ys_flag_test_pair(c_cond)?;
                                if !flag_ok(pair.0)
                                    || !ys_verify_throw_close_subtree(
                                        std::slice::from_ref(*close_if),
                                        it,
                                        it_name,
                                        pair.0,
                                        &pair.1,
                                        async_,
                                        hoisted_phis,
                                        enclosing_catches,
                                    )
                                {
                                    return None;
                                }
                                flag = Some(pair);
                                saw_close_if = true;
                            }
                            _ => return None,
                        }
                    }
                    saw_method_if = true;
                    continue;
                }
                if let Some(((t, t_name), positive)) = ys_flag_test_pair(cond) {
                    if Some(t) == eq_m {
                        let (assign_arm, other_arm) = if !positive {
                            (then, otherwise)
                        } else {
                            (otherwise, then)
                        };
                        check_assign_arm(assign_arm)?;
                        let osig = ys_sig(other_arm);
                        let other_empty = if !positive {
                            osig.is_empty()
                        } else {
                            matches!(osig.as_slice(), [] | [SNode::Break { .. }])
                        };
                        if !other_empty {
                            if saw_close_if {
                                return None;
                            }
                            match osig.as_slice() {
                                [close_lbl @ SNode::Labeled { .. }] => {
                                    let pair = ys_labeled_close_flag(close_lbl)?;
                                    if !flag_ok(pair.0)
                                        || !ys_verify_throw_close_subtree(
                                            std::slice::from_ref(*close_lbl),
                                            it,
                                            it_name,
                                            pair.0,
                                            &pair.1,
                                            async_,
                                            hoisted_phis,
                                            enclosing_catches,
                                        )
                                    {
                                        return None;
                                    }
                                    flag = Some(pair);
                                    saw_close_if = true;
                                }
                                [close_if @ SNode::If { cond: c_cond, .. }] => {
                                    let (pair, _) = ys_flag_test_pair(c_cond)?;
                                    if !flag_ok(pair.0)
                                        || !ys_verify_throw_close_subtree(
                                            std::slice::from_ref(*close_if),
                                            it,
                                            it_name,
                                            pair.0,
                                            &pair.1,
                                            async_,
                                            hoisted_phis,
                                            enclosing_catches,
                                        )
                                    {
                                        return None;
                                    }
                                    flag = Some(pair);
                                    saw_close_if = true;
                                }
                                _ => return None,
                            }
                        }
                        saw_method_if = true;
                        continue;
                    }
                    if !saw_close_if
                        && flag_ok(t)
                        && ys_verify_throw_close_subtree(
                            std::slice::from_ref(n),
                            it,
                            it_name,
                            t,
                            &t_name,
                            async_,
                            hoisted_phis,
                            enclosing_catches,
                        )
                    {
                        flag = Some((t, t_name));
                        saw_close_if = true;
                        continue;
                    }
                }
                return None;
            }
            SNode::Labeled { .. } if !saw_close_if => {
                let pair = ys_labeled_close_flag(n)?;
                if !flag_ok(pair.0)
                    || !ys_verify_throw_close_subtree(
                        std::slice::from_ref(n),
                        it,
                        it_name,
                        pair.0,
                        &pair.1,
                        async_,
                        hoisted_phis,
                        enclosing_catches,
                    )
                {
                    return None;
                }
                flag = Some(pair);
                saw_close_if = true;
            }
            _ => return None,
        }
    }
    throw_m?;
    if !saw_method_if || !saw_close_if {
        return None;
    }
    flag
}

pub(in crate::folds) fn ys_contains_throw_not_exists(nodes: &[SNode]) -> bool {
    if ys_contains_elided(nodes, "ThrowNotExists") {
        return true;
    }
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        if let Leaf::Raw(Stmt::Throw(Expr::Call {
                            callee,
                            args,
                            kind: erek_ir::op::CallKind::New,
                            ..
                        })) = l
                            && matches!(callee.as_ref(), Expr::Ident(k) if k == "ReferenceError")
                            && matches!(
                                args.as_slice(),
                                [Expr::Lit(Lit::String(msg))] if msg == "Variable does not exist"
                            )
                        {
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
                SNode::Block(body)
                | SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Labeled { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

pub(in crate::folds) fn ys_is_pure_plumbing_leaf(l: &Leaf) -> bool {
    ys_skip_plumbing_leaf(l)
}

pub(in crate::folds) fn ys_skip_plumbing_leaf(l: &Leaf) -> bool {
    matches!(l, Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState")
        || matches!(
            l,
            Leaf::Raw(Stmt::PhiAssign {
                exceptional: true,
                value,
                ..
            }) if ys_is_pure_exc_value(value)
        )
}

pub(in crate::folds) fn ys_match_sync_suspend_loopback(
    runs: &[&SNode],
    res: ValueId,
    phis: &BTreeMap<String, ValueId>,
    rt_name: &str,
    rv_name: &str,
) -> Option<(ValueId, String)> {
    let _ = phis;
    let check_loopback = |lrun: &[Leaf], g_id: ValueId, resume: ValueId| -> Option<()> {
        let wrapped = SNode::Stmts(lrun.to_vec());
        let _header_block = ys_assign_run(&wrapped)?;
        let mut saw_mode = false;
        let mut saw_value = false;
        for l in lrun {
            let Leaf::Raw(Stmt::PhiAssign {
                target,
                value,
                exceptional,
                ..
            }) = l
            else {
                return None;
            };
            if *exceptional {
                if !ys_is_pure_exc_value(value) {
                    return None;
                }
                continue;
            }
            if *target == rt_name && ys_driver(value, false, g_id) {
                saw_mode = true;
            }
            if *target == rv_name && temp_value(value) == Some(resume) {
                saw_value = true;
            }
        }
        (saw_mode && saw_value).then_some(())
    };
    match runs {
        [SNode::Stmts(srun), SNode::Stmts(lrun)] => {
            let srun_sig: Vec<&Leaf> = srun.iter().filter(|l| !ys_skip_plumbing_leaf(l)).collect();
            let [
                Leaf::Raw(Stmt::Expr(Expr::Yield { value })),
                Leaf::Raw(Stmt::Declare {
                    value: drv,
                    value_id: resume,
                    ..
                }),
            ] = srun_sig.as_slice()
            else {
                ys_trace("sync-tail:suspend-shape");
                return None;
            };
            if temp_value(value) != Some(res) {
                return None;
            }
            let Expr::GeneratorDriver {
                resume: true,
                genobj,
            } = drv
            else {
                return None;
            };
            let (g_id, g_name) = ys_temp_pair(genobj)?;
            if check_loopback(lrun, g_id, *resume).is_none() {
                ys_trace("sync-tail:loopback-anchors");
                return None;
            }
            Some((g_id, g_name))
        }
        [SNode::Stmts(crun)] => {
            let crun_sig: Vec<Leaf> = crun
                .iter()
                .filter(|l| !ys_skip_plumbing_leaf(l))
                .cloned()
                .collect();
            let [
                Leaf::Raw(Stmt::Expr(Expr::Yield { value })),
                Leaf::Raw(Stmt::Declare {
                    value: drv,
                    value_id: resume,
                    ..
                }),
                lrun @ ..,
            ] = crun_sig.as_slice()
            else {
                ys_trace("sync-tail:suspend-shape");
                return None;
            };
            if temp_value(value) != Some(res) {
                return None;
            }
            let Expr::GeneratorDriver {
                resume: true,
                genobj,
            } = drv
            else {
                return None;
            };
            let (g_id, g_name) = ys_temp_pair(genobj)?;
            if check_loopback(lrun, g_id, *resume).is_none() {
                ys_trace("sync-tail:loopback-anchors");
                return None;
            }
            Some((g_id, g_name))
        }
        _ => {
            ys_trace("sync-tail:suspend-run");
            None
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "sync yield-star tail matcher binds distinct SSA phis, loop label, and `.return()` cleanup"
)]
fn ys_match_loop_tail_sync_ext(
    sig: &[&SNode],
    phis: &BTreeMap<String, ValueId>,
    rt: ValueId,
    it: ValueId,
    rv: ValueId,
    exit_decl: ValueId,
    flag_id: ValueId,
    exit_phi: (ValueId, String),
    rt_name: String,
    rv_name: String,
    it_name: String,
    flag_name: String,
    loop_label: Option<&str>,
    ret_cleanup: Vec<SNode>,
) -> Option<YsLoop> {
    if !matches!(sig.len(), 4 | 7) {
        ys_trace("sync-tail:skeleton");
        return None;
    }
    let precall = sig[2];
    let done_if = sig[3];
    let pre_phis = ys_phi_decls(precall)?;
    let exit_id = pre_phis.get(&exit_phi.1).copied()?;
    let exit_phi = (exit_id, exit_phi.1);
    let SNode::Stmts(prun) = precall else {
        return None;
    };
    let mut res = None;
    let mut done = None;
    for l in &prun[pre_phis.len()..] {
        match l {
            Leaf::Raw(Stmt::Declare {
                value: Expr::Call {
                    callee, this, args, ..
                },
                value_id,
                ..
            }) => {
                if !pre_phis.values().any(|v| temp_value(callee) == Some(*v)) {
                    return None;
                }
                let Expr::Temp { value: this_t, .. } = this.as_deref()? else {
                    return None;
                };
                if *this_t != it {
                    return None;
                }
                let [Expr::Temp { value: arg, .. }] = args.as_slice() else {
                    return None;
                };
                if *arg != rv {
                    return None;
                }
                res = Some(*value_id);
            }
            Leaf::Raw(Stmt::Declare {
                value, value_id, ..
            }) => {
                if ys_prop(value, "done") == res {
                    done = Some(*value_id);
                }
            }
            Leaf::Raw(Stmt::Elided { op, .. }) if *op == "ThrowIfNotObject" => {}
            Leaf::Raw(Stmt::ThrowIfNotObject { .. }) => {}
            l if ys_skip_plumbing_leaf(l) => {}
            _ => return None,
        }
    }
    let Some(res) = res else {
        ys_trace("sync-tail:call");
        return None;
    };
    let Some(done) = done else {
        ys_trace("sync-tail:done-decl");
        return None;
    };
    let SNode::If {
        cond,
        then,
        otherwise,
    } = done_if
    else {
        return None;
    };
    if ys_flag_test(cond) != Some((done, true)) {
        return None;
    }
    let ((g_id, g_name), bind, continuation, in_loop_exit) = match sig {
        [_, _, _, _, suspend, loopback, SNode::Continue { .. }] => {
            let [SNode::Break { .. }] = ys_sig(then).as_slice() else {
                return None;
            };
            if !ys_sig(otherwise).is_empty() {
                return None;
            }
            let g_pair = ys_match_sync_suspend_loopback(
                &[*suspend, *loopback],
                res,
                phis,
                &rt_name,
                &rv_name,
            )?;
            (g_pair, None, Vec::new(), false)
        }
        [_, _, _, _] => {
            let then_sig = ys_sig(then);
            let (exit_if, has_break) = match then_sig.as_slice() {
                [exit_if, SNode::Break { .. }] => (*exit_if, true),
                [exit_if] => (*exit_if, false),
                _ => return None,
            };
            let (bind, continuation) =
                ys_match_exit_with_expected_cleanup(exit_if, exit_phi.0, res, &ret_cleanup)?;
            if !has_break && !ys_continuation_exits_loop_for_label(&continuation, loop_label) {
                return None;
            }
            let nsig = ys_sig(otherwise);
            let [next_runs @ .., SNode::Continue { .. }] = nsig.as_slice() else {
                return None;
            };
            let g_pair = ys_match_sync_suspend_loopback(next_runs, res, phis, &rt_name, &rv_name)?;
            (g_pair, bind, continuation, true)
        }
        _ => return None,
    };
    let _ = exit_decl;
    let it_in_phis = phis.values().any(|v| *v == it);
    let g_in_phis = phis.values().any(|v| *v == g_id);
    let flag_in_phis = phis.values().any(|v| *v == flag_id);
    Some(YsLoop {
        rt: (rt, rt_name),
        rv: (rv, rv_name),
        it: (it, it_name),
        it_in_phis,
        g: (g_id, g_name),
        g_in_phis,
        flag: (flag_id, flag_name),
        flag_in_phis,
        next_method_val: None,
        exit_phi,
        bind,
        continuation,
        in_loop_exit,
        ret_cleanup,
        consumed_consts: BTreeSet::new(),
    })
}

/// `mode != num`: `IsFalse|JumpEqz(Eq(m, num))` or `(IsTrue|JumpNez)? NotEq(m, num)`.
pub(in crate::folds) fn ys_mode_neq_test(cond: &Expr, m: ValueId, num: f64) -> Option<()> {
    ys_mode_num_test(cond, m, num, CmpOp::Eq, CmpOp::NotEq)
}

/// `mode == num`: `IsFalse|JumpEqz(NotEq(m, num))` or `(IsTrue|JumpNez)? Eq(m, num)`.
pub(in crate::folds) fn ys_mode_eq_test(cond: &Expr, m: ValueId, num: f64) -> Option<()> {
    ys_mode_num_test(cond, m, num, CmpOp::NotEq, CmpOp::Eq)
}

pub(in crate::folds) fn ys_mode_num_test(
    cond: &Expr,
    m: ValueId,
    num: f64,
    negated_op: CmpOp,
    positive_op: CmpOp,
) -> Option<()> {
    let (cmp_expr, positive) = ys_strip_polarity_wrappers(cond);
    let want_op = if positive { positive_op } else { negated_op };
    let Expr::Compare {
        op: o, left, right, ..
    } = cmp_expr
    else {
        return None;
    };
    if *o != want_op {
        return None;
    }
    let ok = |t: &Expr, n: &Expr| {
        temp_value(t) == Some(m)
            && matches!(n, Expr::Lit(Lit::Number(b)) if f64::from_bits(*b) == num)
    };
    (ok(left, right) || ok(right, left)).then_some(())
}

/// A loop-back assign set: all phi assigns to one block, containing
/// `rt ← mode` (a temp, or the RETURN(0.0) literal when `mode_zero`)
/// and `rv ← value`; then a `Continue`.
pub(in crate::folds) fn ys_loopback(
    then: &[SNode],
    otherwise: &[SNode],
    rt_name: &str,
    rv_name: &str,
    mode: Option<ValueId>,
    value: Option<ValueId>,
    mode_zero: bool,
) -> Option<()> {
    if !otherwise.is_empty() && !ys_sig(otherwise).is_empty() {
        return None;
    }
    let tsig = ys_sig(then);
    let (assigns, is_last) = match tsig.as_slice() {
        [a, SNode::Continue { .. }] => (*a, true),
        [a] => (*a, false),
        _ => return None,
    };
    if !is_last && tsig.len() != 1 {
        return None;
    }
    let SNode::Stmts(run) = assigns else {
        return None;
    };
    if run.is_empty() {
        return None;
    }
    let mut to = None;
    let mut saw_rt = false;
    let mut saw_rv = false;
    for l in run {
        let Leaf::Raw(Stmt::PhiAssign {
            target,
            value: v,
            to: t,
            exceptional,
        }) = l
        else {
            return None;
        };
        if *exceptional {
            // Pure catch-region context plumbing — interspersed machinery (#147).
            if !ys_is_pure_exc_value(v) {
                return None;
            }
            continue;
        }
        if let Some(prev) = to {
            if prev != *t {
                return None;
            }
        } else {
            to = Some(*t);
        }
        if target == rt_name {
            let ok = if mode_zero {
                matches!(v, Expr::Lit(Lit::Number(b)) if f64::from_bits(*b) == 0.0)
            } else {
                temp_value(v) == mode
            };
            if !ok {
                return None;
            }
            saw_rt = true;
        }
        if target == rv_name {
            if temp_value(v) != value {
                return None;
            }
            saw_rv = true;
        }
    }
    (saw_rt && saw_rv).then_some(())
}

// ── the completion dispatch (sync sibling) ─────────────────────────

/// The completion-dispatch match result: the optional completion-value
/// binding (name, id) and the continuation nodes.
pub(in crate::folds) type ExitMatch = (Option<(String, ValueId)>, Vec<SNode>);

/// Match the sync completion dispatch sitting right after the loop:
/// `if (!exitReturn) { value = res.value; <continuation> } else {
/// v2 = res.value; return v2 }`. Returns the binding (when the
/// completion value is used) and the continuation.
#[cfg(test)]
pub(in crate::folds) fn ys_match_exit(
    n: &SNode,
    exit_phi: ValueId,
    res: ValueId,
) -> Option<ExitMatch> {
    ys_match_exit_with_expected_cleanup(n, exit_phi, res, &[])
}

fn ys_match_exit_with_expected_cleanup(
    n: &SNode,
    exit_phi: ValueId,
    res: ValueId,
    expected_cleanup: &[SNode],
) -> Option<ExitMatch> {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = n
    else {
        return None;
    };
    let (t, positive) = ys_flag_test(cond)?;
    if t != exit_phi || positive {
        return None;
    }
    let tsig: Vec<&SNode> = ys_sig(then)
        .into_iter()
        .filter(|sn| !is_non_marker_honest(sn))
        .collect();
    let [SNode::Stmts(first), rest @ ..] = tsig.as_slice() else {
        return None;
    };
    let load_idx = first.iter().position(|l| !ys_skip_plumbing_leaf(l))?;
    let (bind, first_rest) = match &first[load_idx] {
        Leaf::Raw(Stmt::Declare {
            name,
            value,
            value_id,
            ..
        }) if ys_prop(value, "value") == Some(res) => {
            (Some((name.clone(), *value_id)), &first[load_idx + 1..])
        }
        Leaf::Raw(Stmt::Expr(e)) if ys_prop(e, "value") == Some(res) => {
            (None, &first[load_idx + 1..])
        }
        _ => return None,
    };
    let mut continuation: Vec<SNode> = Vec::new();
    if !first_rest.is_empty() {
        continuation.push(SNode::Stmts(first_rest.to_vec()));
    }
    continuation.extend(rest.iter().map(|n| (*n).clone()));

    if expected_cleanup.is_empty() {
        let rsig: Vec<&SNode> = ys_sig(otherwise)
            .into_iter()
            .filter(|sn| !is_non_marker_honest(sn))
            .collect();
        let [SNode::Stmts(rrun)] = rsig.as_slice() else {
            return None;
        };
        let rrun_sig: Vec<&Leaf> = rrun.iter().filter(|l| !ys_skip_plumbing_leaf(l)).collect();
        match rrun_sig.as_slice() {
            [
                Leaf::Raw(Stmt::Declare {
                    value: v2load,
                    value_id: v2,
                    ..
                }),
                Leaf::Raw(Stmt::Return(Some(ret_e))),
                tail @ ..,
            ] => {
                if ys_prop(v2load, "value") != Some(res) || temp_value(ret_e) != Some(*v2) {
                    return None;
                }
                if !tail
                    .iter()
                    .all(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { .. } | Stmt::Unreachable)))
                {
                    return None;
                }
            }
            [Leaf::Raw(Stmt::Return(Some(ret_e))), tail @ ..] => {
                if ys_prop(ret_e, "value") != Some(res) {
                    return None;
                }
                if !tail
                    .iter()
                    .all(|l| matches!(l, Leaf::Raw(Stmt::PhiAssign { .. } | Stmt::Unreachable)))
                {
                    return None;
                }
            }
            _ => return None,
        }
        return Some((bind, continuation));
    }

    let owned_oth: Vec<SNode> = otherwise
        .iter()
        .filter(|sn| !ys_is_exc_run(sn) && !is_non_marker_honest(sn))
        .cloned()
        .collect();
    let (ret_e, mut exit_cleanup) = ys_split_trailing_return_with_cleanup(&owned_oth)?;
    if ys_prop(&ret_e, "value") != Some(res) {
        let v2_id = temp_value(&ret_e)?;
        let Some(SNode::Stmts(first_c)) = exit_cleanup.first_mut() else {
            return None;
        };
        let d_pos = first_c.iter().position(|l| !ys_skip_plumbing_leaf(l))?;
        let (_, decl_id, decl_val) = ys_declare_of(&first_c[d_pos])?;
        if decl_id != v2_id || ys_prop(decl_val, "value") != Some(res) {
            return None;
        }
        first_c.drain(..=d_pos);
        if first_c.is_empty() {
            exit_cleanup.remove(0);
        }
    }
    if exit_cleanup.is_empty()
        || crate::folds::control::canon_nodes_deep(&exit_cleanup)
            != crate::folds::control::canon_nodes_deep(expected_cleanup)
    {
        return None;
    }
    Some((bind, continuation))
}

fn ys_slice_breaks_to_label(nodes: &[SNode], target: &str) -> bool {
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

/// Whether every reachable path through `nodes` exits the enclosing `while (true)`
/// driver loop (via `Return`, `Throw`, `Unreachable`, or `Break`) without falling
/// through to the end of `nodes` or continuing the driver loop.
pub(in crate::folds) fn ys_continuation_exits_loop(nodes: &[SNode]) -> bool {
    ys_continuation_exits_loop_for_label(nodes, None)
}

pub(in crate::folds) fn ys_continuation_exits_loop_for_label(
    nodes: &[SNode],
    driver_label: Option<&str>,
) -> bool {
    #[derive(Clone, Copy)]
    struct Res {
        exits: bool,
        bad_continue: bool,
    }
    enum Step<'a> {
        Seq {
            slice: &'a [SNode],
            idx: usize,
            awaiting: bool,
        },
        Node(&'a SNode),
        FinishIf {
            non_empty: bool,
        },
        FinishLabeled {
            can_break_out: bool,
        },
        FinishTry {
            catch_count: usize,
            has_finally: bool,
        },
    }
    const FALLTHROUGH: Res = Res {
        exits: false,
        bad_continue: false,
    };
    let mut steps: Vec<Step<'_>> = vec![Step::Seq {
        slice: nodes,
        idx: 0,
        awaiting: false,
    }];
    let mut vals: Vec<Res> = Vec::new();
    while let Some(step) = steps.pop() {
        match step {
            Step::Seq {
                slice,
                idx,
                awaiting,
            } => {
                if awaiting {
                    let r = vals.pop().unwrap_or(FALLTHROUGH);
                    if r.bad_continue {
                        vals.push(Res {
                            exits: false,
                            bad_continue: true,
                        });
                        continue;
                    }
                    if r.exits {
                        vals.push(Res {
                            exits: true,
                            bad_continue: false,
                        });
                        continue;
                    }
                }
                if idx >= slice.len() {
                    vals.push(FALLTHROUGH);
                } else {
                    steps.push(Step::Seq {
                        slice,
                        idx: idx + 1,
                        awaiting: true,
                    });
                    steps.push(Step::Node(&slice[idx]));
                }
            }
            Step::Node(n) => match n {
                SNode::Stmts(run) => vals.push(Res {
                    exits: run.iter().any(|l| {
                        matches!(
                            l,
                            Leaf::Raw(Stmt::Return(_) | Stmt::Throw(_) | Stmt::Unreachable)
                        )
                    }),
                    bad_continue: false,
                }),
                SNode::Break { .. } => vals.push(Res {
                    exits: true,
                    bad_continue: false,
                }),
                SNode::Continue { label } => match label.as_deref() {
                    None => vals.push(Res {
                        exits: false,
                        bad_continue: true,
                    }),
                    Some(l) if Some(l) == driver_label => vals.push(Res {
                        exits: false,
                        bad_continue: true,
                    }),
                    Some(_) => vals.push(Res {
                        exits: true,
                        bad_continue: false,
                    }),
                },
                SNode::If {
                    then, otherwise, ..
                } => {
                    steps.push(Step::FinishIf {
                        non_empty: !then.is_empty() && !otherwise.is_empty(),
                    });
                    steps.push(Step::Seq {
                        slice: otherwise,
                        idx: 0,
                        awaiting: false,
                    });
                    steps.push(Step::Seq {
                        slice: then,
                        idx: 0,
                        awaiting: false,
                    });
                }
                SNode::Block(body) => steps.push(Step::Seq {
                    slice: body,
                    idx: 0,
                    awaiting: false,
                }),
                SNode::Labeled { label, body } => {
                    steps.push(Step::FinishLabeled {
                        can_break_out: ys_slice_breaks_to_label(body, label),
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        awaiting: false,
                    });
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    steps.push(Step::FinishTry {
                        catch_count: catches.len(),
                        has_finally: finally.is_some(),
                    });
                    if let Some(f) = finally {
                        steps.push(Step::Seq {
                            slice: f,
                            idx: 0,
                            awaiting: false,
                        });
                    }
                    for c in catches.iter().rev() {
                        steps.push(Step::Seq {
                            slice: &c.body,
                            idx: 0,
                            awaiting: false,
                        });
                    }
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        awaiting: false,
                    });
                }
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Switch { .. }
                | SNode::Honest(_) => vals.push(FALLTHROUGH),
            },
            Step::FinishIf { non_empty } => {
                let o = vals.pop().unwrap_or(FALLTHROUGH);
                let t = vals.pop().unwrap_or(FALLTHROUGH);
                vals.push(Res {
                    exits: non_empty && t.exits && o.exits && !t.bad_continue && !o.bad_continue,
                    bad_continue: t.bad_continue || o.bad_continue,
                });
            }
            Step::FinishLabeled { can_break_out } => {
                let mut b = vals.pop().unwrap_or(FALLTHROUGH);
                if can_break_out {
                    b.exits = false;
                }
                vals.push(b);
            }
            Step::FinishTry {
                catch_count,
                has_finally,
            } => {
                let fin = has_finally.then(|| vals.pop().unwrap_or(FALLTHROUGH));
                let mut catches_exit = true;
                let mut bad_continue = fin.is_some_and(|f| f.bad_continue);
                for _ in 0..catch_count {
                    let c = vals.pop().unwrap_or(FALLTHROUGH);
                    catches_exit &= c.exits;
                    bad_continue |= c.bad_continue;
                }
                let body = vals.pop().unwrap_or(FALLTHROUGH);
                bad_continue |= body.bad_continue;
                let exits =
                    !bad_continue && (fin.is_some_and(|f| f.exits) || (body.exits && catches_exit));
                vals.push(Res {
                    exits,
                    bad_continue,
                });
            }
        }
    }
    vals.pop().is_some_and(|r| r.exits && !r.bad_continue)
}

// ── the setup runs ─────────────────────────────────────────────────

/// The setup run directly before the phi-init: its last two declares
/// must be `iter = GetIterator(obj)` (async: GetAsyncIterator) and
/// `next = iter.next`. Returns (delegate obj expr, iter id, next id,
/// prefix leaves).
#[cfg(test)]
pub(in crate::folds) fn ys_match_setup(
    n: &SNode,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
) -> Option<(Expr, ValueId, ValueId, Vec<Leaf>)> {
    ys_match_setup_with_flag(n, async_, uses, None, &BTreeMap::new())
}

fn ys_declare_or_hoisted_phi_of<'a>(
    l: &'a Leaf,
    hoisted_phis: &BTreeMap<String, ValueId>,
) -> Option<(&'a str, ValueId, &'a Expr)> {
    if let Some(d) = ys_declare_of(l) {
        return Some(d);
    }
    if let Leaf::Raw(Stmt::PhiAssign {
        target,
        value,
        exceptional: false,
        ..
    }) = l
        && let Some(&vid) = hoisted_phis.get(target)
    {
        return Some((target.as_str(), vid, value));
    }
    None
}

pub(in crate::folds) fn ys_match_setup_with_flag(
    n: &SNode,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    want_flag: Option<ValueId>,
    hoisted_phis: &BTreeMap<String, ValueId>,
) -> Option<(Expr, ValueId, ValueId, Vec<Leaf>)> {
    let SNode::Stmts(run) = n else {
        return None;
    };
    ys_match_setup_leaves(run, async_, uses, want_flag, hoisted_phis)
}

fn ys_match_setup_leaves(
    run: &[Leaf],
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    want_flag: Option<ValueId>,
    hoisted_phis: &BTreeMap<String, ValueId>,
) -> Option<(Expr, ValueId, ValueId, Vec<Leaf>)> {
    let need = 2 + usize::from(want_flag.is_some());
    let mut rev_sig: Vec<usize> = Vec::with_capacity(need);
    for (idx, l) in run.iter().enumerate().rev() {
        if !ys_skip_plumbing_leaf(l) {
            rev_sig.push(idx);
            if rev_sig.len() == need {
                break;
            }
        }
    }
    if rev_sig.len() < need {
        return None;
    }
    let mut pos = 0usize;
    if let Some(fid) = want_flag {
        let flag_idx = rev_sig[0];
        let (_, decl_id, decl_val) = ys_declare_or_hoisted_phi_of(&run[flag_idx], hoisted_phis)?;
        if decl_id != fid || !matches!(decl_val, Expr::Lit(Lit::Bool(false))) {
            return None;
        }
        pos = 1;
    }
    let next_idx = rev_sig[pos];
    let iter_idx = rev_sig[pos + 1];
    let (.., next_id, next_val) = ys_declare_or_hoisted_phi_of(&run[next_idx], hoisted_phis)?;
    let (_, iter_id, iter_val) = ys_declare_or_hoisted_phi_of(&run[iter_idx], hoisted_phis)?;
    let Expr::Iter { op, obj, .. } = iter_val else {
        return None;
    };
    let want = if async_ {
        IterOp::GetAsyncIterator
    } else {
        IterOp::GetIterator
    };
    if *op != want {
        return None;
    }
    if ys_prop(next_val, "next") != Some(iter_id) {
        return None;
    }
    for l in &run[iter_idx + 1..] {
        if let Leaf::Raw(Stmt::PhiAssign { value, .. }) = l
            && (expr_uses_value(value, iter_id) || expr_uses_value(value, next_id))
        {
            return None;
        }
    }
    let mut delegate = (**obj).clone();
    let mut prefix: Vec<Leaf> = run[..iter_idx].to_vec();
    // Inline trailing single-use temp declares into the delegate
    // expr (`t = inner(); yield* t` → `yield* inner()`): the removed
    // pieces between the declare and the yield* are all consumed
    // machinery, so the observable evaluation order is unchanged.
    while let Expr::Temp { value: t, .. } = &delegate {
        let Some(last_sig) = prefix.iter().rposition(|l| !ys_skip_plumbing_leaf(l)) else {
            break;
        };
        let Leaf::Raw(Stmt::Declare {
            value, value_id, ..
        }) = &prefix[last_sig]
        else {
            break;
        };
        if value_id != t || uses.get(t).copied().unwrap_or(0) != 1 {
            break;
        }
        delegate = value.clone();
        prefix.remove(last_sig);
    }
    Some((delegate, iter_id, next_id, prefix))
}

/// The phi-init run: all phi assigns; the non-exceptional ones go to
/// one block and must set mode ← NEXT(2.0) and received ← undefined,
/// plus any loop-header phis still present for flag / iter / genobj / next.
#[cfg(test)]
pub(in crate::folds) fn ys_match_init(
    n: &SNode,
    lp: &YsLoop,
    iter: ValueId,
    next: ValueId,
) -> Option<()> {
    let empty_env = BTreeMap::new();
    let mut dummy = BTreeSet::new();
    ys_match_init_env(n, lp, iter, next, &empty_env, &mut dummy)
}

pub(in crate::folds) fn ys_match_init_env(
    n: &SNode,
    lp: &YsLoop,
    iter: ValueId,
    next: ValueId,
    const_env: &BTreeMap<ValueId, f64>,
    consumed: &mut BTreeSet<ValueId>,
) -> Option<()> {
    let SNode::Stmts(run) = n else {
        return None;
    };
    ys_match_init_leaves(run, lp, iter, next, const_env, consumed)
}

fn ys_match_init_leaves(
    run: &[Leaf],
    lp: &YsLoop,
    iter: ValueId,
    next: ValueId,
    const_env: &BTreeMap<ValueId, f64>,
    consumed: &mut BTreeSet<ValueId>,
) -> Option<()> {
    if run.is_empty() {
        return None;
    }
    let mut to = None;
    let mut saw_rt = false;
    let mut saw_rv = false;
    let mut saw_flag = false;
    let mut saw_it = false;
    let mut saw_g = false;
    let mut saw_next = 0usize;
    let mut spec = BTreeSet::new();
    for l in run {
        if matches!(l, Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState") {
            continue;
        }
        let Leaf::Raw(Stmt::PhiAssign {
            target,
            value,
            to: t,
            exceptional,
        }) = l
        else {
            return None;
        };
        if *exceptional {
            if !ys_is_pure_exc_value(value) {
                return None;
            }
            continue;
        }
        if let Some(prev) = to {
            if prev != *t {
                return None;
            }
        } else {
            to = Some(*t);
        }
        if *target == lp.rt.1 {
            if ys_resolve_num_expr(value, const_env, &mut spec) != Some(2.0) {
                return None;
            }
            saw_rt = true;
        } else if *target == lp.rv.1 {
            if !matches!(value, Expr::Lit(Lit::Undefined)) {
                return None;
            }
            saw_rv = true;
        } else if lp.flag_in_phis && *target == lp.flag.1 {
            if !matches!(value, Expr::Lit(Lit::Bool(false))) {
                return None;
            }
            saw_flag = true;
        } else if lp.it_in_phis && *target == lp.it.1 {
            if temp_value(value) != Some(iter) {
                return None;
            }
            saw_it = true;
        } else if lp.g_in_phis && *target == lp.g.1 {
            saw_g = true;
        } else if temp_value(value) == Some(next) {
            saw_next += 1;
        } else {
            return None;
        }
    }
    let flag_ok = if lp.flag_in_phis { saw_flag } else { true };
    let it_ok = if lp.it_in_phis {
        saw_it
    } else {
        lp.it.0 == iter
    };
    let g_ok = if lp.g_in_phis { saw_g } else { true };
    let next_ok = saw_next == 1 || (saw_next == 0 && lp.next_method_val == Some(next));
    if saw_rt && saw_rv && flag_ok && it_ok && g_ok && next_ok {
        consumed.extend(spec);
        Some(())
    } else {
        None
    }
}

/// Match a single `SNode::Stmts` run `[prefix..., setup_decls..., trailing_init_phi_assigns...]`
/// in `O(|trailing_phis|)` without `Vec<Leaf>` slice cloning (#147).
fn ys_match_combined_setup_init(
    n: &SNode,
    lp: &YsLoop,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    const_env: &BTreeMap<ValueId, f64>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    consumed: &mut BTreeSet<ValueId>,
) -> Option<(Expr, ValueId, ValueId, Vec<Leaf>)> {
    let SNode::Stmts(run) = n else {
        return None;
    };
    let want_flag = (!lp.flag_in_phis).then_some(lp.flag.0);
    let mut min_split = run.len();
    while min_split > 0 {
        match &run[min_split - 1] {
            Leaf::Raw(Stmt::PhiAssign { .. }) => min_split -= 1,
            Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState" => min_split -= 1,
            _ => break,
        }
    }
    if min_split == run.len() {
        return None;
    }
    // `setup` ends right at `min_split` (when `iter`/`next`/`flag` are `Declare`s)
    // or includes at most 3 hoisted non-exceptional `PhiAssign` setup leaves (`iter`,
    // `next`, and optional `want_flag`) starting at `min_split`.
    let max_hoisted_setup = 2 + usize::from(want_flag.is_some());
    let mut cands = Vec::with_capacity(max_hoisted_setup + 1);
    if min_split >= 1 && min_split < run.len() {
        cands.push(min_split);
    }
    let mut non_exc_seen = 0usize;
    for (offset, l) in run[min_split..].iter().enumerate() {
        if let Leaf::Raw(Stmt::PhiAssign {
            exceptional: false, ..
        }) = l
        {
            non_exc_seen += 1;
            let split_at = min_split + offset + 1;
            if split_at >= 1 && split_at < run.len() {
                cands.push(split_at);
            }
            if non_exc_seen >= max_hoisted_setup {
                break;
            }
        }
    }
    for split_at in cands.into_iter().rev() {
        let Some((delegate, iter, next, prefix)) =
            ys_match_setup_leaves(&run[..split_at], async_, uses, want_flag, hoisted_phis)
        else {
            continue;
        };
        let mut spec = BTreeSet::new();
        if ys_match_init_leaves(&run[split_at..], lp, iter, next, const_env, &mut spec).is_some() {
            consumed.extend(spec);
            return Some((delegate, iter, next, prefix));
        }
    }
    None
}

// ── apply ──────────────────────────────────────────────────────────

/// Build the yield* statement node.
pub(in crate::folds) fn ys_stmt(lp: &YsLoop, delegate: Expr) -> SNode {
    let leaf = match &lp.bind {
        Some((name, id)) => Leaf::Raw(Stmt::Declare {
            name: name.clone(),
            mutable: false,
            value: Expr::YieldStar {
                value: Box::new(delegate),
            },
            value_id: *id,
        }),
        None => Leaf::Raw(Stmt::Expr(Expr::YieldStar {
            value: Box::new(delegate),
        })),
    };
    SNode::Stmts(vec![leaf])
}

/// Arrangement A: bare siblings `[…, setup, Honest*, init, Honest*, While, exit?]`
/// OR combined `[…, setup+init, Honest*, While, exit?]`.
#[allow(
    clippy::too_many_arguments,
    reason = "bare yield-star applier threads sequence index, async mode, use counts, const_env, hoisted_phis, stats, and metadata"
)]
fn ys_apply_bare_env(
    nodes: &mut Vec<SNode>,
    i: usize,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    const_env: &BTreeMap<ValueId, f64>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    anc_catches: &[Vec<crate::structure::CatchClause>],
    consumed_consts: &mut BTreeSet<ValueId>,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) -> Option<usize> {
    let Some(mut lp) = ys_match_loop_env(&nodes[i], async_, const_env, hoisted_phis, anc_catches)
    else {
        ys_trace("loop");
        return None;
    };
    let prev_sig_idx = |from: usize| -> Option<usize> {
        let mut j = from;
        while j > 0 {
            j -= 1;
            if !is_non_marker_honest(&nodes[j]) && !ys_is_exc_run(&nodes[j]) {
                return Some(j);
            }
        }
        None
    };
    let init_idx = prev_sig_idx(i)?;
    let want_flag = (!lp.flag_in_phis).then_some(lp.flag.0);
    let mut init_consts = BTreeSet::new();
    let matched_pre = if let Some(s_idx) = prev_sig_idx(init_idx)
        && let Some((del, iter, next, pref)) =
            ys_match_setup_with_flag(&nodes[s_idx], async_, uses, want_flag, hoisted_phis)
        && ys_match_init_env(
            &nodes[init_idx],
            &lp,
            iter,
            next,
            const_env,
            &mut init_consts,
        )
        .is_some()
    {
        Some((s_idx, iter, del, pref))
    } else if let Some((del, iter, _next, pref)) = ys_match_combined_setup_init(
        &nodes[init_idx],
        &lp,
        async_,
        uses,
        const_env,
        hoisted_phis,
        &mut init_consts,
    ) {
        Some((init_idx, iter, del, pref))
    } else {
        None
    };
    let Some((start_idx, iter_vid, delegate, prefix)) = matched_pre else {
        ys_trace("setup/init");
        return None;
    };
    let kept_honest: Vec<SNode> = nodes[start_idx + 1..i]
        .iter()
        .filter(|n| is_non_marker_honest(n))
        .cloned()
        .collect();
    let total_loop_yields = ys_count_yield_exprs_in_node(&nodes[i]);
    let next_i = if !async_ && !lp.in_loop_exit {
        let res = ys_sync_res(&nodes[i])?;
        let (bind, continuation) = nodes.get(i + 1).and_then(|n| {
            ys_match_exit_with_expected_cleanup(n, lp.exit_phi.0, res, &lp.ret_cleanup)
        })?;
        lp.bind = bind;
        lp.continuation = continuation;
        let prov_marker = meta.register_ys_prov(YieldStarProvMode::FromIter {
            iter_val: Some(iter_vid),
            internal_yields: total_loop_yields,
        });
        let mut new: Vec<SNode> = Vec::new();
        if !prefix.is_empty() {
            new.push(SNode::Stmts(prefix));
        }
        new.extend(kept_honest);
        if !lp.ret_cleanup.is_empty() {
            new.push(meta.register_ys_cleanup(std::mem::take(&mut lp.ret_cleanup)));
        }
        new.push(prov_marker);
        new.push(ys_stmt(&lp, delegate));
        let cursor_past_ys = start_idx + new.len();
        new.extend(lp.continuation);
        nodes.splice(start_idx..i + 2, new);
        cursor_past_ys
    } else {
        let cont_yields: usize = lp
            .continuation
            .iter()
            .map(ys_count_yield_exprs_in_node)
            .sum();
        let internal_yields = total_loop_yields.saturating_sub(cont_yields);
        let prov_marker = meta.register_ys_prov(YieldStarProvMode::FromIter {
            iter_val: Some(iter_vid),
            internal_yields,
        });
        let mut new: Vec<SNode> = Vec::new();
        if !prefix.is_empty() {
            new.push(SNode::Stmts(prefix));
        }
        new.extend(kept_honest);
        if !lp.ret_cleanup.is_empty() {
            new.push(meta.register_ys_cleanup(std::mem::take(&mut lp.ret_cleanup)));
        }
        new.push(prov_marker);
        new.push(ys_stmt(&lp, delegate));
        let cursor_past_ys = start_idx + new.len();
        new.extend(lp.continuation);
        nodes.splice(start_idx..i + 1, new);
        cursor_past_ys
    };
    consumed_consts.extend(lp.consumed_consts);
    consumed_consts.extend(init_consts);
    stats.yield_star_sites += 1;
    if lp.bind.is_some() {
        stats.yield_star_bound += 1;
    }
    Some(next_i)
}

/// The sync loop's call-result temp (re-derived for the exit match).
pub(in crate::folds) fn ys_sync_res(w: &SNode) -> Option<ValueId> {
    let SNode::While { body, .. } = w else {
        return None;
    };
    let sig = ys_sig(body);
    let SNode::Stmts(prun) = sig.get(2)? else {
        return None;
    };
    for l in prun {
        if let Leaf::Raw(Stmt::Declare {
            value: Expr::Call { .. },
            value_id,
            ..
        }) = l
        {
            return Some(*value_id);
        }
    }
    None
}

/// Descend iteratively through nested single-child `Try` wrappers (ignoring
/// diagnostic `SNode::Honest` notes) to the innermost body sequence.
pub(in crate::folds) fn ys_innermost_body_mut(mut t: &mut SNode) -> &mut Vec<SNode> {
    loop {
        let sole_try_idx = match t {
            SNode::Try {
                body,
                finally: None,
                ..
            } => {
                let mut found = None;
                let mut count = 0usize;
                for (idx, n) in body.iter().enumerate() {
                    if !is_non_marker_honest(n) {
                        count += 1;
                        if matches!(n, SNode::Try { finally: None, .. }) {
                            found = Some(idx);
                        }
                    }
                }
                if count == 1 { found } else { None }
            }
            _ => None,
        };
        if let Some(idx) = sole_try_idx {
            let SNode::Try { body, .. } = t else {
                unreachable!()
            };
            t = &mut body[idx];
        } else {
            let SNode::Try { body, .. } = t else {
                unreachable!()
            };
            return body;
        }
    }
}

pub(in crate::folds) fn ys_innermost_body(mut t: &SNode) -> Option<&Vec<SNode>> {
    loop {
        let SNode::Try {
            body,
            finally: None,
            ..
        } = t
        else {
            return None;
        };
        let mut sole_try = None;
        let mut count = 0usize;
        for n in body {
            if !is_non_marker_honest(n) {
                count += 1;
                if matches!(n, SNode::Try { finally: None, .. }) {
                    sole_try = Some(n);
                }
            }
        }
        if count == 1
            && let Some(inner) = sole_try
        {
            t = inner;
        } else {
            return Some(body);
        }
    }
}

/// Arrangement B: try fragments `[Try(setup+init), Try(While), Try(exit)?]`.
#[cfg(test)]
pub(in crate::folds) fn ys_apply_fragments(
    nodes: &mut [SNode],
    i: usize,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    stats: &mut FoldStats,
) -> bool {
    let const_env = BTreeMap::new();
    let hoisted_phis = BTreeMap::new();
    let mut consumed = BTreeSet::new();
    let mut meta = CoroFoldMeta::default();
    ys_apply_fragments_env(
        nodes,
        i,
        async_,
        uses,
        &const_env,
        &hoisted_phis,
        &[],
        &mut consumed,
        stats,
        &mut meta,
    )
    .is_some()
}

/// Fast zero-allocation pre-filter confirming `while_node` has the coroutine
/// `yield*` header shape and contains `GeneratorDriver` or `Yield` before
/// canonicalizing enclosing `Try` handler chains (#147).
fn ys_while_has_coro_driver_quick(while_node: &SNode) -> bool {
    let SNode::While {
        cond: None, body, ..
    } = while_node
    else {
        return false;
    };
    let mut sig_it = body.iter().filter(|n| !ys_is_exc_run(n));
    let Some(SNode::Stmts(hdr)) = sig_it.next() else {
        return false;
    };
    let Some(SNode::If { .. }) = sig_it.next() else {
        return false;
    };
    if sig_it.next().is_none() || sig_it.next().is_none() {
        return false;
    }
    let Some(last_hdr) = hdr.iter().rev().find(|l| !ys_skip_plumbing_leaf(l)) else {
        return false;
    };
    if !matches!(
        last_hdr,
        Leaf::Raw(Stmt::Declare {
            value: Expr::Lit(Lit::Bool(false)),
            ..
        })
    ) {
        return false;
    }
    let expr_has_coro = |root: &Expr| -> bool {
        let mut estack = vec![root];
        while let Some(e) = estack.pop() {
            if matches!(e, Expr::GeneratorDriver { .. } | Expr::Yield { .. }) {
                return true;
            }
            estack.extend(expr_children(e));
        }
        false
    };
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    if ls
                        .iter()
                        .any(|l| leaf_exprs(l).into_iter().any(expr_has_coro))
                    {
                        return true;
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_has_coro(cond) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body: b, .. } => {
                    if cond.as_ref().is_some_and(expr_has_coro) {
                        return true;
                    }
                    stack.push(b);
                }
                SNode::DoWhile { body: b, cond, .. } => {
                    if expr_has_coro(cond) {
                        return true;
                    }
                    stack.push(b);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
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
                    stack.push(b);
                }
                SNode::Switch { disc, cases } => {
                    if expr_has_coro(disc) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(expr_has_coro) {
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

/// Collect the ordered chain of non-empty canonical `CatchClause` handlers along
/// the nested single-child `SNode::Try { finally: None, .. }` spine of `t` (#147).
fn ys_enclosing_try_catches_chain(
    mut t: &SNode,
) -> Option<Vec<Vec<crate::structure::CatchClause>>> {
    let mut chain = Vec::new();
    loop {
        let SNode::Try {
            body,
            catches,
            finally: None,
            ..
        } = t
        else {
            return None;
        };
        if !catches.is_empty() {
            chain.push(crate::folds::control::canon_catches_deep(catches));
        }
        let mut sole_try = None;
        let mut count = 0usize;
        for n in body {
            if !is_non_marker_honest(n) {
                count += 1;
                if matches!(n, SNode::Try { finally: None, .. }) {
                    sole_try = Some(n);
                }
            }
        }
        if count == 1
            && let Some(inner) = sole_try
        {
            t = inner;
        } else {
            return Some(chain);
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "fragmented yield-star applier threads sequence index, async mode, use counts, const_env, hoisted_phis, stats, and metadata"
)]
fn ys_apply_fragments_env(
    nodes: &mut [SNode],
    i: usize,
    async_: bool,
    uses: &BTreeMap<ValueId, usize>,
    const_env: &BTreeMap<ValueId, f64>,
    hoisted_phis: &BTreeMap<String, ValueId>,
    anc_catches: &[Vec<crate::structure::CatchClause>],
    consumed_consts: &mut BTreeSet<ValueId>,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) -> Option<usize> {
    let mut prev_frag_idx = i;
    loop {
        if prev_frag_idx == 0 {
            return None;
        }
        prev_frag_idx -= 1;
        if !is_non_marker_honest(&nodes[prev_frag_idx]) {
            break;
        }
    }
    if !matches!(&nodes[prev_frag_idx], SNode::Try { finally: None, .. }) {
        return None;
    }
    let loop_body = ys_innermost_body(&nodes[i])?;
    let lsig = ys_sig(loop_body);
    let Some(while_node @ SNode::While { cond: None, .. }) = lsig.last().copied() else {
        return None;
    };
    if !lsig[..lsig.len() - 1]
        .iter()
        .all(|n| is_non_marker_honest(n))
        || !ys_while_has_coro_driver_quick(while_node)
    {
        return None;
    }

    let loop_catches_chain = ys_enclosing_try_catches_chain(&nodes[i])?;
    let mut full_enclosing_catches: Vec<Vec<crate::structure::CatchClause>> =
        Vec::with_capacity(anc_catches.len() + loop_catches_chain.len());
    full_enclosing_catches.extend_from_slice(anc_catches);
    full_enclosing_catches.extend(loop_catches_chain.iter().cloned());
    let Some(mut lp) = ys_match_loop_env(
        while_node,
        async_,
        const_env,
        hoisted_phis,
        &full_enclosing_catches,
    ) else {
        ys_trace("frag:loop");
        return None;
    };
    let total_loop_yields = ys_count_yield_exprs_in_node(while_node);

    if ys_enclosing_try_catches_chain(&nodes[prev_frag_idx]).as_ref() != Some(&loop_catches_chain) {
        ys_trace("frag:setup-catches-mismatch");
        return None;
    }
    let Some(setup_body) = ys_innermost_body(&nodes[prev_frag_idx]) else {
        ys_trace("frag:setup-body");
        return None;
    };
    let ssig: Vec<&SNode> = setup_body
        .iter()
        .filter(|n| !ys_is_exc_run(n) && !is_non_marker_honest(n))
        .collect();
    if ssig.is_empty() {
        return None;
    }
    let want_flag = (!lp.flag_in_phis).then_some(lp.flag.0);
    let mut init_consts = BTreeSet::new();
    let matched_setup = if ssig.len() >= 2
        && let Some((del, iter, next, pref)) =
            ys_match_setup_with_flag(ssig[ssig.len() - 2], async_, uses, want_flag, hoisted_phis)
        && ys_match_init_env(
            ssig[ssig.len() - 1],
            &lp,
            iter,
            next,
            const_env,
            &mut init_consts,
        )
        .is_some()
    {
        Some((true, iter, del, pref))
    } else if let Some((del, iter, _next, pref)) = ys_match_combined_setup_init(
        ssig[ssig.len() - 1],
        &lp,
        async_,
        uses,
        const_env,
        hoisted_phis,
        &mut init_consts,
    ) {
        Some((false, iter, del, pref))
    } else {
        None
    };
    let Some((two_setup_nodes, iter_vid, delegate, prefix)) = matched_setup else {
        ys_trace("frag:setup/init");
        return None;
    };

    let mut next_frag_idx = i + 1;
    if !async_ && !lp.in_loop_exit {
        let res = ys_sync_res(while_node)?;
        while next_frag_idx < nodes.len() && is_non_marker_honest(&nodes[next_frag_idx]) {
            next_frag_idx += 1;
        }
        if nodes
            .get(next_frag_idx)
            .and_then(ys_enclosing_try_catches_chain)
            .as_ref()
            != Some(&loop_catches_chain)
        {
            ys_trace("frag:exit-catches-mismatch");
            return None;
        }
        let exit_body = nodes.get(next_frag_idx).and_then(ys_innermost_body)?;
        let esig: Vec<&SNode> = exit_body
            .iter()
            .filter(|n| !ys_is_exc_run(n) && !is_non_marker_honest(n))
            .collect();
        let [exit_node] = esig.as_slice() else {
            return None;
        };
        let Some((bind, continuation)) =
            ys_match_exit_with_expected_cleanup(exit_node, lp.exit_phi.0, res, &lp.ret_cleanup)
        else {
            ys_trace("frag:exit");
            return None;
        };
        lp.bind = bind;
        lp.continuation = continuation;
    }

    let internal_yields = if async_ || lp.in_loop_exit {
        let cont_yields: usize = lp
            .continuation
            .iter()
            .map(ys_count_yield_exprs_in_node)
            .sum();
        total_loop_yields.saturating_sub(cont_yields)
    } else {
        total_loop_yields
    };

    {
        let body = ys_innermost_body_mut(&mut nodes[i]);
        let pos = body
            .iter()
            .rposition(|n| matches!(n, SNode::While { .. }))?;
        let mut new = Vec::new();
        if !lp.ret_cleanup.is_empty() {
            new.push(meta.register_ys_cleanup(std::mem::take(&mut lp.ret_cleanup)));
        }
        new.push(meta.register_ys_prov(YieldStarProvMode::FromIter {
            iter_val: Some(iter_vid),
            internal_yields,
        }));
        new.push(ys_stmt(&lp, delegate));
        if async_ || lp.in_loop_exit {
            new.extend(std::mem::take(&mut lp.continuation));
        }
        body.splice(pos..pos + 1, new);
    }
    {
        let body = ys_innermost_body_mut(&mut nodes[prev_frag_idx]);
        let sig_positions: Vec<usize> = body
            .iter()
            .enumerate()
            .filter(|(_, n)| !ys_is_exc_run(n) && !is_non_marker_honest(n))
            .map(|(p, _)| p)
            .collect();
        if two_setup_nodes {
            let (setup_pos, init_pos) = (
                sig_positions[sig_positions.len() - 2],
                sig_positions[sig_positions.len() - 1],
            );
            body.remove(init_pos);
            if prefix.is_empty() {
                body.remove(setup_pos);
            } else {
                body[setup_pos] = SNode::Stmts(prefix);
            }
        } else {
            let combined_pos = sig_positions[sig_positions.len() - 1];
            if prefix.is_empty() {
                body.remove(combined_pos);
            } else {
                body[combined_pos] = SNode::Stmts(prefix);
            }
        }
    }
    if !async_ && !lp.in_loop_exit {
        let body = ys_innermost_body_mut(&mut nodes[next_frag_idx]);
        if let Some(pos) = body
            .iter()
            .position(|n| !ys_is_exc_run(n) && !is_non_marker_honest(n))
        {
            body.splice(pos..pos + 1, lp.continuation);
        }
    }
    consumed_consts.extend(lp.consumed_consts);
    consumed_consts.extend(init_consts);
    stats.yield_star_sites += 1;
    if lp.bind.is_some() {
        stats.yield_star_bound += 1;
    }
    Some(i + 1)
}
