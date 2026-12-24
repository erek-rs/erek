//! Plain `async` completion driver and suspend/resume state-machine folds.

use crate::folds::machines::generator::resolve_num;
use crate::folds::*;

// ── Fold 7: async driver completion (N68/G6, R4) ─────────────────────

/// Fold the es2abc async-completion pair back to source-level control
/// flow: an `AsyncResolve(v)` whose result is immediately returned is
/// the async function's completion — `return v`; an `AsyncReject(v)`
/// whose result is immediately returned is the catch-all rejection
/// wrapper — `throw v`. Runs only inside async kinds (the
/// `AsyncResolve`/`AsyncReject` ops are async-completion semantics; the
/// kind gate keeps a hypothetical stray op in a non-async body LOUD
/// rather than folded).
///
/// Two shapes are matched (both adjacency-strict, the es2abc shape —
/// `asyncfunctionresolve v` + `return` are consecutive bytecodes):
///
/// - temp form: `const t = asyncDriver(v); return t;` with `t` used
///   exactly once in the whole tree;
/// - inlined form: `return asyncDriver(v);` directly.
///
/// Everything else (a dead result, a multi-use result, a non-adjacent
/// use) keeps the documented hard-fallback node. Runs BEFORE
/// [`fold`]'s `dissolve_rethrow_trys`, so the folded catch-all
/// (`catch (e) { throw e; }`) dissolves as the semantic no-op it is.
pub fn async_driver_fold(nodes: &mut [SNode], kind: FunctionKind, stats: &mut FoldStats) {
    if !matches!(
        kind,
        FunctionKind::Async | FunctionKind::AsyncArrow | FunctionKind::AsyncGenerator
    ) {
        return;
    }
    // Whole-tree use counts, computed once up front: the fold moves the
    // AsyncDriver's value expression from the declare into the
    // return/throw, which preserves every OTHER temp's reference count,
    // so the counts stay valid across the mutations.
    let mut uses = BTreeMap::new();
    count_temp_uses(nodes, &mut uses);
    // N70: whole-tree Declare counts per temp. The structurer's
    // finally-style try fragmentation DUPLICATES the catch-all handler
    // body (the copies share SSA value ids), so a folded temp's use
    // count is N copies × 1 use, not 1 — the temp-form fold pairs each
    // declare with its adjacent return when uses == declares (each
    // copy is self-contained).
    let mut decls: BTreeMap<ValueId, usize> = BTreeMap::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::Declare { value_id, .. }) = l {
            *decls.entry(*value_id).or_insert(0) += 1;
        }
    });
    async_fold_seq(nodes, &uses, &decls, stats);
}

pub(in crate::folds) fn async_fold_seq(
    nodes: &mut [SNode],
    uses: &BTreeMap<ValueId, usize>,
    decls: &BTreeMap<ValueId, usize>,
    stats: &mut FoldStats,
) {
    walk_stmts_runs_mut(nodes, |run| fold_async_run(run, uses, decls, stats));
}

/// One leaf run: fold adjacent AsyncDriver declares into their
/// return/throw consumer.
pub(in crate::folds) fn fold_async_run(
    run: &mut Vec<Leaf>,
    uses: &BTreeMap<ValueId, usize>,
    decls: &BTreeMap<ValueId, usize>,
    stats: &mut FoldStats,
) {
    let mut i = 0;
    while i < run.len() {
        // Inlined form: `return asyncDriver(v)` directly.
        if let Leaf::Raw(Stmt::Return(Some(Expr::AsyncDriver { resolve, value }))) = &run[i] {
            let (resolve, value) = (*resolve, (**value).clone());
            run[i] = Leaf::Raw(if resolve {
                Stmt::Return(Some(value))
            } else {
                Stmt::Throw(value)
            });
            stats.async_driver += 1;
            i += 1;
            continue;
        }
        // Temp form: `const t = asyncDriver(v); return t;` — adjacent,
        // and `t` used exactly once in the whole tree (the return).
        if let Leaf::Raw(Stmt::Declare {
            value: Expr::AsyncDriver { resolve, value },
            value_id,
            ..
        }) = &run[i]
        {
            let (resolve, value, vid) = (*resolve, (**value).clone(), *value_id);
            let adjacent_return = matches!(
                run.get(i + 1),
                Some(Leaf::Raw(Stmt::Return(Some(e)))) if temp_value(e) == Some(vid)
            );
            // uses == declares: exactly one use per declare — each
            // (possibly duplicated) copy is consumed by its own
            // adjacent return. The pre-duplication shape is 1 == 1.
            if adjacent_return
                && uses.get(&vid).copied().unwrap_or(0) == decls.get(&vid).copied().unwrap_or(0)
            {
                run.remove(i);
                run[i] = Leaf::Raw(if resolve {
                    Stmt::Return(Some(value))
                } else {
                    Stmt::Throw(value)
                });
                stats.async_driver += 1;
                continue; // re-examine index i
            }
        }
        i += 1;
    }
}

// ── Async suspend/resume fold (N68 remainder, R4) ──────────────────
//
// VENDOR LOWERING MODEL (es2panda
// `compiler/function/asyncFunctionBuilder.cpp` `Prepare`/
// `DirectReturn`/`CleanUp` + `compiler/function/functionBuilder.cpp`
// `Await`/`SuspendResumeExecution`/`resumeGenerator`/`HandleCompletion`;
// `enum class ResumeMode { RETURN=0, THROW=1, NEXT=2 }` in
// `functionBuilder.h`; runtime `ecmascript/interpreter/
// interpreter-inl.cpp` `ASYNCFUNCTIONAWAITUNCAUGHT_V8` :5357-5366,
// `SUSPENDGENERATOR_V8` :5279):
//
// - `Prepare` (async function entry): `AsyncFunctionEnter()` → funcObj
//   (elided at Stage A — §5 row 72; invisible in JS source) + the
//   catch-all `AsyncFunctionReject` wrapper (folded by
//   [`async_driver_fold`], N68/G6).
// - `Await` (per `await v`): `AsyncFunctionAwaitUncaught(funcObj)`
//   awaiting the acc value; `SuspendGenerator(funcObj)` suspending with
//   the acc; then the completion pair `ResumeGenerator(funcObj)` →
//   completionValue, `GetResumeMode(funcObj)` → completionType, and
//   `HandleCompletion` — for the ASYNC builder kind this is the THROW
//   test ONLY (no RETURN arm): `if (type == THROW) throw value;`
//   otherwise `value` is the await's resumption value and the body
//   continues. Source form: `await v` — the await expression's value
//   IS the resumption value, and a rejected promise throws.
//
// The fold eliminates the plumbing per await site: the await decl +
// the suspend stmt + the ResumeGenerator/GetResumeMode pair + the
// mode dispatch dissolve into `await v` (binding the resumption value
// at the await site when it has real uses); the dispatch's
// continuation (the real control flow) is spliced in place.
//
// SOUNDNESS / HONESTY (R4 budget, mirroring d-P11): the fold
// is per-function all-or-nothing gated on the ENTRY protocol — the
// unique `AsyncFunctionEnter` fallback temp (the funcObj) must exist
// and every visible use of it must be machinery (the `GeneratorDriver`
// genobj operand or a catch-region context phi assign). A function
// failing the gate keeps ALL of its machinery as documented fallbacks
// (today's behavior); with the gate passed, a non-matching site keeps
// its own loud fallbacks (counted). `FunctionKind::AsyncGenerator`
// carries no `AsyncFunctionEnter` (its entry is the generator
// `CreateGeneratorObj` protocol and its yields the
// `AsyncGeneratorResolve` machinery) and is a no-op here by
// construction — [`async_generator_machine_fold`] (d-P14) owns that
// kind.

/// Fold context for one async function body.
pub(in crate::folds) struct AsyncMachineCx {
    /// The unique `AsyncFunctionEnter` fallback temp (the funcObj).
    pub(in crate::folds) genobj: ValueId,
    /// N70: the funcObj plus its loop-header phi aliases (the constant
    /// funcObj routed through bookkeeping phis in loop-driving bodies).
    pub(in crate::folds) aliases: BTreeSet<ValueId>,
    /// N70: temps thrown at some loop's structural continuation (the
    /// verified break-routing targets for the loop-exit dispatch).
    pub(in crate::folds) exit_throws: BTreeSet<ValueId>,
    /// Pure number-constant temps (the mode immediate, when the
    /// profile materializes it) by value id.
    pub(in crate::folds) const_env: BTreeMap<ValueId, u64>,
    /// Const temps a successful dispatch match resolved.
    pub(in crate::folds) consumed_consts: BTreeSet<ValueId>,
    /// Whole-tree temp use counts, computed once up front.
    pub(in crate::folds) uses: BTreeMap<ValueId, usize>,
    /// Whole-tree `Stmt::Declare` counts per temp (`K` when Stage-B tail
    /// duplication clones a block across `K` arms).
    pub(in crate::folds) decls: BTreeMap<ValueId, usize>,
    /// Direct `SuspendGenerator(t)` operand use counts per temp.
    pub(in crate::folds) suspend_uses: BTreeMap<ValueId, usize>,
    /// Resume temps tentatively bound to `Stmt::Declare` at folded await sites,
    /// downgraded to `Stmt::Expr(Expr::Await)` post-fold when `0` uses remain.
    pub(in crate::folds) folded_resumes: BTreeSet<ValueId>,
}

/// Fold the es2abc async suspend/resume machinery back into plain
/// `await` control flow. No-op for non-async kinds; the
/// async-generator kind is a no-op here (no `AsyncFunctionEnter`) —
/// [`async_generator_machine_fold`] (d-P14) owns it.
pub fn async_machine_fold(nodes: &mut Vec<SNode>, kind: FunctionKind, stats: &mut FoldStats) {
    if !matches!(kind, FunctionKind::Async | FunctionKind::AsyncArrow) {
        return;
    }
    // The entry gate: exactly one `AsyncFunctionEnter` fallback temp
    // (the funcObj). Zero: nothing to fold (a hypothetical machinery
    // user without the temp keeps its fallbacks). More than one: not
    // the vendor shape — bail entirely.
    let mut enters = Vec::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::Declare {
            value: Expr::Fallback { op, .. },
            value_id,
            ..
        }) = l
            && *op == "AsyncFunctionEnter"
        {
            enters.push(*value_id);
        }
    });
    let [genobj] = enters[..] else {
        return;
    };
    // N70: the funcObj is a per-invocation constant, but in loop-driving
    // bodies (the plain-async `for await` driver shape) es2abc's
    // try-region/loop bookkeeping routes it through header phi temps —
    // the machinery's genobj operand reads the phi, not the entry temp.
    // Compute the alias closure: phi temps whose every assign is the
    // funcObj or another alias (self-assigns are neutral), with at
    // least one real funcObj-source assign.
    let aliases = funcobj_aliases(nodes, genobj);
    // Every visible use of the funcObj (and of each alias) must be
    // machinery: a `GeneratorDriver` genobj operand, or a catch-region
    // context phi assign (`phi = funcobj` — the es2abc try-region
    // bookkeeping the rethrow-only handler never reads). Any other use
    // is not the vendor shape — bail, keeping everything loud.
    if !funcobj_uses_are_machinery(nodes, &aliases) {
        return;
    }
    // N70: the loop-internal await's mode dispatch may exit the loop
    // (`if (mode == THROW) break;`) to a `throw <resume>` block the
    // structurer places AFTER the loop (canonical loop-exit emission)
    // instead of the inline-throw arm the straight-line shape uses.
    // Pre-verify the routing: the temp thrown at each loop's structural
    // continuation. A break-routed dispatch matches only when its
    // resume temp's exit throw is found here.
    let exit_throws = collect_loop_exit_throws(nodes);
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
    let mut uses = BTreeMap::new();
    count_temp_uses(nodes, &mut uses);
    let mut decls: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut suspend_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    walk_leaves(nodes, &mut |l| match l {
        Leaf::Raw(Stmt::Declare { value_id, .. }) => {
            *decls.entry(*value_id).or_insert(0) += 1;
        }
        Leaf::Raw(Stmt::Expr(Expr::Yield { value })) => {
            if let Some(v) = temp_value(value) {
                *suspend_uses.entry(v).or_insert(0) += 1;
            }
        }
        _ => {}
    });
    let has_multi_decl = decls.values().any(|&d| d > 1);
    let backup = has_multi_decl.then(|| (nodes.clone(), stats.clone()));
    let mut cx = AsyncMachineCx {
        genobj,
        aliases,
        exit_throws,
        const_env,
        consumed_consts: BTreeSet::new(),
        uses,
        decls,
        suspend_uses,
        folded_resumes: BTreeSet::new(),
    };
    let mut matched_temp_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut matched_temp_decls: BTreeMap<ValueId, usize> = BTreeMap::new();
    async_machine_seq_tracked(
        nodes,
        &mut cx,
        stats,
        &BTreeSet::new(),
        &mut matched_temp_uses,
        &mut matched_temp_decls,
    );
    if let Some((orig_nodes, orig_stats)) = backup {
        let mut lopsided: BTreeSet<ValueId> = BTreeSet::new();
        for (&vid, &m_decls) in &matched_temp_decls {
            let total_decls = cx.decls.get(&vid).copied().unwrap_or(0);
            if total_decls > 1 {
                let total_uses = cx.uses.get(&vid).copied().unwrap_or(0);
                let m_uses = matched_temp_uses.get(&vid).copied().unwrap_or(0);
                if m_decls != total_decls || m_uses != total_uses {
                    lopsided.insert(vid);
                }
            }
        }
        if !lopsided.is_empty() {
            *nodes = orig_nodes;
            *stats = orig_stats;
            cx.consumed_consts.clear();
            cx.folded_resumes.clear();
            matched_temp_uses.clear();
            matched_temp_decls.clear();
            async_machine_seq_tracked(
                nodes,
                &mut cx,
                stats,
                &lopsided,
                &mut matched_temp_uses,
                &mut matched_temp_decls,
            );
        }
    }
    finalize_folded_async_resumes(nodes, &cx.folded_resumes, stats);
    // Sweep the temps the fold made dead: resolved mode-immediate
    // consts, and the funcObj fallback temp itself once its remaining
    // uses are only dead catch-region phi assigns (N68 remainder item:
    // the `AsyncFunctionEnter` elided-value fallback resolves when the
    // machinery that consumed the value is gone). A partially folded
    // function keeps the temp — and the surviving sites keep their
    // loud fallbacks.
    sweep_async_machinery(nodes, genobj, &cx.aliases, &cx.consumed_consts);
}

/// N70: the alias closure of the funcObj temp — phi temps whose every
/// assign is the funcObj or another alias (loop-header bookkeeping
/// routing the constant funcObj through phis; self-assigns are
/// neutral). An alias must have at least one assign from a DIFFERENT
/// alias (a real funcObj source — a phi fed only by itself is dead
/// bookkeeping, not the funcObj). The returned set includes `genobj`.
pub(in crate::folds) fn funcobj_aliases(nodes: &[SNode], genobj: ValueId) -> BTreeSet<ValueId> {
    funcobj_aliases_with_extra_live(nodes, &[], genobj)
}

pub(in crate::folds) fn funcobj_aliases_with_extra_live(
    nodes: &[SNode],
    extra_live_seqs: &[&[SNode]],
    genobj: ValueId,
) -> BTreeSet<ValueId> {
    // Phi temp name → value id (PhiAssign targets are name-linked).
    let mut phi_ids: BTreeMap<String, ValueId> = BTreeMap::new();
    // Phi target name → assigned value exprs.
    let mut assigns: BTreeMap<String, Vec<Expr>> = BTreeMap::new();
    let mut collect_phi_leaf = |l: &Leaf| match l {
        Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
            phi_ids.insert(name.clone(), *value_id);
        }
        Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
            assigns
                .entry(target.clone())
                .or_default()
                .push(value.clone());
        }
        _ => {}
    };
    walk_leaves(nodes, &mut collect_phi_leaf);
    for seq in extra_live_seqs {
        walk_leaves(seq, &mut collect_phi_leaf);
    }
    let mut aliases: BTreeSet<ValueId> = [genobj].into_iter().collect();
    loop {
        let mut grew = false;
        for (name, vid) in &phi_ids {
            if aliases.contains(vid) {
                continue;
            }
            let Some(vals) = assigns.get(name) else {
                continue; // assign-less phi: dead bookkeeping, not an alias
            };
            let mut has_real_source = false;
            let ok = vals.iter().all(|v| match temp_value(v) {
                Some(src) if src == *vid => true, // self-assign: neutral
                Some(src) if aliases.contains(&src) => {
                    has_real_source = true;
                    true
                }
                _ => false,
            });
            if ok && has_real_source {
                aliases.insert(*vid);
                grew = true;
            }
        }
        if !grew {
            return aliases;
        }
    }
}

/// N70: the temps thrown at each loop's structural continuation (the
/// first significant statement after the loop, descending through
/// finally-style try wrappers). Used to verify the break-routed
/// mode==THROW dispatch of the for-await driver shape: the folded
/// `await`'s implicit rejection throw is equivalent only when the
/// removed `break` routed to `throw <resume temp>`.
pub(in crate::folds) fn collect_loop_exit_throws(nodes: &[SNode]) -> BTreeSet<ValueId> {
    enum FsTask<'a> {
        Slice(&'a [SNode]),
        StopIfNone,
    }
    fn first_significant_stmt(nodes: &[SNode]) -> Option<&Stmt> {
        let mut stack = vec![FsTask::Slice(nodes)];
        while let Some(task) = stack.pop() {
            match task {
                FsTask::StopIfNone => return None,
                FsTask::Slice(slice) => {
                    let Some((n, rest)) = slice.split_first() else {
                        continue;
                    };
                    match n {
                        SNode::Honest(_) => {
                            if !rest.is_empty() {
                                stack.push(FsTask::Slice(rest));
                            }
                        }
                        SNode::Stmts(run) => {
                            let sig = run.iter().find(|l| {
                                !matches!(
                                    l,
                                    Leaf::Raw(Stmt::PhiAssign { .. } | Stmt::PhiDecl { .. })
                                ) && !matches!(
                                    l,
                                    Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState"
                                )
                            });
                            match sig {
                                None => {
                                    if !rest.is_empty() {
                                        stack.push(FsTask::Slice(rest));
                                    }
                                }
                                Some(Leaf::Raw(s)) => return Some(s),
                                Some(_) => return None,
                            }
                        }
                        SNode::Try { body, .. } => {
                            if !rest.is_empty() {
                                stack.push(FsTask::Slice(rest));
                            }
                            stack.push(FsTask::Slice(body));
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            stack.push(FsTask::StopIfNone);
                            stack.push(FsTask::Slice(body));
                        }
                        _ => return None,
                    }
                }
            }
        }
        None
    }
    fn continuation_throw(stack: &[&[SNode]]) -> Option<ValueId> {
        for level in stack.iter().rev() {
            match first_significant_stmt(level) {
                Some(Stmt::Throw(e)) => return temp_value(e),
                Some(_) => return None,
                None => continue,
            }
        }
        None
    }
    enum VisitTask<'a> {
        Slice(&'a [SNode]),
        PopCont,
    }
    let mut out = BTreeSet::new();
    let mut cont_stack: Vec<&[SNode]> = Vec::new();
    let mut tasks = vec![VisitTask::Slice(nodes)];
    while let Some(task) = tasks.pop() {
        match task {
            VisitTask::PopCont => {
                cont_stack.pop();
            }
            VisitTask::Slice(slice) => {
                let Some((n, rest)) = slice.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    tasks.push(VisitTask::Slice(rest));
                }
                cont_stack.push(rest);
                tasks.push(VisitTask::PopCont);
                match n {
                    SNode::While { body, .. } | SNode::DoWhile { body, .. } => {
                        if let Some(t) = continuation_throw(&cont_stack) {
                            out.insert(t);
                        }
                        tasks.push(VisitTask::Slice(body));
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        tasks.push(VisitTask::Slice(otherwise));
                        tasks.push(VisitTask::Slice(then));
                    }
                    SNode::Block(body)
                    | SNode::Labeled { body, .. }
                    | SNode::ForOf { body, .. }
                    | SNode::ForIn { body, .. } => {
                        tasks.push(VisitTask::Slice(body));
                    }
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(f) = finally {
                            tasks.push(VisitTask::Slice(f));
                        }
                        for c in catches.iter().rev() {
                            tasks.push(VisitTask::Slice(&c.body));
                        }
                        tasks.push(VisitTask::Slice(body));
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases.iter().rev() {
                            tasks.push(VisitTask::Slice(&c.body));
                        }
                    }
                    SNode::Stmts(_)
                    | SNode::Break { .. }
                    | SNode::Continue { .. }
                    | SNode::Honest(_) => {}
                }
            }
        }
    }
    out
}

/// The entry-gate check: every occurrence of the funcObj temp (and of
/// each N70 phi alias of it) is a `GeneratorDriver` genobj operand or
/// a phi assign of the temp.
pub(in crate::folds) fn funcobj_uses_are_machinery(
    nodes: &[SNode],
    aliases: &BTreeSet<ValueId>,
) -> bool {
    fn expr_ok(root: &Expr, aliases: &BTreeSet<ValueId>) -> bool {
        let mut stack: Vec<(&Expr, bool)> = vec![(root, false)];
        while let Some((e, in_genobj_slot)) = stack.pop() {
            if let Some(v) = temp_value(e)
                && aliases.contains(&v)
            {
                if !in_genobj_slot {
                    return false;
                }
                continue;
            }
            match e {
                Expr::GeneratorDriver { genobj: g, .. } => stack.push((g, true)),
                _ => {
                    for c in expr_children(e) {
                        stack.push((c, false));
                    }
                }
            }
        }
        true
    }
    let mut ok = true;
    walk_leaves(nodes, &mut |l| {
        if !ok {
            return;
        }
        if let Leaf::Raw(Stmt::PhiAssign { value, .. }) = l {
            ok = !aliases.iter().any(|a| expr_uses_value(value, *a))
                || temp_value(value).is_some_and(|v| aliases.contains(&v));
            return;
        }
        for e in leaf_exprs(l) {
            if !expr_ok(e, aliases) {
                ok = false;
                return;
            }
        }
    });
    ok
}

/// Mode operand form at an async resume-mode dispatch site.
#[derive(Clone, Copy)]
pub(in crate::folds) enum AsyncMode {
    /// Mode inlined directly inside the dispatch condition.
    Inlined,
    /// `const m = GetResumeMode(g);`
    Raw(ValueId),
    /// `const cmp = GetResumeMode(g) == 1;` (split before `isfalse`/`jeqz` by `R2-C1`).
    EqThrow(ValueId),
    /// `const cmp = GetResumeMode(g) != 1;` (split before `isfalse`/`jeqz` by `R2-C1`).
    NeqThrow(ValueId),
}

/// One matched await site (immutable match; applied separately).
pub(in crate::folds) struct AsyncSite {
    /// `(node_idx, leaf_idx)` of the machinery leaves, pushed tail-first
    /// so per-node leaf indices are strictly descending.
    pub(in crate::folds) remove: Vec<(usize, usize)>,
    /// Offset of the dispatch node from `nodes[i]` (1 + the number of
    /// intervening phi-partition runs).
    pub(in crate::folds) dispatch_off: usize,
    /// Exclusive end index in `nodes` replaced when splicing `continuation`
    /// (`i + dispatch_off + 1` for inline throw/break arms, or `nodes.len()`
    /// when a diverging non-THROW arm leaves `throw <resume>;` as the sibling tail).
    pub(in crate::folds) dispatch_end: usize,
    /// The awaited value expression (moved into the folded `await`).
    pub(in crate::folds) awaited: Expr,
    /// The resume temp binding, when the `ResumeGenerator` result was
    /// a declared temp (always in practice: its uses live in sibling
    /// blocks, so Stage A never inlines it).
    pub(in crate::folds) resume: Option<(ValueId, String)>,
    /// The dispatch's continuation (the real control flow).
    pub(in crate::folds) continuation: Vec<SNode>,
    /// Declared `AwaitUncaught` temp consumed by this site (`1` use in `SuspendGenerator`).
    pub(in crate::folds) awaited_temp: Option<ValueId>,
    /// Declared mode/comparison temp consumed by this site and its local `If.cond` use count.
    pub(in crate::folds) mode_temp: Option<(ValueId, usize)>,
}

fn count_value_uses_in_expr(root: &Expr, vid: ValueId) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if temp_value(cur) == Some(vid) {
            count += 1;
        }
        stack.extend(expr_children(cur));
    }
    count
}

fn count_value_uses_in_leaf(leaf: &Leaf, vid: ValueId) -> usize {
    leaf_exprs(leaf)
        .into_iter()
        .map(|e| count_value_uses_in_expr(e, vid))
        .sum()
}

pub(in crate::folds) fn is_phi_or_gen_state(l: &Leaf) -> bool {
    matches!(
        l,
        Leaf::Raw(Stmt::PhiAssign { value, .. })
            if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
    ) || matches!(l, Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState")
}

/// The index of the previous non-phi-assign leaf before `cur`
/// (block-end phi materializations interleave with the machinery).
pub(in crate::folds) fn prev_non_phi(run: &[Leaf], cur: &mut usize) -> Option<usize> {
    while *cur > 0 {
        *cur -= 1;
        if !is_phi_or_gen_state(&run[*cur]) {
            return Some(*cur);
        }
    }
    None
}

/// Previous non-phi-assign leaf walking backwards across adjacent
/// `SNode::Stmts` runs (`R2-C1` splits protected blocks before
/// handler-live `Sta` writes, spreading the await site across adjacent
/// statement runs with block-end phi assigns in between).
pub(in crate::folds) fn prev_non_phi_multi<'a>(
    nodes: &'a [SNode],
    ni: &mut usize,
    li: &mut usize,
) -> Option<(usize, usize, &'a Leaf)> {
    loop {
        let SNode::Stmts(run) = nodes.get(*ni)? else {
            return None;
        };
        while *li > 0 {
            *li -= 1;
            if !is_phi_or_gen_state(&run[*li]) {
                return Some((*ni, *li, &run[*li]));
            }
        }
        if *ni == 0 || !matches!(nodes.get(*ni - 1), Some(SNode::Stmts(_))) {
            return None;
        }
        *ni -= 1;
        let SNode::Stmts(prev_run) = &nodes[*ni] else {
            unreachable!()
        };
        *li = prev_run.len();
    }
}

/// Match an await site ending in `nodes[i]` (`[decl a = AwaitUncaught(v),
/// SuspendGenerator-stmt(a), decl r = ResumeGenerator(g)?, decl m =
/// GetResumeMode(g)?]`, possibly split across adjacent `SNode::Stmts`
/// runs by `R2-C1`) + `nodes[i + dispatch_off]` (the `mode == THROW`
/// dispatch).
pub(in crate::folds) fn match_await_site(
    nodes: &[SNode],
    i: usize,
    cx: &mut AsyncMachineCx,
) -> Option<AsyncSite> {
    let SNode::Stmts(run_i) = &nodes[i] else {
        return None;
    };
    let mut remove: Vec<(usize, usize)> = Vec::new();
    let mut ni = i;
    let mut li = run_i.len();
    let mut spec_consts: BTreeSet<ValueId> = BTreeSet::new();
    // Optional mode decl (tail-most machinery decl).
    let mut mode = AsyncMode::Inlined;
    let mut save = (ni, li);
    if let Some((mni, mli, leaf)) = prev_non_phi_multi(nodes, &mut ni, &mut li) {
        let is_mode_drv = |e: &Expr| {
            matches!(
                e,
                Expr::GeneratorDriver {
                    resume: false,
                    genobj: mg,
                } if temp_value(mg).is_some_and(|v| cx.aliases.contains(&v))
            )
        };
        match leaf {
            Leaf::Raw(Stmt::Declare {
                value, value_id, ..
            }) if is_mode_drv(value) => {
                mode = AsyncMode::Raw(*value_id);
                remove.push((mni, mli));
            }
            Leaf::Raw(Stmt::Declare {
                value:
                    Expr::Compare {
                        op: op @ (CmpOp::Eq | CmpOp::StrictEq | CmpOp::NotEq | CmpOp::StrictNotEq),
                        left,
                        right,
                    },
                value_id,
                ..
            }) if cx.uses.get(value_id).copied().unwrap_or(0)
                <= cx.decls.get(value_id).copied().unwrap_or(1).max(1) =>
            {
                let bits = if is_mode_drv(left) {
                    resolve_num(right, &cx.const_env, &mut spec_consts)
                } else if is_mode_drv(right) {
                    resolve_num(left, &cx.const_env, &mut spec_consts)
                } else {
                    None
                };
                if bits.is_some_and(|b| f64::from_bits(b) == 1.0) {
                    mode = if matches!(op, CmpOp::Eq | CmpOp::StrictEq) {
                        AsyncMode::EqThrow(*value_id)
                    } else {
                        AsyncMode::NeqThrow(*value_id)
                    };
                    remove.push((mni, mli));
                } else {
                    spec_consts.clear();
                    (ni, li) = save;
                }
            }
            _ => (ni, li) = save,
        }
    }
    // Optional resume decl.
    let mut resume: Option<(ValueId, String)> = None;
    save = (ni, li);
    if let Some((rni, rli, leaf)) = prev_non_phi_multi(nodes, &mut ni, &mut li) {
        match leaf {
            Leaf::Raw(Stmt::Declare {
                name,
                value:
                    Expr::GeneratorDriver {
                        resume: true,
                        genobj: rg,
                    },
                value_id,
                ..
            }) if temp_value(rg).is_some_and(|v| cx.aliases.contains(&v)) => {
                resume = Some((*value_id, name.clone()));
                remove.push((rni, rli));
            }
            _ => (ni, li) = save,
        }
    }
    // Required: the suspend stmt (`SuspendGenerator` — recovered as a
    // `Yield` expression; in an async body that is never a source
    // yield).
    let (sni, sli, sleaf) = prev_non_phi_multi(nodes, &mut ni, &mut li)?;
    let Leaf::Raw(Stmt::Expr(Expr::Yield { value })) = sleaf else {
        return None;
    };
    let awaited: Expr;
    let mut awaited_temp: Option<ValueId> = None;
    match value.as_ref() {
        // Declared form: `const a = await v;` then the suspend of `a`.
        // Under Stage-B tail duplication across `K` arms, `a` has `decls[a] == K`,
        // `uses[a] == K`, and `suspend_uses[a] == K` (every use of `a` is its arm's
        // `SuspendGenerator(a)`).
        Expr::Temp { value: at, .. } => {
            let u = cx.uses.get(at).copied().unwrap_or(0);
            let d = cx.decls.get(at).copied().unwrap_or(0);
            let su = cx.suspend_uses.get(at).copied().unwrap_or(0);
            let ok = if d == 0 { u == 1 } else { u == d && su == d };
            if !ok {
                return None;
            }
            let (ani, ali, aleaf) = prev_non_phi_multi(nodes, &mut ni, &mut li)?;
            let Leaf::Raw(Stmt::Declare {
                value:
                    Expr::Await {
                        value: x,
                        uncaught: true,
                    },
                value_id,
                ..
            }) = aleaf
            else {
                return None;
            };
            if value_id != at {
                return None;
            }
            awaited = (**x).clone();
            awaited_temp = Some(*at);
            remove.push((sni, sli));
            remove.push((ani, ali));
        }
        // Inlined form: the suspend carries the `await` directly.
        Expr::Await {
            value: x,
            uncaught: true,
        } => {
            awaited = (**x).clone();
            remove.push((sni, sli));
        }
        _ => return None,
    }
    // The dispatch follows, separated from the machinery run by any
    // number of phi-partition / empty runs.
    let mut dispatch_off = 1;
    while match nodes.get(i + dispatch_off) {
        Some(SNode::Honest(_)) => true,
        Some(SNode::Stmts(run)) => run.iter().all(is_phi_or_gen_state),
        _ => false,
    } {
        dispatch_off += 1;
    }
    let dispatch_idx = i + dispatch_off;
    let dispatch_node = nodes.get(dispatch_idx)?;
    let sibling_tail = nodes.get(dispatch_idx + 1..).unwrap_or(&[]);
    let (continuation, consumes_sibling_tail) = match_async_dispatch_mode_with_tail(
        dispatch_node,
        sibling_tail,
        mode,
        resume.as_ref().map(|(r, _)| *r),
        cx,
        &mut spec_consts,
    )?;
    let dispatch_end = if consumes_sibling_tail {
        nodes.len()
    } else {
        dispatch_idx + 1
    };
    let min_ni = remove.iter().map(|&(rni, _)| rni).min().unwrap_or(i);
    let is_removed_leaf =
        |qni: usize, qli: usize| remove.iter().any(|&(rni, rli)| rni == qni && rli == qli);
    let surviving_site_uses_temp = |vid: ValueId| -> bool {
        for (off, node) in nodes[min_ni..dispatch_idx].iter().enumerate() {
            let qni = min_ni + off;
            if let SNode::Stmts(run) = node {
                for (qli, leaf) in run.iter().enumerate() {
                    if !is_removed_leaf(qni, qli) && count_value_uses_in_leaf(leaf, vid) > 0 {
                        return true;
                    }
                }
            } else if nodes_use_temp(std::slice::from_ref(node), vid) {
                return true;
            }
        }
        false
    };
    if let Some(at) = awaited_temp {
        // Per-site `O(1)` local + global parity check (#147): `total_u == total_d`
        // (with multi-decl `total_d > 1` guarded by post-pass `lopsided` rollback)
        // plus `count_value_uses_in_leaf(sleaf, at) == 1` guarantees `0` uses of `at`
        // outside the folded suspend statements without rescanning `continuation` or
        // `nodes[dispatch_end..]`.
        let total_u = cx.uses.get(&at).copied().unwrap_or(0);
        let total_d = cx.decls.get(&at).copied().unwrap_or(0).max(1);
        if total_u != total_d
            || count_value_uses_in_leaf(sleaf, at) != 1
            || expr_uses_value(&awaited, at)
            || surviving_site_uses_temp(at)
        {
            return None;
        }
    }
    let mut mode_temp: Option<(ValueId, usize)> = None;
    if let AsyncMode::Raw(cid) | AsyncMode::EqThrow(cid) | AsyncMode::NeqThrow(cid) = mode {
        let SNode::If { cond, .. } = dispatch_node else {
            return None;
        };
        let total_u = cx.uses.get(&cid).copied().unwrap_or(0);
        let total_d = cx.decls.get(&cid).copied().unwrap_or(0).max(1);
        let cond_uses = count_value_uses_in_expr(cond, cid);
        // Per-site `O(|cond|)` check (#147): `cond_uses == 1` and
        // `total_u == total_d` prove `0` uses of `cid` outside the folded
        // dispatch condition(s) without `O(N^2)` subtree rescanning.
        if cond_uses != 1
            || total_u != total_d
            || expr_uses_value(&awaited, cid)
            || surviving_site_uses_temp(cid)
        {
            return None;
        }
        mode_temp = Some((cid, cond_uses));
    }
    cx.consumed_consts.extend(spec_consts);
    Some(AsyncSite {
        remove,
        dispatch_off,
        dispatch_end,
        awaited,
        resume,
        continuation,
        awaited_temp,
        mode_temp,
    })
}

/// Match the async resume-mode dispatch (`HandleCompletion`, ASYNC
/// builder kind): a single `mode == THROW(1)` test (either polarity,
/// either operand order, the immediate inline or via a pure const
/// temp, the mode operand a `Temp` of the matched mode decl or an
/// inlined `GetResumeMode`) whose THROW arm is exactly
/// `throw <resume>;`; the other arm is the continuation.
#[cfg(test)]
pub(in crate::folds) fn match_async_dispatch(
    n: &SNode,
    mode: Option<ValueId>,
    resume: Option<ValueId>,
    cx: &mut AsyncMachineCx,
) -> Option<Vec<SNode>> {
    let amode = mode.map_or(AsyncMode::Inlined, AsyncMode::Raw);
    let mut spec_consts = BTreeSet::new();
    let (cont, _) =
        match_async_dispatch_mode_with_tail(n, &[], amode, resume, cx, &mut spec_consts)?;
    cx.consumed_consts.extend(spec_consts);
    Some(cont)
}

fn arm_has_no_significant_stmts(arm: &[SNode]) -> bool {
    arm.iter().all(|n| match n {
        SNode::Honest(_) => true,
        SNode::Stmts(run) => run.iter().all(is_phi_or_gen_state),
        _ => false,
    })
}

#[derive(Clone, Default)]
pub(in crate::folds) struct AbruptFlow {
    pub(in crate::folds) falls_through: bool,
    pub(in crate::folds) has_unlabeled_break: bool,
    pub(in crate::folds) labeled_breaks: BTreeSet<String>,
    pub(in crate::folds) has_uncaught_throw: bool,
}

fn merge_labeled_breaks(dst: &mut BTreeSet<String>, mut src: BTreeSet<String>) {
    if dst.len() < src.len() {
        std::mem::swap(dst, &mut src);
    }
    for lbl in src {
        dst.insert(lbl);
    }
}

/// Single-pass `O(N log² N)` bottom-up iterative abrupt/throw flow summary over `nodes`
/// (conservative small-to-large `BTreeSet` merge bound), avoiding nested subtree re-scans
/// on `Labeled` / `While` chains (#147).
pub(in crate::folds) fn compute_abrupt_flow(nodes: &[SNode]) -> AbruptFlow {
    enum Step<'a> {
        Seq {
            slice: &'a [SNode],
            idx: usize,
            acc: Option<AbruptFlow>,
        },
        Node(&'a SNode),
        FinishIf,
        FinishLabeled(&'a str),
        FinishInfiniteWhile(Option<&'a str>),
        FinishCondLoop(Option<&'a str>),
        FinishSwitch(usize),
        FinishTry {
            catch_count: usize,
            has_catch_all: bool,
            has_finally: bool,
        },
    }

    let mut steps = vec![Step::Seq {
        slice: nodes,
        idx: 0,
        acc: None,
    }];
    let mut vals: Vec<AbruptFlow> = Vec::new();

    while let Some(step) = steps.pop() {
        match step {
            Step::Seq {
                slice,
                mut idx,
                mut acc,
            } => {
                if let Some(mut prev) = acc.take() {
                    let child = vals.pop().unwrap_or(AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    });
                    prev.falls_through = child.falls_through;
                    prev.has_unlabeled_break |= child.has_unlabeled_break;
                    merge_labeled_breaks(&mut prev.labeled_breaks, child.labeled_breaks);
                    prev.has_uncaught_throw |= child.has_uncaught_throw;
                    if !prev.falls_through {
                        vals.push(prev);
                        continue;
                    }
                    idx += 1;
                    if idx >= slice.len() {
                        vals.push(prev);
                        continue;
                    }
                    steps.push(Step::Seq {
                        slice,
                        idx,
                        acc: Some(prev),
                    });
                    steps.push(Step::Node(&slice[idx]));
                    continue;
                }
                if idx >= slice.len() {
                    vals.push(AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    });
                    continue;
                }
                steps.push(Step::Seq {
                    slice,
                    idx,
                    acc: Some(AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    }),
                });
                steps.push(Step::Node(&slice[idx]));
            }
            Step::Node(node) => match node {
                SNode::Stmts(run) => {
                    let mut flow = AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    };
                    for l in run {
                        match l {
                            Leaf::Raw(Stmt::Throw(_)) => {
                                flow.falls_through = false;
                                flow.has_uncaught_throw = true;
                                break;
                            }
                            Leaf::Raw(Stmt::Return(_) | Stmt::Unreachable) => {
                                flow.falls_through = false;
                                break;
                            }
                            _ => {}
                        }
                    }
                    vals.push(flow);
                }
                SNode::Break { label: None } => vals.push(AbruptFlow {
                    falls_through: false,
                    has_unlabeled_break: true,
                    ..AbruptFlow::default()
                }),
                SNode::Break { label: Some(l) } => {
                    let mut labeled_breaks = BTreeSet::new();
                    labeled_breaks.insert(l.clone());
                    vals.push(AbruptFlow {
                        falls_through: false,
                        has_unlabeled_break: false,
                        labeled_breaks,
                        has_uncaught_throw: false,
                    });
                }
                SNode::Continue { .. } => vals.push(AbruptFlow {
                    falls_through: false,
                    ..AbruptFlow::default()
                }),
                SNode::Honest(_) => vals.push(AbruptFlow {
                    falls_through: true,
                    ..AbruptFlow::default()
                }),
                SNode::Block(body) => steps.push(Step::Seq {
                    slice: body,
                    idx: 0,
                    acc: None,
                }),
                SNode::If {
                    then, otherwise, ..
                } => {
                    steps.push(Step::FinishIf);
                    steps.push(Step::Seq {
                        slice: otherwise,
                        idx: 0,
                        acc: None,
                    });
                    steps.push(Step::Seq {
                        slice: then,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::Labeled { label, body } => {
                    steps.push(Step::FinishLabeled(label.as_str()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::While {
                    label,
                    cond: None,
                    body,
                } => {
                    steps.push(Step::FinishInfiniteWhile(label.as_deref()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::While {
                    label,
                    cond: Some(_),
                    body,
                }
                | SNode::DoWhile { label, body, .. } => {
                    steps.push(Step::FinishCondLoop(label.as_deref()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => {
                    steps.push(Step::FinishCondLoop(None));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::Switch { cases, .. } => {
                    steps.push(Step::FinishSwitch(cases.len()));
                    for c in cases.iter().rev() {
                        steps.push(Step::Seq {
                            slice: &c.body,
                            idx: 0,
                            acc: None,
                        });
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let has_catch_all = catches.iter().any(|c| c.type_classes.is_empty());
                    steps.push(Step::FinishTry {
                        catch_count: catches.len(),
                        has_catch_all,
                        has_finally: finally.is_some(),
                    });
                    if let Some(f) = finally {
                        steps.push(Step::Seq {
                            slice: f,
                            idx: 0,
                            acc: None,
                        });
                    }
                    for c in catches.iter().rev() {
                        steps.push(Step::Seq {
                            slice: &c.body,
                            idx: 0,
                            acc: None,
                        });
                    }
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
            },
            Step::FinishIf => {
                let o = vals.pop().unwrap_or_default();
                let mut t = vals.pop().unwrap_or_default();
                t.falls_through |= o.falls_through;
                t.has_unlabeled_break |= o.has_unlabeled_break;
                merge_labeled_breaks(&mut t.labeled_breaks, o.labeled_breaks);
                t.has_uncaught_throw |= o.has_uncaught_throw;
                vals.push(t);
            }
            Step::FinishLabeled(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                let broke_self = b.labeled_breaks.remove(lbl);
                b.falls_through |= broke_self;
                vals.push(b);
            }
            Step::FinishInfiniteWhile(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                let broke_unlabeled = b.has_unlabeled_break;
                b.has_unlabeled_break = false;
                let broke_self = lbl.is_some_and(|l| b.labeled_breaks.remove(l));
                b.falls_through = broke_unlabeled || broke_self;
                vals.push(b);
            }
            Step::FinishCondLoop(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                b.has_unlabeled_break = false;
                if let Some(l) = lbl {
                    b.labeled_breaks.remove(l);
                }
                b.falls_through = true;
                vals.push(b);
            }
            Step::FinishSwitch(case_count) => {
                let mut out = AbruptFlow {
                    falls_through: true,
                    ..AbruptFlow::default()
                };
                for _ in 0..case_count {
                    let c = vals.pop().unwrap_or_default();
                    merge_labeled_breaks(&mut out.labeled_breaks, c.labeled_breaks);
                    out.has_uncaught_throw |= c.has_uncaught_throw;
                }
                vals.push(out);
            }
            Step::FinishTry {
                catch_count,
                has_catch_all,
                has_finally,
            } => {
                let fin_flow = has_finally.then(|| vals.pop().unwrap_or_default());
                let mut catches_fall_through = false;
                let mut catches_unlabeled_break = false;
                let mut catches_labeled_breaks = BTreeSet::new();
                let mut catches_throw = false;
                for _ in 0..catch_count {
                    let c = vals.pop().unwrap_or_default();
                    catches_fall_through |= c.falls_through;
                    catches_unlabeled_break |= c.has_unlabeled_break;
                    merge_labeled_breaks(&mut catches_labeled_breaks, c.labeled_breaks);
                    catches_throw |= c.has_uncaught_throw;
                }
                let mut b = vals.pop().unwrap_or_default();
                let try_catch_falls = b.falls_through || catches_fall_through;
                let mut has_uncaught_throw =
                    (!has_catch_all && b.has_uncaught_throw) || catches_throw;
                let mut has_unlabeled_break = b.has_unlabeled_break || catches_unlabeled_break;
                merge_labeled_breaks(&mut b.labeled_breaks, catches_labeled_breaks);

                let falls_through = if let Some(ff) = fin_flow {
                    has_uncaught_throw |= ff.has_uncaught_throw;
                    if !ff.falls_through {
                        has_unlabeled_break = ff.has_unlabeled_break;
                        b.labeled_breaks = ff.labeled_breaks;
                        false
                    } else {
                        has_unlabeled_break |= ff.has_unlabeled_break;
                        merge_labeled_breaks(&mut b.labeled_breaks, ff.labeled_breaks);
                        try_catch_falls
                    }
                } else {
                    try_catch_falls
                };
                vals.push(AbruptFlow {
                    falls_through,
                    has_unlabeled_break,
                    labeled_breaks: b.labeled_breaks,
                    has_uncaught_throw,
                });
            }
        }
    }
    vals.pop().unwrap_or(AbruptFlow {
        falls_through: true,
        ..AbruptFlow::default()
    })
}

/// Iteratively test whether every execution path through `nodes` terminates
/// abruptly (`return`, `throw`, `break`, `continue`, or `unreachable`) without
/// falling through to the following sibling statement.
pub(crate) fn seq_ends_abruptly(nodes: &[SNode]) -> bool {
    !compute_abrupt_flow(nodes).falls_through
}

/// Precompute `seq_ends_abruptly(slice)` for every non-empty sequence slice in
/// `root` (keyed by `(slice.as_ptr() as usize, slice.len())`) alongside the set
/// of individual `SNode` pointers (`node as *const SNode as usize`) that never
/// fall through, in one bottom-up iterative post-order pass (`O(N log² N)`
/// conservative small-to-large `BTreeSet` merge bound, zero recursion).
pub(crate) fn precompute_abrupt_seqs(
    root: &[SNode],
) -> (BTreeMap<(usize, usize), bool>, BTreeSet<usize>) {
    enum Step<'a> {
        Seq {
            slice: &'a [SNode],
            idx: usize,
            acc: Option<(AbruptFlow, bool)>,
        },
        Node(&'a SNode),
        FinishIf,
        FinishLabeled(&'a str),
        FinishInfiniteWhile(Option<&'a str>),
        FinishCondLoop(Option<&'a str>),
        FinishSwitch(usize),
        FinishTry {
            catch_count: usize,
            has_catch_all: bool,
            has_finally: bool,
        },
    }

    let mut out = BTreeMap::new();
    let mut abrupt_nodes = BTreeSet::new();
    let mut steps = vec![Step::Seq {
        slice: root,
        idx: 0,
        acc: None,
    }];
    let mut vals: Vec<AbruptFlow> = Vec::new();

    while let Some(step) = steps.pop() {
        match step {
            Step::Seq {
                slice,
                mut idx,
                mut acc,
            } => {
                if let Some((mut prev, mut frozen)) = acc.take() {
                    let child = vals.pop().unwrap_or(AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    });
                    if !child.falls_through {
                        abrupt_nodes.insert(&slice[idx] as *const SNode as usize);
                    }
                    if !frozen {
                        prev.falls_through = child.falls_through;
                        prev.has_unlabeled_break |= child.has_unlabeled_break;
                        merge_labeled_breaks(&mut prev.labeled_breaks, child.labeled_breaks);
                        prev.has_uncaught_throw |= child.has_uncaught_throw;
                        if !prev.falls_through {
                            frozen = true;
                        }
                    }
                    idx += 1;
                    if idx >= slice.len() {
                        if !slice.is_empty() {
                            out.insert((slice.as_ptr() as usize, slice.len()), !prev.falls_through);
                        }
                        vals.push(prev);
                        continue;
                    }
                    steps.push(Step::Seq {
                        slice,
                        idx,
                        acc: Some((prev, frozen)),
                    });
                    steps.push(Step::Node(&slice[idx]));
                    continue;
                }
                if idx >= slice.len() {
                    vals.push(AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    });
                    continue;
                }
                steps.push(Step::Seq {
                    slice,
                    idx,
                    acc: Some((
                        AbruptFlow {
                            falls_through: true,
                            ..AbruptFlow::default()
                        },
                        false,
                    )),
                });
                steps.push(Step::Node(&slice[idx]));
            }
            Step::Node(node) => match node {
                SNode::Stmts(run) => {
                    let mut flow = AbruptFlow {
                        falls_through: true,
                        ..AbruptFlow::default()
                    };
                    for l in run {
                        match l {
                            Leaf::Raw(Stmt::Throw(_)) => {
                                flow.falls_through = false;
                                flow.has_uncaught_throw = true;
                                break;
                            }
                            Leaf::Raw(Stmt::Return(_) | Stmt::Unreachable) => {
                                flow.falls_through = false;
                                break;
                            }
                            _ => {}
                        }
                    }
                    vals.push(flow);
                }
                SNode::Break { label: None } => vals.push(AbruptFlow {
                    falls_through: false,
                    has_unlabeled_break: true,
                    ..AbruptFlow::default()
                }),
                SNode::Break { label: Some(l) } => {
                    let mut labeled_breaks = BTreeSet::new();
                    labeled_breaks.insert(l.clone());
                    vals.push(AbruptFlow {
                        falls_through: false,
                        has_unlabeled_break: false,
                        labeled_breaks,
                        has_uncaught_throw: false,
                    });
                }
                SNode::Continue { .. } => vals.push(AbruptFlow {
                    falls_through: false,
                    ..AbruptFlow::default()
                }),
                SNode::Honest(_) => vals.push(AbruptFlow {
                    falls_through: true,
                    ..AbruptFlow::default()
                }),
                SNode::Block(body) => steps.push(Step::Seq {
                    slice: body,
                    idx: 0,
                    acc: None,
                }),
                SNode::If {
                    then, otherwise, ..
                } => {
                    steps.push(Step::FinishIf);
                    steps.push(Step::Seq {
                        slice: otherwise,
                        idx: 0,
                        acc: None,
                    });
                    steps.push(Step::Seq {
                        slice: then,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::Labeled { label, body } => {
                    steps.push(Step::FinishLabeled(label.as_str()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::While {
                    label,
                    cond: None,
                    body,
                } => {
                    steps.push(Step::FinishInfiniteWhile(label.as_deref()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::While {
                    label,
                    cond: Some(_),
                    body,
                }
                | SNode::DoWhile { label, body, .. } => {
                    steps.push(Step::FinishCondLoop(label.as_deref()));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => {
                    steps.push(Step::FinishCondLoop(None));
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
                SNode::Switch { cases, .. } => {
                    steps.push(Step::FinishSwitch(cases.len()));
                    for c in cases.iter().rev() {
                        steps.push(Step::Seq {
                            slice: &c.body,
                            idx: 0,
                            acc: None,
                        });
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let has_catch_all = catches.iter().any(|c| c.type_classes.is_empty());
                    steps.push(Step::FinishTry {
                        catch_count: catches.len(),
                        has_catch_all,
                        has_finally: finally.is_some(),
                    });
                    if let Some(f) = finally {
                        steps.push(Step::Seq {
                            slice: f,
                            idx: 0,
                            acc: None,
                        });
                    }
                    for c in catches.iter().rev() {
                        steps.push(Step::Seq {
                            slice: &c.body,
                            idx: 0,
                            acc: None,
                        });
                    }
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                        acc: None,
                    });
                }
            },
            Step::FinishIf => {
                let o = vals.pop().unwrap_or_default();
                let mut t = vals.pop().unwrap_or_default();
                t.falls_through |= o.falls_through;
                t.has_unlabeled_break |= o.has_unlabeled_break;
                merge_labeled_breaks(&mut t.labeled_breaks, o.labeled_breaks);
                t.has_uncaught_throw |= o.has_uncaught_throw;
                vals.push(t);
            }
            Step::FinishLabeled(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                let broke_self = b.labeled_breaks.remove(lbl);
                b.falls_through |= broke_self;
                vals.push(b);
            }
            Step::FinishInfiniteWhile(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                let broke_unlabeled = b.has_unlabeled_break;
                b.has_unlabeled_break = false;
                let broke_self = lbl.is_some_and(|l| b.labeled_breaks.remove(l));
                b.falls_through = broke_unlabeled || broke_self;
                vals.push(b);
            }
            Step::FinishCondLoop(lbl) => {
                let mut b = vals.pop().unwrap_or_default();
                b.has_unlabeled_break = false;
                if let Some(l) = lbl {
                    b.labeled_breaks.remove(l);
                }
                b.falls_through = true;
                vals.push(b);
            }
            Step::FinishSwitch(case_count) => {
                let mut sw = AbruptFlow {
                    falls_through: true,
                    ..AbruptFlow::default()
                };
                for _ in 0..case_count {
                    let c = vals.pop().unwrap_or_default();
                    merge_labeled_breaks(&mut sw.labeled_breaks, c.labeled_breaks);
                    sw.has_uncaught_throw |= c.has_uncaught_throw;
                }
                vals.push(sw);
            }
            Step::FinishTry {
                catch_count,
                has_catch_all,
                has_finally,
            } => {
                let fin_flow = has_finally.then(|| vals.pop().unwrap_or_default());
                let mut catches_fall_through = false;
                let mut catches_unlabeled_break = false;
                let mut catches_labeled_breaks = BTreeSet::new();
                let mut catches_throw = false;
                for _ in 0..catch_count {
                    let c = vals.pop().unwrap_or_default();
                    catches_fall_through |= c.falls_through;
                    catches_unlabeled_break |= c.has_unlabeled_break;
                    merge_labeled_breaks(&mut catches_labeled_breaks, c.labeled_breaks);
                    catches_throw |= c.has_uncaught_throw;
                }
                let mut b = vals.pop().unwrap_or_default();
                let try_catch_falls = b.falls_through || catches_fall_through;
                let mut has_uncaught_throw =
                    (!has_catch_all && b.has_uncaught_throw) || catches_throw;
                let mut has_unlabeled_break = b.has_unlabeled_break || catches_unlabeled_break;
                merge_labeled_breaks(&mut b.labeled_breaks, catches_labeled_breaks);

                let falls_through = if let Some(ff) = fin_flow {
                    has_uncaught_throw |= ff.has_uncaught_throw;
                    if !ff.falls_through {
                        has_unlabeled_break = ff.has_unlabeled_break;
                        b.labeled_breaks = ff.labeled_breaks;
                        false
                    } else {
                        has_unlabeled_break |= ff.has_unlabeled_break;
                        merge_labeled_breaks(&mut b.labeled_breaks, ff.labeled_breaks);
                        try_catch_falls
                    }
                } else {
                    try_catch_falls
                };
                vals.push(AbruptFlow {
                    falls_through,
                    has_unlabeled_break,
                    labeled_breaks: b.labeled_breaks,
                    has_uncaught_throw,
                });
            }
        }
    }
    (out, abrupt_nodes)
}

/// Iteratively test whether every execution path through `nodes` terminates
/// abruptly via `return`, `break`, `continue`, or `unreachable` with **zero**
/// uncaught `Stmt::Throw` statements anywhere in `nodes` (#147).
pub(in crate::folds) fn seq_ends_abruptly_without_throw(nodes: &[SNode]) -> bool {
    let flow = compute_abrupt_flow(nodes);
    !flow.falls_through && !flow.has_uncaught_throw
}

pub(in crate::folds) fn match_async_dispatch_mode_with_tail(
    n: &SNode,
    sibling_tail: &[SNode],
    mode: AsyncMode,
    resume: Option<ValueId>,
    cx: &AsyncMachineCx,
    spec_consts: &mut BTreeSet<ValueId>,
) -> Option<(Vec<SNode>, bool)> {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = n
    else {
        return None;
    };
    let mut positive = true;
    let mut e = cond;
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
            } => {
                e = operand;
            }
            _ => break,
        }
    }
    let genobj = &cx.aliases;
    match mode {
        AsyncMode::EqThrow(cid) => {
            if temp_value(e) != Some(cid) {
                return None;
            }
        }
        AsyncMode::NeqThrow(cid) => {
            if temp_value(e) != Some(cid) {
                return None;
            }
            positive = !positive;
        }
        AsyncMode::Raw(_) | AsyncMode::Inlined => {
            let Expr::Compare {
                op: op @ (CmpOp::Eq | CmpOp::StrictEq | CmpOp::NotEq | CmpOp::StrictNotEq),
                left,
                right,
            } = e
            else {
                return None;
            };
            if matches!(op, CmpOp::NotEq | CmpOp::StrictNotEq) {
                positive = !positive;
            }
            let is_mode = |e: &Expr| match mode {
                AsyncMode::Raw(md) => temp_value(e) == Some(md),
                AsyncMode::Inlined => matches!(
                    e,
                    Expr::GeneratorDriver {
                        resume: false,
                        genobj: mg,
                    } if temp_value(mg).is_some_and(|v| genobj.contains(&v))
                ),
                AsyncMode::EqThrow(_) | AsyncMode::NeqThrow(_) => false,
            };
            let bits = if is_mode(left) {
                resolve_num(right, &cx.const_env, spec_consts)
            } else if is_mode(right) {
                resolve_num(left, &cx.const_env, spec_consts)
            } else {
                None
            }?;
            // The ASYNC `HandleCompletion` tests THROW(1) only.
            if f64::from_bits(bits) != 1.0 {
                return None;
            }
        }
    }
    let (throw_arm, cont) = if positive {
        (then, otherwise)
    } else {
        (otherwise, then)
    };
    if check_async_throw_arm(throw_arm, resume, genobj).is_some() {
        return Some((cont.clone(), false));
    }
    // N70: the loop-exit routing (break arm) — the continuation arm is
    // spliced in place exactly as for the inline-throw shape. The exit
    // throw the `break` routed to stays in place (dead post-fold: the
    // loop's remaining exits are terminal).
    if check_async_break_arm(throw_arm, resume, cx).is_some() {
        return Some((cont.clone(), false));
    }
    // OHOS 5.1–7.0 es2abc abrupt-`then` sibling-throw shape:
    // `if (GetResumeMode(g) != 1.0) { <abrupt cont> } throw <resume>;`
    if !sibling_tail.is_empty()
        && arm_has_no_significant_stmts(throw_arm)
        && seq_ends_abruptly(cont)
        && (check_async_throw_arm(sibling_tail, resume, genobj).is_some()
            || check_async_break_arm(sibling_tail, resume, cx).is_some())
    {
        return Some((cont.clone(), true));
    }
    None
}

/// The THROW arm: exactly `throw <resume>;` (+ the dead `Unreachable`,
/// any dead loop-bookkeeping `break`s, and any phi-partition runs — the
/// es2abc try-region bookkeeping assigns, which the parent block's own
/// assigns replicate for the folded await's throw), where `<resume>` is
/// the matched resume temp — or the inlined `ResumeGenerator` when the
/// result was never declared.
pub(in crate::folds) fn check_async_throw_arm(
    arm: &[SNode],
    resume: Option<ValueId>,
    genobj: &BTreeSet<ValueId>,
) -> Option<()> {
    let mut found = false;
    for n in arm {
        match n {
            // Phi partitions are block-end bookkeeping — skip.
            SNode::Stmts(run) if run.iter().all(is_phi_or_gen_state) => {}
            SNode::Stmts(run) => {
                if found {
                    return None;
                }
                // (A mixed run with interleaved phi assigns is fine
                // too.)
                let significant: Vec<&Leaf> =
                    run.iter().filter(|l| !is_phi_or_gen_state(l)).collect();
                match significant.as_slice() {
                    [Leaf::Raw(Stmt::Throw(value))]
                    | [Leaf::Raw(Stmt::Throw(value)), Leaf::Raw(Stmt::Unreachable)] => {
                        let ok = match resume {
                            Some(r) => temp_value(value) == Some(r),
                            None => matches!(
                                value,
                                Expr::GeneratorDriver {
                                    resume: true,
                                    genobj: rg,
                                } if temp_value(rg).is_some_and(|v| genobj.contains(&v))
                            ),
                        };
                        if !ok {
                            return None;
                        }
                        found = true;
                    }
                    _ => return None,
                }
            }
            // Dead loop-bookkeeping breaks and try-boundary notes after/around the throw.
            SNode::Break { .. } | SNode::Honest(_) => {}
            _ => return None,
        }
    }
    found.then_some(())
}

/// N70: the loop-internal dispatch's THROW arm when the structurer
/// routes the throw out of the loop — exactly one unlabeled `break`
/// (+ phi partitions). Sound only when the loop's continuation is
/// verified to be `throw <resume temp>` (the pre-pass
/// [`collect_loop_exit_throws`]): the folded `await`'s implicit
/// rejection throw then replaces the routing.
pub(in crate::folds) fn check_async_break_arm(
    arm: &[SNode],
    resume: Option<ValueId>,
    cx: &AsyncMachineCx,
) -> Option<()> {
    let r = resume?;
    if !cx.exit_throws.contains(&r) {
        return None;
    }
    let mut found = false;
    for n in arm {
        match n {
            SNode::Stmts(run) if run.iter().all(is_phi_or_gen_state) => {}
            SNode::Honest(_) => {}
            SNode::Break { label: None } if !found => found = true,
            _ => return None,
        }
    }
    found.then_some(())
}

/// The rewrite pass: children first (inner sites fold before the
/// outer sites whose continuations contain them), then the scan.
fn async_machine_seq_tracked(
    nodes: &mut Vec<SNode>,
    cx: &mut AsyncMachineCx,
    stats: &mut FoldStats,
    forbidden_temps: &BTreeSet<ValueId>,
    matched_uses: &mut BTreeMap<ValueId, usize>,
    matched_decls: &mut BTreeMap<ValueId, usize>,
) {
    fold_snode_vecs_postorder(nodes, |seq| {
        let mut i = 0;
        while i + 1 < seq.len() {
            let site = match_await_site(seq, i, cx);
            match site {
                Some(site)
                    if site
                        .awaited_temp
                        .is_none_or(|at| !forbidden_temps.contains(&at))
                        && site
                            .mode_temp
                            .is_none_or(|(cid, _)| !forbidden_temps.contains(&cid)) =>
                {
                    let Some(&(insert_ni, insert_li)) = site.remove.last() else {
                        i += 1;
                        continue;
                    };
                    if let Some(at) = site.awaited_temp {
                        *matched_decls.entry(at).or_insert(0) += 1;
                        *matched_uses.entry(at).or_insert(0) += 1;
                    }
                    if let Some((cid, c_uses)) = site.mode_temp {
                        *matched_decls.entry(cid).or_insert(0) += 1;
                        *matched_uses.entry(cid).or_insert(0) += c_uses;
                    }
                    for &(rni, rli) in &site.remove {
                        let SNode::Stmts(run) = &mut seq[rni] else {
                            continue;
                        };
                        run.remove(rli);
                    }
                    let aw = Expr::Await {
                        value: Box::new(site.awaited),
                        uncaught: true,
                    };
                    if let SNode::Stmts(run) = &mut seq[insert_ni] {
                        let insert_at = insert_li.min(run.len());
                        match site.resume {
                            Some((r, name)) => {
                                run.insert(
                                    insert_at,
                                    Leaf::Raw(Stmt::Declare {
                                        name,
                                        mutable: false,
                                        value: aw,
                                        value_id: r,
                                    }),
                                );
                                cx.folded_resumes.insert(r);
                            }
                            None => run.insert(insert_at, Leaf::Raw(Stmt::Expr(aw))),
                        }
                    }
                    stats.async_machine_sites += 1;
                    seq.splice(i + site.dispatch_off..site.dispatch_end, site.continuation);
                    i = insert_ni + 1;
                }
                _ => i += 1,
            }
        }
    });
}

/// Downgrade tentatively bound `const <r> = await <v>;` declarations to bare
/// `await <v>;` expression statements whenever `<r>` has `0` remaining uses
/// across the folded body (including tail-duplicated `K`-copy await sites whose
/// `K` throw arms have all dissolved), and count `stats.async_machine_bound`
/// for sites whose resume binding remains live.
fn finalize_folded_async_resumes(
    nodes: &mut [SNode],
    folded_resumes: &BTreeSet<ValueId>,
    stats: &mut FoldStats,
) {
    if folded_resumes.is_empty() {
        return;
    }
    let mut post_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    count_temp_uses(nodes, &mut post_uses);
    walk_stmts_runs_mut(nodes, |run| {
        for leaf in run.iter_mut() {
            let downgrade_or_keep = match leaf {
                Leaf::Raw(Stmt::Declare {
                    mutable: false,
                    value: Expr::Await { uncaught: true, .. },
                    value_id,
                    ..
                }) if folded_resumes.contains(value_id) => {
                    Some(post_uses.get(value_id).copied().unwrap_or(0) == 0)
                }
                _ => None,
            };
            match downgrade_or_keep {
                Some(true) => {
                    let Leaf::Raw(Stmt::Declare { value, .. }) =
                        std::mem::replace(leaf, Leaf::Raw(Stmt::Unreachable))
                    else {
                        continue;
                    };
                    *leaf = Leaf::Raw(Stmt::Expr(value));
                }
                Some(false) => {
                    stats.async_machine_bound += 1;
                }
                None => {}
            }
        }
    });
}

/// Post-fold sweep: remove the resolved mode-immediate consts, and the
/// funcObj fallback temp once its remaining uses are only dead
/// catch-region phi assigns (`phi = funcobj` where the phi temp is
/// never read — es2abc try-region bookkeeping the rethrow-only handler
/// does not consume). Those phi assigns go with it, and a phi decl
/// left with no assigns and no reads goes too. Any other surviving
/// use keeps everything (loud partial fold).
pub(in crate::folds) fn sweep_async_machinery(
    nodes: &mut [SNode],
    genobj: ValueId,
    aliases: &BTreeSet<ValueId>,
    consumed: &BTreeSet<ValueId>,
) {
    sweep_async_machinery_with_extra_live(nodes, &[], genobj, aliases, consumed);
}

fn walk_control_header_exprs(nodes: &[SNode], f: &mut dyn FnMut(&Expr)) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    f(cond);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        f(c);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    f(cond);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    f(iter);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    f(obj);
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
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
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    f(disc);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            f(t);
                        }
                        stack.push(&c.body);
                    }
                }
            }
        }
    }
}

pub(in crate::folds) fn sweep_async_machinery_with_extra_live(
    nodes: &mut [SNode],
    extra_live_seqs: &[&[SNode]],
    genobj: ValueId,
    aliases: &BTreeSet<ValueId>,
    consumed: &BTreeSet<ValueId>,
) {
    let mut extra_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    for seq in extra_live_seqs {
        count_temp_uses(seq, &mut extra_uses);
    }
    let mut uses: BTreeMap<ValueId, usize> = extra_uses.clone();
    count_temp_uses(nodes, &mut uses);
    // Phi temps by name (PhiAssign targets are name-linked).
    let mut phi_ids: BTreeMap<String, ValueId> = BTreeMap::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
            phi_ids.insert(name.clone(), *value_id);
        }
    });
    for seq in extra_live_seqs {
        walk_leaves(seq, &mut |l| {
            if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l {
                phi_ids.insert(name.clone(), *value_id);
            }
        });
    }
    // Classify alias uses: a `phi = <alias>` assign FEEDS the phi
    // target (bookkeeping); any other occurrence is a REAL use. An
    // alias is dead bookkeeping when it has no real use and every phi
    // it feeds is dead bookkeeping too (the es2abc try-region chains —
    // N70: `v62 = v65; v65 = v7` — transitive, so a fixpoint).
    let mut feeds: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut real_use: BTreeSet<ValueId> = BTreeSet::new();
    let mark_expr_aliases = |root: &Expr, real: &mut BTreeSet<ValueId>| {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            if let Expr::Temp { value, .. } = cur
                && aliases.contains(value)
            {
                real.insert(*value);
            }
            estack.extend(expr_children(cur));
        }
    };
    // Alias-valued assigns into DEAD non-alias phi temps lose just the
    // assign (the temp keeps its other sources) — the pre-N70 behavior.
    let mut strip_only: BTreeSet<String> = BTreeSet::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiAssign { target, value, .. }) = l {
            let Some(v) = temp_value(value) else {
                // A richer phi-assign value may still read an alias.
                mark_expr_aliases(value, &mut real_use);
                return;
            };
            if !aliases.contains(&v) {
                return;
            }
            match phi_ids.get(target) {
                Some(tv) if aliases.contains(tv) => {
                    feeds.entry(v).or_default().push(*tv);
                }
                Some(tv) if uses.get(tv).copied().unwrap_or(0) == 0 => {
                    strip_only.insert(target.clone());
                }
                _ => {
                    real_use.insert(v);
                }
            }
            return;
        }
        for e in leaf_exprs(l) {
            mark_expr_aliases(e, &mut real_use);
        }
    });
    // Also scan all control-header expressions (`If.cond`, `While.cond`, `DoWhile.cond`,
    // `ForOf.iter`, `ForIn.obj`, `Switch.disc`, `Switch.cases[].tests`) in `nodes` (#147)
    // because `walk_leaves` visits only `SNode::Stmts` leaves.
    walk_control_header_exprs(nodes, &mut |e| {
        mark_expr_aliases(e, &mut real_use);
    });
    // Any occurrence of an alias (including control-header expressions such as
    // `If.cond` / `Switch.disc` / loop headers counted by `extra_uses`) or `PhiAssign`
    // inside stashed `extra_live_seqs` (such as `pending_ys_cleanups` restored later
    // by `reconcile_ys_return_cleanups`) is a live use because `strip_genobj_phi_assigns`
    // only strips `nodes` (#147).
    for &a in aliases {
        if extra_uses.get(&a).copied().unwrap_or(0) > 0 {
            real_use.insert(a);
        }
    }
    let mut extra_remaining_phi_targets: BTreeSet<String> = BTreeSet::new();
    for seq in extra_live_seqs {
        walk_leaves(seq, &mut |l| {
            if let Leaf::Raw(Stmt::PhiAssign { target, .. }) = l {
                extra_remaining_phi_targets.insert(target.clone());
                if let Some(&tv) = phi_ids.get(target)
                    && aliases.contains(&tv)
                {
                    real_use.insert(tv);
                }
            }
        });
    }
    strip_only.retain(|t| !extra_remaining_phi_targets.contains(t));
    // Backward fixpoint: an alias is alive when it has a real use or
    // feeds an alive alias.
    let mut alive: BTreeSet<ValueId> = real_use;
    loop {
        let mut grew = false;
        for (a, targets) in &feeds {
            if !alive.contains(a) && targets.iter().any(|t| alive.contains(t)) {
                alive.insert(*a);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut dead: BTreeSet<ValueId> = consumed
        .iter()
        .copied()
        .filter(|v| uses.get(v).copied().unwrap_or(0) == 0)
        .collect();
    if alive.is_empty() {
        // The whole bookkeeping web is dead: strip every assign into a
        // dead alias (all alias-valued by construction) and the
        // alias-valued assigns into dead non-alias phi temps, then the
        // decls left assign-less (and unread).
        let dead_alias_names: BTreeSet<String> = phi_ids
            .iter()
            .filter(|(_, vid)| aliases.contains(*vid) && !alive.contains(*vid))
            .map(|(n, _)| n.clone())
            .collect();
        let mut phi_targets = dead_alias_names.clone();
        phi_targets.extend(strip_only);
        let genobj_remaining_uses = if !phi_targets.is_empty() {
            strip_genobj_phi_assigns(nodes, aliases, &phi_targets);
            let mut remaining: BTreeSet<String> = extra_remaining_phi_targets;
            walk_leaves(nodes, &mut |l| {
                if let Leaf::Raw(Stmt::PhiAssign { target, .. }) = l {
                    remaining.insert(target.clone());
                }
            });
            let mut post_uses: BTreeMap<ValueId, usize> = extra_uses.clone();
            count_temp_uses(nodes, &mut post_uses);
            strip_dead_phi_decls(nodes, &phi_targets, &remaining, &post_uses);
            post_uses.get(&genobj).copied().unwrap_or(0)
        } else {
            uses.get(&genobj).copied().unwrap_or(0)
        };
        if genobj_remaining_uses == 0 && extra_uses.get(&genobj).copied().unwrap_or(0) == 0 {
            dead.insert(genobj);
        }
    } else if !strip_only.is_empty() {
        // Even when the genObj alias web remains alive (e.g. a subsequent
        // `yield*` loop still reads `genobj`), alias-valued catch-context
        // phi assigns targeting unread non-alias phi decls are dead
        // bookkeeping and must be stripped so they do not force `genobj`
        // to hoist out of its entry `try` block.
        strip_genobj_phi_assigns(nodes, aliases, &strip_only);
    }
    if !dead.is_empty() {
        sweep_dead_decls(nodes, &dead);
    }
}

/// Remove `PhiAssign` leaves assigning a funcObj-alias temp to one of
/// the dead phi targets.
pub(in crate::folds) fn strip_genobj_phi_assigns(
    nodes: &mut [SNode],
    aliases: &BTreeSet<ValueId>,
    targets: &BTreeSet<String>,
) {
    walk_stmts_runs_mut(nodes, |run| {
        run.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                    if targets.contains(target)
                        && temp_value(value).is_some_and(|v| aliases.contains(&v))
            )
        });
    });
}

/// Remove `PhiDecl`s for stripped targets that have no remaining
/// assigns and no reads.
pub(in crate::folds) fn strip_dead_phi_decls(
    nodes: &mut [SNode],
    targets: &BTreeSet<String>,
    remaining: &BTreeSet<String>,
    uses: &BTreeMap<ValueId, usize>,
) {
    walk_stmts_runs_mut(nodes, |run| {
        run.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::PhiDecl { name, value_id })
                    if targets.contains(name)
                        && !remaining.contains(name)
                        && uses.get(value_id).copied().unwrap_or(0) == 0
            )
        });
    });
}
