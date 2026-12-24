//! Hermes Legacy (`v84`–`v96`) generator (`function*`), `yield*` delegation,
//! and generator `try ... finally` desugaring fold (`#147`).
//!
//! In Hermes `v84`–`v96`, `hermesc` lowers `function*` bodies using
//! `CreateGenerator` + `SaveGenerator` + `ResumeGenerator(dst, is_return)`.
//! `erek-hbc-ir` folds adjacent `SaveGenerator`+`ResumeGenerator` pairs into
//! `dst = Op::Yield(val)` + `Op::GetResumeMode(gen)` (`0.0 == RETURN`,
//! `1.0 == NEXT`), leaving:
//! 1. Entry `.return()` guard: `if (GetResumeMode(g) === 0.0) return undefined; else <BODY>`
//! 2. Plain `yield` `.return()` guard: `const r = yield v; if (GetResumeMode(g) === 0.0) return r; else <CONT>`
//! 3. `yield*` delegation loop: `[Symbol.iterator]` setup + outer `while (true)`
//!    with `.throw()` `try/catch` and inner `.return()` `while (true)`
//! 4. Generator `try ... finally` where `<F>` is duplicated into `catch (e) { <F>; throw e; }`,
//!    early `.return()` arms (`if (GetResumeMode(g) === 0.0) { <F>; return r; }`),
//!    and normal completion.
//!
//! Every traversal, matcher, and rewriter in this module is 100% iterative
//! (`Vec` workstacks, zero recursion) and deterministic (`BTreeMap`/`BTreeSet`).

use crate::folds::control::{
    FTok, FtCtx, canon_catches_deep, canon_nodes_deep, coalesce_split_trys_tree_with_opts,
    extract_try_region_info, extract_try_region_info_at, ft_flatten, ft_flatten_clean,
    ft_list_fallthrough, ft_regroup, ft_strip_exits_deep_collecting, nodes_use_name_anywhere,
    normalize_trys_in_seq_with_opts, parse_try_region_tag, try_body_blocks_finally_synthesis,
};
use crate::folds::loops::nodes_use_any;
use crate::folds::machines::async_fn::{compute_abrupt_flow, seq_ends_abruptly};
use crate::folds::*;
use crate::structure::CatchClause;

struct HbcGenCx {
    genobj_id: ValueId,
    genobj_name: String,
    const_env: BTreeMap<ValueId, f64>,
    cmp_env: BTreeMap<ValueId, (bool, Option<ValueId>)>,
    undef_names: BTreeSet<String>,
    nullish_names: BTreeSet<String>,
    str_env: BTreeMap<String, (ValueId, String)>,
    lit_env: BTreeMap<String, ValueId>,
    consumed_consts: BTreeSet<ValueId>,
    folded_yield_resumes: BTreeSet<ValueId>,
    swept_phi_candidates: BTreeSet<String>,
}

/// Fold Hermes Legacy (`v84`–`v96`) generator entry/yield `.return()` guards,
/// `yield*` delegation loops, and generator `try ... finally` idioms.
pub(crate) fn hbc_legacy_gen_fold_with_meta(
    nodes: &mut Vec<SNode>,
    kind: FunctionKind,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    if kind != FunctionKind::Generator || stats.gen_driver_entry > 0 {
        return;
    }
    meta.allow_try_finally_lit_return = true;
    let Some(mut cx) = discover_hbc_legacy_gen(nodes) else {
        return;
    };

    let norm_sync_trys = |seq: &mut Vec<SNode>| normalize_trys_in_seq_with_opts(seq, true, None);

    // Pre-coalesce split Stage-B `Try` wrappers across the AST (sync `Generator`).
    coalesce_split_trys_tree_with_opts(nodes, true, None);
    fold_snode_vecs_postorder(nodes, norm_sync_trys);

    // 1. Entry `.return()` guard: `if (GetResumeMode(g) === 0.0) return undefined; else <BODY>`.
    if !fold_entry_return_guard(nodes, &mut cx, stats) {
        return;
    }
    meta.hbc_legacy_gen_folded = true;
    coalesce_split_trys_tree_with_opts(nodes, true, None);
    fold_snode_vecs_postorder(nodes, norm_sync_trys);

    // Refresh single-def literal/numeric constants & comparison temps after coalescing.
    cx.refresh_const_and_cmp_envs(nodes);

    // 2. Fold Hermes `v84`–`v96` `yield*` delegation loops in top-down pre-order.
    fold_hbc_yield_star_tree(nodes, &mut cx, stats, meta);

    // Re-coalesce any split `Try`s brought together by `yield*` loop removal.
    coalesce_split_trys_tree_with_opts(nodes, true, None);
    fold_snode_vecs_postorder(nodes, norm_sync_trys);

    // 3. Post-order bottom-up fold of plain `yield` `.return()` guards and
    //    Hermes generator `try ... finally` blocks.
    fold_plain_yields_and_finally_postorder(nodes, &mut cx, stats, meta);

    // 3b. If `fold_plain_yields_and_finally_postorder` recovered an outer
    //     `try ... finally` around split `Try` fragments of a `yield*` loop
    //     (enabling `PureLiteralReturnAtEnd` coalescing), run one post-finally
    //     coalescing + `yield*` pass.
    if nodes_have_resume_mode_read(nodes) {
        coalesce_split_trys_tree_with_opts(nodes, true, None);
        fold_snode_vecs_postorder(nodes, norm_sync_trys);
        cx.refresh_const_and_cmp_envs(nodes);
        let prev_ys = stats.yield_star_sites;
        fold_hbc_yield_star_tree(nodes, &mut cx, stats, meta);
        if stats.yield_star_sites > prev_ys {
            coalesce_split_trys_tree_with_opts(nodes, true, None);
            fold_snode_vecs_postorder(nodes, norm_sync_trys);
            fold_plain_yields_and_finally_postorder(nodes, &mut cx, stats, meta);
        }
    }

    // 4. Record folded plain `Op::Yield` resume `ValueId`s in `meta`; actual
    //    0-use `Declare -> Stmt::Expr` downgrading and `SourceAnchor` queue
    //    construction run in `finalize_coro_provenance_in_emission_order` AFTER
    //    `fold_with_params_and_meta` / `fold_finally` strip any duplicate copies (#147).
    meta.hbc_folded_yield_resumes = cx.folded_yield_resumes.clone();

    // 5. Sweep dead `CreateGenerator`, consumed literal/numeric/comparison temps, and
    //    any hoisted `var it; var next;` `PhiDecl`s whose assignments were
    //    completely folded away.
    let mut post_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    count_temp_uses(nodes, &mut post_uses);
    for cleanup_nodes in meta.pending_ys_cleanups.values() {
        count_temp_uses(cleanup_nodes, &mut post_uses);
    }
    let mut dead_vids: BTreeSet<ValueId> = cx.consumed_consts;
    dead_vids.insert(cx.genobj_id);
    for &cid in cx.cmp_env.keys() {
        dead_vids.insert(cid);
    }
    let dead_vids: BTreeSet<ValueId> = dead_vids
        .into_iter()
        .filter(|v| post_uses.get(v).copied().unwrap_or(0) == 0)
        .collect();
    if !dead_vids.is_empty() {
        sweep_dead_decls(nodes, &dead_vids);
    }
    sweep_dead_hoisted_phi_decls(nodes, &cx.swept_phi_candidates, &meta.pending_ys_cleanups);
    crate::folds::control::ensure_all_phi_assign_targets_declared(nodes, &[]);
}

fn discover_hbc_legacy_gen(nodes: &[SNode]) -> Option<HbcGenCx> {
    let mut genobjs: Vec<(ValueId, String)> = Vec::new();
    let mut has_resume_gen = false;
    let mut mode_reads = 0usize;

    let scan_expr = |root: &Expr, has_resume: &mut bool, mode_cnt: &mut usize| {
        let mut estack = vec![root];
        while let Some(e) = estack.pop() {
            if let Expr::GeneratorDriver { resume, .. } = e {
                if *resume {
                    *has_resume = true;
                } else {
                    *mode_cnt += 1;
                }
            }
            for c in expr_children(e) {
                estack.push(c);
            }
        }
    };

    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        if let Leaf::Raw(Stmt::Declare {
                            name,
                            value: Expr::CreateGenerator { .. },
                            value_id,
                            ..
                        }) = l
                        {
                            genobjs.push((*value_id, name.clone()));
                        }
                        for e in leaf_exprs(l) {
                            scan_expr(e, &mut has_resume_gen, &mut mode_reads);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    scan_expr(cond, &mut has_resume_gen, &mut mode_reads);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        scan_expr(c, &mut has_resume_gen, &mut mode_reads);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    scan_expr(cond, &mut has_resume_gen, &mut mode_reads);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    scan_expr(iter, &mut has_resume_gen, &mut mode_reads);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    scan_expr(obj, &mut has_resume_gen, &mut mode_reads);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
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
                SNode::Switch { disc, cases } => {
                    scan_expr(disc, &mut has_resume_gen, &mut mode_reads);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            scan_expr(t, &mut has_resume_gen, &mut mode_reads);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    if has_resume_gen || mode_reads == 0 || genobjs.len() != 1 {
        return None;
    }
    let (genobj_id, genobj_name) = genobjs.into_iter().next()?;
    let mut cx = HbcGenCx {
        genobj_id,
        genobj_name,
        const_env: BTreeMap::new(),
        cmp_env: BTreeMap::new(),
        undef_names: BTreeSet::new(),
        nullish_names: BTreeSet::new(),
        str_env: BTreeMap::new(),
        lit_env: BTreeMap::new(),
        consumed_consts: BTreeSet::new(),
        folded_yield_resumes: BTreeSet::new(),
        swept_phi_candidates: BTreeSet::new(),
    };
    cx.refresh_const_and_cmp_envs(nodes);
    Some(cx)
}

impl HbcGenCx {
    fn refresh_const_and_cmp_envs(&mut self, nodes: &[SNode]) {
        self.const_env.clear();
        self.cmp_env.clear();
        self.undef_names.clear();
        self.nullish_names.clear();
        self.str_env.clear();
        self.lit_env.clear();
        let mut decl_counts: BTreeMap<ValueId, usize> = BTreeMap::new();
        let mut name_decl_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut mutated_names: BTreeSet<String> = BTreeSet::new();
        let mut num_cands: Vec<(ValueId, String, f64)> = Vec::new();
        let mut undef_cands: Vec<(ValueId, String)> = Vec::new();
        let mut nullish_cands: Vec<(ValueId, String)> = Vec::new();
        let mut str_cands: Vec<(ValueId, String, String)> = Vec::new();
        let mut lit_cands: Vec<(ValueId, String)> = Vec::new();
        let mut raw_decls: Vec<(ValueId, String, Expr)> = Vec::new();

        walk_leaves(nodes, &mut |l| match l {
            Leaf::Raw(Stmt::Declare {
                name,
                value,
                value_id,
                ..
            }) => {
                *decl_counts.entry(*value_id).or_insert(0) += 1;
                *name_decl_counts.entry(name.clone()).or_insert(0) += 1;
                if let Expr::Lit(lit) = value {
                    lit_cands.push((*value_id, name.clone()));
                    match lit {
                        Lit::Number(bits) => {
                            num_cands.push((*value_id, name.clone(), f64::from_bits(*bits)));
                        }
                        Lit::Undefined => {
                            undef_cands.push((*value_id, name.clone()));
                            nullish_cands.push((*value_id, name.clone()));
                        }
                        Lit::Null | Lit::Hole | Lit::AccessorPlaceholder => {
                            nullish_cands.push((*value_id, name.clone()));
                        }
                        Lit::String(s) => {
                            str_cands.push((*value_id, name.clone(), s.clone()));
                        }
                        _ => {}
                    }
                } else if matches!(value, Expr::Compare { .. }) {
                    raw_decls.push((*value_id, name.clone(), value.clone()));
                }
            }
            Leaf::Decl { name, .. }
            | Leaf::Raw(Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name }) => {
                *name_decl_counts.entry(name.clone()).or_insert(0) += 1;
            }
            Leaf::Destructure { keys, rest, .. } => {
                *name_decl_counts.entry(rest.clone()).or_insert(0) += 1;
                for (_, target) in keys {
                    *name_decl_counts.entry(target.clone()).or_insert(0) += 1;
                }
            }
            Leaf::ObjDestructure { keys, .. } => {
                for (_, target) in keys {
                    *name_decl_counts.entry(target.clone()).or_insert(0) += 1;
                }
            }
            Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. } => {
                mutated_names.insert(target.clone());
            }
            Leaf::Raw(
                Stmt::LexStore { name, .. }
                | Stmt::GlobalStore { name, .. }
                | Stmt::ModuleStore { name, .. },
            ) => {
                mutated_names.insert(name.clone());
            }
            _ => {}
        });

        let is_single_unmutated = |vid: ValueId, nm: &str| -> bool {
            name_decl_counts.get(nm).copied() == Some(1)
                && decl_counts.get(&vid).copied() == Some(1)
                && !mutated_names.contains(nm)
        };

        for (vid, nm) in lit_cands {
            if is_single_unmutated(vid, &nm) {
                self.lit_env.insert(nm, vid);
            }
        }
        for (vid, nm) in undef_cands {
            if is_single_unmutated(vid, &nm) {
                self.undef_names.insert(nm);
            }
        }
        for (vid, nm) in nullish_cands {
            if is_single_unmutated(vid, &nm) {
                self.nullish_names.insert(nm);
            }
        }
        for (vid, nm, s) in str_cands {
            if is_single_unmutated(vid, &nm) {
                self.str_env.insert(nm, (vid, s));
            }
        }
        for (vid, name, num) in num_cands {
            if decl_counts.get(&vid).copied() == Some(1) && !mutated_names.contains(&name) {
                self.const_env.insert(vid, num);
            }
        }
        let empty_cmp = BTreeMap::new();
        for (vid, name, expr) in raw_decls {
            if decl_counts.get(&vid).copied() == Some(1) && !mutated_names.contains(&name) {
                let mut used_c = BTreeSet::new();
                if let Some(eq_zero) = match_mode_zero_expr(
                    &expr,
                    self.genobj_id,
                    &self.const_env,
                    &empty_cmp,
                    &mut used_c,
                ) {
                    self.cmp_env
                        .insert(vid, (eq_zero, used_c.into_iter().next()));
                }
            }
        }
    }
}

/// Returns `Some(true)` when `cond` evaluates truthy on `GetResumeMode(genobj) == 0.0`
/// (`.return()` mode), or `Some(false)` when `cond` evaluates truthy on
/// `GetResumeMode(genobj) != 0.0` (`.next()` mode).
fn match_mode_zero_expr(
    cond: &Expr,
    genobj_id: ValueId,
    const_env: &BTreeMap<ValueId, f64>,
    cmp_env: &BTreeMap<ValueId, (bool, Option<ValueId>)>,
    consumed_consts: &mut BTreeSet<ValueId>,
) -> Option<bool> {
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
    if let Expr::Temp { value, .. } = e
        && let Some(&(eq_zero, maybe_c)) = cmp_env.get(value)
    {
        if let Some(cv) = maybe_c {
            consumed_consts.insert(cv);
        }
        return Some(if positive { eq_zero } else { !eq_zero });
    }
    let Expr::Compare { op, left, right } = e else {
        return None;
    };
    let is_eq = match op {
        CmpOp::StrictEq | CmpOp::Eq => true,
        CmpOp::StrictNotEq | CmpOp::NotEq => false,
        _ => return None,
    };
    if !is_eq {
        positive = !positive;
    }
    let is_mode_read = |side: &Expr| -> bool {
        matches!(
            side,
            Expr::GeneratorDriver { resume: false, genobj }
                if temp_value(genobj) == Some(genobj_id)
        )
    };
    let is_zero_num = |side: &Expr, consumed: &mut BTreeSet<ValueId>| -> bool {
        match side {
            Expr::Lit(Lit::Number(bits)) => f64::from_bits(*bits) == 0.0,
            Expr::Temp { value, .. } if const_env.get(value).copied() == Some(0.0) => {
                consumed.insert(*value);
                true
            }
            _ => false,
        }
    };
    if (is_mode_read(left) && is_zero_num(right, consumed_consts))
        || (is_mode_read(right) && is_zero_num(left, consumed_consts))
    {
        Some(positive)
    } else {
        None
    }
}

fn is_preamble_leaf(l: &Leaf, cx: &HbcGenCx) -> bool {
    match l {
        Leaf::Raw(
            Stmt::PhiDecl { .. } | Stmt::ScopePush { .. } | Stmt::ScopePop | Stmt::Elided { .. },
        ) => true,
        Leaf::Raw(Stmt::Declare {
            value: Expr::CreateGenerator { .. },
            value_id,
            ..
        }) => *value_id == cx.genobj_id,
        Leaf::Raw(Stmt::Declare {
            value: Expr::Lit(_),
            ..
        }) => true,
        Leaf::Raw(Stmt::Declare {
            value:
                Expr::GeneratorDriver {
                    resume: false,
                    genobj,
                },
            ..
        }) => temp_value(genobj) == Some(cx.genobj_id),
        Leaf::Raw(Stmt::Declare { value_id, .. }) if cx.cmp_env.contains_key(value_id) => true,
        Leaf::Decl {
            value: None | Some(Expr::Lit(_)),
            ..
        } => true,
        _ => false,
    }
}

fn is_return_undefined_arm(
    nodes: &[SNode],
    cx: &HbcGenCx,
    used_consts: &mut BTreeSet<ValueId>,
) -> bool {
    let mut undef_temps: BTreeSet<String> = cx.undef_names.clone();
    let mut saw_return = false;
    for n in nodes {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    if saw_return {
                        if !matches!(l, Leaf::Raw(Stmt::Unreachable | Stmt::Elided { .. })) {
                            return false;
                        }
                        continue;
                    }
                    match l {
                        Leaf::Raw(Stmt::Elided { .. }) => {}
                        Leaf::Raw(Stmt::Declare {
                            name,
                            value: Expr::Lit(Lit::Undefined),
                            ..
                        }) => {
                            undef_temps.insert(name.clone());
                        }
                        Leaf::Raw(Stmt::Return(None | Some(Expr::Lit(Lit::Undefined)))) => {
                            saw_return = true;
                        }
                        Leaf::Raw(Stmt::Return(Some(e)))
                            if temp_name(e).is_some_and(|nm| undef_temps.contains(nm)) =>
                        {
                            if let Some(nm) = temp_name(e)
                                && let Some(&vid) = cx.lit_env.get(nm)
                            {
                                used_consts.insert(vid);
                            }
                            saw_return = true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    saw_return
}

fn fold_entry_return_guard(
    nodes: &mut Vec<SNode>,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
) -> bool {
    let mut idx = 0usize;
    while idx < nodes.len() {
        match &nodes[idx] {
            n if is_non_marker_honest(n) => idx += 1,
            SNode::Stmts(ls) if ls.iter().all(|l| is_preamble_leaf(l, cx)) => idx += 1,
            SNode::If { .. } => break,
            _ => return false,
        }
    }
    if idx >= nodes.len() {
        return false;
    }
    let mut used_consts = BTreeSet::new();
    let body_arm = {
        let SNode::If {
            cond,
            then,
            otherwise,
        } = &nodes[idx]
        else {
            return false;
        };
        let Some(then_is_ret) = match_mode_zero_expr(
            cond,
            cx.genobj_id,
            &cx.const_env,
            &cx.cmp_env,
            &mut used_consts,
        ) else {
            return false;
        };
        let (ret_arm, cont_arm) = if then_is_ret {
            (then, otherwise)
        } else {
            (otherwise, then)
        };
        if !is_return_undefined_arm(ret_arm, cx, &mut used_consts) {
            return false;
        }
        cont_arm.clone()
    };
    cx.consumed_consts.extend(used_consts);
    nodes.splice(idx..idx + 1, body_arm);
    stats.gen_driver_entry += 1;
    stats.gen_driver_sites += 1;
    true
}

// ── Hermes `v84`–`v96` `yield*` Delegation Loop Fold ──────────────────────

struct HbcYieldStarMatch {
    pre_start_node_idx: usize,
    pre_keep_len: usize,
    pre_full_remove_nodes: Vec<usize>,
    hoist_after_if_pos: Option<usize>,
    exit_assign_pos: Option<(usize, usize)>,
    exit_phi_node_idx: Option<usize>,
    exit_phi_leaf_idx: Option<usize>,
    exit_use_node_idx: usize,
    exit_use_leaf_idx: usize,
    rewritten_exit_leaf: Leaf,
    is_bound: bool,
    primary_yield_val: Option<ValueId>,
    internal_yields: usize,
    cleanup: Vec<SNode>,
    internal_names: Vec<String>,
}

struct YsChildContext {
    seq: Vec<SNode>,
    pushed_region: Option<u32>,
    pushed_catch: Option<Vec<CatchClause>>,
    pushed_finally: Option<Vec<SNode>>,
}

fn take_ys_child(node: &mut SNode, slot: usize, try_reg: Option<u32>) -> Option<YsChildContext> {
    match node {
        SNode::If {
            then, otherwise, ..
        } => match slot {
            0 => Some(YsChildContext {
                seq: std::mem::take(then),
                pushed_region: None,
                pushed_catch: None,
                pushed_finally: None,
            }),
            1 => Some(YsChildContext {
                seq: std::mem::take(otherwise),
                pushed_region: None,
                pushed_catch: None,
                pushed_finally: None,
            }),
            _ => None,
        },
        SNode::Block(body)
        | SNode::While { body, .. }
        | SNode::DoWhile { body, .. }
        | SNode::Labeled { body, .. }
        | SNode::ForOf { body, .. }
        | SNode::ForIn { body, .. } => (slot == 0).then(|| YsChildContext {
            seq: std::mem::take(body),
            pushed_region: None,
            pushed_catch: None,
            pushed_finally: None,
        }),
        SNode::Try {
            body,
            catches,
            finally,
            ..
        } => {
            if slot == 0 {
                let pushed_catch = (!catches.is_empty()).then(|| canon_catches_deep(catches));
                let pushed_finally = finally.as_ref().map(|f| canon_nodes_deep(f));
                Some(YsChildContext {
                    seq: std::mem::take(body),
                    pushed_region: try_reg,
                    pushed_catch,
                    pushed_finally,
                })
            } else if slot <= catches.len() {
                Some(YsChildContext {
                    seq: std::mem::take(&mut catches[slot - 1].body),
                    pushed_region: None,
                    pushed_catch: None,
                    pushed_finally: None,
                })
            } else if slot == catches.len() + 1 {
                finally.as_mut().map(|f| YsChildContext {
                    seq: std::mem::take(f),
                    pushed_region: None,
                    pushed_catch: None,
                    pushed_finally: None,
                })
            } else {
                None
            }
        }
        SNode::Switch { cases, .. } => cases.get_mut(slot).map(|c| YsChildContext {
            seq: std::mem::take(&mut c.body),
            pushed_region: None,
            pushed_catch: None,
            pushed_finally: None,
        }),
        SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => None,
    }
}

fn put_ys_child(node: &mut SNode, slot: usize, child: Vec<SNode>) {
    match node {
        SNode::If {
            then, otherwise, ..
        } => {
            if slot == 0 {
                *then = child;
            } else if slot == 1 {
                *otherwise = child;
            }
        }
        SNode::Block(body)
        | SNode::While { body, .. }
        | SNode::DoWhile { body, .. }
        | SNode::Labeled { body, .. }
        | SNode::ForOf { body, .. }
        | SNode::ForIn { body, .. } => {
            if slot == 0 {
                *body = child;
            }
        }
        SNode::Try {
            body,
            catches,
            finally,
            ..
        } => {
            if slot == 0 {
                *body = child;
            } else if slot <= catches.len() {
                catches[slot - 1].body = child;
            } else if slot == catches.len() + 1
                && let Some(f) = finally.as_mut()
            {
                *f = child;
            }
        }
        SNode::Switch { cases, .. } => {
            if let Some(c) = cases.get_mut(slot) {
                c.body = child;
            }
        }
        SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
    }
}

#[derive(Clone, Copy)]
struct EnclosingTryEnv<'a> {
    region_counts: &'a BTreeMap<u32, usize>,
    catches: &'a [Vec<CatchClause>],
    finallys: &'a [Vec<SNode>],
}

fn fold_hbc_yield_star_tree(
    nodes: &mut Vec<SNode>,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
) {
    struct Frame {
        seq: Vec<SNode>,
        idx: usize,
        next_slot: usize,
        pushed_region: Option<u32>,
        pushed_catch: bool,
        pushed_finally: bool,
    }
    let mut global_non_phi_name_counts: BTreeMap<String, usize> = BTreeMap::new();
    adjust_non_phi_name_counts(nodes, &mut global_non_phi_name_counts, true);
    for cleanup_nodes in meta.pending_ys_cleanups.values() {
        adjust_non_phi_name_counts(cleanup_nodes, &mut global_non_phi_name_counts, true);
    }
    let mut region_counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut catch_stack: Vec<Vec<CatchClause>> = Vec::new();
    let mut finally_stack: Vec<Vec<SNode>> = Vec::new();
    let mut stack = vec![Frame {
        seq: std::mem::take(nodes),
        idx: 0,
        next_slot: 0,
        pushed_region: None,
        pushed_catch: false,
        pushed_finally: false,
    }];
    let mut completed_child: Option<Vec<SNode>> = None;

    while let Some(top) = stack.last_mut() {
        if let Some(child_seq) = completed_child.take() {
            put_ys_child(&mut top.seq[top.idx], top.next_slot - 1, child_seq);
        }
        if top.idx < top.seq.len() {
            let env = EnclosingTryEnv {
                region_counts: &region_counts,
                catches: &catch_stack,
                finallys: &finally_stack,
            };
            if top.next_slot == 0
                && let Some(next_idx) = try_fold_hbc_yield_star_in_seq_at(
                    &mut top.seq,
                    top.idx,
                    cx,
                    stats,
                    meta,
                    env,
                    &mut global_non_phi_name_counts,
                )
            {
                top.idx = next_idx;
                continue;
            }
            let slot = top.next_slot;
            let try_reg = extract_try_region_info_at(&top.seq, top.idx).map(|(r, _)| r);
            if let Some(child_ctx) = take_ys_child(&mut top.seq[top.idx], slot, try_reg) {
                top.next_slot = slot + 1;
                if let Some(r) = child_ctx.pushed_region {
                    *region_counts.entry(r).or_insert(0) += 1;
                }
                let pushed_catch = if let Some(c) = child_ctx.pushed_catch {
                    catch_stack.push(c);
                    true
                } else {
                    false
                };
                let pushed_finally = if let Some(f) = child_ctx.pushed_finally {
                    finally_stack.push(f);
                    true
                } else {
                    false
                };
                stack.push(Frame {
                    seq: child_ctx.seq,
                    idx: 0,
                    next_slot: 0,
                    pushed_region: child_ctx.pushed_region,
                    pushed_catch,
                    pushed_finally,
                });
            } else {
                top.idx += 1;
                top.next_slot = 0;
            }
            continue;
        }
        let Some(done) = stack.pop() else {
            break;
        };
        if let Some(r) = done.pushed_region
            && let Some(cnt) = region_counts.get_mut(&r)
        {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                region_counts.remove(&r);
            }
        }
        if done.pushed_catch {
            catch_stack.pop();
        }
        if done.pushed_finally {
            finally_stack.pop();
        }
        if stack.is_empty() {
            *nodes = done.seq;
            return;
        }
        completed_child = Some(done.seq);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Hermes yield* sequence folder updates shared incremental non-phi name counts in O(|window|)"
)]
fn try_fold_hbc_yield_star_in_seq_at(
    seq: &mut Vec<SNode>,
    i: usize,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    meta: &mut CoroFoldMeta,
    enclosing: EnclosingTryEnv<'_>,
    global_non_phi_name_counts: &mut BTreeMap<String, usize>,
) -> Option<usize> {
    if !matches!(
        seq.get(i),
        Some(SNode::While { cond: None, .. } | SNode::Labeled { .. })
    ) {
        return None;
    }
    let mut cand_consts = BTreeSet::new();
    let mut m = match_hbc_yield_star_at(seq, i, cx, enclosing, &mut cand_consts)?;

    // Verify 0 remaining uses of internal `yield*` temps outside `[base..end_orig]`
    // in `O(|window|)` via function-wide incremental non-`PhiDecl` counts, and
    // trial-mutate only the bounded local site window `[base..end_orig]`.
    let base = m.pre_start_node_idx;
    let end_orig = if m.hoist_after_if_pos.is_some() {
        i + 1
    } else {
        (m.exit_use_node_idx + 1).min(seq.len())
    };
    let mut window_counts = BTreeMap::new();
    adjust_non_phi_name_counts(&seq[base..end_orig], &mut window_counts, true);
    if m.internal_names.iter().any(|nm| {
        global_non_phi_name_counts.get(nm).copied().unwrap_or(0)
            > window_counts.get(nm).copied().unwrap_or(0)
    }) {
        return None;
    }
    let mut trial_window = seq[base..end_orig].to_vec();
    let local_m = HbcYieldStarMatch {
        pre_start_node_idx: 0,
        pre_keep_len: m.pre_keep_len,
        pre_full_remove_nodes: m
            .pre_full_remove_nodes
            .iter()
            .map(|&idx| idx - base)
            .collect(),
        hoist_after_if_pos: m.hoist_after_if_pos,
        exit_assign_pos: m.exit_assign_pos.map(|(ni, li)| (ni - base, li)),
        exit_phi_node_idx: m.exit_phi_node_idx.map(|ni| ni - base),
        exit_phi_leaf_idx: m.exit_phi_leaf_idx,
        exit_use_node_idx: m.exit_use_node_idx - base,
        exit_use_leaf_idx: m.exit_use_leaf_idx,
        rewritten_exit_leaf: m.rewritten_exit_leaf.clone(),
        is_bound: m.is_bound,
        primary_yield_val: m.primary_yield_val,
        internal_yields: m.internal_yields,
        cleanup: Vec::new(),
        internal_names: Vec::new(),
    };
    let _ = apply_hbc_yield_star_match(&mut trial_window, i - base, &local_m, meta, false);
    if nodes_use_any_non_phi_decl(&trial_window, &m.internal_names) {
        return None;
    }
    if !m.cleanup.is_empty() {
        let mut dummy_stats = FoldStats::default();
        fold_plain_yields_and_finally_postorder(&mut m.cleanup, cx, &mut dummy_stats, meta);
    }
    // Commit on `seq` (registering `<C>` and provenance markers in `meta`), updating
    // `global_non_phi_name_counts` incrementally across `[base..end_orig]` -> `[base..new_end]`.
    let suffix_len = seq.len() - end_orig;
    adjust_non_phi_name_counts(&seq[base..end_orig], global_non_phi_name_counts, false);
    let committed_next = apply_hbc_yield_star_match(seq, i, &m, meta, true);
    let new_end = seq.len() - suffix_len;
    adjust_non_phi_name_counts(&seq[base..new_end], global_non_phi_name_counts, true);
    if !m.cleanup.is_empty() {
        adjust_non_phi_name_counts(&m.cleanup, global_non_phi_name_counts, true);
    }
    cx.consumed_consts.extend(cand_consts);
    for nm in m.internal_names {
        cx.swept_phi_candidates.insert(nm);
    }
    stats.yield_star_sites += 1;
    if m.is_bound {
        stats.yield_star_bound += 1;
    }
    Some(committed_next)
}

fn apply_hbc_yield_star_match(
    seq: &mut Vec<SNode>,
    while_idx: usize,
    m: &HbcYieldStarMatch,
    meta: &mut CoroFoldMeta,
    commit_meta: bool,
) -> usize {
    // 0. If Stage-B absorbed the diverging post-`yield*` exit block into
    //    `&outer_body[if_pos + 1..]`, hoist it out to `seq[while_idx + 1..]` first.
    if let Some(ifp) = m.hoist_after_if_pos
        && let SNode::While { body, .. } = &mut seq[while_idx]
    {
        let hoisted: Vec<SNode> = body.drain(ifp + 1..).collect();
        seq.splice(while_idx + 1..while_idx + 1, hoisted);
    }

    // 1. Update exit leaf (and optional `out_phi = res;` + `var out_phi;` leaves) first while indices > `while_idx` are stable.
    if let SNode::Stmts(ls) = &mut seq[m.exit_use_node_idx] {
        ls[m.exit_use_leaf_idx] = m.rewritten_exit_leaf.clone();
    }
    let mut ys_leaf_idx = m.exit_use_leaf_idx;
    let mut rm_exit_leaves: Vec<(usize, usize)> = Vec::new();
    if let (Some(pni), Some(pli)) = (m.exit_phi_node_idx, m.exit_phi_leaf_idx) {
        rm_exit_leaves.push((pni, pli));
    }
    if let Some((ani, ali)) = m.exit_assign_pos {
        rm_exit_leaves.push((ani, ali));
    }
    rm_exit_leaves.sort_unstable();
    let mut empty_exit_nodes: Vec<usize> = Vec::new();
    for &(rni, rli) in rm_exit_leaves.iter().rev() {
        if let SNode::Stmts(ls) = &mut seq[rni] {
            ls.remove(rli);
            if rni == m.exit_use_node_idx && rli < ys_leaf_idx {
                ys_leaf_idx -= 1;
            }
            if ls.is_empty() && !empty_exit_nodes.contains(&rni) {
                empty_exit_nodes.push(rni);
            }
        }
    }
    let ys_node_idx = m.exit_use_node_idx;
    // Insert `.return()` cleanup marker (if non-empty) and per-site `SourceAnchor`
    // provenance marker immediately before the `yield*` leaf (#147).
    let mut markers_before_ys: Vec<SNode> = Vec::new();
    if !m.cleanup.is_empty() {
        let marker = if commit_meta {
            meta.register_ys_cleanup(m.cleanup.clone())
        } else {
            SNode::Honest(format!("{YS_CLEANUP_MARKER_PREFIX}0"))
        };
        markers_before_ys.push(marker);
    }
    if commit_meta {
        markers_before_ys.push(meta.register_ys_prov(YieldStarProvMode::FromYieldsOnly {
            primary_yield_val: m.primary_yield_val,
            internal_yields: m.internal_yields,
        }));
    }
    let mut inserted_before_ys = 0usize;
    if !markers_before_ys.is_empty() {
        if ys_leaf_idx == 0 {
            let mlen = markers_before_ys.len();
            seq.splice(ys_node_idx..ys_node_idx, markers_before_ys);
            inserted_before_ys = mlen;
        } else if let SNode::Stmts(ls_ref) = &mut seq[ys_node_idx] {
            let ls = std::mem::take(ls_ref);
            let before = ls[..ys_leaf_idx].to_vec();
            let after = ls[ys_leaf_idx..].to_vec();
            let mlen = markers_before_ys.len();
            let mut splice_nodes = Vec::with_capacity(mlen + 2);
            splice_nodes.push(SNode::Stmts(before));
            splice_nodes.extend(markers_before_ys);
            splice_nodes.push(SNode::Stmts(after));
            seq.splice(ys_node_idx..ys_node_idx + 1, splice_nodes);
            inserted_before_ys = mlen + 1;
        }
    }
    empty_exit_nodes.sort_unstable();
    for rni in empty_exit_nodes.into_iter().rev() {
        if rni != m.exit_use_node_idx {
            let adj = if rni > ys_node_idx {
                rni + inserted_before_ys
            } else {
                rni
            };
            seq.remove(adj);
        }
    }

    // 2. Remove the `While` node at `while_idx`.
    seq.remove(while_idx);

    // 3. Remove any wholly consumed preceding `SNode::Stmts` runs in reverse
    //    index order, then truncate `seq[m.pre_start_node_idx]`.
    let mut next_i = while_idx;
    for &rm_idx in m.pre_full_remove_nodes.iter().rev() {
        seq.remove(rm_idx);
        next_i = next_i.saturating_sub(1);
    }
    if let SNode::Stmts(pre_ls) = &mut seq[m.pre_start_node_idx] {
        pre_ls.truncate(m.pre_keep_len);
        if pre_ls.is_empty() {
            seq.remove(m.pre_start_node_idx);
            next_i = next_i.saturating_sub(1);
        }
    }
    next_i
}

fn match_hbc_yield_star_at(
    seq: &[SNode],
    while_idx: usize,
    cx: &HbcGenCx,
    enclosing: EnclosingTryEnv<'_>,
    consumed_consts: &mut BTreeSet<ValueId>,
) -> Option<HbcYieldStarMatch> {
    struct OuterLoopCandidate<'a> {
        outer_exit_label: Option<&'a str>,
        while_node: &'a SNode,
        outer_label: &'a Option<String>,
        outer_body: &'a [SNode],
        labeled_exit_tail: Option<&'a [SNode]>,
    }
    let OuterLoopCandidate {
        outer_exit_label,
        while_node,
        outer_label,
        outer_body,
        labeled_exit_tail,
    } = match &seq[while_idx] {
        w @ SNode::While {
            label,
            cond: None,
            body,
        } => OuterLoopCandidate {
            outer_exit_label: None,
            while_node: w,
            outer_label: label,
            outer_body: body.as_slice(),
            labeled_exit_tail: None,
        },
        SNode::Labeled { label, body } => {
            let sig_pos: Vec<usize> = body
                .iter()
                .enumerate()
                .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
                .collect();
            if sig_pos.len() != 2 {
                return None;
            }
            let w_pos = sig_pos[0];
            let w @ SNode::While {
                label: w_lbl,
                cond: None,
                body: w_body,
            } = &body[w_pos]
            else {
                return None;
            };
            OuterLoopCandidate {
                outer_exit_label: Some(label.as_str()),
                while_node: w,
                outer_label: w_lbl,
                outer_body: w_body.as_slice(),
                labeled_exit_tail: Some(&body[w_pos + 1..]),
            }
        }
        _ => return None,
    };

    // 1. Collect consecutive preceding `SNode::Stmts` runs (Stage-B emits
    //    `BlockParts.main` and `BlockParts.phi` as consecutive `Stmts` nodes).
    let mut pre_runs: Vec<usize> = Vec::new();
    let mut scan = while_idx;
    while scan > 0 {
        scan -= 1;
        if is_non_marker_honest(&seq[scan]) {
            continue;
        }
        if matches!(&seq[scan], SNode::Stmts(_)) {
            pre_runs.push(scan);
        } else {
            break;
        }
    }
    if pre_runs.is_empty() {
        return None;
    }
    pre_runs.reverse();
    let mut merged_pre: Vec<Leaf> = Vec::new();
    let mut leaf_origins: Vec<(usize, usize)> = Vec::new();
    for &r_idx in &pre_runs {
        if let SNode::Stmts(ls) = &seq[r_idx] {
            for (li, l) in ls.iter().enumerate() {
                merged_pre.push(l.clone());
                leaf_origins.push((r_idx, li));
            }
        }
    }
    let setup = match_hbc_ys_setup(&merged_pre, cx, consumed_consts)?;
    let (pre_start_node_idx, pre_keep_len) = leaf_origins.get(setup.keep_len).copied()?;
    let pre_full_remove_nodes: Vec<usize> = pre_runs
        .into_iter()
        .filter(|&ri| ri > pre_start_node_idx)
        .collect();

    // 2. Outer `While` header: `var rv_phi; res = next.call(it, rv_phi); [ThrowIfNotObject(res);] done = res.done;`.
    //    Stage-B emits `BlockParts.phi` (`var rv_phi;`) and `BlockParts.main` as
    //    consecutive `SNode::Stmts` nodes, so merge all leading `Stmts` runs.
    let sig_outer_pos: Vec<usize> = outer_body
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
        .collect();
    let mut hdr_sig_end = 0usize;
    let mut hdr_ls: Vec<Leaf> = Vec::new();
    while hdr_sig_end < sig_outer_pos.len() {
        if let SNode::Stmts(ls) = &outer_body[sig_outer_pos[hdr_sig_end]] {
            hdr_ls.extend_from_slice(ls);
            hdr_sig_end += 1;
        } else {
            break;
        }
    }
    if hdr_sig_end == 0 || hdr_sig_end >= sig_outer_pos.len() {
        return None;
    }
    let (res_name, done_names, mut hdr_internals) = match_hbc_ys_outer_header(
        &hdr_ls,
        &setup.it_name,
        &setup.next_name,
        &setup.rv_phi,
        cx,
        consumed_consts,
    )?;

    // 3. `if (done)` (or `L$after: { if (done) { ... break L$after; } else { ... } }`
    //    when the post-`yield*` exit block was absorbed into `&outer_body[if_pos + 1..]`).
    let if_pos = sig_outer_pos[hdr_sig_end];
    let has_after_if_sig = sig_outer_pos.len() > hdr_sig_end + 1;
    let (inner_exit_label, if_node_ref): (Option<&str>, &SNode) = match &outer_body[if_pos] {
        n @ SNode::If { .. } => (None, n),
        SNode::Labeled { label, body } if outer_exit_label.is_none() && has_after_if_sig => {
            let mut inner_sig = body.iter().filter(|n| !is_non_marker_honest(n));
            let first = inner_sig.next()?;
            if inner_sig.next().is_some() || !matches!(first, SNode::If { .. }) {
                return None;
            }
            (Some(label.as_str()), first)
        }
        _ => return None,
    };
    let SNode::If {
        cond: done_cond,
        then: done_then,
        otherwise: done_else,
    } = if_node_ref
    else {
        return None;
    };
    let (dc_inner, dc_pos) = strip_cond_polarity(done_cond);
    let dc_name = temp_name(dc_inner)?;
    if !done_names.iter().any(|d| d == dc_name) {
        return None;
    }
    let (done_arm, rem_else) = if dc_pos {
        (done_then.as_slice(), done_else.as_slice())
    } else {
        (done_else.as_slice(), done_then.as_slice())
    };
    let done_out_phi = match_hbc_done_break_arm(
        done_arm,
        &res_name,
        outer_label.as_deref(),
        inner_exit_label,
    )?;

    let after_if_slice = &outer_body[if_pos + 1..];
    let effective_exit_label = outer_exit_label.or(inner_exit_label);
    let mut hoist_after_if_pos: Option<usize> = None;
    let raw_loop_rem: &[SNode] = if !has_after_if_sig {
        rem_else
    } else if rem_else.iter().all(is_non_marker_honest) {
        after_if_slice
    } else if seq[while_idx + 1..].iter().all(is_non_marker_honest)
        && seq_ends_abruptly(after_if_slice)
        && !slice_targets_this_loop(after_if_slice, outer_label.as_deref())
    {
        hoist_after_if_pos = Some(if_pos);
        rem_else
    } else {
        return None;
    };

    // Resolve post-loop `out_phi` up front (either assigned inside `if (done)`,
    // inside `labeled_exit_tail` of a Ramsey `L$after: { while; out_phi = res; }`
    // wrapper, or at the head of `exit_slice` right after `While` when `b_done` was empty).
    let exit_slice = match hoist_after_if_pos {
        Some(ifp) => &outer_body[ifp + 1..],
        None => &seq[while_idx + 1..],
    };
    let (out_phi, exit_assign_pos) = if let Some(lbl_tail) = labeled_exit_tail {
        if done_out_phi.is_some() || hoist_after_if_pos.is_some() {
            return None;
        }
        let tail_sig: Vec<&SNode> = lbl_tail
            .iter()
            .filter(|n| !is_non_marker_honest(n))
            .collect();
        let [SNode::Stmts(tail_ls)] = tail_sig.as_slice() else {
            return None;
        };
        let mut found_out_phi: Option<String> = None;
        for l in tail_ls {
            match l {
                Leaf::Raw(Stmt::Elided { .. }) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value,
                    exceptional: false,
                    ..
                }) if found_out_phi.is_none() && temp_name(value) == Some(res_name.as_str()) => {
                    found_out_phi = Some(target.clone());
                }
                _ => return None,
            }
        }
        (found_out_phi?, None)
    } else {
        match done_out_phi {
            Some(op) => (op, None),
            None => resolve_post_loop_out_phi(exit_slice, while_idx + 1, &res_name)?,
        }
    };

    // 4. Peel duplicate enclosing `Try` wrappers inside `raw_loop_rem`
    //    (preserving preceding `SNode::Honest("try region R: ...")` tags during peeling).
    let peeled_rem = peel_enclosing_trys_slice(raw_loop_rem, enclosing);
    let (
        throw_catches,
        primary_yield_val,
        inner_phi,
        inner_while,
        after_inner_while,
        tail_dup_exit,
        mut body_internals,
        y1_to_block,
        y2_to_block,
    ) = match peeled_rem.as_slice() {
        [
            SNode::Try {
                body: tb,
                catches: tc,
                finally: None,
                ..
            },
        ] => {
            // Merged `region 0` `Try` containing `[const y1 = yield res; inner_phi = y1; while (true) { ... }]`.
            if hoist_after_if_pos.is_some() {
                return None;
            }
            let tb_sig: Vec<&SNode> = tb.iter().filter(|n| !is_non_marker_honest(n)).collect();
            let (&w, head_stmts) = tb_sig.split_last()?;
            if !matches!(w, SNode::While { cond: None, .. }) || head_stmts.is_empty() {
                return None;
            }
            let mut yls: Vec<Leaf> = Vec::new();
            for hn in head_stmts {
                let SNode::Stmts(ls) = hn else {
                    return None;
                };
                yls.extend_from_slice(ls);
            }
            let (y1_vid, y1_name, iphi, y1_blk) = match_yield_into_phi(&yls, &res_name)?;
            let (t_dup, mut t_int, y2_blk) = verify_hbc_throw_catch(
                tc,
                &setup.it_name,
                &iphi,
                &out_phi,
                outer_label.as_deref(),
                effective_exit_label,
                enclosing,
                cx,
                consumed_consts,
            )?;
            t_int.push(y1_name);
            (
                tc.as_slice(),
                Some(y1_vid),
                iphi,
                w,
                &[][..],
                t_dup,
                t_int,
                y1_blk,
                y2_blk,
            )
        }
        [
            SNode::Try {
                body: tb1,
                catches: tc1,
                finally: None,
                ..
            },
            second,
            rest @ ..,
        ] => {
            let tb1_sig: Vec<&SNode> = tb1.iter().filter(|n| !is_non_marker_honest(n)).collect();
            if tb1_sig.is_empty() {
                return None;
            }
            let mut yls: Vec<Leaf> = Vec::new();
            for hn in &tb1_sig {
                let SNode::Stmts(ls) = hn else {
                    return None;
                };
                yls.extend_from_slice(ls);
            }
            let (y1_vid, y1_name, iphi, y1_blk) = match_yield_into_phi(&yls, &res_name)?;
            let (t_dup, mut t_int, y2_blk) = verify_hbc_throw_catch(
                tc1,
                &setup.it_name,
                &iphi,
                &out_phi,
                outer_label.as_deref(),
                effective_exit_label,
                enclosing,
                cx,
                consumed_consts,
            )?;
            t_int.push(y1_name);
            let w = match *second {
                w @ SNode::While { .. } => w,
                SNode::Try {
                    body: tb2,
                    catches: tc2,
                    finally: None,
                    ..
                } if rest.is_empty() && canon_catches_deep(tc1) == canon_catches_deep(tc2) => {
                    let tb2_sig: Vec<&SNode> =
                        tb2.iter().filter(|n| !is_non_marker_honest(n)).collect();
                    let [w @ SNode::While { cond: None, .. }] = tb2_sig.as_slice() else {
                        return None;
                    };
                    *w
                }
                _ => return None,
            };
            (
                tc1.as_slice(),
                Some(y1_vid),
                iphi,
                w,
                rest,
                t_dup,
                t_int,
                y1_blk,
                y2_blk,
            )
        }
        _ => return None,
    };

    // 5. Verify inner `.return()` loop (`while (true)` or `while (mode === 0.0)`), extract `<C>`,
    //    and prove all three delegated suspend sites (`y1`, `y2`, `y3`) target the exact same
    //    resume-dispatch `BlockId` distinct from `outer_hdr_block` (#147).
    let (cleanup, ret_internals, y3_to_block) = verify_hbc_return_loop(
        inner_while,
        after_inner_while,
        hoist_after_if_pos.is_some(),
        cx,
        &setup.it_name,
        &setup.rv_phi,
        setup.outer_hdr_block,
        &inner_phi,
        outer_label.as_deref(),
        throw_catches,
        enclosing,
        consumed_consts,
    )?;
    if y1_to_block != y2_to_block
        || y2_to_block != y3_to_block
        || y1_to_block == setup.outer_hdr_block
    {
        return None;
    }

    // 6. Match post-loop exit (`seq[while_idx + 1..]` or hoisted `&outer_body[if_pos + 1..]`).
    let HbcYsExitMatch {
        exit_phi_node_idx,
        exit_phi_leaf_idx,
        exit_use_node_idx,
        exit_use_leaf_idx,
        rewritten_exit_leaf,
        is_bound,
    } = match_hbc_ys_exit(
        &HbcYsExitQuery {
            exit_slice,
            base_idx: while_idx + 1,
            out_phi: &out_phi,
            skip_assign_pos: exit_assign_pos,
            delegate_expr: &setup.delegate_expr,
            tail_dup_exit: tail_dup_exit.as_deref(),
        },
        cx,
        consumed_consts,
    )?;

    // Outer-scope / hoisted / header temps that must have 0 remaining uses outside
    // the folded `yield*` site once `While` and setup/exit plumbing are removed
    // (including `done_names`, while excluding catch-local tail-duplicated user decl
    // names such as `const value = out_phi.value;` inside `body_internals`; #147).
    let mut outer_internal_names = setup.internal_names;
    outer_internal_names.push(inner_phi);
    outer_internal_names.push(out_phi);
    outer_internal_names.push(res_name.clone());
    outer_internal_names.extend(done_names.iter().cloned());
    outer_internal_names.extend(hdr_internals.iter().cloned());

    // `<C>` must not reference any outer OR loop-internal `yield*` temp or `genobj`.
    if !cleanup.is_empty() {
        let mut all_internals = outer_internal_names.clone();
        all_internals.append(&mut hdr_internals);
        all_internals.append(&mut body_internals);
        all_internals.extend(ret_internals);
        all_internals.extend(done_names);
        if nodes_use_any(&cleanup, &all_internals)
            || nodes_use_name_anywhere(&cleanup, &cx.genobj_name)
        {
            return None;
        }
    }

    let internal_yields = match hoist_after_if_pos {
        Some(ifp) => outer_body[..=ifp].iter().map(count_yield_exprs).sum(),
        None => count_yield_exprs(while_node),
    };

    Some(HbcYieldStarMatch {
        pre_start_node_idx,
        pre_keep_len,
        pre_full_remove_nodes,
        hoist_after_if_pos,
        exit_assign_pos,
        exit_phi_node_idx,
        exit_phi_leaf_idx,
        exit_use_node_idx,
        exit_use_leaf_idx,
        rewritten_exit_leaf,
        is_bound,
        primary_yield_val,
        internal_yields,
        cleanup,
        internal_names: outer_internal_names,
    })
}

struct HbcYsSetup {
    keep_len: usize,
    delegate_expr: Expr,
    it_name: String,
    next_name: String,
    rv_phi: String,
    outer_hdr_block: erek_ir::BlockId,
    internal_names: Vec<String>,
}

fn match_hbc_ys_setup(
    pre_ls: &[Leaf],
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<HbcYsSetup> {
    let is_noise = |l: &Leaf| {
        matches!(l, Leaf::Raw(Stmt::Elided { .. }))
            || matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
            )
    };
    let mut end = pre_ls.len();
    while end > 0 && is_noise(&pre_ls[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        return None;
    }

    // 1. Trailing `rv_phi = undefined` (`PhiAssign`).
    let mut cur = end - 1;
    let (rv_phi, rv_val, outer_hdr_block) = match &pre_ls[cur] {
        Leaf::Raw(Stmt::PhiAssign {
            target,
            value,
            to,
            exceptional: false,
        }) => (target.clone(), value, *to),
        _ => return None,
    };
    let mut internal_names: Vec<String> = vec![rv_phi.clone()];
    if !matches!(rv_val, Expr::Lit(Lit::Undefined)) {
        let uname = temp_name(rv_val)?;
        // Allow either an immediately preceding `const u = undefined; rv_phi = u;`
        // or a function-wide hoisted `const v59 = undefined;` (`cx.undef_names`).
        let mut matched_adj_undef = false;
        if cur > 0 {
            let mut u_pos = cur - 1;
            while u_pos > 0 && is_noise(&pre_ls[u_pos]) {
                u_pos -= 1;
            }
            if matches!(
                &pre_ls[u_pos],
                Leaf::Raw(Stmt::Declare {
                    name,
                    value: Expr::Lit(Lit::Undefined),
                    ..
                }) if name == uname
            ) {
                internal_names.push(uname.to_string());
                cur = u_pos;
                matched_adj_undef = true;
            }
        }
        if !matched_adj_undef {
            if cx.undef_names.contains(uname) {
                if let Some(&vid) = cx.lit_env.get(uname) {
                    cand_consts.insert(vid);
                }
            } else {
                return None;
            }
        }
    }
    if cur == 0 {
        return None;
    }
    cur -= 1;
    while cur > 0 && is_noise(&pre_ls[cur]) {
        cur -= 1;
    }

    // 2. `next = it.next` or `next = it[v_next]` (`Declare` or `PhiAssign`).
    let (next_name, it_from_next) = match &pre_ls[cur] {
        Leaf::Raw(Stmt::Declare { name, value, .. }) => {
            let obj = match_prop_access(value, "next", &cx.str_env, cand_consts)?;
            (name.clone(), temp_name(obj)?.to_string())
        }
        Leaf::Raw(Stmt::PhiAssign {
            target,
            value,
            exceptional: false,
            ..
        }) => {
            let obj = match_prop_access(value, "next", &cx.str_env, cand_consts)?;
            (target.clone(), temp_name(obj)?.to_string())
        }
        _ => return None,
    };
    internal_names.push(next_name.clone());
    if cur == 0 {
        return None;
    }
    cur -= 1;
    while cur > 0 && is_noise(&pre_ls[cur]) {
        cur -= 1;
    }

    // 3. Optional `ThrowIfNotObject(it)`.
    if let Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) = &pre_ls[cur] {
        if temp_name(value) != Some(it_from_next.as_str()) || cur == 0 {
            return None;
        }
        cur -= 1;
        while cur > 0 && is_noise(&pre_ls[cur]) {
            cur -= 1;
        }
    }

    // 4. Iterator acquisition into `it_from_next`.
    fn assign_lhs_rhs(l: &Leaf) -> Option<(&str, &Expr)> {
        match l {
            Leaf::Raw(Stmt::Declare { name, value, .. }) => Some((name.as_str(), value)),
            Leaf::Raw(Stmt::PhiAssign {
                target,
                value,
                exceptional: false,
                ..
            }) => Some((target.as_str(), value)),
            _ => None,
        }
    }
    let (lhs_it, rhs_it) = assign_lhs_rhs(&pre_ls[cur])?;
    if lhs_it != it_from_next {
        return None;
    }
    internal_names.push(it_from_next.clone());

    // Hermes `v84`–`v96` `yield*` acquires the delegate iterator exclusively via
    // `[Symbol.iterator]` property lookup + call (never `Op::GetIterator`, which
    // belongs solely to `for..of` / `iter_insts`; #147).
    // Pattern B (`del[sym]()`) or Pattern C (`fn_t = del[sym]; Call { callee: fn_t, this: Some(del), args: [] }`).
    let (delegate_expr, sym_name, sym_prev_idx) = match rhs_it {
        Expr::Call {
            callee,
            this,
            args,
            kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
        } => {
            if let Expr::PropDyn { object, key } = callee.as_ref()
                && args.is_empty()
                && this.as_deref().is_none_or(|t| t == object.as_ref())
            {
                let sym_nm = temp_name(key)?.to_string();
                ((**object).clone(), sym_nm, cur.checked_sub(1)?)
            } else {
                let (fn_nm, del_arg) = if let Some(this_e) = this.as_deref()
                    && args.is_empty()
                {
                    (temp_name(callee.as_ref())?, this_e)
                } else {
                    return None;
                };
                let mut fn_idx = cur.checked_sub(1)?;
                while fn_idx > 0 && is_noise(&pre_ls[fn_idx]) {
                    fn_idx -= 1;
                }
                let (fn_lhs, fn_rhs) = assign_lhs_rhs(&pre_ls[fn_idx])?;
                if fn_lhs != fn_nm {
                    return None;
                }
                let Expr::PropDyn { object, key } = fn_rhs else {
                    return None;
                };
                if object.as_ref() != del_arg {
                    return None;
                }
                internal_names.push(fn_nm.to_string());
                let sym_nm = temp_name(key)?.to_string();
                (del_arg.clone(), sym_nm, fn_idx.checked_sub(1)?)
            }
        }
        _ => return None,
    };

    // Match `const sym = Symbol.iterator;` (and optional `const sym_ctor = Symbol;`).
    let mut sym_idx = sym_prev_idx;
    while sym_idx > 0 && is_noise(&pre_ls[sym_idx]) {
        sym_idx -= 1;
    }
    let (s_lhs, s_rhs) = assign_lhs_rhs(&pre_ls[sym_idx])?;
    if s_lhs != sym_name {
        return None;
    }
    let sym_obj = match_prop_access(s_rhs, "iterator", &cx.str_env, cand_consts)?;
    internal_names.push(sym_name);

    let mut keep_len = sym_idx;
    let sym_ok = match sym_obj {
        Expr::Ident(id) if id == "Symbol" => true,
        other
            if match_prop_access(other, "Symbol", &cx.str_env, cand_consts)
                .is_some_and(|o| matches!(o, Expr::GlobalThis)) =>
        {
            true
        }
        other => {
            if let Some(ctor_nm) = temp_name(other)
                && sym_idx > 0
            {
                let mut c_idx = sym_idx - 1;
                while c_idx > 0 && is_noise(&pre_ls[c_idx]) {
                    c_idx -= 1;
                }
                if let Some((c_lhs, c_rhs)) = assign_lhs_rhs(&pre_ls[c_idx])
                    && c_lhs == ctor_nm
                    && (matches!(c_rhs, Expr::Ident(id) if id == "Symbol")
                        || match_prop_access(c_rhs, "Symbol", &cx.str_env, cand_consts)
                            .is_some_and(|o| matches!(o, Expr::GlobalThis)))
                {
                    internal_names.push(ctor_nm.to_string());
                    keep_len = c_idx;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
    };
    if !sym_ok {
        return None;
    }

    Some(HbcYsSetup {
        keep_len,
        delegate_expr,
        it_name: it_from_next,
        next_name,
        rv_phi,
        outer_hdr_block,
        internal_names,
    })
}

fn match_hbc_ys_outer_header(
    hdr_ls: &[Leaf],
    it_name: &str,
    next_name: &str,
    rv_phi: &str,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<(String, Vec<String>, Vec<String>)> {
    let is_noise = |l: &Leaf| {
        matches!(l, Leaf::Raw(Stmt::Elided { .. }))
            || matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
            )
    };
    let mut k = 0usize;
    let mut saw_rv_decl = false;
    while k < hdr_ls.len() {
        match &hdr_ls[k] {
            Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == rv_phi => {
                saw_rv_decl = true;
                k += 1;
            }
            l if is_noise(l) => k += 1,
            _ => break,
        }
    }
    if !saw_rv_decl {
        return None;
    }
    // Receiver-bound `Call { callee: next, this: Some(it), args: [rv_phi] }`
    let res_name = match hdr_ls.get(k)? {
        Leaf::Raw(Stmt::Declare {
            name,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            ..
        })
        | Leaf::Raw(Stmt::PhiAssign {
            target: name,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            exceptional: false,
            ..
        }) => {
            let ok = temp_name(callee) == Some(next_name)
                && this.as_deref().and_then(temp_name) == Some(it_name)
                && args.len() == 1
                && temp_name(&args[0]) == Some(rv_phi);
            if !ok {
                return None;
            }
            name.clone()
        }
        _ => return None,
    };
    k += 1;
    while let Some(l) = hdr_ls.get(k) {
        if is_noise(l) {
            k += 1;
        } else if let Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) = l {
            if temp_name(value) != Some(res_name.as_str()) {
                return None;
            }
            k += 1;
        } else {
            break;
        }
    }
    let mut done_names = Vec::new();
    match hdr_ls.get(k)? {
        Leaf::Raw(Stmt::Declare { name, value, .. })
            if expr_prop_key_matches(value, &res_name, "done", &cx.str_env, cand_consts) =>
        {
            done_names.push(name.clone());
            k += 1;
        }
        _ => return None,
    }
    while hdr_ls.get(k).is_some_and(is_noise) {
        k += 1;
    }
    if let Some(Leaf::Raw(Stmt::Declare {
        name,
        value:
            Expr::Call {
                callee,
                this: None,
                args,
                ..
            },
        ..
    })) = hdr_ls.get(k)
        && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
        && args.len() == 1
        && temp_name(&args[0]).is_some_and(|n| done_names.iter().any(|d| d == n))
    {
        done_names.push(name.clone());
        k += 1;
    }
    while hdr_ls.get(k).is_some_and(is_noise) {
        k += 1;
    }
    if k != hdr_ls.len() {
        return None;
    }
    Some((res_name, done_names, Vec::new()))
}

fn strip_cond_polarity(cond: &Expr) -> (&Expr, bool) {
    let mut e = cond;
    let mut pos = true;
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
                pos = !pos;
                e = operand;
            }
            _ => break,
        }
    }
    (e, pos)
}

fn match_hbc_done_break_arm(
    done_arm: &[SNode],
    res_name: &str,
    outer_label: Option<&str>,
    inner_exit_label: Option<&str>,
) -> Option<Option<String>> {
    let sig: Vec<&SNode> = done_arm
        .iter()
        .filter(|n| !is_non_marker_honest(n))
        .collect();
    let (SNode::Break { label: brk_lbl }, head_stmts) = sig.split_last()? else {
        return None;
    };
    if let Some(iel) = inner_exit_label {
        if brk_lbl.as_deref() != Some(iel) {
            return None;
        }
    } else if let Some(bl) = brk_lbl.as_deref()
        && outer_label != Some(bl)
    {
        return None;
    }
    if head_stmts.is_empty() {
        return Some(None);
    }
    let mut out_phi: Option<String> = None;
    for hn in head_stmts {
        let SNode::Stmts(ls) = hn else {
            return None;
        };
        for l in ls {
            match l {
                Leaf::Raw(Stmt::Elided { .. }) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value,
                    exceptional: false,
                    ..
                }) if out_phi.is_none() && temp_name(value) == Some(res_name) => {
                    out_phi = Some(target.clone());
                }
                _ => return None,
            }
        }
    }
    Some(Some(out_phi?))
}

fn peel_enclosing_trys_slice<'a>(
    nodes: &'a [SNode],
    enclosing: EnclosingTryEnv<'_>,
) -> Vec<&'a SNode> {
    let refs: Vec<&'a SNode> = nodes.iter().collect();
    peel_enclosing_trys_refs(&refs, enclosing)
}

fn peel_enclosing_trys_refs<'a>(
    nodes: &[&'a SNode],
    enclosing: EnclosingTryEnv<'_>,
) -> Vec<&'a SNode> {
    let mut out: Vec<&'a SNode> = Vec::new();
    let mut stack: Vec<&'a SNode> = nodes.iter().rev().copied().collect();
    let mut pending_honest_reg: Option<u32> = None;
    while let Some(n) = stack.pop() {
        if let SNode::Honest(h) = n
            && !h.starts_with(YS_CLEANUP_MARKER_PREFIX)
        {
            if let Some((rid, _)) = parse_try_region_tag(h) {
                pending_honest_reg = Some(rid);
            }
            continue;
        }
        let prev_reg = pending_honest_reg.take();
        if let SNode::Try {
            body,
            catches,
            finally: None,
            ..
        } = n
        {
            let own_reg = extract_try_region_info(n).map(|(r, _)| r).or(prev_reg);
            let reg_dup =
                own_reg.is_some_and(|r| enclosing.region_counts.get(&r).copied().unwrap_or(0) > 0);
            let catch_dup = !catches.is_empty() && {
                let cc = canon_catches_deep(catches);
                enclosing.catches.iter().any(|ec| ec == &cc)
            };
            let fin_dup = catches.len() == 1
                && !enclosing.finallys.is_empty()
                && extract_f_before_rethrow(&catches[0]).is_some_and(|f| {
                    let fc = canon_nodes_deep(&f);
                    enclosing.finallys.iter().any(|ef| ef == &fc)
                });
            if reg_dup || catch_dup || fin_dup {
                for child in body.iter().rev() {
                    stack.push(child);
                }
                continue;
            }
        }
        out.push(n);
    }
    out
}

fn match_yield_into_phi(
    ls: &[Leaf],
    expected_yield_arg: &str,
) -> Option<(ValueId, String, String, erek_ir::BlockId)> {
    let mut clean: Vec<&Leaf> = ls
        .iter()
        .filter(|l| {
            !matches!(l, Leaf::Raw(Stmt::Elided { .. }))
                && !matches!(
                    l,
                    Leaf::Raw(Stmt::PhiAssign {
                        exceptional: true,
                        value,
                        ..
                    }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                )
        })
        .collect();
    if clean.len() != 2 {
        return None;
    }
    let second = clean.pop()?;
    let first = clean.pop()?;
    let (y_vid, y_name) = match first {
        Leaf::Raw(Stmt::Declare {
            name,
            value: Expr::Yield { value },
            value_id,
            ..
        }) if temp_name(value) == Some(expected_yield_arg) => (*value_id, name.clone()),
        _ => return None,
    };
    let (iphi, to_block) = match second {
        Leaf::Raw(Stmt::PhiAssign {
            target,
            value,
            to,
            exceptional: false,
        }) if temp_name(value) == Some(y_name.as_str()) => (target.clone(), *to),
        _ => return None,
    };
    Some((y_vid, y_name, iphi, to_block))
}

fn match_prop_access<'a>(
    e: &'a Expr,
    key_str: &str,
    str_env: &BTreeMap<String, (ValueId, String)>,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<&'a Expr> {
    match e {
        Expr::PropName { object, name, .. } if name == key_str => Some(object.as_ref()),
        Expr::PropDyn { object, key } => match key.as_ref() {
            Expr::Lit(Lit::String(s)) if s == key_str => Some(object.as_ref()),
            other => {
                let knm = temp_name(other)?;
                let (vid, s) = str_env.get(knm)?;
                if s == key_str {
                    cand_consts.insert(*vid);
                    Some(object.as_ref())
                } else {
                    None
                }
            }
        },
        _ => None,
    }
}

fn expr_prop_key_matches(
    e: &Expr,
    obj_name: &str,
    key_str: &str,
    str_env: &BTreeMap<String, (ValueId, String)>,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    match_prop_access(e, key_str, str_env, cand_consts).and_then(temp_name) == Some(obj_name)
}

fn check_lit_temp(
    nm: &str,
    local_lits: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    if local_lits.contains(nm) {
        true
    } else if let Some(&vid) = cx.lit_env.get(nm) {
        cand_consts.insert(vid);
        true
    } else {
        false
    }
}

fn check_nullish_temp(
    nm: &str,
    local_nullish: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    if local_nullish.contains(nm) {
        true
    } else if cx.nullish_names.contains(nm) {
        if let Some(&vid) = cx.lit_env.get(nm) {
            cand_consts.insert(vid);
        }
        true
    } else {
        false
    }
}

fn check_undef_temp(
    nm: &str,
    local_undefs: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    if local_undefs.contains(nm) {
        true
    } else if cx.undef_names.contains(nm) {
        if let Some(&vid) = cx.lit_env.get(nm) {
            cand_consts.insert(vid);
        }
        true
    } else {
        false
    }
}

fn is_hbc_protocol_cond_expr(
    cond: &Expr,
    subjects: &BTreeSet<String>,
    local_lit_temps: &BTreeSet<String>,
    local_nullish_temps: &BTreeSet<String>,
    boolean_ctors: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    let mut saw_subject = false;
    let mut stack = vec![cond];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Unary {
                op:
                    UnOp::TypeOf
                    | UnOp::LogicalNot
                    | UnOp::IsTrue
                    | UnOp::IsFalse
                    | UnOp::JumpEqz
                    | UnOp::JumpNez,
                operand,
            } => stack.push(operand),
            Expr::Logical { left, right, .. }
            | Expr::Compare {
                op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Compare {
                op: CmpOp::Eq | CmpOp::NotEq,
                left,
                right,
            } => {
                let left_nullish = crate::expr::is_nullish_lit(left)
                    || matches!(left.as_ref(), Expr::Ident(id) if id == "undefined")
                    || temp_name(left).is_some_and(|nm| {
                        check_nullish_temp(nm, local_nullish_temps, cx, cand_consts)
                    });
                let right_nullish = crate::expr::is_nullish_lit(right)
                    || matches!(right.as_ref(), Expr::Ident(id) if id == "undefined")
                    || temp_name(right).is_some_and(|nm| {
                        check_nullish_temp(nm, local_nullish_temps, cx, cand_consts)
                    });
                if !left_nullish && !right_nullish {
                    return false;
                }
                stack.push(right);
                stack.push(left);
            }
            Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
            } if args.len() == 1
                && (matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
                    || temp_name(callee).is_some_and(|t| boolean_ctors.contains(t))) =>
            {
                stack.push(&args[0]);
            }
            Expr::Lit(_) => {}
            Expr::Ident(id) if id == "undefined" => {
                if subjects.contains(id) {
                    saw_subject = true;
                }
            }
            Expr::Temp { .. } | Expr::Ident(_) => {
                let Some(nm) = temp_name(cur) else {
                    return false;
                };
                if subjects.contains(nm) {
                    saw_subject = true;
                } else if !check_lit_temp(nm, local_lit_temps, cx, cand_consts) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    saw_subject
}

fn is_hbc_type_error_call_expr(
    e: &Expr,
    type_error_ctors: &BTreeSet<String>,
    throw_type_error_fns: &BTreeSet<String>,
    local_lit_temps: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<bool> {
    let Expr::Call {
        callee,
        this,
        args,
        kind:
            erek_ir::op::CallKind::New | erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
    } = e
    else {
        return None;
    };
    let is_throw_helper = match callee.as_ref() {
        Expr::Ident(id) if id == "TypeError" => false,
        Expr::Ident(id) if id == "throwTypeError" => true,
        other
            if match_prop_access(other, "TypeError", &cx.str_env, cand_consts)
                .is_some_and(|o| matches!(o, Expr::GlobalThis)) =>
        {
            false
        }
        other
            if match_prop_access(other, "throwTypeError", &cx.str_env, cand_consts)
                .is_some_and(|o| matches!(o, Expr::GlobalThis)) =>
        {
            true
        }
        other => {
            let nm = temp_name(other)?;
            if type_error_ctors.contains(nm) {
                false
            } else if throw_type_error_fns.contains(nm) {
                true
            } else {
                return None;
            }
        }
    };
    if let Some(t) = this.as_deref() {
        let this_ok = matches!(t, Expr::Lit(Lit::Undefined) | Expr::GlobalThis)
            || matches!(t, Expr::Ident(h) if h == "undefined")
            || temp_name(t).is_some_and(|nm| check_lit_temp(nm, local_lit_temps, cx, cand_consts));
        if !this_ok {
            return None;
        }
    }
    if args.len() > 1
        || !args.iter().all(|a| {
            matches!(a, Expr::Lit(_))
                || temp_name(a).is_some_and(|t| check_lit_temp(t, local_lit_temps, cx, cand_consts))
        })
    {
        return None;
    }
    Some(is_throw_helper)
}

fn match_undefined_test_any<'a>(
    node: &'a SNode,
    candidates: &BTreeSet<String>,
    local_undefs: &BTreeSet<String>,
    local_nullish: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<(String, &'a [SNode], &'a [SNode])> {
    let mut is_undef_side = |e: &Expr, loose: bool| -> bool {
        matches!(e, Expr::Lit(Lit::Undefined))
            || (loose && crate::expr::is_nullish_lit(e))
            || matches!(e, Expr::Ident(id) if id == "undefined")
            || temp_name(e).is_some_and(|nm| {
                if loose {
                    check_nullish_temp(nm, local_nullish, cx, cand_consts)
                } else {
                    check_undef_temp(nm, local_undefs, cx, cand_consts)
                }
            })
    };
    match node {
        SNode::If {
            cond,
            then,
            otherwise,
        } => {
            let (inner, mut pos) = strip_cond_polarity(cond);
            let Expr::Compare { op, left, right } = inner else {
                return None;
            };
            let (is_eq, loose) = match op {
                CmpOp::StrictEq => (true, false),
                CmpOp::Eq => (true, true),
                CmpOp::StrictNotEq => (false, false),
                CmpOp::NotEq => (false, true),
                _ => return None,
            };
            if !is_eq {
                pos = !pos;
            }
            let tested = if is_undef_side(left, loose) {
                temp_name(right)?
            } else if is_undef_side(right, loose) {
                temp_name(left)?
            } else {
                return None;
            };
            if !candidates.contains(tested) {
                return None;
            }
            let (u_arm, d_arm) = if pos {
                (then.as_slice(), otherwise.as_slice())
            } else {
                (otherwise.as_slice(), then.as_slice())
            };
            Some((tested.to_string(), u_arm, d_arm))
        }
        SNode::Switch { disc, cases } if cases.len() == 2 => {
            let tested = temp_name(disc)?;
            if !candidates.contains(tested) {
                return None;
            }
            let undef_case = cases
                .iter()
                .find(|c| c.tests.len() == 1 && is_undef_side(&c.tests[0], false))?;
            let def_case = cases.iter().find(|c| c.tests.is_empty())?;
            Some((
                tested.to_string(),
                undef_case.body.as_slice(),
                def_case.body.as_slice(),
            ))
        }
        _ => None,
    }
}

fn peel_trys_and_wrappers<'a>(
    nodes: &[&'a SNode],
    enclosing: EnclosingTryEnv<'_>,
    wrapper_labels: &mut BTreeSet<&'a str>,
) -> Vec<&'a SNode> {
    let mut cur = peel_enclosing_trys_refs(nodes, enclosing);
    loop {
        match cur.as_slice() {
            [SNode::Block(body)] => {
                cur = peel_enclosing_trys_slice(body, enclosing);
            }
            [SNode::Labeled { label, body }] => {
                wrapper_labels.insert(label.as_str());
                cur = peel_enclosing_trys_slice(body, enclosing);
            }
            _ => return cur,
        }
    }
}

/// Structurally verify the Hermes `.throw()` catch block on `region 0` (#147),
/// returning any tail-duplicated post-loop exit slice (if present inside `if (done_t)`),
/// internal temp names defined inside the catch, and the resume-dispatch `BlockId`
/// targeted by `not_done`'s `inner_phi` `PhiAssign`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal .throw()-catch verifier validates iterator/phi bindings against enclosing Try context"
)]
fn verify_hbc_throw_catch(
    catches: &[CatchClause],
    it_name: &str,
    inner_phi: &str,
    out_phi: &str,
    outer_label: Option<&str>,
    outer_exit_label: Option<&str>,
    enclosing: EnclosingTryEnv<'_>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<(Option<Vec<SNode>>, Vec<String>, erek_ir::BlockId)> {
    let [catch] = catches else {
        return None;
    };
    let err_b = catch.binding.as_deref()?;
    let mut internals: Vec<String> = Vec::new();
    let mut local_phi_decls: BTreeSet<String> = BTreeSet::new();
    let mut throw_m_temps: BTreeSet<String> = BTreeSet::new();
    let mut close_m_temps: BTreeSet<String> = BTreeSet::new();
    let mut close_res_names: BTreeSet<String> = BTreeSet::new();
    let mut lit_temps: BTreeSet<String> = BTreeSet::new();
    let mut nullish_temps: BTreeSet<String> = BTreeSet::new();
    let mut local_undefs: BTreeSet<String> = BTreeSet::new();
    let mut err_temps: BTreeSet<String> = [err_b.to_string()].into_iter().collect();
    let mut type_error_ctors: BTreeSet<String> = BTreeSet::new();
    let mut boolean_ctors: BTreeSet<String> = BTreeSet::new();
    let mut throw_type_error_fns: BTreeSet<String> = BTreeSet::new();
    let mut type_error_insts: BTreeSet<String> = BTreeSet::new();

    // Pass 1: collect internal method/literal/ctor/error temps inside `catch.body`.
    walk_leaves(&catch.body, &mut |l| match l {
        Leaf::Raw(Stmt::CatchBind { name, .. }) => {
            err_temps.insert(name.clone());
            if name != inner_phi && name != out_phi {
                internals.push(name.clone());
            }
        }
        Leaf::Raw(Stmt::Declare { name, value, .. }) => {
            if expr_prop_key_matches(value, it_name, "throw", &cx.str_env, cand_consts) {
                throw_m_temps.insert(name.clone());
            } else if expr_prop_key_matches(value, it_name, "return", &cx.str_env, cand_consts) {
                close_m_temps.insert(name.clone());
            } else if let Expr::Lit(lit) = value {
                lit_temps.insert(name.clone());
                if matches!(lit, Lit::Undefined) {
                    local_undefs.insert(name.clone());
                }
                if crate::expr::is_nullish_lit(value) {
                    nullish_temps.insert(name.clone());
                }
            } else if matches!(value, Expr::Ident(id) if id == "TypeError")
                || match_prop_access(value, "TypeError", &cx.str_env, cand_consts)
                    .is_some_and(|o| matches!(o, Expr::GlobalThis))
            {
                type_error_ctors.insert(name.clone());
            } else if matches!(value, Expr::Ident(id) if id == "Boolean")
                || match_prop_access(value, "Boolean", &cx.str_env, cand_consts)
                    .is_some_and(|o| matches!(o, Expr::GlobalThis))
            {
                boolean_ctors.insert(name.clone());
            } else if matches!(value, Expr::Ident(id) if id == "throwTypeError")
                || match_prop_access(value, "throwTypeError", &cx.str_env, cand_consts)
                    .is_some_and(|o| matches!(o, Expr::GlobalThis))
            {
                throw_type_error_fns.insert(name.clone());
            }
            if name != inner_phi && name != out_phi {
                internals.push(name.clone());
            }
        }
        Leaf::Raw(Stmt::PhiAssign {
            target: name,
            value,
            ..
        }) => {
            if expr_prop_key_matches(value, it_name, "throw", &cx.str_env, cand_consts) {
                throw_m_temps.insert(name.clone());
            } else if expr_prop_key_matches(value, it_name, "return", &cx.str_env, cand_consts) {
                close_m_temps.insert(name.clone());
            }
            if name != inner_phi && name != out_phi {
                internals.push(name.clone());
            }
        }
        Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
            local_phi_decls.insert(name.clone());
            if name != inner_phi && name != out_phi {
                internals.push(name.clone());
            }
        }
        _ => {}
    });
    if throw_m_temps.is_empty() {
        return None;
    }

    // Transitive temp aliases across nullish phi joins and helper lookups.
    loop {
        let mut grew = false;
        walk_leaves(&catch.body, &mut |l| match l {
            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                if let Some(src) = temp_name(value) {
                    if throw_m_temps.contains(src) && throw_m_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if close_m_temps.contains(src) && close_m_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if check_lit_temp(src, &lit_temps, cx, cand_consts)
                        && lit_temps.insert(name.clone())
                    {
                        grew = true;
                    }
                    if check_nullish_temp(src, &nullish_temps, cx, cand_consts)
                        && nullish_temps.insert(name.clone())
                    {
                        grew = true;
                    }
                    if check_undef_temp(src, &local_undefs, cx, cand_consts)
                        && local_undefs.insert(name.clone())
                    {
                        grew = true;
                    }
                    if err_temps.contains(src) && err_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if type_error_ctors.contains(src) && type_error_ctors.insert(name.clone()) {
                        grew = true;
                    }
                    if boolean_ctors.contains(src) && boolean_ctors.insert(name.clone()) {
                        grew = true;
                    }
                    if throw_type_error_fns.contains(src)
                        && throw_type_error_fns.insert(name.clone())
                    {
                        grew = true;
                    }
                }
            }
            Leaf::Raw(Stmt::PhiAssign {
                target: name,
                value,
                ..
            }) => {
                if let Some(src) = temp_name(value) {
                    if throw_m_temps.contains(src) && throw_m_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if close_m_temps.contains(src) && close_m_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if err_temps.contains(src) && err_temps.insert(name.clone()) {
                        grew = true;
                    }
                }
            }
            _ => {}
        });
        if !grew {
            break;
        }
    }

    let mut wrapper_labels: BTreeSet<&str> = BTreeSet::new();
    let catch_refs: Vec<&SNode> = catch.body.iter().collect();
    let catch_nodes = peel_trys_and_wrappers(&catch_refs, enclosing, &mut wrapper_labels);
    if catch_nodes.len() < 2 {
        return None;
    }

    // Locate the `throw_m_phi === undefined` (or `== null`) dispatch.
    let mut found_dispatch: Option<(usize, &[SNode], &[SNode])> = None;
    for (idx, &cn) in catch_nodes.iter().enumerate().skip(1) {
        if let Some((_, u_arm, d_arm)) = match_undefined_test_any(
            cn,
            &throw_m_temps,
            &local_undefs,
            &nullish_temps,
            cx,
            cand_consts,
        ) {
            found_dispatch = Some((idx, u_arm, d_arm));
        }
    }
    let (dispatch_idx, undef_arm, inline_def_arm) = found_dispatch?;

    // 1. Prefix before dispatch: strictly 1 `it["throw"]` lookup + pure nullish
    //    coalescing into `throw_m_phi` (0 calls, 0 yields, 0 throws, 0 `.return` lookups).
    let prefix_peeled = peel_enclosing_trys_refs(&catch_nodes[..dispatch_idx], enclosing);
    let mut throw_lookup_count = 0usize;
    let mut pstack: Vec<Vec<&SNode>> = vec![prefix_peeled];
    while let Some(pseq) = pstack.pop() {
        for pn in pseq {
            match pn {
                pn if is_non_marker_honest(pn) => {}
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. }
                                | Stmt::CatchBind { .. }
                                | Stmt::Unreachable
                                | Stmt::Elided { .. },
                            ) => {}
                            Leaf::Raw(Stmt::PhiAssign {
                                exceptional: true,
                                value,
                                ..
                            }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                value,
                            ) => {}
                            Leaf::Raw(Stmt::PhiAssign {
                                target,
                                value,
                                exceptional: false,
                                ..
                            }) => {
                                let target_ok = local_phi_decls.contains(target);
                                let val_ok = crate::expr::is_nullish_lit(value)
                                    || temp_name(value).is_some_and(|src| {
                                        throw_m_temps.contains(src)
                                            || err_temps.contains(src)
                                            || check_lit_temp(src, &lit_temps, cx, cand_consts)
                                    });
                                if !target_ok || !val_ok {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                if expr_prop_key_matches(
                                    value,
                                    it_name,
                                    "throw",
                                    &cx.str_env,
                                    cand_consts,
                                ) {
                                    throw_lookup_count += 1;
                                } else if matches!(value, Expr::Lit(_))
                                    || (matches!(
                                        value,
                                        Expr::Ident(id)
                                            if matches!(
                                                id.as_str(),
                                                "TypeError"
                                                    | "Boolean"
                                                    | "throwTypeError"
                                                    | "undefined"
                                            ) || id == it_name
                                                || err_temps.contains(id)
                                    ))
                                    || temp_name(value).is_some_and(|src| {
                                        src == it_name
                                            || err_temps.contains(src)
                                            || throw_m_temps.contains(src)
                                            || check_lit_temp(src, &lit_temps, cx, cand_consts)
                                            || type_error_ctors.contains(src)
                                            || boolean_ctors.contains(src)
                                            || throw_type_error_fns.contains(src)
                                    })
                                    || match_prop_access(
                                        value,
                                        "prototype",
                                        &cx.str_env,
                                        cand_consts,
                                    )
                                    .is_some_and(|object| {
                                        matches!(object, Expr::Ident(id) if id == "TypeError")
                                            || temp_name(object)
                                                .is_some_and(|t| type_error_ctors.contains(t))
                                    })
                                    || [
                                        "TypeError",
                                        "Boolean",
                                        "throwTypeError",
                                        "Object",
                                        "Symbol",
                                        "undefined",
                                    ]
                                    .iter()
                                    .any(|g| {
                                        match_prop_access(value, g, &cx.str_env, cand_consts)
                                            .is_some_and(|o| matches!(o, Expr::GlobalThis))
                                    })
                                {
                                } else if is_hbc_protocol_cond_expr(
                                    value,
                                    &throw_m_temps,
                                    &lit_temps,
                                    &nullish_temps,
                                    &boolean_ctors,
                                    cx,
                                    cand_consts,
                                ) {
                                    throw_m_temps.insert(name.clone());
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
                    if !is_hbc_protocol_cond_expr(
                        cond,
                        &throw_m_temps,
                        &lit_temps,
                        &nullish_temps,
                        &boolean_ctors,
                        cx,
                        cand_consts,
                    ) {
                        return None;
                    }
                    pstack.push(peel_enclosing_trys_slice(otherwise, enclosing));
                    pstack.push(peel_enclosing_trys_slice(then, enclosing));
                }
                SNode::Switch { disc, cases } => {
                    let disc_ok = temp_name(disc).is_some_and(|t| throw_m_temps.contains(t));
                    let tests_ok = cases.iter().all(|c| {
                        c.tests.iter().all(|t| {
                            crate::expr::is_nullish_lit(t)
                                || matches!(t, Expr::Ident(id) if id == "undefined")
                                || temp_name(t).is_some_and(|nm| {
                                    check_nullish_temp(nm, &nullish_temps, cx, cand_consts)
                                })
                        })
                    });
                    if !disc_ok || !tests_ok {
                        return None;
                    }
                    for c in cases.iter().rev() {
                        pstack.push(peel_enclosing_trys_slice(&c.body, enclosing));
                    }
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => {
                    pstack.push(peel_enclosing_trys_slice(body, enclosing));
                }
                SNode::Break { .. } => {}
                _ => return None,
            }
        }
    }
    if throw_lookup_count != 1 {
        return None;
    }

    // 2. `undef_arm`: optional `IteratorClose(it)` (<= 1 `it["return"]` lookup,
    //    <= 1 `close_m.call(it)` call, optional `ThrowIfNotObject(close_res)` strictly
    //    on `close_res`, 0 `.throw` calls, 0 yields), ending unconditionally in
    //    exactly 1 `TypeError` construction/helper call + `Throw`!
    let mut undef_inner_labels: BTreeSet<&str> = BTreeSet::new();
    let undef_refs: Vec<&SNode> = undef_arm.iter().collect();
    let undef_peeled = peel_trys_and_wrappers(&undef_refs, enclosing, &mut undef_inner_labels);
    let mut ret_lookup_count = 0usize;
    let mut close_call_count = 0usize;
    let mut type_error_call_count = 0usize;
    let mut type_error_throw_count = 0usize;
    let mut close_subjects: BTreeSet<String> = close_m_temps.clone();

    let is_close_call_expr = |call_e: &Expr, close_m: &BTreeSet<String>| -> bool {
        match call_e {
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } => temp_name(obj) == Some(it_name),
            Expr::Call {
                callee,
                this,
                args,
                kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
            } => {
                temp_name(callee).is_some_and(|t| close_m.contains(t))
                    && this.as_deref().and_then(temp_name) == Some(it_name)
                    && args.is_empty()
            }
            _ => false,
        }
    };

    enum UndefStep<'a> {
        Nodes(Vec<&'a SNode>),
        PopLabel(&'a str),
        PopSwitch,
    }
    let mut active_undef_labels: BTreeSet<&str> = BTreeSet::new();
    let mut undef_switch_depth = 0usize;
    let mut ustack = vec![UndefStep::Nodes(undef_peeled.clone())];
    while let Some(ustep) = ustack.pop() {
        match ustep {
            UndefStep::PopLabel(lbl) => {
                active_undef_labels.remove(lbl);
            }
            UndefStep::PopSwitch => {
                undef_switch_depth = undef_switch_depth.saturating_sub(1);
            }
            UndefStep::Nodes(useq) => {
                for un in useq {
                    match un {
                        un if is_non_marker_honest(un) => {}
                        SNode::Stmts(ls) => {
                            for l in ls {
                                match l {
                                    Leaf::Raw(
                                        Stmt::PhiDecl { .. }
                                        | Stmt::CatchBind { .. }
                                        | Stmt::Unreachable
                                        | Stmt::Elided { .. },
                                    ) => {}
                                    Leaf::Raw(Stmt::PhiAssign {
                                        exceptional: true,
                                        value,
                                        ..
                                    }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                        value,
                                    ) => {}
                                    Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) => {
                                        if !temp_name(value).is_some_and(|t| {
                                            close_res_names.contains(t) || t == it_name
                                        }) {
                                            return None;
                                        }
                                    }
                                    Leaf::Raw(Stmt::Expr(expr)) => {
                                        if is_close_call_expr(expr, &close_m_temps) {
                                            close_call_count += 1;
                                        } else if is_hbc_type_error_call_expr(
                                            expr,
                                            &type_error_ctors,
                                            &throw_type_error_fns,
                                            &lit_temps,
                                            cx,
                                            cand_consts,
                                        ) == Some(true)
                                        {
                                            type_error_call_count += 1;
                                            type_error_throw_count += 1;
                                        } else if match_prop_access(
                                            expr,
                                            "prototype",
                                            &cx.str_env,
                                            cand_consts,
                                        )
                                        .is_some_and(|object| {
                                            matches!(object, Expr::Ident(id) if id == "TypeError")
                                                || temp_name(object)
                                                    .is_some_and(|t| type_error_ctors.contains(t))
                                        }) {
                                        } else {
                                            return None;
                                        }
                                    }
                                    Leaf::Raw(Stmt::Throw(thrown_e)) => {
                                        if let Some(is_helper) = is_hbc_type_error_call_expr(
                                            thrown_e,
                                            &type_error_ctors,
                                            &throw_type_error_fns,
                                            &lit_temps,
                                            cx,
                                            cand_consts,
                                        ) {
                                            let _ = is_helper;
                                            type_error_call_count += 1;
                                            type_error_throw_count += 1;
                                        } else if temp_name(thrown_e)
                                            .is_some_and(|t| type_error_insts.contains(t))
                                        {
                                            type_error_throw_count += 1;
                                        } else {
                                            return None;
                                        }
                                    }
                                    Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                        if expr_prop_key_matches(
                                            value,
                                            it_name,
                                            "return",
                                            &cx.str_env,
                                            cand_consts,
                                        ) {
                                            ret_lookup_count += 1;
                                            close_m_temps.insert(name.clone());
                                            close_subjects.insert(name.clone());
                                        } else if is_close_call_expr(value, &close_m_temps) {
                                            close_call_count += 1;
                                            close_res_names.insert(name.clone());
                                            close_subjects.insert(name.clone());
                                        } else if let Some(is_helper) = is_hbc_type_error_call_expr(
                                            value,
                                            &type_error_ctors,
                                            &throw_type_error_fns,
                                            &lit_temps,
                                            cx,
                                            cand_consts,
                                        ) {
                                            type_error_call_count += 1;
                                            if is_helper {
                                                type_error_throw_count += 1;
                                            } else {
                                                type_error_insts.insert(name.clone());
                                            }
                                        } else if matches!(value, Expr::Lit(_))
                                            || (matches!(
                                                value,
                                                Expr::Ident(id)
                                                    if matches!(
                                                        id.as_str(),
                                                        "TypeError"
                                                            | "Boolean"
                                                            | "throwTypeError"
                                                            | "undefined"
                                                    ) || id == it_name
                                            ))
                                            || match_prop_access(
                                                value,
                                                "prototype",
                                                &cx.str_env,
                                                cand_consts,
                                            )
                                            .is_some_and(|object| {
                                                matches!(
                                                    object,
                                                    Expr::Ident(id) if id == "TypeError"
                                                ) || temp_name(object)
                                                    .is_some_and(|t| type_error_ctors.contains(t))
                                            })
                                            || [
                                                "TypeError",
                                                "Boolean",
                                                "throwTypeError",
                                                "Object",
                                                "Symbol",
                                                "undefined",
                                            ]
                                            .iter()
                                            .any(|g| {
                                                match_prop_access(
                                                    value,
                                                    g,
                                                    &cx.str_env,
                                                    cand_consts,
                                                )
                                                .is_some_and(|o| matches!(o, Expr::GlobalThis))
                                            })
                                        {
                                        } else if let Some(src) = temp_name(value) {
                                            let known = src == it_name
                                                || close_m_temps.contains(src)
                                                || close_res_names.contains(src)
                                                || check_lit_temp(src, &lit_temps, cx, cand_consts)
                                                || type_error_ctors.contains(src)
                                                || type_error_insts.contains(src)
                                                || boolean_ctors.contains(src)
                                                || throw_type_error_fns.contains(src)
                                                || close_subjects.contains(src);
                                            if !known {
                                                return None;
                                            }
                                            if close_res_names.contains(src) {
                                                close_res_names.insert(name.clone());
                                            }
                                            if type_error_insts.contains(src) {
                                                type_error_insts.insert(name.clone());
                                            }
                                            if close_subjects.contains(src) {
                                                close_subjects.insert(name.clone());
                                            }
                                        } else if is_hbc_protocol_cond_expr(
                                            value,
                                            &close_subjects,
                                            &lit_temps,
                                            &nullish_temps,
                                            &boolean_ctors,
                                            cx,
                                            cand_consts,
                                        ) {
                                            close_subjects.insert(name.clone());
                                        } else {
                                            return None;
                                        }
                                    }
                                    Leaf::Raw(Stmt::PhiAssign {
                                        target,
                                        value,
                                        exceptional: false,
                                        ..
                                    }) => {
                                        if !local_phi_decls.contains(target) {
                                            return None;
                                        }
                                        if is_close_call_expr(value, &close_m_temps) {
                                            close_call_count += 1;
                                            close_res_names.insert(target.clone());
                                            close_subjects.insert(target.clone());
                                        } else if crate::expr::is_nullish_lit(value)
                                            || temp_name(value).is_some_and(|src| {
                                                close_m_temps.contains(src)
                                                    || close_res_names.contains(src)
                                                    || check_lit_temp(
                                                        src,
                                                        &lit_temps,
                                                        cx,
                                                        cand_consts,
                                                    )
                                            })
                                        {
                                            if temp_name(value)
                                                .is_some_and(|s| close_res_names.contains(s))
                                            {
                                                close_res_names.insert(target.clone());
                                            }
                                            close_subjects.insert(target.clone());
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
                            if !is_hbc_protocol_cond_expr(
                                cond,
                                &close_subjects,
                                &lit_temps,
                                &nullish_temps,
                                &boolean_ctors,
                                cx,
                                cand_consts,
                            ) {
                                return None;
                            }
                            ustack.push(UndefStep::Nodes(peel_enclosing_trys_slice(
                                otherwise, enclosing,
                            )));
                            ustack
                                .push(UndefStep::Nodes(peel_enclosing_trys_slice(then, enclosing)));
                        }
                        SNode::Switch { disc, cases } => {
                            let disc_ok =
                                temp_name(disc).is_some_and(|t| close_subjects.contains(t));
                            let tests_ok = cases.iter().all(|c| {
                                c.tests.iter().all(|t| {
                                    crate::expr::is_nullish_lit(t)
                                        || matches!(t, Expr::Ident(id) if id == "undefined")
                                        || temp_name(t).is_some_and(|nm| {
                                            check_nullish_temp(nm, &nullish_temps, cx, cand_consts)
                                        })
                                })
                            });
                            if !disc_ok || !tests_ok {
                                return None;
                            }
                            undef_switch_depth += 1;
                            ustack.push(UndefStep::PopSwitch);
                            for c in cases.iter().rev() {
                                ustack.push(UndefStep::Nodes(peel_enclosing_trys_slice(
                                    &c.body, enclosing,
                                )));
                            }
                        }
                        SNode::Block(body) => {
                            ustack
                                .push(UndefStep::Nodes(peel_enclosing_trys_slice(body, enclosing)));
                        }
                        SNode::Labeled { label, body } => {
                            active_undef_labels.insert(label.as_str());
                            ustack.push(UndefStep::PopLabel(label.as_str()));
                            ustack
                                .push(UndefStep::Nodes(peel_enclosing_trys_slice(body, enclosing)));
                        }
                        SNode::Break { label: None } if undef_switch_depth > 0 => {}
                        SNode::Break { label: Some(lbl) }
                            if active_undef_labels.contains(lbl.as_str()) => {}
                        _ => return None,
                    }
                }
            }
        }
    }
    if ret_lookup_count > 1
        || close_call_count > 1
        || type_error_call_count != 1
        || type_error_throw_count != 1
    {
        return None;
    }
    // Verify `undef_peeled` ends unconditionally in the single `TypeError` throw / helper call.
    let last_undef_sig = undef_peeled
        .iter()
        .rev()
        .find(|n| !is_non_marker_honest(n))?;
    let undef_ends_in_te = match last_undef_sig {
        SNode::Stmts(ls) => {
            let last_leaf = ls.iter().rev().find(|l| {
                !matches!(l, Leaf::Raw(Stmt::Unreachable | Stmt::Elided { .. }))
                    && !matches!(
                        l,
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                    )
            });
            match last_leaf {
                Some(Leaf::Raw(Stmt::Throw(thrown_e))) => {
                    is_hbc_type_error_call_expr(
                        thrown_e,
                        &type_error_ctors,
                        &throw_type_error_fns,
                        &lit_temps,
                        cx,
                        cand_consts,
                    )
                    .is_some()
                        || temp_name(thrown_e).is_some_and(|t| type_error_insts.contains(t))
                }
                Some(Leaf::Raw(Stmt::Expr(e) | Stmt::Declare { value: e, .. })) => {
                    is_hbc_type_error_call_expr(
                        e,
                        &type_error_ctors,
                        &throw_type_error_fns,
                        &lit_temps,
                        cx,
                        cand_consts,
                    ) == Some(true)
                }
                _ => false,
            }
        }
        _ => false,
    };
    if !undef_ends_in_te {
        return None;
    }

    // 3. `def_arm` (inline else-arm or following siblings when `undef_arm` ended abruptly):
    //    exactly 1 `res_t = throw_m.call(it, err)` call, optional `ThrowIfNotObject(res_t)`
    //    strictly on `res_t`, exactly 1 `done_t = res_t.done` (+ optional `Boolean(done_t)`),
    //    followed by `If (done_t)` with `done` and `not_done` branches!
    let trailing_def_sibs = &catch_nodes[dispatch_idx + 1..];
    let has_trailing_def_sig = trailing_def_sibs.iter().any(|n| !is_non_marker_honest(n));
    let def_refs: Vec<&SNode> = if !has_trailing_def_sig {
        inline_def_arm.iter().collect()
    } else if inline_def_arm.iter().all(is_non_marker_honest) {
        trailing_def_sibs.to_vec()
    } else {
        return None;
    };
    let def_peeled = peel_trys_and_wrappers(&def_refs, enclosing, &mut wrapper_labels);
    let mut call_end = 0usize;
    let mut call_ls: Vec<Leaf> = Vec::new();
    while call_end < def_peeled.len() {
        if is_non_marker_honest(def_peeled[call_end]) {
            call_end += 1;
            continue;
        }
        if let SNode::Stmts(ls) = def_peeled[call_end] {
            call_ls.extend_from_slice(ls);
            call_end += 1;
        } else {
            break;
        }
    }
    if call_ls.is_empty() || call_end >= def_peeled.len() {
        return None;
    }

    let is_def_noise = |l: &Leaf| {
        matches!(
            l,
            Leaf::Raw(Stmt::Elided { .. } | Stmt::PhiDecl { .. } | Stmt::CatchBind { .. })
        ) || matches!(
            l,
            Leaf::Raw(Stmt::PhiAssign {
                exceptional: true,
                value,
                ..
            }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
        )
    };
    let mut dk = 0usize;
    while call_ls.get(dk).is_some_and(is_def_noise) {
        dk += 1;
    }
    let res_t_name = match call_ls.get(dk)? {
        Leaf::Raw(Stmt::Declare {
            name,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            ..
        })
        | Leaf::Raw(Stmt::PhiAssign {
            target: name,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            exceptional: false,
            ..
        }) => {
            let is_throw_call = temp_name(callee).is_some_and(|t| throw_m_temps.contains(t))
                && this.as_deref().and_then(temp_name) == Some(it_name)
                && args.len() == 1
                && temp_name(&args[0]).is_some_and(|t| err_temps.contains(t));
            if !is_throw_call {
                return None;
            }
            name.clone()
        }
        _ => return None,
    };
    dk += 1;
    while let Some(l) = call_ls.get(dk) {
        if is_def_noise(l) {
            dk += 1;
        } else if let Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) = l {
            if temp_name(value) != Some(res_t_name.as_str()) {
                return None;
            }
            dk += 1;
        } else {
            break;
        }
    }
    let mut done_t_names = Vec::new();
    match call_ls.get(dk)? {
        Leaf::Raw(Stmt::Declare { name, value, .. })
            if expr_prop_key_matches(value, &res_t_name, "done", &cx.str_env, cand_consts) =>
        {
            done_t_names.push(name.clone());
            dk += 1;
        }
        _ => return None,
    }
    while call_ls.get(dk).is_some_and(is_def_noise) {
        dk += 1;
    }
    if let Some(Leaf::Raw(Stmt::Declare {
        name,
        value:
            Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
            },
        ..
    })) = call_ls.get(dk)
        && (matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
            || temp_name(callee).is_some_and(|t| boolean_ctors.contains(t)))
        && args.len() == 1
        && temp_name(&args[0]).is_some_and(|n| done_t_names.iter().any(|d| d == n))
    {
        done_t_names.push(name.clone());
        dk += 1;
    }
    while call_ls.get(dk).is_some_and(is_def_noise) {
        dk += 1;
    }
    if dk != call_ls.len() {
        return None;
    }

    let SNode::If {
        cond: dt_cond,
        then: dt_then,
        otherwise: dt_else,
    } = def_peeled[call_end]
    else {
        return None;
    };
    let (dt_inner, dt_pos) = strip_cond_polarity(dt_cond);
    let dt_name = temp_name(dt_inner)?;
    if !done_t_names.iter().any(|d| d == dt_name) {
        return None;
    }
    let (inline_done_arm, inline_not_done_arm) = if dt_pos {
        (dt_then.as_slice(), dt_else.as_slice())
    } else {
        (dt_else.as_slice(), dt_then.as_slice())
    };
    let after_dt = &def_peeled[call_end + 1..];
    let has_after_dt_sig = after_dt.iter().any(|n| !is_non_marker_honest(n));
    let (done_refs, not_done_refs): (Vec<&SNode>, Vec<&SNode>) = if !has_after_dt_sig {
        (
            inline_done_arm.iter().collect(),
            inline_not_done_arm.iter().collect(),
        )
    } else if inline_not_done_arm.iter().all(is_non_marker_honest) {
        (inline_done_arm.iter().collect(), after_dt.to_vec())
    } else if inline_done_arm.iter().all(is_non_marker_honest) {
        (after_dt.to_vec(), inline_not_done_arm.iter().collect())
    } else {
        return None;
    };

    // 3a. `done` branch: `out_phi = res_t;` + (`Break` targeting outer delegation `While`
    //     or abrupt `tail_dup_exit`), 0 calls/yields/throws!
    let dispatch_is_switch =
        matches!(catch_nodes[dispatch_idx], SNode::Switch { .. }) && !has_trailing_def_sig;
    let done_peeled = peel_trys_and_wrappers(&done_refs, enclosing, &mut wrapper_labels);
    let is_outer_loop_break = |bl: &Option<String>| -> bool {
        match bl.as_deref() {
            Some(lbl) => {
                (outer_label == Some(lbl) || outer_exit_label == Some(lbl))
                    && !wrapper_labels.contains(lbl)
            }
            None => !dispatch_is_switch && outer_exit_label.is_none(),
        }
    };
    let mut saw_out_phi_assign = false;
    let mut tail_dup_exit: Option<Vec<SNode>> = None;
    for (ni, dn) in done_peeled.iter().enumerate() {
        if is_non_marker_honest(dn) {
            continue;
        }
        let SNode::Stmts(ls) = dn else {
            return None;
        };
        for (li, l) in ls.iter().enumerate() {
            if is_def_noise(l) {
                continue;
            }
            if let Leaf::Raw(Stmt::PhiAssign {
                target,
                value,
                exceptional: false,
                ..
            }) = l
                && target == out_phi
                && temp_name(value) == Some(res_t_name.as_str())
            {
                saw_out_phi_assign = true;
                let mut rem_nodes: Vec<SNode> = Vec::new();
                if li + 1 < ls.len() {
                    rem_nodes.push(SNode::Stmts(ls[li + 1..].to_vec()));
                }
                for &rn in &done_peeled[ni + 1..] {
                    rem_nodes.push(rn.clone());
                }
                let rem_sig: Vec<&SNode> = rem_nodes
                    .iter()
                    .filter(|rn| !is_non_marker_honest(rn))
                    .collect();
                match rem_sig.as_slice() {
                    [] => return None,
                    [SNode::Break { label }] => {
                        if !is_outer_loop_break(label) {
                            return None;
                        }
                        tail_dup_exit = None;
                    }
                    _ => {
                        let flow = compute_abrupt_flow(&rem_nodes);
                        if flow.falls_through
                            || (dispatch_is_switch && flow.has_unlabeled_break)
                            || flow
                                .labeled_breaks
                                .iter()
                                .any(|l| wrapper_labels.contains(l.as_str()))
                            || slice_targets_this_loop_continue(&rem_nodes, outer_label)
                        {
                            return None;
                        }
                        tail_dup_exit = Some(rem_nodes);
                    }
                }
                break;
            }
            return None;
        }
        if saw_out_phi_assign {
            break;
        }
    }
    if !saw_out_phi_assign {
        return None;
    }

    // 3b. `not_done` branch: `y_t = yield res_t; inner_phi = y_t;` (+ optional inner-wrapper
    //     `Break`), 0 calls/throws! Any `SNode::Continue` is rejected outright because
    //     continuing `outer_while` would bypass `inner_while`'s `ResumeGenerator` mode
    //     dispatch and `rv_phi = inner_phi` forwarding (#147).
    let not_done_peeled = peel_trys_and_wrappers(&not_done_refs, enclosing, &mut wrapper_labels);
    let not_done_sig: Vec<&SNode> = not_done_peeled
        .into_iter()
        .filter(|n| !is_non_marker_honest(n))
        .collect();
    let cont_stmts = match not_done_sig.split_last()? {
        (SNode::Continue { .. }, _) => return None,
        (SNode::Break { label: bl }, rest) if !rest.is_empty() => {
            if !bl.as_deref().is_some_and(|l| {
                wrapper_labels.contains(l) && Some(l) != outer_label && Some(l) != outer_exit_label
            }) {
                return None;
            }
            rest
        }
        _ => not_done_sig.as_slice(),
    };
    if cont_stmts.is_empty() {
        return None;
    }
    let mut y_ls: Vec<Leaf> = Vec::new();
    for cn in cont_stmts {
        let SNode::Stmts(ls) = cn else {
            return None;
        };
        y_ls.extend_from_slice(ls);
    }
    let (_, y_t_name, iphi, y2_to_block) = match_yield_into_phi(&y_ls, &res_t_name)?;
    if iphi != inner_phi {
        return None;
    }
    internals.push(res_t_name);
    internals.extend(done_t_names);
    internals.push(y_t_name);

    internals.retain(|n| n != inner_phi && n != out_phi);
    Some((tail_dup_exit, internals, y2_to_block))
}

fn match_undefined_test_if<'a>(
    node: &'a SNode,
    target_name: &str,
    local_undefs: &BTreeSet<String>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<(&'a [SNode], &'a [SNode])> {
    let mut is_undef_side = |e: &Expr| -> bool {
        matches!(e, Expr::Lit(Lit::Undefined))
            || temp_name(e).is_some_and(|nm| check_undef_temp(nm, local_undefs, cx, cand_consts))
    };
    match node {
        SNode::If {
            cond,
            then,
            otherwise,
        } => {
            let (inner, mut pos) = strip_cond_polarity(cond);
            let Expr::Compare { op, left, right } = inner else {
                return None;
            };
            let is_eq = match op {
                CmpOp::StrictEq | CmpOp::Eq => true,
                CmpOp::StrictNotEq | CmpOp::NotEq => false,
                _ => return None,
            };
            if !is_eq {
                pos = !pos;
            }
            let tested = if is_undef_side(left) {
                temp_name(right)?
            } else if is_undef_side(right) {
                temp_name(left)?
            } else {
                return None;
            };
            if tested != target_name {
                return None;
            }
            Some(if pos {
                (then.as_slice(), otherwise.as_slice())
            } else {
                (otherwise.as_slice(), then.as_slice())
            })
        }
        SNode::Switch { disc, cases }
            if temp_name(disc) == Some(target_name) && cases.len() == 2 =>
        {
            let undef_case = cases
                .iter()
                .find(|c| c.tests.len() == 1 && is_undef_side(&c.tests[0]))?;
            let def_case = cases.iter().find(|c| c.tests.is_empty())?;
            Some((undef_case.body.as_slice(), def_case.body.as_slice()))
        }
        _ => None,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal .return()-loop verifier validates iterator/phi bindings against enclosing Try context"
)]
fn verify_hbc_return_loop(
    inner_while: &SNode,
    after_inner_while: &[&SNode],
    require_explicit_outer_cont: bool,
    cx: &HbcGenCx,
    it_name: &str,
    rv_phi: &str,
    outer_hdr_block: erek_ir::BlockId,
    inner_phi: &str,
    outer_label: Option<&str>,
    throw_catches: &[CatchClause],
    enclosing: EnclosingTryEnv<'_>,
    consumed_consts: &mut BTreeSet<ValueId>,
) -> Option<(Vec<SNode>, Vec<String>, erek_ir::BlockId)> {
    let SNode::While {
        label: inner_label,
        cond: inner_cond,
        body,
    } = inner_while
    else {
        return None;
    };

    let verify_rv_backedge = |stmts_nodes: &[&SNode]| -> bool {
        let mut saw_rv = false;
        for nms in stmts_nodes {
            let SNode::Stmts(nm_ls) = nms else {
                return false;
            };
            for l in nm_ls {
                match l {
                    Leaf::Raw(Stmt::Elided { .. }) => {}
                    Leaf::Raw(Stmt::PhiAssign {
                        exceptional: true,
                        value,
                        ..
                    }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                    Leaf::Raw(Stmt::PhiAssign {
                        target,
                        value,
                        to,
                        exceptional: false,
                    }) if !saw_rv
                        && target == rv_phi
                        && temp_name(value) == Some(inner_phi)
                        && *to == outer_hdr_block =>
                    {
                        saw_rv = true;
                    }
                    _ => return false,
                }
            }
        }
        saw_rv
    };

    let owned_ret_slice: Vec<SNode>;
    let raw_ret_slice: &[SNode] = if let Some(wcond) = inner_cond {
        // Form B (`while (GetResumeMode(g) === 0.0) { var inner_phi; ... } rv_phi = inner_phi; continue;`):
        if match_mode_zero_expr(
            wcond,
            cx.genobj_id,
            &cx.const_env,
            &cx.cmp_env,
            consumed_consts,
        ) != Some(true)
        {
            return None;
        }
        let (after_stmts, opt_cont) = match after_inner_while.split_last() {
            Some((SNode::Continue { label: cl }, rest)) if !rest.is_empty() => (rest, Some(cl)),
            _ => (after_inner_while, None),
        };
        if require_explicit_outer_cont && opt_cont.is_none() {
            return None;
        }
        if let Some(cl) = opt_cont
            && let Some(l) = cl.as_deref()
            && outer_label != Some(l)
        {
            return None;
        }
        if after_stmts.is_empty() || !verify_rv_backedge(after_stmts) {
            return None;
        }
        // Strip leading `var inner_phi;` from the first significant `Stmts` in `body`:
        let mut tmp_body = body.clone();
        let first_sig = tmp_body.iter().position(|n| !is_non_marker_honest(n))?;
        let SNode::Stmts(ls0) = &mut tmp_body[first_sig] else {
            return None;
        };
        let mut stripped_inner = false;
        let mut idx0 = 0usize;
        while idx0 < ls0.len() {
            match &ls0[idx0] {
                Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == inner_phi => {
                    ls0.remove(idx0);
                    stripped_inner = true;
                    break;
                }
                Leaf::Raw(Stmt::Elided { .. }) => {
                    idx0 += 1;
                }
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {
                    idx0 += 1;
                }
                _ => break,
            }
        }
        if !stripped_inner {
            return None;
        }
        if ls0.is_empty() {
            tmp_body.remove(first_sig);
        }
        owned_ret_slice = tmp_body;
        &owned_ret_slice
    } else {
        // Form A (`while (true) { var inner_phi; if (GetResumeMode(g) !== 0.0) { rv_phi = inner_phi; continue L; } ... }`):
        if !after_inner_while.is_empty() {
            return None;
        }
        let sig_pos: Vec<usize> = body
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
            .collect();
        if sig_pos.len() < 2 {
            return None;
        }

        // 1. Leading `var inner_phi;`.
        let mut hdr_end = 0usize;
        let mut hdr_ls: Vec<Leaf> = Vec::new();
        while hdr_end < sig_pos.len() {
            if let SNode::Stmts(ls) = &body[sig_pos[hdr_end]] {
                hdr_ls.extend_from_slice(ls);
                hdr_end += 1;
            } else {
                break;
            }
        }
        if hdr_end == 0 || hdr_end >= sig_pos.len() {
            return None;
        }
        let mut saw_inner_decl = false;
        for l in &hdr_ls {
            match l {
                Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == inner_phi => {
                    saw_inner_decl = true;
                }
                Leaf::Raw(Stmt::Elided { .. }) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                _ => return None,
            }
        }
        if !saw_inner_decl {
            return None;
        }

        // 2. Mode check: `if (GetResumeMode(g) !== 0.0) { rv_phi = inner_phi; continue outer_label; }`.
        let mif_pos = sig_pos[hdr_end];
        let SNode::If {
            cond: mcond,
            then: mthen,
            otherwise: melse,
        } = &body[mif_pos]
        else {
            return None;
        };
        let then_is_ret = match_mode_zero_expr(
            mcond,
            cx.genobj_id,
            &cx.const_env,
            &cx.cmp_env,
            consumed_consts,
        )?;
        let (ret_arm_inline, next_mode_arm) = if then_is_ret {
            (mthen.as_slice(), melse.as_slice())
        } else {
            (melse.as_slice(), mthen.as_slice())
        };
        let nm_sig: Vec<&SNode> = next_mode_arm
            .iter()
            .filter(|n| !is_non_marker_honest(n))
            .collect();
        let (SNode::Continue { label: cont_lbl }, nm_stmts) = nm_sig.split_last()? else {
            return None;
        };
        let outer_lbl_str = outer_label?;
        if cont_lbl.as_deref() != Some(outer_lbl_str)
            || nm_stmts.is_empty()
            || !verify_rv_backedge(nm_stmts)
        {
            return None;
        }

        // 3. Remainder of `.return()` arm:
        let after_mif_slice = &body[mif_pos + 1..];
        let has_rem_sibs = sig_pos.len() > hdr_end + 1;
        if !has_rem_sibs {
            ret_arm_inline
        } else if ret_arm_inline.iter().all(is_non_marker_honest) {
            after_mif_slice
        } else {
            return None;
        }
    };

    let mut all_enclosing_catches = enclosing.catches.to_vec();
    if !throw_catches.is_empty() {
        all_enclosing_catches.push(canon_catches_deep(throw_catches));
    }
    let ret_env = EnclosingTryEnv {
        region_counts: enclosing.region_counts,
        catches: &all_enclosing_catches,
        finallys: enclosing.finallys,
    };
    let ret_nodes = peel_enclosing_trys_slice(raw_ret_slice, ret_env);
    if ret_nodes.len() < 3 {
        return None;
    }

    // Locate `var ret_m_phi;` followed immediately by `if (ret_m_phi === undefined)`
    // (remembering that when `undef_arm` ends abruptly in `return inner_phi;`,
    // Stage-B places `def_arm` as the following sibling nodes `&ret_nodes[dispatch_idx + 1..]`).
    let mut local_undefs = BTreeSet::new();
    let mut local_nullish = BTreeSet::new();
    for rn in &ret_nodes {
        if let SNode::Stmts(ls) = rn {
            for l in ls {
                if let Leaf::Raw(Stmt::Declare { name, value, .. }) = l {
                    if matches!(value, Expr::Lit(Lit::Undefined)) {
                        local_undefs.insert(name.clone());
                    }
                    if crate::expr::is_nullish_lit(value) {
                        local_nullish.insert(name.clone());
                    }
                }
            }
        }
    }
    let mut found_dispatch: Option<(usize, String, &[SNode], &[SNode])> = None;
    for idx in 1..ret_nodes.len() {
        let SNode::Stmts(prev_ls) = ret_nodes[idx - 1] else {
            continue;
        };
        let Some(cand_phi) = prev_ls.iter().rev().find_map(|l| match l {
            Leaf::Raw(Stmt::PhiDecl { name, .. }) => Some(name.clone()),
            _ => None,
        }) else {
            continue;
        };
        if let Some((u_arm, d_arm)) = match_undefined_test_if(
            ret_nodes[idx],
            &cand_phi,
            &local_undefs,
            cx,
            consumed_consts,
        ) {
            found_dispatch = Some((idx, cand_phi, u_arm, d_arm));
            break;
        }
    }
    let (dispatch_idx, ret_m_phi, undef_arm, inline_def_arm) = found_dispatch?;
    let prefix_nodes = &ret_nodes[..dispatch_idx];

    // Verify `prefix_nodes` performs strictly 1 `it["return"]` lookup + optional nullish
    // coalescing without arbitrary conditions or side effects (#147).
    let mut internals: Vec<String> = vec![ret_m_phi.clone()];
    let mut ret_m_temps: BTreeSet<String> = [ret_m_phi.clone()].into_iter().collect();
    let mut prefix_phi_decls: BTreeSet<String> = [ret_m_phi.clone()].into_iter().collect();
    let mut prefix_lit_temps: BTreeSet<String> = local_undefs;
    let mut prefix_nullish_temps: BTreeSet<String> = local_nullish;
    let mut ret_lookup_count = 0usize;
    let prefix_owned: Vec<SNode> = prefix_nodes.iter().map(|n| (*n).clone()).collect();
    walk_leaves(&prefix_owned, &mut |l| match l {
        Leaf::Raw(Stmt::Declare { name, value, .. }) => {
            if expr_prop_key_matches(value, it_name, "return", &cx.str_env, consumed_consts) {
                ret_lookup_count += 1;
                ret_m_temps.insert(name.clone());
            } else if matches!(value, Expr::Lit(_)) {
                prefix_lit_temps.insert(name.clone());
                if crate::expr::is_nullish_lit(value) {
                    prefix_nullish_temps.insert(name.clone());
                }
            }
            internals.push(name.clone());
        }
        Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
            prefix_phi_decls.insert(name.clone());
            internals.push(name.clone());
        }
        _ => {}
    });
    if ret_lookup_count != 1 {
        return None;
    }
    loop {
        let mut grew = false;
        walk_leaves(&prefix_owned, &mut |l| match l {
            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                if let Some(src) = temp_name(value) {
                    if ret_m_temps.contains(src) && ret_m_temps.insert(name.clone()) {
                        grew = true;
                    }
                    if check_lit_temp(src, &prefix_lit_temps, cx, consumed_consts)
                        && prefix_lit_temps.insert(name.clone())
                    {
                        grew = true;
                    }
                    if check_nullish_temp(src, &prefix_nullish_temps, cx, consumed_consts)
                        && prefix_nullish_temps.insert(name.clone())
                    {
                        grew = true;
                    }
                }
            }
            Leaf::Raw(Stmt::PhiAssign {
                target: name,
                value,
                ..
            }) => {
                if let Some(src) = temp_name(value)
                    && ret_m_temps.contains(src)
                    && ret_m_temps.insert(name.clone())
                {
                    grew = true;
                }
            }
            _ => {}
        });
        if !grew {
            break;
        }
    }
    let empty_bool_ctors = BTreeSet::new();
    let mut pstack: Vec<&[SNode]> = vec![&prefix_owned];
    while let Some(pseq) = pstack.pop() {
        for pn in pseq {
            match pn {
                pn if is_non_marker_honest(pn) => {}
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. } | Stmt::Elided { .. } | Stmt::Unreachable,
                            ) => {}
                            Leaf::Raw(Stmt::PhiAssign {
                                exceptional: true,
                                value,
                                ..
                            }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                value,
                            ) => {}
                            Leaf::Raw(Stmt::PhiAssign {
                                target,
                                value,
                                exceptional: false,
                                ..
                            }) => {
                                let target_ok = prefix_phi_decls.contains(target);
                                let val_ok = matches!(value, Expr::Lit(Lit::Undefined | Lit::Null))
                                    || temp_name(value).is_some_and(|t| {
                                        ret_m_temps.contains(t)
                                            || check_lit_temp(
                                                t,
                                                &prefix_lit_temps,
                                                cx,
                                                consumed_consts,
                                            )
                                    });
                                if !target_ok || !val_ok {
                                    return None;
                                }
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                if matches!(value, Expr::Lit(_))
                                    || expr_prop_key_matches(
                                        value,
                                        it_name,
                                        "return",
                                        &cx.str_env,
                                        consumed_consts,
                                    )
                                    || temp_name(value).is_some_and(|t| {
                                        ret_m_temps.contains(t)
                                            || check_lit_temp(
                                                t,
                                                &prefix_lit_temps,
                                                cx,
                                                consumed_consts,
                                            )
                                    })
                                {
                                } else if is_hbc_protocol_cond_expr(
                                    value,
                                    &ret_m_temps,
                                    &prefix_lit_temps,
                                    &prefix_nullish_temps,
                                    &empty_bool_ctors,
                                    cx,
                                    consumed_consts,
                                ) {
                                    ret_m_temps.insert(name.clone());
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
                    if !is_hbc_protocol_cond_expr(
                        cond,
                        &ret_m_temps,
                        &prefix_lit_temps,
                        &prefix_nullish_temps,
                        &empty_bool_ctors,
                        cx,
                        consumed_consts,
                    ) {
                        return None;
                    }
                    pstack.push(otherwise);
                    pstack.push(then);
                }
                SNode::Switch { disc, cases } => {
                    let disc_ok = temp_name(disc).is_some_and(|t| ret_m_temps.contains(t));
                    let tests_ok = cases.iter().all(|c| {
                        c.tests.iter().all(|t| {
                            matches!(t, Expr::Lit(Lit::Undefined | Lit::Null))
                                || matches!(t, Expr::Ident(id) if id == "undefined")
                                || temp_name(t).is_some_and(|nm| {
                                    check_nullish_temp(
                                        nm,
                                        &prefix_nullish_temps,
                                        cx,
                                        consumed_consts,
                                    )
                                })
                        })
                    });
                    if !disc_ok || !tests_ok {
                        return None;
                    }
                    for c in cases.iter().rev() {
                        pstack.push(&c.body);
                    }
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => pstack.push(body),
                SNode::Break { .. } => {}
                _ => return None,
            }
        }
    }

    // 4. `undef_arm`: `[<C_1...>, return inner_phi;]`.
    let (cleanup_1, ret_expr_1) = split_arm_before_trailing_return(undef_arm)?;
    if temp_name(&ret_expr_1) != Some(inner_phi) {
        return None;
    }

    // 5. `def_arm`: either `inline_def_arm` or following siblings `&ret_nodes[dispatch_idx + 1..]`.
    let trailing_def_sibs = &ret_nodes[dispatch_idx + 1..];
    let has_trailing_def_sig = trailing_def_sibs.iter().any(|n| !is_non_marker_honest(n));
    let def_refs: Vec<&SNode> = if !has_trailing_def_sig {
        inline_def_arm.iter().collect()
    } else if inline_def_arm.iter().all(is_non_marker_honest) {
        trailing_def_sibs.to_vec()
    } else {
        return None;
    };
    let def_peeled = peel_enclosing_trys_refs(&def_refs, ret_env);
    let mut call_end = 0usize;
    let mut call_ls: Vec<Leaf> = Vec::new();
    while call_end < def_peeled.len() {
        if let SNode::Stmts(ls) = def_peeled[call_end] {
            call_ls.extend_from_slice(ls);
            call_end += 1;
        } else {
            break;
        }
    }
    if call_end == 0 || call_end >= def_peeled.len() {
        return None;
    }
    let (ret_r_name, done_r_names) = match_ret_call_and_done(
        &call_ls,
        &ret_m_phi,
        it_name,
        inner_phi,
        cx,
        consumed_consts,
    )?;
    internals.push(ret_r_name.clone());
    internals.extend(done_r_names.clone());

    let SNode::If {
        cond: dr_cond,
        then: dr_then,
        otherwise: dr_else,
    } = def_peeled[call_end]
    else {
        return None;
    };
    let (dr_inner, dr_pos) = strip_cond_polarity(dr_cond);
    let dr_name = temp_name(dr_inner)?;
    if !done_r_names.iter().any(|d| d == dr_name) {
        return None;
    }
    let (done_r_arm, not_done_r_arm) = if dr_pos {
        (dr_then.as_slice(), dr_else.as_slice())
    } else {
        (dr_else.as_slice(), dr_then.as_slice())
    };
    let cont_refs: Vec<&SNode> = if def_peeled.len() == call_end + 1 {
        not_done_r_arm.iter().collect()
    } else if def_peeled.len() >= call_end + 2 && not_done_r_arm.iter().all(is_non_marker_honest) {
        def_peeled[call_end + 1..].to_vec()
    } else {
        return None;
    };
    let cont_peeled = peel_enclosing_trys_refs(&cont_refs, ret_env);
    // `cont_peeled` is `[Stmts+([const y3 = yield ret_r; inner_phi = y3;]), (Continue)?]`.
    let (cont_stmts_slice, opt_cont) = match cont_peeled.split_last() {
        Some((SNode::Continue { label: cl }, rest)) if !rest.is_empty() => (rest, Some(cl)),
        _ => (cont_peeled.as_slice(), None),
    };
    if let Some(cl) = opt_cont
        && let Some(l) = cl.as_deref()
        && inner_label.as_deref() != Some(l)
    {
        return None;
    }
    if cont_stmts_slice.is_empty() {
        return None;
    }
    let mut y3_ls: Vec<Leaf> = Vec::new();
    for cn in cont_stmts_slice {
        let SNode::Stmts(ls) = cn else {
            return None;
        };
        y3_ls.extend_from_slice(ls);
    }
    let (_, y3_name, ip3, y3_to_block) = match_yield_into_phi(&y3_ls, &ret_r_name)?;
    if ip3 != inner_phi {
        return None;
    }
    internals.push(y3_name);

    // `done_r_arm`: optional leading `const val_t = ret_r.value;`, `<C_2...>`, `return val_t | ret_r.value;`.
    let (mut cleanup_2, ret_expr_2) = split_arm_before_trailing_return(done_r_arm)?;
    let mut val_temp: Option<String> = None;
    if let Some(SNode::Stmts(first_ls)) = cleanup_2.first_mut() {
        let mut lead_idx = 0usize;
        while lead_idx < first_ls.len()
            && matches!(&first_ls[lead_idx], Leaf::Raw(Stmt::Elided { .. }))
        {
            lead_idx += 1;
        }
        if let Some(Leaf::Raw(Stmt::Declare { name, value, .. })) = first_ls.get(lead_idx)
            && expr_prop_key_matches(value, &ret_r_name, "value", &cx.str_env, consumed_consts)
        {
            val_temp = Some(name.clone());
            internals.push(name.clone());
            first_ls.remove(lead_idx);
            if first_ls.is_empty() {
                cleanup_2.remove(0);
            }
        }
    }
    let ret_2_ok = if let Some(vt) = val_temp.as_deref() {
        temp_name(&ret_expr_2) == Some(vt) && !nodes_use_name_anywhere(&cleanup_2, vt)
    } else {
        expr_prop_key_matches(
            &ret_expr_2,
            &ret_r_name,
            "value",
            &cx.str_env,
            consumed_consts,
        )
    };
    if !ret_2_ok {
        return None;
    }

    if canon_nodes_deep(&cleanup_1) != canon_nodes_deep(&cleanup_2) {
        return None;
    }

    Some((cleanup_1, internals, y3_to_block))
}

fn match_ret_call_and_done(
    ls: &[Leaf],
    ret_m_phi: &str,
    it_name: &str,
    inner_phi: &str,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<(String, Vec<String>)> {
    let is_noise = |l: &Leaf| {
        matches!(l, Leaf::Raw(Stmt::Elided { .. }))
            || matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
            )
    };
    let mut k = 0usize;
    while ls.get(k).is_some_and(is_noise) {
        k += 1;
    }
    let ret_r_name = match ls.get(k)? {
        Leaf::Raw(Stmt::Declare {
            name,
            value:
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind: erek_ir::op::CallKind::Dynamic | erek_ir::op::CallKind::Direct,
                },
            ..
        }) => {
            let ok = temp_name(callee) == Some(ret_m_phi)
                && this.as_deref().and_then(temp_name) == Some(it_name)
                && args.len() == 1
                && temp_name(&args[0]) == Some(inner_phi);
            if !ok {
                return None;
            }
            name.clone()
        }
        _ => return None,
    };
    k += 1;
    while let Some(l) = ls.get(k) {
        if is_noise(l) {
            k += 1;
        } else if let Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) = l {
            if temp_name(value) != Some(ret_r_name.as_str()) {
                return None;
            }
            k += 1;
        } else {
            break;
        }
    }
    let mut done_names = Vec::new();
    match ls.get(k)? {
        Leaf::Raw(Stmt::Declare { name, value, .. })
            if expr_prop_key_matches(value, &ret_r_name, "done", &cx.str_env, cand_consts) =>
        {
            done_names.push(name.clone());
            k += 1;
        }
        _ => return None,
    }
    while ls.get(k).is_some_and(is_noise) {
        k += 1;
    }
    if let Some(Leaf::Raw(Stmt::Declare {
        name,
        value:
            Expr::Call {
                callee,
                this: None,
                args,
                ..
            },
        ..
    })) = ls.get(k)
        && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
        && args.len() == 1
        && temp_name(&args[0]).is_some_and(|n| done_names.iter().any(|d| d == n))
    {
        done_names.push(name.clone());
        k += 1;
    }
    while ls.get(k).is_some_and(is_noise) {
        k += 1;
    }
    if k != ls.len() {
        return None;
    }
    Some((ret_r_name, done_names))
}

fn split_arm_before_trailing_return(arm: &[SNode]) -> Option<(Vec<SNode>, Expr)> {
    let mut toks: Vec<FTok> = ft_flatten(arm)
        .into_iter()
        .filter(|t| match t {
            FTok::Leaf(Leaf::Raw(Stmt::Elided { op, .. })) => *op != "SetGeneratorState",
            FTok::Node(n) => !is_non_marker_honest(n),
            _ => true,
        })
        .collect();
    while matches!(toks.last(), Some(FTok::Leaf(Leaf::Raw(Stmt::Unreachable)))) {
        toks.pop();
    }
    let Some(FTok::Leaf(Leaf::Raw(Stmt::Return(Some(ret_e))))) = toks.pop() else {
        return None;
    };
    let nodes = ft_regroup(toks);
    if ft_flatten_clean(&nodes).is_empty() {
        Some((Vec::new(), ret_e))
    } else {
        Some((nodes, ret_e))
    }
}

fn is_out_phi_value_expr(
    e: &Expr,
    out_phi: &str,
    str_env: &BTreeMap<String, (ValueId, String)>,
    cand_consts: &mut BTreeSet<ValueId>,
) -> bool {
    expr_prop_key_matches(e, out_phi, "value", str_env, cand_consts)
}

fn slice_targets_this_loop(nodes: &[SNode], outer_label: Option<&str>) -> bool {
    // `(slice, in_inner_loop, in_inner_switch)`
    let mut stack: Vec<(&[SNode], bool, bool)> = vec![(nodes, false, false)];
    while let Some((slice, in_loop, in_switch)) = stack.pop() {
        for n in slice {
            match n {
                SNode::Break { label: None } if !in_loop && !in_switch => return true,
                SNode::Continue { label: None } if !in_loop => return true,
                SNode::Break { label: Some(l) } | SNode::Continue { label: Some(l) } => {
                    if outer_label == Some(l.as_str()) {
                        return true;
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, in_loop, in_switch));
                    stack.push((then, in_loop, in_switch));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                    stack.push((b, in_loop, in_switch));
                }
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => {
                    stack.push((b, true, in_switch));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push((&c.body, in_loop, true));
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push((f, in_loop, in_switch));
                    }
                    for c in catches.iter().rev() {
                        stack.push((&c.body, in_loop, in_switch));
                    }
                    stack.push((body, in_loop, in_switch));
                }
                SNode::Stmts(_)
                | SNode::Honest(_)
                | SNode::Break { .. }
                | SNode::Continue { .. } => {}
            }
        }
    }
    false
}

fn resolve_post_loop_out_phi(
    exit_slice: &[SNode],
    base_idx: usize,
    res_name: &str,
) -> Option<(String, Option<(usize, usize)>)> {
    for (rel_ni, n) in exit_slice.iter().enumerate() {
        if is_non_marker_honest(n) {
            continue;
        }
        let SNode::Stmts(ls) = n else {
            return None;
        };
        for (li, l) in ls.iter().enumerate() {
            match l {
                Leaf::Raw(Stmt::Elided { .. }) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    exceptional: true,
                    value,
                    ..
                }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value,
                    exceptional: false,
                    ..
                }) if temp_name(value) == Some(res_name) => {
                    return Some((target.clone(), Some((base_idx + rel_ni, li))));
                }
                _ => return None,
            }
        }
    }
    None
}

struct HbcYsExitQuery<'a> {
    exit_slice: &'a [SNode],
    base_idx: usize,
    out_phi: &'a str,
    skip_assign_pos: Option<(usize, usize)>,
    delegate_expr: &'a Expr,
    tail_dup_exit: Option<&'a [SNode]>,
}

struct HbcYsExitMatch {
    exit_phi_node_idx: Option<usize>,
    exit_phi_leaf_idx: Option<usize>,
    exit_use_node_idx: usize,
    exit_use_leaf_idx: usize,
    rewritten_exit_leaf: Leaf,
    is_bound: bool,
}

fn match_hbc_ys_exit(
    q: &HbcYsExitQuery<'_>,
    cx: &HbcGenCx,
    cand_consts: &mut BTreeSet<ValueId>,
) -> Option<HbcYsExitMatch> {
    let HbcYsExitQuery {
        exit_slice,
        base_idx,
        out_phi,
        skip_assign_pos,
        delegate_expr,
        tail_dup_exit,
    } = *q;
    let mut rel_ni = 0usize;
    let mut phi_pos: Option<(usize, usize)> = None;
    let mut use_pos: Option<(usize, usize)> = None;

    while rel_ni < exit_slice.len() {
        if is_non_marker_honest(&exit_slice[rel_ni]) {
            rel_ni += 1;
            continue;
        }
        let SNode::Stmts(ls) = &exit_slice[rel_ni] else {
            return None;
        };
        for (li, l) in ls.iter().enumerate() {
            if skip_assign_pos == Some((base_idx + rel_ni, li)) {
                continue;
            }
            if matches!(l, Leaf::Raw(Stmt::Elided { .. }))
                || matches!(
                    l,
                    Leaf::Raw(Stmt::PhiAssign {
                        exceptional: true,
                        value,
                        ..
                    }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                )
            {
                continue;
            }
            if phi_pos.is_none()
                && matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == out_phi)
            {
                phi_pos = Some((rel_ni, li));
                continue;
            }
            use_pos = Some((rel_ni, li));
            break;
        }
        if use_pos.is_some() {
            break;
        }
        rel_ni += 1;
    }

    let (use_rel_ni, use_li) = use_pos?;
    let SNode::Stmts(ls) = &exit_slice[use_rel_ni] else {
        return None;
    };

    // If `.throw()` tail-duplicated `var out_phi; <exit_tail>`, verify exact canonical match
    // by lazily collecting only `dup_toks.len()` clean tokens from `exit_slice` without
    // cloning the rest of `exit_slice` (#147)!
    if let Some(dup_nodes) = tail_dup_exit {
        let dup_toks = ft_flatten_clean(dup_nodes);
        if dup_toks.is_empty() {
            return None;
        }
        let need = dup_toks.len();
        let mut post_pref_toks: Vec<FTok> = Vec::with_capacity(need);
        let (head_ni, head_li) = phi_pos.unwrap_or((use_rel_ni, use_li));
        if let SNode::Stmts(hls) = &exit_slice[head_ni] {
            collect_clean_ftoks_from_leaves(&hls[head_li..], need, &mut post_pref_toks);
        }
        if post_pref_toks.len() < need {
            collect_clean_ftoks_from_nodes(&exit_slice[head_ni + 1..], need, &mut post_pref_toks);
        }
        if post_pref_toks.len() < need {
            return None;
        }
        let post_pref = ft_regroup(post_pref_toks);
        if canon_nodes_deep(dup_nodes) != canon_nodes_deep(&post_pref) {
            return None;
        }
    }

    let ys_expr = Expr::YieldStar {
        value: Box::new(delegate_expr.clone()),
    };
    let mut cloned_leaf = ls[use_li].clone();
    let is_bound = match &mut cloned_leaf {
        Leaf::Raw(Stmt::Expr(e)) if is_out_phi_value_expr(e, out_phi, &cx.str_env, cand_consts) => {
            *e = ys_expr;
            false
        }
        Leaf::Raw(
            Stmt::Declare { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::LexStore { value, .. }
            | Stmt::ModuleStore { value, .. }
            | Stmt::Return(Some(value)),
        ) if is_out_phi_value_expr(value, out_phi, &cx.str_env, cand_consts) => {
            *value = ys_expr;
            true
        }
        Leaf::Raw(Stmt::PhiAssign {
            value,
            exceptional: false,
            ..
        })
        | Leaf::Assign { value, .. }
            if is_out_phi_value_expr(value, out_phi, &cx.str_env, cand_consts) =>
        {
            *value = ys_expr;
            true
        }
        _ => return None,
    };
    let rewritten = cloned_leaf;

    Some(HbcYsExitMatch {
        exit_phi_node_idx: phi_pos.map(|p| base_idx + p.0),
        exit_phi_leaf_idx: phi_pos.map(|p| p.1),
        exit_use_node_idx: base_idx + use_rel_ni,
        exit_use_leaf_idx: use_li,
        rewritten_exit_leaf: rewritten,
        is_bound,
    })
}

fn count_yield_exprs(root: &SNode) -> usize {
    let mut count = 0usize;
    let count_in_expr = |e: &Expr, cnt: &mut usize| {
        let mut estack = vec![e];
        while let Some(cur) = estack.pop() {
            if matches!(cur, Expr::Yield { .. }) {
                *cnt += 1;
            }
            for c in expr_children(cur) {
                estack.push(c);
            }
        }
    };
    let mut stack: Vec<&[SNode]> = vec![std::slice::from_ref(root)];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        for e in leaf_exprs(l) {
                            count_in_expr(e, &mut count);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    count_in_expr(cond, &mut count);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        count_in_expr(c, &mut count);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    count_in_expr(cond, &mut count);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    count_in_expr(iter, &mut count);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    count_in_expr(obj, &mut count);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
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
                SNode::Switch { disc, cases } => {
                    count_in_expr(disc, &mut count);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            count_in_expr(t, &mut count);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    count
}

// ── Post-Order Plain `yield` `.return()` Guard & Hermes `try ... finally` ──

fn fold_plain_yields_and_finally_postorder(
    nodes: &mut Vec<SNode>,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    meta: &CoroFoldMeta,
) {
    let mut ast_name_counts: BTreeMap<String, usize> = BTreeMap::new();
    adjust_ast_name_counts(nodes, true, &mut ast_name_counts, true);

    // Pass A (top-down pre-order): peels outer `try { try { yield; } finally { F_in } } finally { F_out }`
    // where `F_out` sits immediately before `return r;` on early `.return()` exits.
    let mut pre_stack: Vec<&mut Vec<SNode>> = vec![nodes];
    while let Some(seq) = pre_stack.pop() {
        normalize_trys_in_seq_with_opts(seq, true, None);
        fold_plain_yield_guards_in_seq(seq, cx, stats, Some(&mut ast_name_counts));
        fold_hbc_try_finally_in_seq(seq, cx, stats, meta, &mut ast_name_counts);
        fold_plain_yield_guards_in_seq(seq, cx, stats, Some(&mut ast_name_counts));
        for n in seq.iter_mut().rev() {
            match n {
                SNode::If {
                    then, otherwise, ..
                } => {
                    pre_stack.push(otherwise);
                    pre_stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => pre_stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        pre_stack.push(f);
                    }
                    for c in catches.iter_mut().rev() {
                        pre_stack.push(&mut c.body);
                    }
                    pre_stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter_mut().rev() {
                        pre_stack.push(&mut c.body);
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }

    // Pass B (bottom-up post-order): folds `try`-within-`finally` (`try { A } finally { try { B } finally { C } }`)
    // and any guards exposed after inner folds complete.
    fold_snode_vecs_postorder(nodes, |seq| {
        normalize_trys_in_seq_with_opts(seq, true, None);
        fold_plain_yield_guards_in_seq(seq, cx, stats, Some(&mut ast_name_counts));
        fold_hbc_try_finally_in_seq(seq, cx, stats, meta, &mut ast_name_counts);
        unwrap_sole_inner_try_catch_in_finally_seq(seq);
        fold_plain_yield_guards_in_seq(seq, cx, stats, Some(&mut ast_name_counts));
    });

    // Single linear O(N) sweep for any deeply nested plain `yield` `.return()` guards
    // exposed when an outer `finally` folded during Pass B.
    fold_plain_yield_guards_tree(nodes, cx, stats);
}

fn unwrap_sole_inner_try_catch_in_finally_seq(seq: &mut [SNode]) {
    for node in seq.iter_mut() {
        let SNode::Try {
            body,
            catches,
            note,
            finally: Some(_),
        } = node
        else {
            continue;
        };
        if !catches.is_empty() {
            continue;
        }
        let sig_positions: Vec<usize> = body
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
            .collect();
        let [sole_pos] = sig_positions.as_slice() else {
            continue;
        };
        if !matches!(
            &body[*sole_pos],
            SNode::Try {
                finally: None,
                catches: ic,
                ..
            } if !ic.is_empty()
        ) {
            continue;
        }
        let mut prefix_honest: Vec<SNode> = body.drain(..*sole_pos).collect();
        let mut inner_node = body.remove(0);
        let SNode::Try {
            body: ib,
            catches: ic,
            note: inote,
            finally: None,
        } = &mut inner_node
        else {
            *body = prefix_honest;
            continue;
        };
        let mut inner_body = std::mem::take(ib);
        *catches = std::mem::take(ic);
        if note.is_none() {
            *note = inote.take();
        }
        prefix_honest.append(&mut inner_body);
        prefix_honest.append(body);
        *body = prefix_honest;
    }
}

fn fold_plain_yield_guards_tree(nodes: &mut Vec<SNode>, cx: &mut HbcGenCx, stats: &mut FoldStats) {
    fold_snode_vecs_postorder(nodes, |seq| {
        fold_plain_yield_guards_in_seq(seq, cx, stats, None);
    });
}

fn fold_plain_yield_guards_in_seq(
    seq: &mut Vec<SNode>,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    mut ast_name_counts: Option<&mut BTreeMap<String, usize>>,
) {
    let mut i = 0usize;
    while i < seq.len() {
        let Some((y_vid, y_name)) = trailing_yield_declare(&seq[i]) else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < seq.len() && is_non_marker_honest(&seq[j]) {
            j += 1;
        }
        if j >= seq.len() {
            i += 1;
            continue;
        }
        let mut used_consts = BTreeSet::new();
        let matched_then_is_ret = match &seq[j] {
            SNode::If {
                cond,
                then,
                otherwise,
            } => match_mode_zero_expr(
                cond,
                cx.genobj_id,
                &cx.const_env,
                &cx.cmp_env,
                &mut used_consts,
            )
            .filter(|&then_is_ret| {
                let ret_arm = if then_is_ret { then } else { otherwise };
                is_return_temp_arm(ret_arm, &y_name)
            }),
            _ => None,
        };
        let Some(then_is_ret) = matched_then_is_ret else {
            i += 1;
            continue;
        };
        cx.consumed_consts.extend(used_consts);
        cx.folded_yield_resumes.insert(y_vid);
        let mut removed_if = seq.remove(j);
        if let SNode::If {
            cond,
            then,
            otherwise,
        } = &mut removed_if
        {
            let (ret_arm, cont_nodes) = if then_is_ret {
                (std::mem::take(then), std::mem::take(otherwise))
            } else {
                (std::mem::take(otherwise), std::mem::take(then))
            };
            if let Some(counts) = ast_name_counts.as_deref_mut() {
                adjust_non_phi_name_counts_expr(cond, counts, false);
                adjust_ast_name_counts(&ret_arm, true, counts, false);
            }
            seq.splice(j..j, cont_nodes);
        }
        stats.gen_driver_sites += 1;
        // Re-check from `i + 1` in case the spliced continuation begins with another `yield`!
        i += 1;
    }
}

fn trailing_yield_declare(node: &SNode) -> Option<(ValueId, String)> {
    let SNode::Stmts(ls) = node else {
        return None;
    };
    let last_sig = ls
        .iter()
        .rev()
        .find(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))?;
    match last_sig {
        Leaf::Raw(Stmt::Declare {
            name,
            value: Expr::Yield { .. },
            value_id,
            ..
        }) => Some((*value_id, name.clone())),
        _ => None,
    }
}

fn is_return_temp_arm(nodes: &[SNode], expected_temp: &str) -> bool {
    let mut saw_ret = false;
    for n in nodes {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    if saw_ret {
                        if !matches!(l, Leaf::Raw(Stmt::Unreachable | Stmt::Elided { .. })) {
                            return false;
                        }
                        continue;
                    }
                    match l {
                        Leaf::Raw(Stmt::Elided { .. }) => {}
                        Leaf::Raw(Stmt::Return(Some(e))) if temp_name(e) == Some(expected_temp) => {
                            saw_ret = true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    saw_ret
}

fn fold_hbc_try_finally_in_seq(
    seq: &mut Vec<SNode>,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    meta: &CoroFoldMeta,
    ast_name_counts: &mut BTreeMap<String, usize>,
) {
    let mut i = 0usize;
    while i < seq.len() {
        let Some((replacement, consumed_after)) =
            try_fold_hbc_finally_at(seq, i, cx, stats, meta, ast_name_counts)
        else {
            i += 1;
            continue;
        };
        let repl_len = replacement.len();
        seq.splice(i..i + 1 + consumed_after, replacement);
        i += repl_len;
    }
}

fn is_clean_ignorable_ftok(t: &FTok) -> bool {
    match t {
        FTok::Leaf(Leaf::Raw(Stmt::Elided { op, .. })) => *op == "SetGeneratorState",
        FTok::Node(n) => is_ignorable_honest_or_prov_marker(n),
        _ => false,
    }
}

fn extract_f_before_rethrow(catch: &CatchClause) -> Option<Vec<SNode>> {
    let binding = catch.binding.as_deref()?;
    let mut toks = ft_flatten(&catch.body);
    while matches!(
        toks.last(),
        Some(FTok::Leaf(Leaf::Raw(Stmt::Unreachable)))
            | Some(FTok::Leaf(Leaf::Raw(Stmt::Elided {
                op: "SetGeneratorState",
                ..
            })))
    ) || matches!(toks.last(), Some(FTok::Node(n)) if is_non_marker_honest(n))
    {
        toks.pop();
    }
    let Some(FTok::Leaf(Leaf::Raw(Stmt::Throw(e)))) = toks.pop() else {
        return None;
    };
    if temp_name(&e) != Some(binding) || toks.is_empty() {
        return None;
    }
    let f_nodes = ft_regroup(toks);
    if ft_flatten_clean(&f_nodes).is_empty() || nodes_use_name_anywhere(&f_nodes, binding) {
        return None;
    }
    Some(f_nodes)
}

fn collect_all_declared_names_in_nodes(
    nodes: &[SNode],
    all_defs: &mut BTreeSet<String>,
    phi_defs: &mut BTreeSet<String>,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(Stmt::Declare { name, .. } | Stmt::CatchBind { name })
                            | Leaf::Decl { name, .. } => {
                                all_defs.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                all_defs.insert(name.clone());
                                phi_defs.insert(name.clone());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                all_defs.insert(rest.clone());
                                for (_, t) in keys {
                                    all_defs.insert(t.clone());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    all_defs.insert(t.clone());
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
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Block(b)
                | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::ForOf {
                    binding, body: b, ..
                }
                | SNode::ForIn {
                    binding, body: b, ..
                } => {
                    all_defs.insert(binding.clone());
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
                        if let Some(b) = &c.binding {
                            all_defs.insert(b.clone());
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
}

fn nodes_reference_any_name(nodes: &[SNode], names: &BTreeSet<String>) -> bool {
    if names.is_empty() {
        return false;
    }
    let expr_hits = |root: &Expr| -> bool {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name)
                    if names.contains(name) =>
                {
                    return true;
                }
                Expr::GlobalThis if names.contains("globalThis") => {
                    return true;
                }
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
        false
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        let lhs_hit = match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. },
                            )
                            | Leaf::Decl { name, .. } => names.contains(name),
                            Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Assign { target, .. } => names.contains(target),
                            Leaf::Destructure { keys, rest, .. } => {
                                names.contains(rest) || keys.iter().any(|(_, t)| names.contains(t))
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                keys.iter().any(|(_, t)| names.contains(t))
                            }
                            _ => false,
                        };
                        if lhs_hit || leaf_exprs(l).into_iter().any(&expr_hits) {
                            return true;
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_hits(cond) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond.as_ref().is_some_and(&expr_hits) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_hits(cond) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    if names.contains(binding) || expr_hits(iter) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    if names.contains(binding) || expr_hits(obj) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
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
                        if c.binding.as_deref().is_some_and(|b| names.contains(b)) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_hits(disc) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(&expr_hits) {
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

fn try_fold_hbc_finally_at(
    seq: &[SNode],
    i: usize,
    cx: &mut HbcGenCx,
    stats: &mut FoldStats,
    meta: &CoroFoldMeta,
    ast_name_counts: &mut BTreeMap<String, usize>,
) -> Option<(Vec<SNode>, usize)> {
    let SNode::Try {
        body,
        catches,
        note,
        finally: None,
    } = &seq[i]
    else {
        return None;
    };
    if catches.len() != 1 {
        return None;
    }
    let f_nodes = extract_f_before_rethrow(&catches[0])?;
    let f_tok_len = ft_flatten_clean(&f_nodes).len();
    let f_canon = canon_nodes_deep(&f_nodes);
    if f_tok_len == 0 || f_canon.is_empty() {
        return None;
    }
    let mut stripped_body = body.clone();
    let mut hoisted_after: Option<Vec<SNode>> = None;
    let mut stripped_pref_nodes: Vec<SNode> = Vec::new();
    let mut stripped_defs: BTreeSet<String> = BTreeSet::new();
    let mut dummy_phis: BTreeSet<String> = BTreeSet::new();
    let mut consumed_after_nodes = 0usize;

    if ft_list_fallthrough(&stripped_body) {
        // Case A: `<F>` immediately follows `seq[i]` in `seq[i + 1..]`.
        // Lazily probe only the first `f_tok_len` clean tokens of `seq[i + 1..]`
        // for canonical equality, then slice raw `ft_flatten` tokens so synthetic
        // `SNode::Honest` provenance markers in the retained suffix survive (#147).
        let after_slice = &seq[i + 1..];
        let mut cand_pref_toks = Vec::with_capacity(f_tok_len);
        collect_clean_ftoks_from_nodes(after_slice, f_tok_len, &mut cand_pref_toks);
        if cand_pref_toks.len() == f_tok_len {
            let cand_pref = ft_regroup(cand_pref_toks);
            if canon_nodes_deep(&cand_pref) == f_canon {
                let raw_after = ft_flatten(after_slice);
                let mut clean_seen = 0usize;
                let mut f_end_raw: Option<usize> = None;
                for (r_idx, tok) in raw_after.iter().enumerate() {
                    if !is_clean_ignorable_ftok(tok) {
                        clean_seen += 1;
                        if clean_seen == f_tok_len {
                            f_end_raw = Some(r_idx);
                            break;
                        }
                    }
                }
                if let Some(end_idx) = f_end_raw {
                    let cand_stripped = ft_regroup(raw_after[..=end_idx].to_vec());
                    let cand_retained = ft_regroup(raw_after[end_idx + 1..].to_vec());
                    let mut cand_defs = BTreeSet::new();
                    let mut cand_phis = BTreeSet::new();
                    collect_all_declared_names_in_nodes(
                        &cand_stripped,
                        &mut cand_defs,
                        &mut cand_phis,
                    );
                    if !nodes_reference_any_name(&cand_retained, &cand_defs)
                        && !nodes_reference_any_name(&seq[..i], &cand_defs)
                    {
                        hoisted_after = Some(cand_retained);
                        stripped_pref_nodes = cand_stripped;
                        stripped_defs = cand_defs;
                        consumed_after_nodes = after_slice.len();
                    }
                }
            }
        }
    }
    let hoisted_after = match hoisted_after {
        Some(h) => h,
        None => {
            // Case B: `<F>; (<AFTER>)?` was absorbed into the unique normal-completion
            // spine inside `stripped_body`.
            let (extracted_after, extracted_f_copy) =
                extract_absorbed_normal_finally_tail(&mut stripped_body, f_tok_len, &f_canon, cx)?;
            collect_all_declared_names_in_nodes(
                &extracted_f_copy,
                &mut stripped_defs,
                &mut dummy_phis,
            );
            if nodes_reference_any_name(&extracted_after, &stripped_defs)
                || nodes_reference_any_name(&seq[..i], &stripped_defs)
                || nodes_reference_any_name(&seq[i + 1..], &stripped_defs)
            {
                return None;
            }
            stripped_pref_nodes = extracted_f_copy;
            extracted_after
        }
    };

    let mut labels: Vec<String> = Vec::new();
    let mut strips = 0usize;
    let mut stripped_exit_nodes: Vec<SNode> = Vec::new();
    ft_strip_exits_deep_collecting(
        &mut stripped_body,
        f_tok_len,
        &f_canon,
        FtCtx {
            loops: 0,
            breakables: 0,
        },
        &mut labels,
        &mut strips,
        Some(&mut stripped_exit_nodes),
    )
    .ok()?;
    if try_body_blocks_finally_synthesis(
        &stripped_body,
        &f_nodes,
        Some(&cx.folded_yield_resumes),
        Some(meta),
        false,
    ) {
        return None;
    }
    collect_all_declared_names_in_nodes(&stripped_exit_nodes, &mut stripped_defs, &mut dummy_phis);

    // Every declaration in a stripped `finally` copy (`Stmt::Declare`, `Leaf::Decl`,
    // `Leaf::Destructure`, `Leaf::ObjDestructure`, `Stmt::CatchBind`, `Stmt::PhiDecl`)
    // must have zero references anywhere outside the removed copies and `finally` block,
    // even when `f_nodes` declares the same name, because `finally { ... }` introduces
    // its own JS block scope (#147).
    if !stripped_defs.is_empty() {
        if nodes_reference_any_name(&stripped_body, &stripped_defs) {
            return None;
        }
        let mut local_removed_counts: BTreeMap<String, usize> = BTreeMap::new();
        for c in catches {
            if let Some(b) = &c.binding {
                adjust_non_phi_name_count_entry(b, &mut local_removed_counts, true);
            }
            adjust_ast_name_counts(&c.body, true, &mut local_removed_counts, true);
        }
        adjust_ast_name_counts(&stripped_pref_nodes, true, &mut local_removed_counts, true);
        adjust_ast_name_counts(&stripped_exit_nodes, true, &mut local_removed_counts, true);
        for d in &stripped_defs {
            let total_occ = ast_name_counts.get(d).copied().unwrap_or(0);
            let local_occ = local_removed_counts.get(d).copied().unwrap_or(0);
            if total_occ > local_occ {
                return None;
            }
        }
    }

    // Update `ast_name_counts` incrementally in `O(|F| * strips)` before mutating
    // `stripped_body` via `fold_plain_yield_guards_in_seq`.
    for c in catches {
        if let Some(b) = &c.binding {
            adjust_non_phi_name_count_entry(b, ast_name_counts, false);
        }
        adjust_ast_name_counts(&c.body, true, ast_name_counts, false);
    }
    adjust_ast_name_counts(&stripped_pref_nodes, true, ast_name_counts, false);
    adjust_ast_name_counts(&stripped_exit_nodes, true, ast_name_counts, false);
    let catch_phi_decls = crate::folds::control::extract_phi_decls_from_catches(catches);
    if !catch_phi_decls.is_empty() {
        let hoisted_stmt = SNode::Stmts(catch_phi_decls.clone());
        adjust_ast_name_counts(
            std::slice::from_ref(&hoisted_stmt),
            true,
            ast_name_counts,
            true,
        );
    }
    adjust_ast_name_counts(&f_nodes, true, ast_name_counts, true);

    // Fold any immediate plain `yield` `.return()` guards at the current `stripped_body`
    // sequence level (descendant levels are visited linearly in Pass A / final sweep).
    fold_plain_yield_guards_in_seq(&mut stripped_body, cx, stats, Some(ast_name_counts));

    // Unwrap sole inner `try/catch` into `try { A } catch (e) { B } finally { F }`,
    // deferring when the inner catch is itself a candidate `F_in; throw e;` finally
    // handler so Pass A can fold the inner `finally` first.
    let sig_positions: Vec<usize> = stripped_body
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
        .collect();
    let folded_try = if let [sole_pos] = sig_positions.as_slice()
        && matches!(
            &stripped_body[*sole_pos],
            SNode::Try {
                finally: None,
                catches: ic,
                ..
            } if !ic.is_empty()
                && !(ic.len() == 1 && extract_f_before_rethrow(&ic[0]).is_some())
        ) {
        let mut prefix_honest: Vec<SNode> = stripped_body.drain(..*sole_pos).collect();
        let mut inner_node = stripped_body.remove(0);
        let SNode::Try {
            body: ib,
            catches: ic,
            note: inote,
            finally: None,
        } = &mut inner_node
        else {
            return None;
        };
        let mut inner_body = std::mem::take(ib);
        let inner_catches = std::mem::take(ic);
        let inner_note = inote.take();
        prefix_honest.append(&mut inner_body);
        prefix_honest.append(&mut stripped_body);
        SNode::Try {
            body: prefix_honest,
            catches: inner_catches,
            note: inner_note,
            finally: Some(f_nodes),
        }
    } else {
        SNode::Try {
            body: stripped_body,
            catches: Vec::new(),
            note: note.clone(),
            finally: Some(f_nodes),
        }
    };

    stats.finally_fold += 1;
    let mut out = Vec::new();
    if !catch_phi_decls.is_empty() {
        out.push(SNode::Stmts(catch_phi_decls));
    }
    out.push(folded_try);
    out.extend(hoisted_after);
    Some((out, consumed_after_nodes))
}

fn seq_ends_with_unconditional_throw(nodes: &[SNode]) -> bool {
    let Some(last) = nodes.iter().rev().find(|n| !is_non_marker_honest(n)) else {
        return false;
    };
    match last {
        SNode::Stmts(ls) => ls.iter().any(|l| matches!(l, Leaf::Raw(Stmt::Throw(_)))),
        _ => false,
    }
}

fn collect_clean_ftoks_from_leaves(leaves: &[Leaf], need: usize, out: &mut Vec<FTok>) {
    for l in leaves {
        if out.len() >= need {
            break;
        }
        if matches!(l, Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState") {
            continue;
        }
        out.push(FTok::Leaf(l.clone()));
    }
}

fn collect_clean_ftoks_from_nodes(nodes: &[SNode], need: usize, out: &mut Vec<FTok>) {
    for n in nodes {
        if out.len() >= need {
            break;
        }
        match n {
            n if is_ignorable_honest_or_prov_marker(n) => {}
            SNode::Stmts(ls) => collect_clean_ftoks_from_leaves(ls, need, out),
            other => out.push(FTok::Node(other.clone())),
        }
    }
}

fn ftok_is_abrupt(tok: &FTok) -> bool {
    match tok {
        FTok::Leaf(Leaf::Raw(Stmt::Throw(_) | Stmt::Return(_) | Stmt::Unreachable)) => true,
        FTok::Leaf(_) => false,
        FTok::Node(n) => seq_ends_abruptly(std::slice::from_ref(n)),
    }
}

fn borrowed_win_matches_discriminants(
    raw_toks: &[FTok],
    win_indices: &[usize],
    f_canon: &[SNode],
) -> bool {
    let stmts_disc = std::mem::discriminant(&SNode::Stmts(Vec::new()));
    let mut out_pos = 0usize;
    let mut in_leaf_run = false;
    for &ri in win_indices {
        match &raw_toks[ri] {
            FTok::Leaf(_) => {
                in_leaf_run = true;
            }
            FTok::Node(n) => {
                if in_leaf_run {
                    if f_canon
                        .get(out_pos)
                        .is_none_or(|c| std::mem::discriminant(c) != stmts_disc)
                    {
                        return false;
                    }
                    out_pos += 1;
                    in_leaf_run = false;
                }
                if f_canon
                    .get(out_pos)
                    .is_none_or(|c| std::mem::discriminant(c) != std::mem::discriminant(n))
                {
                    return false;
                }
                out_pos += 1;
            }
        }
    }
    if in_leaf_run {
        if f_canon
            .get(out_pos)
            .is_none_or(|c| std::mem::discriminant(c) != stmts_disc)
        {
            return false;
        }
        out_pos += 1;
    }
    out_pos == f_canon.len()
}

fn collect_local_defs_in_leaf(l: &Leaf, defs: &mut BTreeSet<String>) {
    match l {
        Leaf::Raw(
            Stmt::Declare { name, .. } | Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name },
        )
        | Leaf::Decl { name, .. } => {
            defs.insert(name.clone());
        }
        Leaf::Destructure { keys, rest, .. } => {
            defs.insert(rest.clone());
            for (_, t) in keys {
                defs.insert(t.clone());
            }
        }
        Leaf::ObjDestructure { keys, .. } => {
            for (_, t) in keys {
                defs.insert(t.clone());
            }
        }
        Leaf::Raw(Stmt::LexStore { name, .. }) if name.starts_with('v') => {
            defs.insert(name.clone());
        }
        _ => {}
    }
}

fn collect_local_defs_in_ftok(tok: &FTok) -> BTreeSet<String> {
    let mut defs = BTreeSet::new();
    match tok {
        FTok::Leaf(l) => collect_local_defs_in_leaf(l, &mut defs),
        FTok::Node(root) => {
            let mut stack: Vec<&[SNode]> = vec![std::slice::from_ref(root)];
            while let Some(seq) = stack.pop() {
                for n in seq {
                    match n {
                        SNode::Stmts(ls) => {
                            for l in ls {
                                collect_local_defs_in_leaf(l, &mut defs);
                            }
                        }
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            stack.push(otherwise);
                            stack.push(then);
                        }
                        SNode::While { body: b, .. }
                        | SNode::DoWhile { body: b, .. }
                        | SNode::Block(b)
                        | SNode::Labeled { body: b, .. } => stack.push(b),
                        SNode::ForOf {
                            binding, body: b, ..
                        }
                        | SNode::ForIn {
                            binding, body: b, ..
                        } => {
                            defs.insert(binding.clone());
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
                                if let Some(b) = &c.binding {
                                    defs.insert(b.clone());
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
        }
    }
    defs
}

fn collect_used_names_in_expr(root: &Expr, out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name) => {
                out.insert(name.clone());
            }
            Expr::GlobalThis => {
                out.insert("globalThis".to_string());
            }
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
}

fn collect_used_names_in_leaf(l: &Leaf, out: &mut BTreeSet<String>) {
    match l {
        Leaf::Raw(
            Stmt::Declare { name, .. }
            | Stmt::PhiDecl { name, .. }
            | Stmt::CatchBind { name }
            | Stmt::GlobalStore { name, .. }
            | Stmt::ModuleStore { name, .. },
        )
        | Leaf::Decl { name, .. } => {
            out.insert(name.clone());
        }
        Leaf::Raw(Stmt::PhiAssign { target, .. } | Stmt::LexStore { name: target, .. })
        | Leaf::Assign { target, .. } => {
            out.insert(target.clone());
        }
        Leaf::Destructure { keys, rest, .. } => {
            out.insert(rest.clone());
            for (_, t) in keys {
                out.insert(t.clone());
            }
        }
        Leaf::ObjDestructure { keys, .. } => {
            for (_, t) in keys {
                out.insert(t.clone());
            }
        }
        _ => {}
    }
    for e in leaf_exprs(l) {
        collect_used_names_in_expr(e, out);
    }
}

fn collect_used_names_in_ftok(tok: &FTok) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    match tok {
        FTok::Leaf(l) => collect_used_names_in_leaf(l, &mut out),
        FTok::Node(root) => {
            let mut stack: Vec<&[SNode]> = vec![std::slice::from_ref(root)];
            while let Some(seq) = stack.pop() {
                for n in seq {
                    match n {
                        SNode::Stmts(leaves) => {
                            for l in leaves {
                                collect_used_names_in_leaf(l, &mut out);
                            }
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            collect_used_names_in_expr(cond, &mut out);
                            stack.push(otherwise);
                            stack.push(then);
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                collect_used_names_in_expr(c, &mut out);
                            }
                            stack.push(body);
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            collect_used_names_in_expr(cond, &mut out);
                            stack.push(body);
                        }
                        SNode::ForOf {
                            binding,
                            iter,
                            body,
                            ..
                        } => {
                            out.insert(binding.clone());
                            collect_used_names_in_expr(iter, &mut out);
                            stack.push(body);
                        }
                        SNode::ForIn {
                            binding, obj, body, ..
                        } => {
                            out.insert(binding.clone());
                            collect_used_names_in_expr(obj, &mut out);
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
                                if let Some(b) = &c.binding {
                                    out.insert(b.clone());
                                }
                                stack.push(&c.body);
                            }
                            stack.push(body);
                        }
                        SNode::Switch { disc, cases } => {
                            collect_used_names_in_expr(disc, &mut out);
                            for c in cases.iter().rev() {
                                for t in &c.tests {
                                    collect_used_names_in_expr(t, &mut out);
                                }
                                stack.push(&c.body);
                            }
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                    }
                }
            }
        }
    }
    out
}

fn extract_absorbed_normal_finally_tail(
    root_body: &mut Vec<SNode>,
    f_tok_len: usize,
    f_canon: &[SNode],
    cx: &HbcGenCx,
) -> Option<(Vec<SNode>, Vec<SNode>)> {
    // Walk down the unique normal-completion spine of `root_body` iteratively,
    // collecting any enclosing inner-catch local bindings that `<AFTER>` must not
    // reference once hoisted outside `Try` (Stage-C `escaped_decls` hoists `Try.body`
    // SSA temps across `Try`, whereas `InnerCatch` bindings are scoped to `catch`; `#147`).
    let mut inner_catch_forbidden: BTreeSet<String> = BTreeSet::new();
    let mut spine_depth = 0usize;
    let mut cur: &mut Vec<SNode> = root_body;

    loop {
        let last_pos = cur.iter().rposition(|n| !is_non_marker_honest(n))?;
        let prefix_falls_through = ft_list_fallthrough(&cur[..last_pos]);
        enum Step {
            IfArm(bool),
            InnerCatch,
            InnerBody,
            Stop,
        }
        let mut dummy_consts = BTreeSet::new();
        let step = match &cur[last_pos] {
            SNode::If { cond, .. } if prefix_falls_through => {
                if let Some(then_is_ret) = match_mode_zero_expr(
                    cond,
                    cx.genobj_id,
                    &cx.const_env,
                    &cx.cmp_env,
                    &mut dummy_consts,
                ) {
                    // `return_mode` (`=== 0.0`) is the early `.return()` exit;
                    // `!return_mode` is the normal-completion continuation!
                    Step::IfArm(!then_is_ret)
                } else {
                    Step::Stop
                }
            }
            SNode::Try {
                body: ib,
                catches: ic,
                finally: None,
                ..
            } if ic.len() == 1 && prefix_falls_through => {
                if seq_ends_with_unconditional_throw(ib) {
                    if let Some(b) = ic[0].binding.as_ref() {
                        inner_catch_forbidden.insert(b.clone());
                    }
                    Step::InnerCatch
                } else if seq_ends_with_unconditional_throw(&ic[0].body) {
                    Step::InnerBody
                } else {
                    Step::Stop
                }
            }
            _ => Step::Stop,
        };
        match step {
            Step::IfArm(into_then) => {
                spine_depth += 1;
                let SNode::If {
                    then, otherwise, ..
                } = &mut cur[last_pos]
                else {
                    return None;
                };
                cur = if into_then { then } else { otherwise };
            }
            Step::InnerCatch => {
                spine_depth += 1;
                let SNode::Try { catches, .. } = &mut cur[last_pos] else {
                    return None;
                };
                cur = &mut catches[0].body;
            }
            Step::InnerBody => {
                spine_depth += 1;
                let SNode::Try { body, .. } = &mut cur[last_pos] else {
                    return None;
                };
                cur = body;
            }
            Step::Stop => break,
        }
    }

    // Never extract an "absorbed" finally tail at depth 0 of `Try.body` —
    // every top-level statement of `Try.body` is inside `Try.protected`, whereas
    // an unprotected normal-completion `<F>` copy is only ever absorbed inside a
    // diverging child `If` or inner `Try` arm (`spine_depth >= 1`).
    if spine_depth == 0 {
        return None;
    }

    // Inside `cur`, locate `[<PREFIX...>, <F...>, <AFTER...>]` where `<F>` matches
    // `f_canon`, `<AFTER>` ends abruptly (`Return` / `Throw`), and `<AFTER>` is
    // completely disjoint from all declarations in `<F>` (and from `<PREFIX>` +
    // `inner_catch_forbidden` when inside an `InnerCatch`), while preserving all
    // synthetic provenance markers in `<PREFIX>` and `<AFTER>` (#147).
    let raw_toks = ft_flatten(cur);
    let sig_indices: Vec<usize> = raw_toks
        .iter()
        .enumerate()
        .filter_map(|(idx, t)| (!is_clean_ignorable_ftok(t)).then_some(idx))
        .collect();
    if sig_indices.len() < f_tok_len {
        return None;
    }

    let mut suffix_abrupt = vec![false; raw_toks.len() + 1];
    for idx in (0..raw_toks.len()).rev() {
        suffix_abrupt[idx] = suffix_abrupt[idx + 1] || ftok_is_abrupt(&raw_toks[idx]);
    }
    let has_inner_catch = !inner_catch_forbidden.is_empty();
    let defs_per_tok: Vec<BTreeSet<String>> =
        raw_toks.iter().map(collect_local_defs_in_ftok).collect();
    let uses_per_tok: Vec<BTreeSet<String>> =
        raw_toks.iter().map(collect_used_names_in_ftok).collect();
    let max_start_p = sig_indices.len() - f_tok_len;
    let mut prefix_cursor = if has_inner_catch {
        sig_indices[max_start_p]
    } else {
        0
    };
    let mut prefix_def_counts: BTreeMap<String, usize> = BTreeMap::new();
    for def_set in defs_per_tok.iter().take(prefix_cursor) {
        for d in def_set {
            *prefix_def_counts.entry(d.clone()).or_insert(0) += 1;
        }
    }
    let mut suffix_cursor = raw_toks.len();
    let mut suffix_uses: BTreeSet<String> = BTreeSet::new();
    let mut permanent_forbidden_hit = false;
    let mut active_prefix_hits: BTreeSet<String> = BTreeSet::new();

    // Search right-to-left for `<F>` followed by a non-empty diverging `<AFTER>`
    // (or exact spine tail).
    for start_p in (0..=max_start_p).rev() {
        let raw_f_start = sig_indices[start_p];
        let prev_bound = if start_p > 0 {
            sig_indices[start_p - 1] + 1
        } else {
            0
        };
        let mut actual_f_start = raw_f_start;
        let mut back = raw_f_start;
        while back > prev_bound && is_clean_ignorable_ftok(&raw_toks[back - 1]) {
            back -= 1;
            if matches!(
                &raw_toks[back],
                FTok::Node(n) if CoroFoldMeta::parse_ys_prov_marker(n).is_some()
            ) {
                actual_f_start = back;
            }
        }
        let raw_f_end = sig_indices[start_p + f_tok_len - 1];
        while suffix_cursor > raw_f_end + 1 {
            suffix_cursor -= 1;
            for u in &uses_per_tok[suffix_cursor] {
                if suffix_uses.insert(u.clone()) && has_inner_catch {
                    if inner_catch_forbidden.contains(u) {
                        permanent_forbidden_hit = true;
                    }
                    if prefix_def_counts.contains_key(u) {
                        active_prefix_hits.insert(u.clone());
                    }
                }
            }
        }
        if has_inner_catch {
            while prefix_cursor > actual_f_start {
                prefix_cursor -= 1;
                for d in &defs_per_tok[prefix_cursor] {
                    let remove_def = match prefix_def_counts.get_mut(d) {
                        Some(cnt) => {
                            *cnt = cnt.saturating_sub(1);
                            *cnt == 0
                        }
                        None => false,
                    };
                    if remove_def {
                        prefix_def_counts.remove(d);
                        active_prefix_hits.remove(d);
                    }
                }
            }
        }
        let is_exact_spine_tail = start_p + f_tok_len == sig_indices.len();
        if !is_exact_spine_tail && !suffix_abrupt[raw_f_end + 1] {
            continue;
        }
        if has_inner_catch && (permanent_forbidden_hit || !active_prefix_hits.is_empty()) {
            continue;
        }
        let f_defs_used_in_suffix = !is_exact_spine_tail
            && defs_per_tok[actual_f_start..=raw_f_end]
                .iter()
                .any(|dset| dset.iter().any(|d| suffix_uses.contains(d)));
        if f_defs_used_in_suffix {
            continue;
        }
        let win_indices = &sig_indices[start_p..start_p + f_tok_len];
        if !borrowed_win_matches_discriminants(&raw_toks, win_indices, f_canon) {
            continue;
        }
        let win_toks: Vec<FTok> = win_indices.iter().map(|&ri| raw_toks[ri].clone()).collect();
        let win_nodes = ft_regroup(win_toks);
        if canon_nodes_deep(&win_nodes) != f_canon {
            continue;
        }
        let stripped_f_nodes = ft_regroup(raw_toks[actual_f_start..=raw_f_end].to_vec());
        let after_nodes = if is_exact_spine_tail {
            Vec::new()
        } else {
            ft_regroup(raw_toks[raw_f_end + 1..].to_vec())
        };
        *cur = ft_regroup(raw_toks[..actual_f_start].to_vec());
        return Some((after_nodes, stripped_f_nodes));
    }
    None
}

fn sweep_dead_hoisted_phi_decls(
    nodes: &mut Vec<SNode>,
    candidates: &BTreeSet<String>,
    pending_cleanups: &BTreeMap<u32, Vec<SNode>>,
) {
    if candidates.is_empty() {
        return;
    }
    // Single `O(N)` iterative scan collecting every candidate name that still has
    // a non-`PhiDecl` assignment/declaration or expression read anywhere in `nodes`
    // (or in pending `.return()` cleanups).
    let mut live_names: BTreeSet<String> = BTreeSet::new();
    let record_expr = |e: &Expr, live: &mut BTreeSet<String>| {
        let mut estack = vec![e];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name)
                    if candidates.contains(name) =>
                {
                    live.insert(name.clone());
                }
                Expr::GlobalThis if candidates.contains("globalThis") => {
                    live.insert("globalThis".to_string());
                }
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    for cleanup in pending_cleanups.values() {
        stack.push(cleanup);
    }
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(run) => {
                    for l in run {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { .. }) => {}
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                            | Leaf::Assign { target, value } => {
                                if candidates.contains(target) {
                                    live_names.insert(target.clone());
                                }
                                record_expr(value, &mut live_names);
                            }
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                if candidates.contains(name) {
                                    live_names.insert(name.clone());
                                }
                                record_expr(value, &mut live_names);
                            }
                            Leaf::Decl { name, value, .. } => {
                                if candidates.contains(name) {
                                    live_names.insert(name.clone());
                                }
                                if let Some(v) = value {
                                    record_expr(v, &mut live_names);
                                }
                            }
                            other => {
                                for e in leaf_exprs(other) {
                                    record_expr(e, &mut live_names);
                                }
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    record_expr(cond, &mut live_names);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        record_expr(c, &mut live_names);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    record_expr(cond, &mut live_names);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    if candidates.contains(binding) {
                        live_names.insert(binding.clone());
                    }
                    record_expr(iter, &mut live_names);
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    if candidates.contains(binding) {
                        live_names.insert(binding.clone());
                    }
                    record_expr(obj, &mut live_names);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    record_expr(disc, &mut live_names);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            record_expr(t, &mut live_names);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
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
                        if let Some(b) = &c.binding
                            && candidates.contains(b)
                        {
                            live_names.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    let dead_phis: BTreeSet<String> = candidates
        .iter()
        .filter(|&c| !live_names.contains(c))
        .cloned()
        .collect();
    if dead_phis.is_empty() {
        return;
    }
    fold_snode_vecs_postorder(nodes, |seq| {
        seq.retain_mut(|n| match n {
            SNode::Stmts(run) => {
                run.retain(|l| {
                    !matches!(l, Leaf::Raw(Stmt::PhiDecl { name, .. }) if dead_phis.contains(name))
                });
                !run.is_empty()
            }
            _ => true,
        });
    });
}

fn slice_targets_this_loop_continue(nodes: &[SNode], outer_label: Option<&str>) -> bool {
    // `(slice, inside_inner_loop)`
    let mut stack: Vec<(&[SNode], bool)> = vec![(nodes, false)];
    while let Some((seq, in_inner)) = stack.pop() {
        for n in seq {
            match n {
                SNode::Continue { label: None } if !in_inner => return true,
                SNode::Continue { label: Some(l) } if outer_label == Some(l.as_str()) => {
                    return true;
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, in_inner));
                    stack.push((then, in_inner));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push((b, in_inner)),
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push((b, true)),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push((f, in_inner));
                    }
                    for c in catches.iter().rev() {
                        stack.push((&c.body, in_inner));
                    }
                    stack.push((body, in_inner));
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push((&c.body, in_inner));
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

fn adjust_non_phi_name_count_entry(
    name: &str,
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    if increment {
        *counts.entry(name.to_string()).or_insert(0) += 1;
    } else if let Some(entry) = counts.get_mut(name) {
        *entry = entry.saturating_sub(1);
        if *entry == 0 {
            counts.remove(name);
        }
    }
}

fn adjust_non_phi_name_counts_expr(
    root: &Expr,
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    let mut estack = vec![root];
    while let Some(e) = estack.pop() {
        match e {
            Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name) => {
                adjust_non_phi_name_count_entry(name, counts, increment);
            }
            Expr::GlobalThis => {
                adjust_non_phi_name_count_entry("globalThis", counts, increment);
            }
            _ => {}
        }
        estack.extend(expr_children(e));
    }
}

/// Incrementally adjust non-`PhiDecl` assignment, declaration, and expression
/// reference counts for all names in `nodes` (matching [`nodes_use_any_non_phi_decl`]).
fn adjust_non_phi_name_counts(
    nodes: &[SNode],
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    adjust_ast_name_counts(nodes, false, counts, increment);
}

fn adjust_ast_name_counts(
    nodes: &[SNode],
    include_phi_decls: bool,
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                if include_phi_decls {
                                    adjust_non_phi_name_count_entry(name, counts, increment);
                                }
                                continue;
                            }
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::LexStore { name, .. }
                                | Stmt::GlobalStore { name, .. }
                                | Stmt::ModuleStore { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => {
                                adjust_non_phi_name_count_entry(name, counts, increment);
                            }
                            Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Assign { target, .. } => {
                                adjust_non_phi_name_count_entry(target, counts, increment);
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                adjust_non_phi_name_count_entry(rest, counts, increment);
                                for (_, t) in keys {
                                    adjust_non_phi_name_count_entry(t, counts, increment);
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    adjust_non_phi_name_count_entry(t, counts, increment);
                                }
                            }
                            _ => {}
                        }
                        for e in leaf_exprs(l) {
                            adjust_non_phi_name_counts_expr(e, counts, increment);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    adjust_non_phi_name_counts_expr(cond, counts, increment);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        adjust_non_phi_name_counts_expr(c, counts, increment);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    adjust_non_phi_name_counts_expr(cond, counts, increment);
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
                        if let Some(b) = &c.binding {
                            adjust_non_phi_name_count_entry(b, counts, increment);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    adjust_non_phi_name_count_entry(binding, counts, increment);
                    adjust_non_phi_name_counts_expr(iter, counts, increment);
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    adjust_non_phi_name_count_entry(binding, counts, increment);
                    adjust_non_phi_name_counts_expr(obj, counts, increment);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    adjust_non_phi_name_counts_expr(disc, counts, increment);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            adjust_non_phi_name_counts_expr(t, counts, increment);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

/// Whether `nodes` contains any non-`PhiDecl` assignment, declaration, binding, or
/// expression read of any name in `names` (matching [`adjust_non_phi_name_counts`],
/// allowing hoisted `var <phi>;` declarations above `yield*` that
/// [`sweep_dead_hoisted_phi_decls`] removes once dead; `#147`).
fn nodes_use_any_non_phi_decl(nodes: &[SNode], names: &[String]) -> bool {
    if names.is_empty() {
        return false;
    }
    let name_set: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    let expr_hits = |root: &Expr| -> bool {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name)
                    if name_set.contains(name.as_str()) =>
                {
                    return true;
                }
                Expr::GlobalThis if name_set.contains("globalThis") => {
                    return true;
                }
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
        false
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if matches!(l, Leaf::Raw(Stmt::PhiDecl { .. })) {
                            continue;
                        }
                        let lhs_hit = match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::LexStore { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => name_set.contains(name.as_str()),
                            Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Assign { target, .. } => name_set.contains(target.as_str()),
                            Leaf::Destructure { keys, rest, .. } => {
                                name_set.contains(rest.as_str())
                                    || keys.iter().any(|(_, t)| name_set.contains(t.as_str()))
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                keys.iter().any(|(_, t)| name_set.contains(t.as_str()))
                            }
                            _ => false,
                        };
                        if lhs_hit || leaf_exprs(l).into_iter().any(&expr_hits) {
                            return true;
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_hits(cond) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond.as_ref().is_some_and(&expr_hits) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_hits(cond) {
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
                        if c.binding.as_deref().is_some_and(|b| name_set.contains(b)) {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    if name_set.contains(binding.as_str()) || expr_hits(iter) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    if name_set.contains(binding.as_str()) || expr_hits(obj) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_hits(disc) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(&expr_hits) {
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

fn nodes_have_resume_mode_read(nodes: &[SNode]) -> bool {
    let expr_has_mode_read = |root: &Expr| -> bool {
        let mut estack = vec![root];
        while let Some(e) = estack.pop() {
            if matches!(e, Expr::GeneratorDriver { resume: false, .. }) {
                return true;
            }
            estack.extend(expr_children(e));
        }
        false
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        if leaf_exprs(l).into_iter().any(expr_has_mode_read) {
                            return true;
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_has_mode_read(cond) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond.as_ref().is_some_and(expr_has_mode_read) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_has_mode_read(cond) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if expr_has_mode_read(iter) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_has_mode_read(obj) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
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
                SNode::Switch { disc, cases } => {
                    if expr_has_mode_read(disc) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(expr_has_mode_read) {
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
