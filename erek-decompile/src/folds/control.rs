//! Control-flow desugaring folds: `switch` re-detection and duplicated-`finally` folding.

use super::*;

// ── Fold 5: switch re-detection ──────────────────────────────────────

pub(in crate::folds) fn fold_switches(nodes: &mut [SNode], stats: &mut FoldStats) {
    let mut i = 0;
    while i < nodes.len() {
        let Some((disc, cases)) = match_switch_chain(&nodes[i]) else {
            i += 1;
            continue;
        };
        if cases.len() < 2 {
            i += 1;
            continue;
        }
        stats.switch += 1;
        nodes[i] = SNode::Switch { disc, cases };
        i += 1;
    }
}

/// Match an `if (x === lit) {…} else if (x === lit) {…} …` chain.
pub(in crate::folds) fn match_switch_chain(n: &SNode) -> Option<(Expr, Vec<SwitchCase>)> {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = n
    else {
        return None;
    };
    // Polarity-aware: a `isfalse(x === lit)` / `!(x === lit)` test puts
    // the case body in the FALSE arm and the chain continuation in the
    // true arm (dream gate: the polarity-blind form swapped the arms of
    // `x ?? y` — local/optional-chain).
    let (disc, lit, positive) = switch_test(cond)?;
    let (case_body, cont) = if positive {
        (then, otherwise)
    } else {
        (otherwise, then)
    };
    // An unlabeled `break` in a case arm changes meaning under the
    // fold: before the fold it exits the enclosing LOOP; inside a
    // `switch` it would exit the switch (dream gate:
    // opt-try-catch-func/test-nested-try-catch hung —
    // `case 5.0: break` fell back into the loop, d-P5). The fold is
    // cosmetic; keep the if-chain instead. (Labeled breaks name their
    // target and `continue` ignores switches, so both are safe.)
    if arm_has_loop_break(case_body) {
        return None;
    }
    let mut cases = vec![SwitchCase {
        tests: vec![lit],
        body: with_break(case_body.clone()),
    }];
    let mut rest = cont;
    loop {
        match rest.as_slice() {
            [
                SNode::If {
                    cond: c2,
                    then: t2,
                    otherwise: o2,
                },
            ] => {
                let (d2, lit2, pos2) = switch_test(c2)?;
                if d2 != disc {
                    return None;
                }
                let (body2, cont2) = if pos2 { (t2, o2) } else { (o2, t2) };
                if arm_has_loop_break(body2) {
                    return None;
                }
                cases.push(SwitchCase {
                    tests: vec![lit2],
                    body: with_break(body2.clone()),
                });
                rest = cont2;
            }
            [] => break,
            // A nested switch on the SAME discriminant (a chain folded
            // bottom-up, or the state-machine dispatch chain) flattens
            // into this one's cases.
            [
                SNode::Switch {
                    disc: d2,
                    cases: c2,
                },
            ] if *d2 == disc => {
                cases.extend(c2.iter().cloned());
                break;
            }
            other => {
                if arm_has_loop_break(other) {
                    return None;
                }
                cases.push(SwitchCase {
                    tests: vec![],
                    body: other.to_vec(),
                });
                break;
            }
        }
    }
    Some((disc, cases))
}

/// Whether an arm of a foldable if-chain contains an unlabeled `break`
/// at case-arm depth — a loop exit that a `switch` wrapper would
/// reinterpret as a switch exit. Nested loops/switches intercept their
/// own breaks, so the walk does not descend into them.
pub(in crate::folds) fn arm_has_loop_break(nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Break { label: None } => return true,
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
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
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Switch { .. }
                | SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    false
}

/// The `(discriminant, case-literal)` of a POSITIVE `x === lit`
/// condition. Only the truth-preserving `istrue` wrapper may be
/// stripped — `isfalse`/`!` invert the arms and a `case lit:` body
/// would run on the WRONG polarity (d-P4 dream gate: `x ?? y`'s
/// `isfalse(x === undefined)` chain folded into a switch with the
/// undefined/default arms swapped — local/optional-chain).
pub(in crate::folds) fn switch_test(cond: &Expr) -> Option<(Expr, Expr, bool)> {
    let mut c = cond;
    let mut positive = true;
    loop {
        match c {
            Expr::Unary {
                op: erek_ir::op::UnOp::IsTrue | erek_ir::op::UnOp::JumpNez,
                operand,
            } => c = operand,
            Expr::Unary {
                op:
                    erek_ir::op::UnOp::IsFalse
                    | erek_ir::op::UnOp::JumpEqz
                    | erek_ir::op::UnOp::LogicalNot,
                operand,
            } => {
                positive = !positive;
                c = operand;
            }
            _ => break,
        }
    }
    match c {
        Expr::Compare {
            op: erek_ir::op::CmpOp::StrictEq,
            left,
            right,
        } => {
            let is_disc = |e: &Expr| matches!(e, Expr::Temp { .. } | Expr::Ident(_));
            if is_disc(left) && matches!(right.as_ref(), Expr::Lit(_)) {
                Some((left.as_ref().clone(), right.as_ref().clone(), positive))
            } else if is_disc(right) && matches!(left.as_ref(), Expr::Lit(_)) {
                Some((right.as_ref().clone(), left.as_ref().clone(), positive))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Append a `break` to a case body unless it already ends terminal.
pub(in crate::folds) fn with_break(mut body: Vec<SNode>) -> Vec<SNode> {
    let terminal = body.last().is_some_and(crate::structure::is_terminal_node);
    if !terminal {
        body.push(SNode::Break { label: None });
    }
    body
}

// ── d-P8: the finally fold ──────────────────────────────────────────
//
// es2abc has no `finally` marker: it duplicates the finally body onto
// every exit path of the protected construct and registers an
// exception DISPATCH handler that runs the finally body once and
// rethrows. d-P3's try machinery emits that faithfully but verbosely:
// a handler-protecting outer `try` (the "finally idiom" note) whose
// catch is a phi dispatch — a switch on a phi temp whose
// `case undefined:` arm holds the finally body, followed by a
// rethrow-unless-hole conditional — plus the finally body inlined
// before every `return`/exiting `break`/`continue` and on the
// normal-completion fall-through path.
//
// This fold recognizes that exact shape and re-factors it into
// `try { … } catch … finally { F }`. The equivalence is the JS
// finally completion semantics: F runs on normal completion, before
// any return/break/continue completes, and on exceptional exit —
// exactly the paths es2abc duplicated F onto. The dispatch's
// `default:` arm (skip F when the exception came from F itself)
// matches the finally clause's run-F-once semantics.
//
// Every check is conservative: any shape doubt keeps the duplicated
// form with its honesty notes (the fallback-honesty rule).

/// A flattened statement-list token for the finally fold: one leaf, or
/// one whole nested node (nested nodes never appear in a foldable
/// finally template, so they never match — conservatism for free).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::folds) enum FTok {
    /// A single statement.
    Leaf(Leaf),
    /// A nested structured node.
    Node(SNode),
}

/// Flatten a statement list to tokens (a `Stmts` run becomes one token
/// per leaf; any other node is one opaque token).
pub(in crate::folds) fn ft_flatten(nodes: &[SNode]) -> Vec<FTok> {
    let mut out = Vec::new();
    for n in nodes {
        match n {
            SNode::Stmts(ls) => out.extend(ls.iter().cloned().map(FTok::Leaf)),
            other => out.push(FTok::Node(other.clone())),
        }
    }
    out
}

/// Regroup tokens into a statement list (consecutive leaves share one
/// `Stmts` node; empty runs are dropped). Semantics-neutral: emission
/// iterates leaves regardless of grouping.
pub(in crate::folds) fn ft_regroup(toks: Vec<FTok>) -> Vec<SNode> {
    let mut out: Vec<SNode> = Vec::new();
    let mut run: Vec<Leaf> = Vec::new();
    for t in toks {
        match t {
            FTok::Leaf(l) => run.push(l),
            FTok::Node(n) => {
                if !run.is_empty() {
                    out.push(SNode::Stmts(std::mem::take(&mut run)));
                }
                out.push(n);
            }
        }
    }
    if !run.is_empty() {
        out.push(SNode::Stmts(run));
    }
    out
}

/// The definition-site names of a token run (first-occurrence order) —
/// the names each duplicated finally copy binds for itself (the
/// legalizer disambiguates the copies: `print$1`/`print$2`/…).
pub(in crate::folds) fn ftok_def_names(toks: &[FTok]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |n: &String| {
        if !out.contains(n) {
            out.push(n.clone());
        }
    };
    for t in toks {
        let FTok::Leaf(l) = t else { continue };
        match l {
            Leaf::Raw(Stmt::Declare { name, .. })
            | Leaf::Raw(Stmt::PhiDecl { name, .. })
            | Leaf::Raw(Stmt::CatchBind { name })
            | Leaf::Decl { name, .. } => push(name),
            Leaf::Destructure { keys, rest, .. } => {
                for (_, target) in keys {
                    push(target);
                }
                push(rest);
            }
            Leaf::ObjDestructure { keys, .. } => {
                for (_, target) in keys {
                    push(target);
                }
            }
            _ => {}
        }
    }
    out
}

/// Rename a temp/ident occurrence when it is one of the run's own
/// definition-site names.
pub(in crate::folds) fn canon_name(
    name: &mut String,
    map: &std::collections::HashMap<String, String>,
) {
    if let Some(r) = map.get(name) {
        *name = r.clone();
    }
}

/// Alpha-rename a run-local name inside an expression and erase the
/// SSA provenance of temp references (copies sit at different SSA
/// values; their NAMES carry the identity).
pub(in crate::folds) fn canon_expr(e: &mut Expr, map: &std::collections::HashMap<String, String>) {
    let mut stack: Vec<&mut Expr> = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { value, name } => {
                canon_name(name, map);
                *value = erek_ir::ValueId::new(0);
            }
            Expr::Ident(name) => canon_name(name, map),
            _ => {}
        }
        for c in expr_children_mut(cur).into_iter().rev() {
            stack.push(c);
        }
    }
}

/// Alpha-rename/provenance-erase one statement.
pub(in crate::folds) fn canon_stmt(s: &mut Stmt, map: &std::collections::HashMap<String, String>) {
    match s {
        Stmt::Declare {
            name,
            value,
            value_id,
            ..
        } => {
            canon_name(name, map);
            canon_expr(value, map);
            *value_id = erek_ir::ValueId::new(0);
        }
        Stmt::PhiDecl { name, value_id } => {
            canon_name(name, map);
            *value_id = erek_ir::ValueId::new(0);
        }
        Stmt::PhiAssign {
            target, value, to, ..
        } => {
            canon_name(target, map);
            canon_expr(value, map);
            *to = erek_ir::BlockId::new(0);
        }
        Stmt::Expr(e) | Stmt::Throw(e) => canon_expr(e, map),
        Stmt::ThrowIfNotObject { value, loc } => {
            canon_expr(value, map);
            *loc = None;
        }
        Stmt::Return(Some(e)) => canon_expr(e, map),
        Stmt::StoreProp { object, value, .. } => {
            canon_expr(object, map);
            canon_expr(value, map);
        }
        Stmt::StoreIndex {
            object,
            index,
            value,
            ..
        } => {
            canon_expr(object, map);
            canon_expr(index, map);
            canon_expr(value, map);
        }
        Stmt::StoreDyn {
            object, key, value, ..
        } => {
            canon_expr(object, map);
            canon_expr(key, map);
            canon_expr(value, map);
        }
        Stmt::DefineMethod { object, func, .. } => {
            canon_expr(object, map);
            canon_expr(func, map);
        }
        Stmt::StorePrivate { object, value, .. } => {
            canon_expr(object, map);
            canon_expr(value, map);
        }
        Stmt::StoreSuper { key, value, .. } => {
            if let Some(k) = key {
                canon_expr(k, map);
            }
            canon_expr(value, map);
        }
        Stmt::LexStore { value, .. }
        | Stmt::GlobalStore { value, .. }
        | Stmt::ModuleStore { value, .. } => canon_expr(value, map),
        Stmt::Switch { disc, cases, .. } => {
            canon_expr(disc, map);
            for (c, _) in cases {
                canon_expr(c, map);
            }
        }
        Stmt::CatchBind { name } => canon_name(name, map),
        Stmt::Elided { loc, .. } | Stmt::Fallback { loc, .. } => *loc = None,
        _ => {}
    }
}

/// Alpha-rename/provenance-erase one token.
pub(in crate::folds) fn canon_tok(t: &mut FTok, map: &std::collections::HashMap<String, String>) {
    let FTok::Leaf(l) = t else { return };
    match l {
        Leaf::Raw(s) => canon_stmt(s, map),
        Leaf::Destructure { obj, keys, rest } => {
            canon_expr(obj, map);
            for (_, target) in keys {
                canon_name(target, map);
            }
            canon_name(rest, map);
        }
        Leaf::ObjDestructure { obj, keys, .. } => {
            canon_expr(obj, map);
            for (_, target) in keys {
                canon_name(target, map);
            }
        }
        Leaf::Decl { name, value, .. } => {
            canon_name(name, map);
            if let Some(v) = value {
                canon_expr(v, map);
            }
        }
        Leaf::Assign { target, value } => {
            canon_name(target, map);
            canon_expr(value, map);
        }
    }
}

/// The canonical form of a token run: run-local definition names
/// replaced by first-occurrence placeholders (`#d0`, `#d1`, …) and SSA
/// provenance erased. Two duplicated finally copies are structurally
/// equal IFF their canonical forms are equal (external names — same
/// SSA temps, same literals — compare verbatim).
pub(in crate::folds) fn ft_canon(toks: &[FTok]) -> Vec<FTok> {
    let mut out = toks.to_vec();
    let map: std::collections::HashMap<String, String> = ftok_def_names(toks)
        .into_iter()
        .enumerate()
        .map(|(i, n)| (n, format!("#d{i}")))
        .collect();
    for t in out.iter_mut() {
        canon_tok(t, &map);
    }
    out
}

/// Bookkeeping-only leaf of the es2abc finally dispatch: phi wiring
/// whose value is a plain temp/identifier/literal copy. Anything
/// effectful (calls, stores, real computation) is NOT bookkeeping.
pub(in crate::folds) fn ft_bookkeeping(l: &Leaf) -> bool {
    let simple = |e: &Expr| matches!(e, Expr::Temp { .. } | Expr::Ident(_) | Expr::Lit(_));
    match l {
        Leaf::Raw(Stmt::PhiDecl { .. })
        | Leaf::Raw(Stmt::Unreachable)
        | Leaf::Raw(Stmt::CatchBind { .. }) => true,
        Leaf::Raw(Stmt::PhiAssign { value, .. }) => simple(value),
        Leaf::Raw(Stmt::Declare { value, .. }) => simple(value),
        _ => false,
    }
}

/// The extracted finally idiom.
pub(in crate::folds) struct FinallyIdiom {
    /// The finally body, as raw tokens (emitted verbatim).
    pub(in crate::folds) body: Vec<FTok>,
    /// Its canonical form (the match template).
    pub(in crate::folds) canon: Vec<FTok>,
    /// The phi declarations the dissolved dispatch owned (re-hoisted
    /// before the folded try so surviving dead phi assigns still
    /// resolve to a `var` — module mode is strict).
    pub(in crate::folds) decls: Vec<Leaf>,
}

/// Extract the finally body from a dispatch-shaped handler body (the
/// outer wrapper's catch): phi bookkeeping + exactly one switch whose
/// `case undefined:` arm holds the finally body (default arm pure
/// bookkeeping) + the rethrow-unless-hole conditional whose thrown
/// temp traces through the copy chain to the catch binding.
pub(in crate::folds) fn ft_extract_dispatch(body: &[SNode], binding: &str) -> Option<FinallyIdiom> {
    let toks = ft_flatten(body);
    let mut switch_idx = None;
    let mut rethrow_idx = None;
    for (i, t) in toks.iter().enumerate() {
        match t {
            FTok::Node(SNode::Switch { .. }) => {
                if switch_idx.is_some() {
                    return None; // one dispatch switch only
                }
                switch_idx = Some(i);
            }
            FTok::Node(SNode::If { .. }) => {
                if rethrow_idx.is_some() {
                    return None; // one rethrow conditional only
                }
                rethrow_idx = Some(i);
            }
            FTok::Leaf(l) if ft_bookkeeping(l) => {}
            _ => return None, // anything else is real handler code
        }
    }
    let si = switch_idx?;
    let ri = rethrow_idx?;
    if ri < si {
        return None; // the rethrow follows the dispatch
    }
    // The dispatch switch: disc is a temp/ident; exactly two cases —
    // `case undefined:` (the finally run arm) and `default:` (pure
    // bookkeeping, no re-run of F — matches run-once semantics).
    let FTok::Node(SNode::Switch { disc, cases }) = &toks[si] else {
        unreachable!()
    };
    temp_name(disc)?;
    if cases.len() != 2 {
        return None;
    }
    let run = cases
        .iter()
        .find(|c| c.tests.len() == 1 && matches!(&c.tests[0], Expr::Lit(Lit::Undefined)))?;
    let default = cases.iter().find(|c| c.tests.is_empty())?;
    let run_toks = ft_flatten(&run.body);
    let default_toks = ft_flatten(&default.body);
    // The default arm: pure bookkeeping plus an optional closing break.
    let default_ok = default_toks.iter().all(|t| match t {
        FTok::Leaf(l) => ft_bookkeeping(l),
        FTok::Node(SNode::Break { label: None }) => true,
        _ => false,
    });
    if !default_ok {
        return None;
    }
    // The run arm: [finally body] [trailing bookkeeping] [break?].
    let mut f_len = run_toks.len();
    while f_len > 0 {
        let bk = match &run_toks[f_len - 1] {
            FTok::Leaf(l) => ft_bookkeeping(l),
            FTok::Node(SNode::Break { label: None }) => true,
            _ => false,
        };
        if bk {
            f_len -= 1;
        } else {
            break;
        }
    }
    let fbody: Vec<FTok> = run_toks[..f_len].to_vec();
    if fbody.is_empty() {
        return None;
    }
    // The template: flat statements only, no control transfers, no
    // nested nodes (v1 conservatism — copies must match leaf-for-leaf).
    let template_ok = fbody.iter().all(|t| match t {
        FTok::Leaf(Leaf::Raw(
            Stmt::Return(_) | Stmt::Throw(_) | Stmt::Branch { .. } | Stmt::CondBranch { .. },
        )) => false,
        FTok::Leaf(_) => true,
        FTok::Node(_) => false,
    });
    if !template_ok {
        return None;
    }
    // The rethrow conditional: `if (!(hole != X)) { return; } else {
    // throw X; }` (either polarity), and X must trace through the
    // bookkeeping copy chain to the catch binding.
    let FTok::Node(SNode::If {
        cond,
        then,
        otherwise,
    }) = &toks[ri]
    else {
        unreachable!()
    };
    let thrown = ft_rethrow_temp(cond, then, otherwise)?;
    // Copy chain: target <- source over all bookkeeping assigns.
    let mut edges: Vec<(String, String)> = Vec::new();
    for t in &toks {
        if let FTok::Leaf(l) = t {
            match l {
                Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                | Leaf::Assign { target, value } => {
                    if let Some(src) = temp_name(value) {
                        edges.push((target.clone(), src.to_string()));
                    }
                }
                Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                    if let Some(src) = temp_name(value) {
                        edges.push((name.clone(), src.to_string()));
                    }
                }
                _ => {}
            }
        }
    }
    // BFS from the thrown temp to the binding.
    let mut frontier = vec![thrown];
    let mut seen = std::collections::HashSet::new();
    let mut reaches = false;
    while let Some(x) = frontier.pop() {
        if x == binding {
            reaches = true;
            break;
        }
        if !seen.insert(x.clone()) {
            continue;
        }
        for (t, s) in &edges {
            if *t == x {
                frontier.push(s.clone());
            }
        }
    }
    if !reaches {
        return None;
    }
    // Hoist the dispatch's phi declarations (dead assigns elsewhere in
    // the function still reference them).
    let decls: Vec<Leaf> = toks
        .iter()
        .filter_map(|t| match t {
            FTok::Leaf(l @ Leaf::Raw(Stmt::PhiDecl { .. })) => Some(l.clone()),
            _ => None,
        })
        .collect();
    let canon = ft_canon(&fbody);
    Some(FinallyIdiom {
        body: fbody,
        canon,
        decls,
    })
}

/// The `(hole != X)` rethrow conditional, either polarity; returns the
/// rethrown temp's name when the shape is `{ return; }` vs `{ throw X; }`.
pub(in crate::folds) fn ft_rethrow_temp(
    cond: &Expr,
    then: &[SNode],
    otherwise: &[SNode],
) -> Option<String> {
    let mut e = cond;
    let mut negated = false;
    loop {
        match e {
            Expr::Unary {
                op: erek_ir::op::UnOp::IsTrue | erek_ir::op::UnOp::JumpNez,
                operand,
            } => e = operand,
            Expr::Unary {
                op:
                    erek_ir::op::UnOp::IsFalse
                    | erek_ir::op::UnOp::JumpEqz
                    | erek_ir::op::UnOp::LogicalNot,
                operand,
            } => {
                negated = !negated;
                e = operand;
            }
            _ => break,
        }
    }
    let Expr::Compare {
        op: erek_ir::op::CmpOp::NotEq | erek_ir::op::CmpOp::StrictNotEq,
        left,
        right,
    } = e
    else {
        return None;
    };
    let x = if matches!(left.as_ref(), Expr::Lit(Lit::Hole)) {
        temp_name(right)?
    } else if matches!(right.as_ref(), Expr::Lit(Lit::Hole)) {
        temp_name(left)?
    } else {
        return None;
    };
    // `!(hole != X)`: then = return, else = throw. Un-negated, swapped.
    let (ret_arm, throw_arm) = if negated {
        (then, otherwise)
    } else {
        (otherwise, then)
    };
    // `Ok(None)` = the return arm is clean; `Ok(Some(name))` = the
    // throw arm rethrows `name`.
    let arm_ok = |arm: &[SNode], want_throw: bool| -> Option<Option<String>> {
        let toks = ft_flatten(arm);
        let mut thrown = None;
        let mut saw_terminal = false;
        for t in &toks {
            match t {
                FTok::Leaf(Leaf::Raw(Stmt::Return(None))) if !want_throw => {
                    saw_terminal = true;
                }
                FTok::Leaf(Leaf::Raw(Stmt::Throw(v))) if want_throw => {
                    thrown = Some(temp_name(v)?.to_string());
                    saw_terminal = true;
                }
                FTok::Leaf(l) if ft_bookkeeping(l) => {}
                _ => return None,
            }
        }
        if !saw_terminal {
            return None;
        }
        Some(thrown)
    };
    arm_ok(ret_arm, false)?;
    let thrown = arm_ok(throw_arm, true)??;
    if thrown != x {
        return None; // the hole-guard and the rethrow must agree
    }
    Some(thrown)
}

/// May this statement list complete normally (fall through to whatever
/// follows)? Conservative: any doubt answers `true` (the fold then
/// REQUIRES the normal-completion finally copy — absence bails).
pub(in crate::folds) fn ft_list_fallthrough(nodes: &[SNode]) -> bool {
    run_ft_steps(FtStep::List(nodes))
}

#[cfg(test)]
pub(in crate::folds) fn ft_node_fallthrough(n: &SNode) -> bool {
    run_ft_steps(FtStep::Node(n))
}

enum FtStep<'a> {
    List(&'a [SNode]),
    Node(&'a SNode),
    All(usize),
    Any(usize),
}

fn run_ft_steps(initial: FtStep<'_>) -> bool {
    let mut steps: Vec<FtStep<'_>> = vec![initial];
    let mut vals: Vec<bool> = Vec::new();
    while let Some(step) = steps.pop() {
        match step {
            FtStep::List(slice) => {
                if slice.is_empty() {
                    vals.push(true);
                } else {
                    steps.push(FtStep::All(slice.len()));
                    for n in slice.iter().rev() {
                        steps.push(FtStep::Node(n));
                    }
                }
            }
            FtStep::Node(n) => match n {
                SNode::Stmts(ls) => {
                    vals.push(!ls.iter().any(|l| {
                        matches!(
                            l,
                            Leaf::Raw(Stmt::Return(_))
                                | Leaf::Raw(Stmt::Throw(_))
                                | Leaf::Raw(Stmt::Branch { .. })
                                | Leaf::Raw(Stmt::CondBranch { .. })
                        )
                    }));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    steps.push(FtStep::All(2));
                    steps.push(FtStep::List(otherwise));
                    steps.push(FtStep::List(then));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    // An exceptional path is not a NORMAL completion; a
                    // finally clause runs either way and changes nothing.
                    let _ = finally;
                    if catches.is_empty() {
                        steps.push(FtStep::List(body));
                    } else {
                        steps.push(FtStep::Any(1 + catches.len()));
                        for c in catches.iter().rev() {
                            steps.push(FtStep::List(&c.body));
                        }
                        steps.push(FtStep::List(body));
                    }
                }
                SNode::Block(body) => steps.push(FtStep::List(body)),
                SNode::Break { .. } | SNode::Continue { .. } => vals.push(false),
                // Loops, switches, labeled blocks, honesty comments: may
                // complete (a loop can break out, a comment says nothing).
                SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Switch { .. }
                | SNode::Labeled { .. }
                | SNode::Honest(_) => vals.push(true),
            },
            FtStep::All(k) => {
                let start = vals.len().saturating_sub(k);
                let r = vals.drain(start..).all(|x| x);
                vals.push(r);
            }
            FtStep::Any(k) => {
                let start = vals.len().saturating_sub(k);
                let r = vals.drain(start..).any(|x| x);
                vals.push(r);
            }
        }
    }
    vals.pop().unwrap_or(true)
}

/// Loop/switch nesting context for exit classification within the
/// protected construct C (a `break`/`continue` intercepted INSIDE C
/// needs no finally copy; one leaving C does).
#[derive(Clone, Copy)]
pub(in crate::folds) struct FtCtx {
    /// Enclosing loops within C.
    pub(in crate::folds) loops: usize,
    /// Enclosing loops + switches within C.
    pub(in crate::folds) breakables: usize,
}

fn take_ft_child(
    n: &mut SNode,
    slot: usize,
    ctx: FtCtx,
) -> Option<(Vec<SNode>, FtCtx, Option<String>)> {
    match n {
        SNode::If {
            then, otherwise, ..
        } => match slot {
            0 => Some((std::mem::take(then), ctx, None)),
            1 => Some((std::mem::take(otherwise), ctx, None)),
            _ => None,
        },
        SNode::While { label, body, .. } | SNode::DoWhile { label, body, .. } => {
            (slot == 0).then(|| {
                (
                    std::mem::take(body),
                    FtCtx {
                        loops: ctx.loops + 1,
                        breakables: ctx.breakables + 1,
                    },
                    label.clone(),
                )
            })
        }
        SNode::ForOf { body, .. } | SNode::ForIn { body, .. } => (slot == 0).then(|| {
            (
                std::mem::take(body),
                FtCtx {
                    loops: ctx.loops + 1,
                    breakables: ctx.breakables + 1,
                },
                None,
            )
        }),
        SNode::Switch { cases, .. } => cases.get_mut(slot).map(|c| {
            (
                std::mem::take(&mut c.body),
                FtCtx {
                    loops: ctx.loops,
                    breakables: ctx.breakables + 1,
                },
                None,
            )
        }),
        SNode::Labeled { label, body } => {
            (slot == 0).then(|| (std::mem::take(body), ctx, Some(label.clone())))
        }
        SNode::Block(body) => (slot == 0).then(|| (std::mem::take(body), ctx, None)),
        SNode::Try {
            body,
            catches,
            finally,
            ..
        } => {
            if slot == 0 {
                Some((std::mem::take(body), ctx, None))
            } else if slot <= catches.len() {
                Some((std::mem::take(&mut catches[slot - 1].body), ctx, None))
            } else if slot == 1 + catches.len() {
                finally.as_mut().map(|f| (std::mem::take(f), ctx, None))
            } else {
                None
            }
        }
        SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => None,
    }
}

fn put_ft_child(n: &mut SNode, slot: usize, child: Vec<SNode>) {
    match n {
        SNode::If {
            then, otherwise, ..
        } => match slot {
            0 => *then = child,
            1 => *otherwise = child,
            _ => {}
        },
        SNode::Block(body)
        | SNode::While { body, .. }
        | SNode::DoWhile { body, .. }
        | SNode::ForOf { body, .. }
        | SNode::ForIn { body, .. }
        | SNode::Labeled { body, .. } => {
            if slot == 0 {
                *body = child;
            }
        }
        SNode::Switch { cases, .. } => {
            if let Some(c) = cases.get_mut(slot) {
                c.body = child;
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
            } else if slot == 1 + catches.len()
                && let Some(f) = finally
            {
                *f = child;
            }
        }
        SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
    }
}

fn collect_block_scoped_decls_in_nodes(nodes: &[SNode], out: &mut BTreeSet<String>) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => {
                                out.insert(name.clone());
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
                    out.insert(binding.clone());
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
                            out.insert(b.clone());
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

fn nodes_reference_any_in_set(nodes: &[SNode], names: &BTreeSet<String>) -> bool {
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

fn try_body_or_catches_reference_any(try_node: &SNode, names: &BTreeSet<String>) -> bool {
    if names.is_empty() {
        return false;
    }
    let SNode::Try { body, catches, .. } = try_node else {
        return false;
    };
    nodes_reference_any_in_set(body, names)
        || catches.iter().any(|c| {
            c.binding.as_deref().is_some_and(|b| names.contains(b))
                || nodes_reference_any_in_set(&c.body, names)
        })
}

fn ft_strip_exits_flat(
    nodes: &mut Vec<SNode>,
    idiom: &FinallyIdiom,
    ctx: FtCtx,
    labels: &[String],
    strips: &mut usize,
    mut removed_nodes: Option<&mut Vec<SNode>>,
) -> Result<(), ()> {
    let k = idiom.canon.len();
    let toks = ft_flatten(nodes);
    let mut remove: Vec<usize> = Vec::new();
    for j in 0..toks.len() {
        let needs = match &toks[j] {
            FTok::Leaf(Leaf::Raw(Stmt::Return(_))) => true,
            FTok::Node(SNode::Break { label }) => match label {
                None => ctx.breakables == 0,
                Some(l) => !labels.contains(l),
            },
            FTok::Node(SNode::Continue { label }) => match label {
                None => ctx.loops == 0,
                Some(l) => !labels.contains(l),
            },
            _ => false,
        };
        if !needs {
            continue;
        }
        if j < k {
            return Err(());
        }
        let cand = &toks[j - k..j];
        if ft_canon(cand) != idiom.canon {
            return Err(());
        }
        if let FTok::Leaf(Leaf::Raw(Stmt::Return(Some(v)))) = &toks[j] {
            let mut assigned: Vec<&str> = Vec::new();
            for t in cand {
                match t {
                    FTok::Leaf(
                        Leaf::Raw(
                            Stmt::PhiAssign { target, .. }
                            | Stmt::Declare { name: target, .. }
                            | Stmt::CatchBind { name: target },
                        )
                        | Leaf::Assign { target, .. }
                        | Leaf::Decl { name: target, .. },
                    ) => assigned.push(target),
                    FTok::Leaf(Leaf::Destructure { keys, rest, .. }) => {
                        assigned.push(rest);
                        for (_, tgt) in keys {
                            assigned.push(tgt);
                        }
                    }
                    FTok::Leaf(Leaf::ObjDestructure { keys, .. }) => {
                        for (_, tgt) in keys {
                            assigned.push(tgt);
                        }
                    }
                    _ => {}
                }
            }
            if assigned.iter().any(|n| expr_uses_name(v, n)) {
                return Err(());
            }
        }
        remove.extend(j - k..j);
        *strips += 1;
    }
    if remove.is_empty() {
        return Ok(());
    }
    let mut kept: Vec<FTok> = Vec::with_capacity(toks.len().saturating_sub(remove.len()));
    let mut stripped_toks: Vec<FTok> = Vec::new();
    for (i, t) in toks.into_iter().enumerate() {
        if remove.contains(&i) {
            if removed_nodes.is_some() {
                stripped_toks.push(t);
            }
        } else {
            kept.push(t);
        }
    }
    if let Some(out) = removed_nodes.as_mut() {
        out.extend(ft_regroup(stripped_toks));
    }
    *nodes = ft_regroup(kept);
    Ok(())
}

/// Strip the inlined finally copies preceding every exit of the
/// protected construct. `Err(())` = an exit without its copy — the
/// fold bails and the duplicated form stays (honesty rule).
#[cfg(test)]
pub(in crate::folds) fn ft_strip_exits(
    nodes: &mut Vec<SNode>,
    idiom: &FinallyIdiom,
    ctx: FtCtx,
    labels: &mut Vec<String>,
    strips: &mut usize,
) -> Result<(), ()> {
    ft_strip_exits_collecting(nodes, idiom, ctx, labels, strips, None)
}

fn ft_strip_exits_collecting(
    nodes: &mut Vec<SNode>,
    idiom: &FinallyIdiom,
    ctx: FtCtx,
    labels: &mut Vec<String>,
    strips: &mut usize,
    mut removed_nodes: Option<&mut Vec<SNode>>,
) -> Result<(), ()> {
    struct Frame {
        seq: Vec<SNode>,
        idx: usize,
        next_slot: usize,
        has_detached_child: bool,
        ctx: FtCtx,
        pop_label: bool,
    }

    let mut stack = vec![Frame {
        seq: std::mem::take(nodes),
        idx: 0,
        next_slot: 0,
        has_detached_child: false,
        ctx,
        pop_label: false,
    }];
    let mut completed_child: Option<Vec<SNode>> = None;

    while let Some(top) = stack.last_mut() {
        if let Some(child_seq) = completed_child.take() {
            put_ft_child(&mut top.seq[top.idx], top.next_slot - 1, child_seq);
            top.has_detached_child = false;
        }
        if top.idx < top.seq.len() {
            let slot = top.next_slot;
            if let Some((child_seq, child_ctx, push_lbl)) =
                take_ft_child(&mut top.seq[top.idx], slot, top.ctx)
            {
                top.next_slot = slot + 1;
                top.has_detached_child = true;
                let pop_label = push_lbl.is_some();
                if let Some(l) = push_lbl {
                    labels.push(l);
                }
                stack.push(Frame {
                    seq: child_seq,
                    idx: 0,
                    next_slot: 0,
                    has_detached_child: false,
                    ctx: child_ctx,
                    pop_label,
                });
            } else {
                top.idx += 1;
                top.next_slot = 0;
            }
            continue;
        }

        let res = ft_strip_exits_flat(
            &mut top.seq,
            idiom,
            top.ctx,
            labels,
            strips,
            removed_nodes.as_deref_mut(),
        );
        if res.is_err() {
            while stack.len() > 1 {
                let Some(child_frame) = stack.pop() else {
                    break;
                };
                if child_frame.pop_label {
                    labels.pop();
                }
                if let Some(parent) = stack.last_mut()
                    && parent.has_detached_child
                {
                    put_ft_child(
                        &mut parent.seq[parent.idx],
                        parent.next_slot - 1,
                        child_frame.seq,
                    );
                    parent.has_detached_child = false;
                }
            }
            if let Some(root) = stack.pop() {
                *nodes = root.seq;
            }
            return Err(());
        }

        let Some(done) = stack.pop() else {
            break;
        };
        if done.pop_label {
            labels.pop();
        }
        if stack.is_empty() {
            *nodes = done.seq;
            return Ok(());
        }
        completed_child = Some(done.seq);
    }
    Ok(())
}

/// Function-wide Euler-tour DFS interval table for `O(1)` sequence-outside
/// identifier reference queries in `O(|AST|)` time and memory (`#147`).
pub(in crate::folds) struct SeqNameSpans {
    seq_bounds: Vec<(u32, u32)>,
    // Determinism note (N20): queried strictly via `spans.get(name)` for `bool`
    // interval containment; never iterated to assign IDs or order output.
    spans: std::collections::HashMap<String, (u32, u32)>,
}

impl SeqNameSpans {
    #[inline]
    pub(in crate::folds) fn seq_count(&self) -> usize {
        self.seq_bounds.len()
    }

    #[inline]
    pub(in crate::folds) fn has_reference_outside_seq(&self, name: &str, seq_id: u32) -> bool {
        let Some(&(tin_s, tout_s)) = self.seq_bounds.get(seq_id as usize) else {
            return true;
        };
        self.spans
            .get(name)
            .is_some_and(|&(lo, hi)| lo < tin_s || hi > tout_s)
    }
}

/// Precomputed function-wide Euler-tour identifier intervals paired with the active `seq_id`.
#[derive(Clone, Copy)]
pub(in crate::folds) struct SeqNameSpanCtx<'a> {
    pub(in crate::folds) spans: &'a SeqNameSpans,
    pub(in crate::folds) seq_id: u32,
}

/// Function-wide escape and coroutine context for `finally` recovery (`#147`).
#[derive(Clone, Copy, Default)]
pub(in crate::folds) struct FinallyEscapeCtx<'a> {
    pub(in crate::folds) escaped: Option<&'a BTreeSet<String>>,
    pub(in crate::folds) name_spans: Option<SeqNameSpanCtx<'a>>,
    pub(in crate::folds) coro_meta: Option<&'a CoroFoldMeta>,
}

impl FinallyEscapeCtx<'_> {
    fn has_reference_outside_seq(&self, decl_names: &BTreeSet<String>) -> bool {
        if let Some(SeqNameSpanCtx { spans, seq_id }) = self.name_spans
            && decl_names
                .iter()
                .any(|d| spans.has_reference_outside_seq(d, seq_id))
        {
            return true;
        }
        false
    }
}

/// Precompute Euler-tour `[tin, tout]` intervals for every `Vec<SNode>` sequence
/// (in the exact preorder `seq_id` order of [`super::fold_snode_vecs_postorder_with_seq_id`])
/// together with `(min_t, max_t)` timestamp spans (`8 bytes` per distinct identifier)
/// in one iterative `O(|AST|)` pass (`0` per-sequence path allocations; `#147`).
pub(in crate::folds) fn compute_name_euler_spans(nodes: &[SNode]) -> SeqNameSpans {
    enum EulerFrame<'a> {
        EnterSeq {
            seq: &'a [SNode],
            catch_binding: Option<&'a str>,
        },
        LeaveSeq(u32),
    }

    let stamp_name =
        |spans: &mut std::collections::HashMap<String, (u32, u32)>, clock: &mut u32, name: &str| {
            let t = *clock;
            *clock = clock.saturating_add(1);
            spans
                .entry(name.to_string())
                .and_modify(|span| {
                    if t < span.0 {
                        span.0 = t;
                    }
                    if t > span.1 {
                        span.1 = t;
                    }
                })
                .or_insert((t, t));
        };

    let stamp_expr = |spans: &mut std::collections::HashMap<String, (u32, u32)>,
                      clock: &mut u32,
                      root: &Expr| {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) | Expr::SelfFunction(name) => {
                    stamp_name(spans, clock, name);
                }
                Expr::GlobalThis => {
                    stamp_name(spans, clock, "globalThis");
                }
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
    };

    let mut seq_bounds: Vec<(u32, u32)> = Vec::new();
    let mut spans: std::collections::HashMap<String, (u32, u32)> = std::collections::HashMap::new();
    let mut clock: u32 = 0;
    let mut frames: Vec<EulerFrame<'_>> = vec![EulerFrame::EnterSeq {
        seq: nodes,
        catch_binding: None,
    }];

    while let Some(frame) = frames.pop() {
        match frame {
            EulerFrame::LeaveSeq(seq_id) => {
                let tout = clock;
                clock = clock.saturating_add(1);
                if let Some(slot) = seq_bounds.get_mut(seq_id as usize) {
                    slot.1 = tout;
                }
            }
            EulerFrame::EnterSeq { seq, catch_binding } => {
                let seq_id = u32::try_from(seq_bounds.len()).unwrap_or(u32::MAX);
                let tin = clock;
                clock = clock.saturating_add(1);
                seq_bounds.push((tin, tin));
                frames.push(EulerFrame::LeaveSeq(seq_id));

                if let Some(b) = catch_binding {
                    stamp_name(&mut spans, &mut clock, b);
                }

                // Stamp all direct leaves and compound-node header expressions of `seq`
                // strictly inside `seq` and outside every child sequence `[tin_child, tout_child]`,
                // then push child sequences in reverse order so they pop in exact left-to-right
                // preorder matching `fold_snode_vecs_postorder_with_seq_id`.
                for n in seq {
                    match n {
                        SNode::Stmts(leaves) => {
                            for l in leaves {
                                match l {
                                    Leaf::Raw(
                                        Stmt::Declare { name, .. }
                                        | Stmt::PhiDecl { name, .. }
                                        | Stmt::CatchBind { name }
                                        | Stmt::LexStore { name, .. }
                                        | Stmt::GlobalStore { name, .. }
                                        | Stmt::ModuleStore { name, .. },
                                    )
                                    | Leaf::Decl { name, .. } => {
                                        stamp_name(&mut spans, &mut clock, name);
                                    }
                                    Leaf::Raw(Stmt::PhiAssign { target, .. })
                                    | Leaf::Assign { target, .. } => {
                                        stamp_name(&mut spans, &mut clock, target);
                                    }
                                    Leaf::Destructure { keys, rest, .. } => {
                                        stamp_name(&mut spans, &mut clock, rest);
                                        for (_, t) in keys {
                                            stamp_name(&mut spans, &mut clock, t);
                                        }
                                    }
                                    Leaf::ObjDestructure { keys, .. } => {
                                        for (_, t) in keys {
                                            stamp_name(&mut spans, &mut clock, t);
                                        }
                                    }
                                    _ => {}
                                }
                                for e in leaf_exprs(l) {
                                    stamp_expr(&mut spans, &mut clock, e);
                                }
                            }
                        }
                        SNode::If { cond, .. } | SNode::DoWhile { cond, .. } => {
                            stamp_expr(&mut spans, &mut clock, cond);
                        }
                        SNode::While { cond: Some(c), .. } => {
                            stamp_expr(&mut spans, &mut clock, c);
                        }
                        SNode::ForOf {
                            binding,
                            iter: head,
                            ..
                        }
                        | SNode::ForIn {
                            binding, obj: head, ..
                        } => {
                            stamp_name(&mut spans, &mut clock, binding);
                            stamp_expr(&mut spans, &mut clock, head);
                        }
                        SNode::Switch { disc, cases } => {
                            stamp_expr(&mut spans, &mut clock, disc);
                            for c in cases {
                                for t in &c.tests {
                                    stamp_expr(&mut spans, &mut clock, t);
                                }
                            }
                        }
                        SNode::While { cond: None, .. }
                        | SNode::Block(_)
                        | SNode::Labeled { .. }
                        | SNode::Try { .. }
                        | SNode::Break { .. }
                        | SNode::Continue { .. }
                        | SNode::Honest(_) => {}
                    }
                }

                for n in seq.iter().rev() {
                    match n {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            frames.push(EulerFrame::EnterSeq {
                                seq: otherwise,
                                catch_binding: None,
                            });
                            frames.push(EulerFrame::EnterSeq {
                                seq: then,
                                catch_binding: None,
                            });
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            frames.push(EulerFrame::EnterSeq {
                                seq: body,
                                catch_binding: None,
                            });
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            if let Some(fin) = finally {
                                frames.push(EulerFrame::EnterSeq {
                                    seq: fin,
                                    catch_binding: None,
                                });
                            }
                            for c in catches.iter().rev() {
                                frames.push(EulerFrame::EnterSeq {
                                    seq: &c.body,
                                    catch_binding: c.binding.as_deref(),
                                });
                            }
                            frames.push(EulerFrame::EnterSeq {
                                seq: body,
                                catch_binding: None,
                            });
                        }
                        SNode::Switch { cases, .. } => {
                            for c in cases.iter().rev() {
                                frames.push(EulerFrame::EnterSeq {
                                    seq: &c.body,
                                    catch_binding: None,
                                });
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
    }

    SeqNameSpans { seq_bounds, spans }
}

fn leaf_has_resume_generator_driver(l: &Leaf) -> bool {
    for root in leaf_exprs(l) {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            if matches!(cur, Expr::GeneratorDriver { resume: true, .. }) {
                return true;
            }
            estack.extend(expr_children(cur));
        }
    }
    false
}

fn seq_has_following_resume_driver(seq: &[SNode], node_idx: usize, leaf_idx: usize) -> bool {
    if let Some(SNode::Stmts(ls)) = seq.get(node_idx)
        && ls
            .get(leaf_idx + 1..)
            .is_some_and(|rest| rest.iter().any(leaf_has_resume_generator_driver))
    {
        return true;
    }
    for next_node in seq.get(node_idx + 1..).unwrap_or(&[]) {
        match next_node {
            SNode::Honest(_) => {}
            SNode::Stmts(ls) => {
                if ls.iter().any(leaf_has_resume_generator_driver) {
                    return true;
                }
            }
            _ => break,
        }
    }
    false
}

/// True when `body` contains an already-folded generator suspension (`Expr::Yield`
/// whose `.return()` arm was already folded away without `f_nodes`, or
/// `Expr::YieldStar` whose pending `.return()` cleanup slice `<C>` cannot strip
/// every enclosing scope from innermost up through `f_nodes` as an exact
/// contiguous removable prefix), forbidding synthesis of a new enclosing
/// `finally { F }` (`#147`).
pub(in crate::folds) fn try_body_blocks_finally_synthesis(
    body: &[SNode],
    f_nodes: &[SNode],
    hbc_folded_resumes: Option<&BTreeSet<ValueId>>,
    coro_meta: Option<&CoroFoldMeta>,
    preview_fold_cleanups: bool,
) -> bool {
    let pending_ys_cleanups = coro_meta.map(|m| &m.pending_ys_cleanups);
    let has_pending_ys = pending_ys_cleanups.is_some_and(|m| !m.is_empty());
    let mut active_scopes: Vec<EnclosingCleanupScope> = if has_pending_ys {
        vec![EnclosingCleanupScope::finally(f_nodes)]
    } else {
        Vec::new()
    };

    let lookup_eff_cleanup = |cid: u32| -> Option<&[SNode]> {
        let meta = coro_meta?;
        if preview_fold_cleanups {
            meta.folded_ys_cleanup_previews
                .get(&cid)
                .or_else(|| meta.pending_ys_cleanups.get(&cid))
                .map(Vec::as_slice)
        } else {
            meta.pending_ys_cleanups.get(&cid).map(Vec::as_slice)
        }
    };

    let check_expr =
        |root: &Expr, cur_ys_cid: &mut Option<u32>, scopes: &[EnclosingCleanupScope]| -> bool {
            let mut estack = vec![root];
            while let Some(cur) = estack.pop() {
                match cur {
                    Expr::Yield { .. } => return true,
                    Expr::YieldStar { .. } => {
                        let Some(cid) = cur_ys_cid.take() else {
                            return true;
                        };
                        let Some(eff_cleanup) = lookup_eff_cleanup(cid) else {
                            return true;
                        };
                        if !cleanup_absorbs_all_scopes_as_prefix(eff_cleanup, scopes) {
                            return true;
                        }
                    }
                    _ => {}
                }
                for ch in expr_children(cur).into_iter().rev() {
                    estack.push(ch);
                }
            }
            false
        };

    enum WalkTask<'a> {
        StepSeq {
            seq: &'a [SNode],
            idx: usize,
            pending_ys_cid: Option<u32>,
        },
        PopScope,
    }

    let mut stack: Vec<WalkTask<'_>> = vec![WalkTask::StepSeq {
        seq: body,
        idx: 0,
        pending_ys_cid: None,
    }];
    while let Some(task) = stack.pop() {
        match task {
            WalkTask::PopScope => {
                if has_pending_ys {
                    let _ = active_scopes.pop();
                }
            }
            WalkTask::StepSeq {
                seq,
                mut idx,
                mut pending_ys_cid,
            } => {
                while idx < seq.len() {
                    let node_idx = idx;
                    let node = &seq[node_idx];
                    idx += 1;
                    if let Some(cid) = CoroFoldMeta::parse_ys_cleanup_marker(node) {
                        pending_ys_cid = Some(cid);
                        continue;
                    }
                    if is_ignorable_honest_or_prov_marker(node) {
                        continue;
                    }
                    let mut cur_ys_cid = pending_ys_cid.take();
                    match node {
                        SNode::Stmts(leaves) => {
                            for (li, leaf) in leaves.iter().enumerate() {
                                match (hbc_folded_resumes, leaf) {
                                    (
                                        Some(folded_resumes),
                                        Leaf::Raw(Stmt::Declare {
                                            value: Expr::Yield { value: inner_v },
                                            value_id,
                                            ..
                                        }),
                                    ) if !folded_resumes.contains(value_id) => {
                                        if check_expr(inner_v, &mut cur_ys_cid, &active_scopes) {
                                            return true;
                                        }
                                    }
                                    (
                                        None,
                                        Leaf::Raw(Stmt::Expr(Expr::Yield { value: inner_v })),
                                    ) if seq_has_following_resume_driver(seq, node_idx, li) => {
                                        if check_expr(inner_v, &mut cur_ys_cid, &active_scopes) {
                                            return true;
                                        }
                                    }
                                    _ => {
                                        for e in leaf_exprs(leaf) {
                                            if check_expr(e, &mut cur_ys_cid, &active_scopes) {
                                                return true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            if check_expr(cond, &mut cur_ys_cid, &active_scopes) {
                                return true;
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: otherwise,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            stack.push(WalkTask::StepSeq {
                                seq: then,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::While { cond, body: b, .. } => {
                            if let Some(c) = cond
                                && check_expr(c, &mut cur_ys_cid, &active_scopes)
                            {
                                return true;
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: b,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::DoWhile { body: b, cond, .. } => {
                            if check_expr(cond, &mut cur_ys_cid, &active_scopes) {
                                return true;
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: b,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::ForOf {
                            is_await,
                            iter,
                            body: b,
                            ..
                        } => {
                            if check_expr(iter, &mut cur_ys_cid, &active_scopes) {
                                return true;
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            if has_pending_ys {
                                active_scopes
                                    .push(extract_for_of_cleanup_scope(*is_await, b, coro_meta));
                                stack.push(WalkTask::PopScope);
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: b,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::ForIn { obj, body: b, .. } => {
                            if check_expr(obj, &mut cur_ys_cid, &active_scopes) {
                                return true;
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: b,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: b,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::Try {
                            body: tb,
                            catches: tc,
                            finally: tf,
                            ..
                        } => {
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            if let Some(f) = tf {
                                stack.push(WalkTask::StepSeq {
                                    seq: f,
                                    idx: 0,
                                    pending_ys_cid: None,
                                });
                                if has_pending_ys {
                                    active_scopes.push(EnclosingCleanupScope::finally(f));
                                    stack.push(WalkTask::PopScope);
                                }
                            }
                            for c in tc.iter().rev() {
                                stack.push(WalkTask::StepSeq {
                                    seq: &c.body,
                                    idx: 0,
                                    pending_ys_cid: None,
                                });
                            }
                            stack.push(WalkTask::StepSeq {
                                seq: tb,
                                idx: 0,
                                pending_ys_cid: None,
                            });
                            break;
                        }
                        SNode::Switch { disc, cases } => {
                            if check_expr(disc, &mut cur_ys_cid, &active_scopes) {
                                return true;
                            }
                            for c in cases {
                                for t in &c.tests {
                                    if check_expr(t, &mut cur_ys_cid, &active_scopes) {
                                        return true;
                                    }
                                }
                            }
                            if idx < seq.len() {
                                stack.push(WalkTask::StepSeq {
                                    seq,
                                    idx,
                                    pending_ys_cid: None,
                                });
                            }
                            for c in cases.iter().rev() {
                                stack.push(WalkTask::StepSeq {
                                    seq: &c.body,
                                    idx: 0,
                                    pending_ys_cid: None,
                                });
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Attempt the finally fold at `nodes[i]` (a handler-protecting outer
/// try carrying the "finally idiom" note). Returns the replacement for
/// `nodes[i..]` on success — the fold may also consume the
/// normal-completion finally copy in the following siblings.
#[cfg(test)]
pub(in crate::folds) fn ft_fold_at(nodes: &[SNode], i: usize) -> Option<Vec<SNode>> {
    ft_fold_at_with_ctx(nodes, i, FinallyEscapeCtx::default(), None)
}

fn ft_fold_at_with_ctx(
    nodes: &[SNode],
    i: usize,
    ctx: FinallyEscapeCtx<'_>,
    try_prov: Option<&mut crate::folds::TryProvArena>,
) -> Option<Vec<SNode>> {
    let SNode::Try {
        body,
        catches,
        note,
        finally: None,
    } = &nodes[i]
    else {
        return None;
    };
    if !note.as_deref().is_some_and(|n| n.contains("finally idiom")) {
        return None;
    }
    if catches.len() != 1 {
        return None;
    }
    let binding = catches[0].binding.clone()?;
    let idiom = ft_extract_dispatch(&catches[0].body, &binding)?;

    // Strip the inlined copies inside the protected construct.
    let mut stripped_body = body.clone();
    let mut labels: Vec<String> = Vec::new();
    let mut strips = 0usize;
    let mut stripped_copies: Vec<SNode> = Vec::new();
    ft_strip_exits_collecting(
        &mut stripped_body,
        &idiom,
        FtCtx {
            loops: 0,
            breakables: 0,
        },
        &mut labels,
        &mut strips,
        Some(&mut stripped_copies),
    )
    .ok()?;
    let idiom_nodes = ft_regroup(idiom.body.clone());
    let hbc_folded = ctx
        .coro_meta
        .filter(|m| m.hbc_legacy_gen_folded)
        .map(|m| &m.hbc_folded_yield_resumes);
    if try_body_blocks_finally_synthesis(
        &stripped_body,
        &idiom_nodes,
        hbc_folded,
        ctx.coro_meta,
        true,
    ) {
        return None;
    }

    // Unwrap a sole inner try/catch: `try { try{A} catch{B} } finally{F}`
    // reads as `try { A } catch { B } finally { F }`.
    let inner_try = if stripped_body.len() == 1
        && matches!(
            &stripped_body[0],
            SNode::Try {
                finally: None,
                catches,
                ..
            } if !catches.is_empty()
        ) {
        match stripped_body.pop() {
            Some(SNode::Try {
                body: ref mut ibody,
                catches: ref mut icatches,
                note: ref mut inote,
                finally: None,
            }) => Some((
                std::mem::take(ibody),
                std::mem::take(icatches),
                inote.take(),
            )),
            _ => None,
        }
    } else {
        None
    };
    let outer_hid = crate::folds::extract_prov_try_handle(note);
    let (mut folded_try, construct_ft, inner_hid) =
        if let Some((ibody, icatches, inote)) = inner_try {
            let ft = ft_list_fallthrough(&ibody)
                || icatches.iter().any(|c| ft_list_fallthrough(&c.body));
            let ih = crate::folds::extract_prov_try_handle(&inote);
            (
                SNode::Try {
                    body: ibody,
                    catches: icatches,
                    note: crate::folds::strip_prov_try_handle_prefix(&inote),
                    finally: Some(ft_regroup(idiom.body.clone())),
                },
                ft,
                ih,
            )
        } else {
            let ft = ft_list_fallthrough(&stripped_body);
            (
                SNode::Try {
                    body: stripped_body,
                    catches: Vec::new(),
                    note: None,
                    finally: Some(ft_regroup(idiom.body.clone())),
                },
                ft,
                None,
            )
        };

    // The normal-completion copy: when the construct can fall through,
    // es2abc placed its finally copy right after the protected span —
    // the immediately following siblings. Consume it, or bail.
    let mut tail = ft_flatten(&nodes[i + 1..]);
    if construct_ft {
        if tail.len() < idiom.canon.len() || ft_canon(&tail[..idiom.canon.len()]) != idiom.canon {
            return None;
        }
        let norm_toks: Vec<FTok> = tail.drain(..idiom.canon.len()).collect();
        stripped_copies.extend(ft_regroup(norm_toks));
    }
    let retained_tail = ft_regroup(tail);
    let mut stripped_block_decls = BTreeSet::new();
    collect_block_scoped_decls_in_nodes(&stripped_copies, &mut stripped_block_decls);
    if !stripped_block_decls.is_empty() {
        if nodes_reference_any_in_set(&retained_tail, &stripped_block_decls)
            || nodes_reference_any_in_set(&nodes[..i], &stripped_block_decls)
            || try_body_or_catches_reference_any(&folded_try, &stripped_block_decls)
            || ctx.has_reference_outside_seq(&stripped_block_decls)
        {
            return None;
        }
        if let Some(esc) = ctx.escaped {
            let internal_esc = crate::emit::escaped_temps(&stripped_copies);
            if stripped_block_decls
                .iter()
                .any(|d| esc.contains(d) && !internal_esc.contains(d))
            {
                return None;
            }
        }
    }

    if let (Some(arena), Some(outer)) = (try_prov, outer_hid) {
        let consumed_tail = if construct_ft {
            crate::folds::summarize_snode_tok_range(&nodes[i + 1..], 0, idiom.canon.len())
        } else {
            Vec::new()
        };
        let hid = arena.push(crate::folds::TryProvOp::FtFinally {
            outer,
            inner: inner_hid,
            consumed_tail,
        });
        if let SNode::Try { note: fnote, .. } = &mut folded_try {
            crate::folds::set_prov_try_handle_on_note(fnote, hid);
        }
    }

    let mut out: Vec<SNode> = Vec::new();
    if !idiom.decls.is_empty() {
        out.push(SNode::Stmts(idiom.decls.clone()));
    }
    out.push(SNode::Honest(format!(
        "finally recovered from es2abc's duplicated-finally idiom (the dispatch handler was finally+rethrow; {strips} inlined copy/copies folded)"
    )));
    out.push(folded_try);
    out.extend(retained_tail);
    Some(out)
}

/// The finally fold driver over one statement list.
#[cfg(test)]
pub(in crate::folds) fn fold_finally(nodes: &mut Vec<SNode>, stats: &mut FoldStats) {
    fold_finally_with_ctx(nodes, FinallyEscapeCtx::default(), stats, None);
}

pub(in crate::folds) fn fold_finally_with_ctx(
    nodes: &mut Vec<SNode>,
    ctx: FinallyEscapeCtx<'_>,
    stats: &mut FoldStats,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    let mut guard_candidates: BTreeSet<String> = BTreeSet::new();
    let mut i = 0;
    while i < nodes.len() {
        let idiom = matches!(
            &nodes[i],
            SNode::Try {
                note: Some(n),
                catches,
                finally: None,
                ..
            } if n.contains("finally idiom") && catches.len() == 1
        );
        if idiom
            && let Some(replacement) = ft_fold_at_with_ctx(nodes, i, ctx, try_prov.as_deref_mut())
        {
            nodes.splice(i.., replacement);
            stats.finally_fold += 1;
            continue;
        }
        if let Some((replacement, guard)) =
            post_try_fold_at_with_ctx(nodes, i, ctx, try_prov.as_deref_mut())
        {
            if let Some(g) = guard {
                guard_candidates.insert(g);
            }
            nodes.splice(i.., replacement);
            stats.finally_fold += 1;
            continue;
        }
        i += 1;
    }
    if !guard_candidates.is_empty() {
        sweep_unused_undefined_guards(nodes, &guard_candidates);
    }
}

// ── Deep iterative SNode canonicalization, Try coalescing, post-try
//    de-absorbed `finally` recovery, and `yield*` `.return()` cleanup
//    reconciliation (#147) ────────────────────────────────────────────

fn is_set_gen_state_leaf(l: &Leaf) -> bool {
    matches!(l, Leaf::Raw(Stmt::Elided { op, .. }) if *op == "SetGeneratorState")
}

fn is_ftok_noise(t: &FTok) -> bool {
    match t {
        FTok::Leaf(l) => is_set_gen_state_leaf(l),
        FTok::Node(n) => is_ignorable_honest_or_prov_marker(n),
    }
}

pub(in crate::folds) fn ft_flatten_clean(nodes: &[SNode]) -> Vec<FTok> {
    ft_flatten(nodes)
        .into_iter()
        .filter(|t| !is_ftok_noise(t))
        .collect()
}

fn merge_adjacent_stmts_in_seq(seq: &mut Vec<SNode>) {
    let mut out: Vec<SNode> = Vec::with_capacity(seq.len());
    for mut n in seq.drain(..) {
        if let SNode::Stmts(ls_ref) = &mut n {
            let mut ls = std::mem::take(ls_ref);
            ls.retain(|l| !is_set_gen_state_leaf(l));
            if ls.is_empty() {
                continue;
            }
            if let Some(SNode::Stmts(prev)) = out.last_mut() {
                prev.extend(ls);
            } else {
                out.push(SNode::Stmts(ls));
            }
        } else if !is_non_marker_honest(&n) {
            out.push(n);
        }
    }
    *seq = out;
}

fn collect_expr_names_into(root: &Expr, out: &mut BTreeSet<String>) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { name, .. } | Expr::Ident(name) => {
                out.insert(name.clone());
            }
            Expr::SelfFunction(name) if !name.is_empty() => {
                out.insert(name.clone());
            }
            Expr::GlobalThis => {
                out.insert("globalThis".to_string());
            }
            _ => {}
        }
        for c in expr_children(cur) {
            stack.push(c);
        }
    }
}

fn collect_phi_writes_and_expr_reads(nodes: &[SNode]) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut phi_writes = BTreeSet::new();
    let mut expr_reads = BTreeSet::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                            | Leaf::Assign { target, value } => {
                                phi_writes.insert(target.clone());
                                collect_expr_names_into(value, &mut expr_reads);
                            }
                            other => {
                                for e in leaf_exprs(other) {
                                    collect_expr_names_into(e, &mut expr_reads);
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
                    collect_expr_names_into(cond, &mut expr_reads);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr_names_into(c, &mut expr_reads);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr_names_into(cond, &mut expr_reads);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr_names_into(iter, &mut expr_reads);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr_names_into(obj, &mut expr_reads);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr_names_into(disc, &mut expr_reads);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_expr_names_into(t, &mut expr_reads);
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
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => stack.push(body),
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    (phi_writes, expr_reads)
}

fn extract_sole_var_throw(node: &SNode) -> Option<(String, Expr)> {
    let SNode::Stmts(ls) = node else {
        return None;
    };
    let mut throw_expr: Option<Expr> = None;
    for l in ls {
        match l {
            l if is_set_gen_state_leaf(l) => {}
            Leaf::Raw(Stmt::Unreachable) if throw_expr.is_some() => {}
            Leaf::Raw(Stmt::Throw(e)) if throw_expr.is_none() => {
                let _ = temp_name(e)?;
                throw_expr = Some(e.clone());
            }
            _ => return None,
        }
    }
    let expr = throw_expr?;
    let nm = temp_name(&expr)?.to_string();
    Some((nm, expr))
}

fn rewrite_unprotected_labeled_breaks_to_throw(
    body: &mut [SNode],
    target_lbl: &str,
    throw_var: &str,
    throw_expr: &Expr,
) {
    // Bail if `throw_var` is locally rebound or mutated anywhere inside `body`.
    let mut rebound = false;
    let mut check_stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = check_stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        let hits = match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => name == throw_var,
                            Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Assign { target, .. } => target == throw_var,
                            Leaf::Destructure { keys, rest, .. } => {
                                rest == throw_var || keys.iter().any(|(_, t)| t == throw_var)
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                keys.iter().any(|(_, t)| t == throw_var)
                            }
                            _ => false,
                        };
                        if hits {
                            rebound = true;
                            break;
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    check_stack.push(otherwise);
                    check_stack.push(then);
                }
                SNode::ForOf {
                    binding, body: b, ..
                }
                | SNode::ForIn {
                    binding, body: b, ..
                } => {
                    if binding == throw_var {
                        rebound = true;
                        break;
                    }
                    check_stack.push(b);
                }
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        check_stack.push(f);
                    }
                    for c in catches {
                        if c.binding.as_deref() == Some(throw_var) {
                            rebound = true;
                            break;
                        }
                        check_stack.push(&c.body);
                    }
                    check_stack.push(b);
                }
                SNode::Block(b)
                | SNode::Labeled { body: b, .. }
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. } => check_stack.push(b),
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        check_stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
            if rebound {
                break;
            }
        }
        if rebound {
            return;
        }
    }

    // Walk `body` only through contexts where a thrown exception escapes directly
    // out of `Labeled(target_lbl)` without hitting any inner `catch` or `finally`.
    let mut stack: Vec<&mut [SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice.iter_mut() {
            if matches!(n, SNode::Break { label: Some(l) } if l == target_lbl) {
                *n = SNode::Stmts(vec![Leaf::Raw(Stmt::Throw(throw_expr.clone()))]);
                continue;
            }
            match n {
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) => stack.push(b),
                SNode::Labeled { label, body: b } => {
                    if label != target_lbl {
                        stack.push(b);
                    }
                }
                SNode::While { label, body: b, .. } | SNode::DoWhile { label, body: b, .. } => {
                    if label.as_deref() != Some(target_lbl) {
                        stack.push(b);
                    }
                }
                SNode::ForOf { .. } | SNode::ForIn { .. } => {
                    // `for..of` runs implicit `IteratorClose` on uncaught `throw` AND on `break`;
                    // skip conservatively so implicit `IteratorClose` differences never arise.
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter_mut() {
                        stack.push(&mut c.body);
                    }
                }
                SNode::Try {
                    body: tb,
                    catches,
                    finally,
                    ..
                } => {
                    if finally.is_none() {
                        if catches.is_empty() {
                            stack.push(tb);
                        }
                        for c in catches.iter_mut() {
                            stack.push(&mut c.body);
                        }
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

fn clean_nodes_for_canon(nodes: &[SNode]) -> (Vec<SNode>, BTreeSet<String>) {
    let mut cloned = nodes.to_vec();
    fold_snode_vecs_postorder(&mut cloned, |seq| {
        seq.retain(|n| !is_ignorable_honest_or_prov_marker(n));
        for n in seq.iter_mut() {
            if let SNode::Try { note, .. } = n {
                *note = None;
            }
            if let SNode::Stmts(leaves) = n {
                leaves.retain(|l| {
                    !matches!(l, Leaf::Raw(Stmt::Unreachable)) && !is_set_gen_state_leaf(l)
                });
            }
        }
        seq.retain(|n| !matches!(n, SNode::Stmts(ls) if ls.is_empty()));
        merge_adjacent_stmts_in_seq(seq);
        if seq.len() >= 2
            && let Some((throw_var, throw_expr)) = extract_sole_var_throw(&seq[seq.len() - 1])
        {
            let prev_idx = seq.len() - 2;
            match &mut seq[prev_idx] {
                SNode::Labeled { label, body } if label.starts_with("L$") => {
                    let lbl = label.clone();
                    rewrite_unprotected_labeled_breaks_to_throw(
                        body,
                        &lbl,
                        &throw_var,
                        &throw_expr,
                    );
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    for arm in [then, otherwise] {
                        if arm.len() == 1
                            && let SNode::Labeled { label, body } = &mut arm[0]
                            && label.starts_with("L$")
                        {
                            let lbl = label.clone();
                            rewrite_unprotected_labeled_breaks_to_throw(
                                body,
                                &lbl,
                                &throw_var,
                                &throw_expr,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    });
    let (phi_writes, expr_reads) = collect_phi_writes_and_expr_reads(&cloned);
    fold_snode_vecs_postorder(&mut cloned, |seq| {
        for n in seq.iter_mut() {
            if let SNode::Stmts(leaves) = n {
                leaves.retain(|l| match l {
                    Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                        phi_writes.contains(name) || expr_reads.contains(name)
                    }
                    _ => true,
                });
            }
        }
        merge_adjacent_stmts_in_seq(seq);
    });
    (cloned, phi_writes)
}

fn canon_name_btree(name: &mut String, map: &BTreeMap<String, String>) {
    if let Some(r) = map.get(name) {
        *name = r.clone();
    }
}

fn canon_expr_btree(e: &mut Expr, map: &BTreeMap<String, String>) {
    let mut stack: Vec<&mut Expr> = vec![e];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { value, name } => {
                canon_name_btree(name, map);
                *value = ValueId::new(0);
            }
            Expr::Ident(name) => canon_name_btree(name, map),
            _ => {}
        }
        for c in expr_children_mut(cur).into_iter().rev() {
            stack.push(c);
        }
    }
}

fn canon_leaf_btree(l: &mut Leaf, map: &BTreeMap<String, String>) {
    match l {
        Leaf::Raw(s) => match s {
            Stmt::Declare {
                name,
                value,
                value_id,
                ..
            } => {
                canon_name_btree(name, map);
                canon_expr_btree(value, map);
                *value_id = ValueId::new(0);
            }
            Stmt::PhiDecl { name, value_id } => {
                canon_name_btree(name, map);
                *value_id = ValueId::new(0);
            }
            Stmt::PhiAssign {
                target, value, to, ..
            } => {
                canon_name_btree(target, map);
                canon_expr_btree(value, map);
                *to = erek_ir::BlockId::new(0);
            }
            Stmt::Expr(e) | Stmt::Throw(e) => canon_expr_btree(e, map),
            Stmt::ThrowIfNotObject { value, loc } => {
                canon_expr_btree(value, map);
                *loc = None;
            }
            Stmt::Return(Some(e)) => canon_expr_btree(e, map),
            Stmt::StoreProp { object, value, .. } => {
                canon_expr_btree(object, map);
                canon_expr_btree(value, map);
            }
            Stmt::StoreIndex {
                object,
                index,
                value,
                ..
            } => {
                canon_expr_btree(object, map);
                canon_expr_btree(index, map);
                canon_expr_btree(value, map);
            }
            Stmt::StoreDyn {
                object, key, value, ..
            } => {
                canon_expr_btree(object, map);
                canon_expr_btree(key, map);
                canon_expr_btree(value, map);
            }
            Stmt::DefineMethod { object, func, .. } => {
                canon_expr_btree(object, map);
                canon_expr_btree(func, map);
            }
            Stmt::StorePrivate { object, value, .. } => {
                canon_expr_btree(object, map);
                canon_expr_btree(value, map);
            }
            Stmt::StoreSuper { key, value, .. } => {
                if let Some(k) = key {
                    canon_expr_btree(k, map);
                }
                canon_expr_btree(value, map);
            }
            Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. } => canon_expr_btree(value, map),
            Stmt::Switch { disc, cases, .. } => {
                canon_expr_btree(disc, map);
                for (c, _) in cases {
                    canon_expr_btree(c, map);
                }
            }
            Stmt::CatchBind { name } => canon_name_btree(name, map),
            Stmt::Elided { loc, .. } | Stmt::Fallback { loc, .. } => *loc = None,
            _ => {}
        },
        Leaf::Destructure { obj, keys, rest } => {
            canon_expr_btree(obj, map);
            for (_, target) in keys {
                canon_name_btree(target, map);
            }
            canon_name_btree(rest, map);
        }
        Leaf::ObjDestructure { obj, keys, .. } => {
            canon_expr_btree(obj, map);
            for (_, target) in keys {
                canon_name_btree(target, map);
            }
        }
        Leaf::Decl { name, value, .. } => {
            canon_name_btree(name, map);
            if let Some(v) = value {
                canon_expr_btree(v, map);
            }
        }
        Leaf::Assign { target, value } => {
            canon_name_btree(target, map);
            canon_expr_btree(value, map);
        }
    }
}

#[derive(Clone)]
enum SmallBitSet {
    Inline(u64),
    Heap(Box<[u64]>),
}

impl SmallBitSet {
    fn new(num_bits: usize) -> Self {
        if num_bits <= 64 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![0u64; num_bits.div_ceil(64)].into_boxed_slice())
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) {
        match self {
            Self::Inline(w) => *w |= 1u64 << bit,
            Self::Heap(words) => words[bit / 64] |= 1u64 << (bit % 64),
        }
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        match self {
            Self::Inline(w) => (*w & (1u64 << bit)) != 0,
            Self::Heap(words) => (words[bit / 64] & (1u64 << (bit % 64))) != 0,
        }
    }

    #[inline]
    fn intersect_with(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => *a &= *b,
            (Self::Heap(a), Self::Heap(b)) => {
                for (wa, wb) in a.iter_mut().zip(b.iter()) {
                    *wa &= *wb;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        match (self, other) {
            (Self::Inline(a), Self::Inline(b)) => *a |= *b,
            (Self::Heap(a), Self::Heap(b)) => {
                for (wa, wb) in a.iter_mut().zip(b.iter()) {
                    *wa |= *wb;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn intersection(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.intersect_with(other);
        out
    }
}

/// Iteratively compute the subset of `phi_writes` names in `nodes` that can be
/// read on at least one forward path BEFORE being definitely written (#147).
/// An entry `Stmt::PhiDecl { name }` is locally bound (alpha-renamable) iff
/// `phi_writes.contains(name) && !read_before_write.contains(name)`.
fn collect_read_before_write_names(
    nodes: &[SNode],
    phi_writes: &BTreeSet<String>,
) -> BTreeSet<String> {
    if phi_writes.is_empty() {
        return BTreeSet::new();
    }
    let phi_names: Vec<&str> = phi_writes.iter().map(String::as_str).collect();
    let phi_idx: BTreeMap<&str, usize> = phi_names
        .iter()
        .copied()
        .enumerate()
        .map(|(i, nm)| (nm, i))
        .collect();
    let num_bits = phi_names.len();
    let (abrupt_seqs, abrupt_nodes) =
        crate::folds::machines::async_fn::precompute_abrupt_seqs(nodes);
    let is_abrupt = |slice: &[SNode]| -> bool {
        !slice.is_empty()
            && abrupt_seqs
                .get(&(slice.as_ptr() as usize, slice.len()))
                .copied()
                .unwrap_or(false)
    };

    enum Step<'a> {
        Seq {
            slice: &'a [SNode],
            idx: usize,
        },
        Node(&'a SNode),
        FinishIf {
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            then_abrupt: bool,
            else_abrupt: bool,
            then_dw: SmallBitSet,
        },
        BeginElse {
            else_slice: &'a [SNode],
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            then_abrupt: bool,
            else_abrupt: bool,
        },
        FinishLabeled {
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            body_abrupt: bool,
        },
        FinishDoWhile {
            cond: &'a Expr,
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
        },
        RestoreLoop {
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            loop_abrupt: bool,
        },
        RestoreLocals(usize),
        SwitchArm {
            cases: &'a [SwitchCase],
            idx: usize,
            base_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            has_default: bool,
            last_case_end_dw: Option<SmallBitSet>,
            last_case_abrupt: bool,
        },
        AfterTryBody {
            catches: &'a [crate::structure::CatchClause],
            finally: Option<&'a [SNode]>,
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            body_abrupt: bool,
        },
        TryCatchArm {
            catches: &'a [crate::structure::CatchClause],
            idx: usize,
            c_base_dw: SmallBitSet,
            catches_reachable: bool,
            finally: Option<&'a [SNode]>,
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            normal_dws: Vec<SmallBitSet>,
            uncaught_body_throw_dw: Option<SmallBitSet>,
        },
        BeginFinallyOrFinishTry {
            finally: Option<&'a [SNode]>,
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            normal_dws: Vec<SmallBitSet>,
            uncaught_tc_throw_dw: Option<SmallBitSet>,
        },
        AfterTryFinally {
            fin: &'a [SNode],
            saved_dw: SmallBitSet,
            saved_lex_len: usize,
            saved_reachable: bool,
            normal_tc_dw: SmallBitSet,
            all_tc_abrupt: bool,
            uncaught_tc_throw_dw: Option<SmallBitSet>,
        },
    }

    let check_expr =
        |root: &Expr, dw: &SmallBitSet, rbw: &mut SmallBitSet, phi_idx: &BTreeMap<&str, usize>| {
            let mut stack: Vec<&Expr> = vec![root];
            while let Some(cur) = stack.pop() {
                if let Expr::Temp { name, .. } | Expr::Ident(name) = cur
                    && let Some(&bit) = phi_idx.get(name.as_str())
                    && !dw.contains(bit)
                {
                    rbw.insert(bit);
                }
                for c in expr_children(cur) {
                    stack.push(c);
                }
            }
        };
    let mark_written =
        |name: &str, dw: &mut SmallBitSet, rbw: &SmallBitSet, phi_idx: &BTreeMap<&str, usize>| {
            if let Some(&bit) = phi_idx.get(name)
                && !rbw.contains(bit)
            {
                dw.insert(bit);
            }
        };
    let push_lexical_local =
        |name: &str, lexical_locals: &mut BTreeSet<String>, lex_trail: &mut Vec<String>| {
            if lexical_locals.insert(name.to_string()) {
                lex_trail.push(name.to_string());
            }
        };
    let truncate_lexical_locals =
        |saved_len: usize, lexical_locals: &mut BTreeSet<String>, lex_trail: &mut Vec<String>| {
            while lex_trail.len() > saved_len {
                if let Some(nm) = lex_trail.pop() {
                    lexical_locals.remove(&nm);
                }
            }
        };
    let record_throw_point =
        |reachable: bool, dw: &SmallBitSet, stack: &mut [Option<SmallBitSet>]| {
            if !reachable {
                return;
            }
            if let Some(top) = stack.last_mut() {
                match top {
                    None => *top = Some(dw.clone()),
                    Some(prev) => prev.intersect_with(dw),
                }
            }
        };
    let opt_intersect_dw = |a: Option<SmallBitSet>, b: Option<SmallBitSet>| match (a, b) {
        (Some(mut sa), Some(sb)) => {
            sa.intersect_with(&sb);
            Some(sa)
        }
        (Some(sa), None) => Some(sa),
        (None, Some(sb)) => Some(sb),
        (None, None) => None,
    };
    let leaf_may_throw = |l: &Leaf, locals: &BTreeSet<String>| match l {
        Leaf::Raw(
            Stmt::PhiDecl { .. }
            | Stmt::CatchBind { .. }
            | Stmt::Unreachable
            | Stmt::Elided { .. }
            | Stmt::ScopePush { .. }
            | Stmt::ScopePop
            | Stmt::Branch { .. },
        ) => false,
        Leaf::Raw(Stmt::Return(opt)) => !opt
            .as_ref()
            .is_none_or(|e| expr_cannot_throw_with_locals(e, locals)),
        Leaf::Raw(
            Stmt::Declare { value, .. }
            | Stmt::PhiAssign { value, .. }
            | Stmt::Expr(value)
            | Stmt::CondBranch { cond: value, .. },
        )
        | Leaf::Assign { value, .. } => !expr_cannot_throw_with_locals(value, locals),
        Leaf::Decl { value, .. } => !value
            .as_ref()
            .is_none_or(|e| expr_cannot_throw_with_locals(e, locals)),
        _ => true,
    };

    let mut def_written = SmallBitSet::new(num_bits);
    // Initialized block-scoped declarative bindings (`catch (e)`, `Stmt::Declare`,
    // `let`/`const` with initializer), tracked via a single `BTreeSet` + reversible
    // `lex_trail` (`O(1)` scope enter, `O(|block_decls|)` scope exit, zero clones).
    let mut lexical_locals: BTreeSet<String> = BTreeSet::new();
    let mut lex_trail: Vec<String> = Vec::new();
    let mut read_before_write = SmallBitSet::new(num_bits);
    let mut reachable = true;
    let mut try_throw_stack: Vec<Option<SmallBitSet>> = Vec::new();
    let mut labeled_break_stack: Vec<(&str, Option<SmallBitSet>)> = Vec::new();
    // `Some(slot)` inside `SNode::Switch`, `None` inside `While`/`DoWhile`/`ForOf`/`ForIn`
    // so unlabeled `break;` inside a nested loop targets the loop rather than an outer `Switch`.
    let mut unlabeled_break_stack: Vec<Option<Option<SmallBitSet>>> = Vec::new();
    let mut steps = vec![Step::Seq {
        slice: nodes,
        idx: 0,
    }];

    while let Some(step) = steps.pop() {
        match step {
            Step::Seq { slice, idx } => {
                if let Some(n) = slice.get(idx) {
                    if idx + 1 < slice.len() {
                        steps.push(Step::Seq {
                            slice,
                            idx: idx + 1,
                        });
                    }
                    steps.push(Step::Node(n));
                }
            }
            Step::RestoreLocals(saved_lex_len) => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
            }
            Step::RestoreLoop {
                saved_dw,
                saved_lex_len,
                saved_reachable,
                loop_abrupt,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let _ = unlabeled_break_stack.pop();
                def_written = saved_dw;
                reachable = saved_reachable && !loop_abrupt;
            }
            Step::FinishLabeled {
                saved_dw,
                saved_lex_len,
                saved_reachable,
                body_abrupt,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let end_dw = std::mem::replace(&mut def_written, SmallBitSet::new(num_bits));
                let break_dw = labeled_break_stack.pop().and_then(|(_, slot)| slot);
                let fall_dw = (!body_abrupt).then_some(end_dw);
                match opt_intersect_dw(fall_dw, break_dw) {
                    Some(dw) => {
                        def_written = dw;
                        reachable = saved_reachable;
                    }
                    None => {
                        def_written = saved_dw;
                        reachable = false;
                    }
                }
            }
            Step::FinishDoWhile {
                cond,
                saved_dw,
                saved_lex_len,
                saved_reachable,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let _ = unlabeled_break_stack.pop();
                if !expr_cannot_throw_with_locals(cond, &lexical_locals) {
                    record_throw_point(saved_reachable, &saved_dw, &mut try_throw_stack);
                }
                check_expr(cond, &saved_dw, &mut read_before_write, &phi_idx);
                def_written = saved_dw;
                reachable = saved_reachable;
            }
            Step::BeginElse {
                else_slice,
                saved_dw,
                saved_lex_len,
                saved_reachable,
                then_abrupt,
                else_abrupt,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let then_dw = std::mem::replace(&mut def_written, saved_dw.clone());
                reachable = saved_reachable;
                steps.push(Step::FinishIf {
                    saved_dw,
                    saved_lex_len,
                    saved_reachable,
                    then_abrupt,
                    else_abrupt,
                    then_dw,
                });
                steps.push(Step::Seq {
                    slice: else_slice,
                    idx: 0,
                });
            }
            Step::FinishIf {
                saved_dw,
                saved_lex_len,
                saved_reachable,
                then_abrupt,
                else_abrupt,
                then_dw,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let else_dw = std::mem::replace(&mut def_written, SmallBitSet::new(num_bits));
                match (then_abrupt, else_abrupt) {
                    (true, true) => {
                        def_written = saved_dw;
                        reachable = false;
                    }
                    (true, false) => {
                        def_written = else_dw;
                        reachable = saved_reachable;
                    }
                    (false, true) => {
                        def_written = then_dw;
                        reachable = saved_reachable;
                    }
                    (false, false) => {
                        def_written = then_dw.intersection(&else_dw);
                        reachable = saved_reachable;
                    }
                }
            }
            Step::SwitchArm {
                cases,
                idx,
                base_dw,
                saved_lex_len,
                saved_reachable,
                has_default,
                mut last_case_end_dw,
                mut last_case_abrupt,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                if idx > 0 {
                    last_case_abrupt = is_abrupt(&cases[idx - 1].body);
                    last_case_end_dw = Some(std::mem::replace(&mut def_written, base_dw.clone()));
                }
                if let Some(c) = cases.get(idx) {
                    if c.tests
                        .iter()
                        .any(|t| !expr_cannot_throw_with_locals(t, &lexical_locals))
                    {
                        record_throw_point(saved_reachable, &base_dw, &mut try_throw_stack);
                    }
                    for t in &c.tests {
                        check_expr(t, &base_dw, &mut read_before_write, &phi_idx);
                    }
                    def_written = base_dw.clone();
                    reachable = saved_reachable;
                    steps.push(Step::SwitchArm {
                        cases,
                        idx: idx + 1,
                        base_dw,
                        saved_lex_len,
                        saved_reachable,
                        has_default,
                        last_case_end_dw,
                        last_case_abrupt,
                    });
                    steps.push(Step::Seq {
                        slice: &c.body,
                        idx: 0,
                    });
                } else {
                    let switch_break_dw = unlabeled_break_stack.pop().flatten().flatten();
                    if !has_default {
                        def_written = base_dw;
                        reachable = saved_reachable;
                    } else {
                        let last_fall_dw =
                            (!last_case_abrupt).then_some(last_case_end_dw).flatten();
                        match opt_intersect_dw(switch_break_dw, last_fall_dw) {
                            Some(dw) => {
                                def_written = dw;
                                reachable = saved_reachable;
                            }
                            None => {
                                def_written = base_dw;
                                reachable = false;
                            }
                        }
                    }
                }
            }
            Step::AfterTryBody {
                catches,
                finally,
                saved_dw,
                saved_lex_len,
                saved_reachable,
                body_abrupt,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let body_end_dw = std::mem::replace(&mut def_written, SmallBitSet::new(num_bits));
                let body_throw_dw = try_throw_stack.pop().flatten();
                let has_catch_all = catches.iter().any(|c| c.type_classes.is_empty());
                let uncaught_body_throw_dw = if has_catch_all {
                    None
                } else {
                    body_throw_dw.clone()
                };
                let catches_reachable = body_throw_dw.is_some();
                let c_base_dw = match body_throw_dw {
                    Some(dw) => dw,
                    None if !body_abrupt => body_end_dw.clone(),
                    None => saved_dw.clone(),
                };
                let mut normal_dws = Vec::new();
                if !body_abrupt {
                    normal_dws.push(body_end_dw);
                }
                if !catches.is_empty() {
                    try_throw_stack.push(None);
                    steps.push(Step::TryCatchArm {
                        catches,
                        idx: 0,
                        c_base_dw,
                        catches_reachable,
                        finally,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        normal_dws,
                        uncaught_body_throw_dw,
                    });
                } else {
                    steps.push(Step::BeginFinallyOrFinishTry {
                        finally,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        normal_dws,
                        uncaught_tc_throw_dw: uncaught_body_throw_dw,
                    });
                }
            }
            Step::TryCatchArm {
                catches,
                idx,
                c_base_dw,
                catches_reachable,
                finally,
                saved_dw,
                saved_lex_len,
                saved_reachable,
                mut normal_dws,
                uncaught_body_throw_dw,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                if idx > 0 {
                    let prev_c_end_dw =
                        std::mem::replace(&mut def_written, SmallBitSet::new(num_bits));
                    if catches_reachable {
                        let prev_c_abrupt = is_abrupt(&catches[idx - 1].body);
                        if !prev_c_abrupt {
                            normal_dws.push(prev_c_end_dw);
                        }
                    }
                }
                if let Some(c) = catches.get(idx) {
                    def_written = c_base_dw.clone();
                    reachable = saved_reachable && catches_reachable;
                    if let Some(b) = c.binding.as_deref() {
                        push_lexical_local(b, &mut lexical_locals, &mut lex_trail);
                        mark_written(b, &mut def_written, &read_before_write, &phi_idx);
                    }
                    steps.push(Step::TryCatchArm {
                        catches,
                        idx: idx + 1,
                        c_base_dw,
                        catches_reachable,
                        finally,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        normal_dws,
                        uncaught_body_throw_dw,
                    });
                    steps.push(Step::Seq {
                        slice: &c.body,
                        idx: 0,
                    });
                } else {
                    let catches_throw_dw = try_throw_stack.pop().flatten();
                    let uncaught_tc_throw_dw = if catches_reachable {
                        opt_intersect_dw(uncaught_body_throw_dw, catches_throw_dw)
                    } else {
                        None
                    };
                    steps.push(Step::BeginFinallyOrFinishTry {
                        finally,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        normal_dws,
                        uncaught_tc_throw_dw,
                    });
                }
            }
            Step::BeginFinallyOrFinishTry {
                finally,
                saved_dw,
                saved_lex_len,
                saved_reachable,
                normal_dws,
                uncaught_tc_throw_dw,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let (normal_tc_dw, all_tc_abrupt) = if normal_dws.is_empty() {
                    (saved_dw.clone(), true)
                } else {
                    let mut it = normal_dws.into_iter();
                    let mut acc = it.next().unwrap_or_else(|| SmallBitSet::new(num_bits));
                    for dw in it {
                        acc.intersect_with(&dw);
                    }
                    (acc, false)
                };
                match finally {
                    None => {
                        if let Some(ut_dw) = uncaught_tc_throw_dw {
                            record_throw_point(saved_reachable, &ut_dw, &mut try_throw_stack);
                        }
                        if all_tc_abrupt {
                            def_written = saved_dw;
                            reachable = false;
                        } else {
                            def_written = normal_tc_dw;
                            reachable = saved_reachable;
                        }
                    }
                    Some(fin) => {
                        def_written = saved_dw.clone();
                        reachable = saved_reachable;
                        try_throw_stack.push(None);
                        steps.push(Step::AfterTryFinally {
                            fin,
                            saved_dw,
                            saved_lex_len,
                            saved_reachable,
                            normal_tc_dw,
                            all_tc_abrupt,
                            uncaught_tc_throw_dw,
                        });
                        steps.push(Step::Seq { slice: fin, idx: 0 });
                    }
                }
            }
            Step::AfterTryFinally {
                fin,
                saved_dw,
                saved_lex_len,
                saved_reachable,
                mut normal_tc_dw,
                all_tc_abrupt,
                uncaught_tc_throw_dw,
            } => {
                truncate_lexical_locals(saved_lex_len, &mut lexical_locals, &mut lex_trail);
                let fin_end_dw = std::mem::replace(&mut def_written, SmallBitSet::new(num_bits));
                let fin_throw_dw = try_throw_stack.pop().flatten();
                let fin_abrupt = is_abrupt(fin);
                if let Some(ft_dw) = fin_throw_dw {
                    record_throw_point(saved_reachable, &ft_dw, &mut try_throw_stack);
                }
                if !fin_abrupt && let Some(mut ut_dw) = uncaught_tc_throw_dw {
                    ut_dw.union_with(&fin_end_dw);
                    record_throw_point(saved_reachable, &ut_dw, &mut try_throw_stack);
                }
                if fin_abrupt || all_tc_abrupt {
                    def_written = saved_dw;
                    reachable = false;
                } else {
                    normal_tc_dw.union_with(&fin_end_dw);
                    def_written = normal_tc_dw;
                    reachable = saved_reachable;
                }
            }
            Step::Node(node) => match node {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if leaf_may_throw(l, &lexical_locals) {
                            record_throw_point(reachable, &def_written, &mut try_throw_stack);
                        }
                        // Reads in RHS expressions execute BEFORE the LHS write (`x = x + 1`).
                        for e in leaf_exprs(l) {
                            check_expr(e, &def_written, &mut read_before_write, &phi_idx);
                        }
                        match l {
                            Leaf::Raw(Stmt::Declare { name, .. } | Stmt::CatchBind { name })
                            | Leaf::Decl {
                                name,
                                value: Some(_),
                                ..
                            } => {
                                push_lexical_local(name, &mut lexical_locals, &mut lex_trail);
                                mark_written(name, &mut def_written, &read_before_write, &phi_idx);
                            }
                            Leaf::Raw(Stmt::PhiAssign { target: name, .. })
                            | Leaf::Assign { target: name, .. } => {
                                mark_written(name, &mut def_written, &read_before_write, &phi_idx);
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                mark_written(rest, &mut def_written, &read_before_write, &phi_idx);
                                for (_, target) in keys {
                                    mark_written(
                                        target,
                                        &mut def_written,
                                        &read_before_write,
                                        &phi_idx,
                                    );
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    mark_written(
                                        target,
                                        &mut def_written,
                                        &read_before_write,
                                        &phi_idx,
                                    );
                                }
                            }
                            Leaf::Raw(Stmt::Return(_) | Stmt::Throw(_) | Stmt::Unreachable) => {
                                reachable = false;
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
                    if !expr_cannot_throw_with_locals(cond, &lexical_locals) {
                        record_throw_point(reachable, &def_written, &mut try_throw_stack);
                    }
                    check_expr(cond, &def_written, &mut read_before_write, &phi_idx);
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    let then_abrupt = is_abrupt(then);
                    let else_abrupt = is_abrupt(otherwise);
                    steps.push(Step::BeginElse {
                        else_slice: otherwise,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        then_abrupt,
                        else_abrupt,
                    });
                    steps.push(Step::Seq {
                        slice: then,
                        idx: 0,
                    });
                }
                SNode::Block(b) => {
                    steps.push(Step::RestoreLocals(lex_trail.len()));
                    steps.push(Step::Seq { slice: b, idx: 0 });
                }
                SNode::Labeled { label, body: b } => {
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    let body_abrupt = is_abrupt(b);
                    labeled_break_stack.push((label.as_str(), None));
                    steps.push(Step::FinishLabeled {
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        body_abrupt,
                    });
                    steps.push(Step::Seq { slice: b, idx: 0 });
                }
                SNode::Switch { disc, cases } => {
                    if !expr_cannot_throw_with_locals(disc, &lexical_locals) {
                        record_throw_point(reachable, &def_written, &mut try_throw_stack);
                    }
                    check_expr(disc, &def_written, &mut read_before_write, &phi_idx);
                    let base_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    let has_default = cases.iter().any(|c| c.tests.is_empty());
                    unlabeled_break_stack.push(Some(None));
                    steps.push(Step::SwitchArm {
                        cases,
                        idx: 0,
                        base_dw,
                        saved_lex_len,
                        saved_reachable,
                        has_default,
                        last_case_end_dw: None,
                        last_case_abrupt: true,
                    });
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        if !expr_cannot_throw_with_locals(c, &lexical_locals) {
                            record_throw_point(reachable, &def_written, &mut try_throw_stack);
                        }
                        check_expr(c, &def_written, &mut read_before_write, &phi_idx);
                    }
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    let loop_abrupt =
                        cond.is_none() && abrupt_nodes.contains(&(node as *const SNode as usize));
                    unlabeled_break_stack.push(None);
                    steps.push(Step::RestoreLoop {
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        loop_abrupt,
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                    });
                }
                SNode::DoWhile { body, cond, .. } => {
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    unlabeled_break_stack.push(None);
                    steps.push(Step::FinishDoWhile {
                        cond,
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                    });
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    record_throw_point(reachable, &def_written, &mut try_throw_stack);
                    check_expr(iter, &def_written, &mut read_before_write, &phi_idx);
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    mark_written(binding, &mut def_written, &read_before_write, &phi_idx);
                    unlabeled_break_stack.push(None);
                    steps.push(Step::RestoreLoop {
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        loop_abrupt: false,
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                    });
                }
                SNode::ForIn { binding, obj, body } => {
                    record_throw_point(reachable, &def_written, &mut try_throw_stack);
                    check_expr(obj, &def_written, &mut read_before_write, &phi_idx);
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    mark_written(binding, &mut def_written, &read_before_write, &phi_idx);
                    unlabeled_break_stack.push(None);
                    steps.push(Step::RestoreLoop {
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        loop_abrupt: false,
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                    });
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    let saved_dw = def_written.clone();
                    let saved_lex_len = lex_trail.len();
                    let saved_reachable = reachable;
                    let body_abrupt = is_abrupt(body);
                    try_throw_stack.push(None);
                    steps.push(Step::AfterTryBody {
                        catches,
                        finally: finally.as_deref(),
                        saved_dw,
                        saved_lex_len,
                        saved_reachable,
                        body_abrupt,
                    });
                    steps.push(Step::Seq {
                        slice: body,
                        idx: 0,
                    });
                }
                SNode::Break { label: Some(lbl) } => {
                    if reachable {
                        for (target_lbl, slot) in labeled_break_stack.iter_mut().rev() {
                            if *target_lbl == lbl.as_str() {
                                match slot {
                                    None => *slot = Some(def_written.clone()),
                                    Some(prev) => prev.intersect_with(&def_written),
                                }
                                break;
                            }
                        }
                    }
                    reachable = false;
                }
                SNode::Break { label: None } => {
                    if reachable && let Some(Some(slot)) = unlabeled_break_stack.last_mut() {
                        match slot {
                            None => *slot = Some(def_written.clone()),
                            Some(prev) => prev.intersect_with(&def_written),
                        }
                    }
                    reachable = false;
                }
                SNode::Continue { .. } => {
                    reachable = false;
                }
                SNode::Honest(_) => {}
            },
        }
    }

    let mut rbw_out = BTreeSet::new();
    for (i, nm) in phi_names.into_iter().enumerate() {
        if read_before_write.contains(i) {
            rbw_out.insert(nm.to_string());
        }
    }
    rbw_out
}

fn collect_deep_defs_and_labels(
    nodes: &[SNode],
    phi_writes: &BTreeSet<String>,
    read_before_write: &BTreeSet<String>,
    def_map: &mut BTreeMap<String, String>,
    lbl_map: &mut BTreeMap<String, String>,
) {
    enum Item<'a> {
        Slice(&'a [SNode]),
        Def(&'a str),
        Lbl(&'a str),
    }
    let mut stack = vec![Item::Slice(nodes)];
    while let Some(item) = stack.pop() {
        match item {
            Item::Def(name) => {
                if !def_map.contains_key(name) {
                    let id = def_map.len();
                    def_map.insert(name.to_string(), format!("#d{id}"));
                }
            }
            Item::Lbl(lbl) => {
                if !lbl_map.contains_key(lbl) {
                    let id = lbl_map.len();
                    lbl_map.insert(lbl.to_string(), format!("#L{id}"));
                }
            }
            Item::Slice(slice) => {
                let Some((first, rest)) = slice.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    stack.push(Item::Slice(rest));
                }
                match first {
                    SNode::Stmts(leaves) => {
                        for l in leaves.iter().rev() {
                            match l {
                                Leaf::Raw(Stmt::Declare { name, .. })
                                | Leaf::Raw(Stmt::CatchBind { name })
                                | Leaf::Decl { name, .. } => stack.push(Item::Def(name)),
                                Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                    // Entry `PhiDecl`s with zero internal writes OR any path
                                    // reading `name` before it is definitely written are free
                                    // external SSA inputs (`v85 != v100`), never locally bound.
                                    if phi_writes.contains(name)
                                        && !read_before_write.contains(name)
                                    {
                                        stack.push(Item::Def(name));
                                    }
                                }
                                Leaf::Destructure { keys, rest, .. } => {
                                    stack.push(Item::Def(rest));
                                    for (_, target) in keys.iter().rev() {
                                        stack.push(Item::Def(target));
                                    }
                                }
                                Leaf::ObjDestructure { keys, .. } => {
                                    for (_, target) in keys.iter().rev() {
                                        stack.push(Item::Def(target));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        stack.push(Item::Slice(otherwise));
                        stack.push(Item::Slice(then));
                    }
                    SNode::Block(body) => stack.push(Item::Slice(body)),
                    SNode::Labeled { label, body } => {
                        stack.push(Item::Slice(body));
                        stack.push(Item::Lbl(label));
                    }
                    SNode::While { label, body, .. } | SNode::DoWhile { label, body, .. } => {
                        stack.push(Item::Slice(body));
                        if let Some(l) = label.as_deref() {
                            stack.push(Item::Lbl(l));
                        }
                    }
                    SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                        stack.push(Item::Slice(body));
                        stack.push(Item::Def(binding));
                    }
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(fin) = finally {
                            stack.push(Item::Slice(fin));
                        }
                        for c in catches.iter().rev() {
                            stack.push(Item::Slice(&c.body));
                            if let Some(b) = c.binding.as_deref() {
                                stack.push(Item::Def(b));
                            }
                        }
                        stack.push(Item::Slice(body));
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases.iter().rev() {
                            stack.push(Item::Slice(&c.body));
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
    }
}

fn apply_deep_canon(
    nodes: &mut [SNode],
    def_map: &BTreeMap<String, String>,
    lbl_map: &BTreeMap<String, String>,
) {
    let mut stack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    canon_leaf_btree(l, def_map);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                canon_expr_btree(cond, def_map);
                stack.push(otherwise);
                stack.push(then);
            }
            SNode::Block(body) => stack.push(body),
            SNode::Labeled { label, body } => {
                canon_name_btree(label, lbl_map);
                stack.push(body);
            }
            SNode::While { label, cond, body } => {
                if let Some(l) = label {
                    canon_name_btree(l, lbl_map);
                }
                if let Some(c) = cond {
                    canon_expr_btree(c, def_map);
                }
                stack.push(body);
            }
            SNode::DoWhile { label, body, cond } => {
                if let Some(l) = label {
                    canon_name_btree(l, lbl_map);
                }
                canon_expr_btree(cond, def_map);
                stack.push(body);
            }
            SNode::ForOf {
                binding,
                iter,
                body,
                ..
            } => {
                canon_name_btree(binding, def_map);
                canon_expr_btree(iter, def_map);
                stack.push(body);
            }
            SNode::ForIn { binding, obj, body } => {
                canon_name_btree(binding, def_map);
                canon_expr_btree(obj, def_map);
                stack.push(body);
            }
            SNode::Try {
                body,
                catches,
                note,
                finally,
            } => {
                *note = None;
                if let Some(fin) = finally {
                    stack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    if let Some(b) = &mut c.binding {
                        canon_name_btree(b, def_map);
                    }
                    stack.push(&mut c.body);
                }
                stack.push(body);
            }
            SNode::Switch { disc, cases } => {
                canon_expr_btree(disc, def_map);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        canon_expr_btree(t, def_map);
                    }
                    stack.push(&mut c.body);
                }
            }
            SNode::Break { label } | SNode::Continue { label } => {
                if let Some(l) = label {
                    canon_name_btree(l, lbl_map);
                }
            }
            SNode::Honest(_) => {}
        }
    }
}

/// Canonicalize an arbitrary `SNode` slice (including nested `Try`, `If`,
/// `Labeled`, and loop nodes) iteratively: drops non-marker `SNode::Honest`,
/// `Try.note`, and `SetGeneratorState` leaves, merges adjacent `Stmts` runs,
/// alpha-renames local definitions and bound labels in deterministic pre-order,
/// and erases SSA `ValueId`/`BlockId` provenance.
pub(in crate::folds) fn canon_nodes_deep(nodes: &[SNode]) -> Vec<SNode> {
    let (mut cleaned, phi_writes) = clean_nodes_for_canon(nodes);
    let read_before_write = collect_read_before_write_names(&cleaned, &phi_writes);
    let mut def_map = BTreeMap::new();
    let mut lbl_map = BTreeMap::new();
    collect_deep_defs_and_labels(
        &cleaned,
        &phi_writes,
        &read_before_write,
        &mut def_map,
        &mut lbl_map,
    );
    apply_deep_canon(&mut cleaned, &def_map, &lbl_map);
    cleaned
}

pub(in crate::folds) fn canon_catches_deep(
    catches: &[crate::structure::CatchClause],
) -> Vec<crate::structure::CatchClause> {
    let dummy = SNode::Try {
        body: Vec::new(),
        catches: catches.to_vec(),
        note: None,
        finally: None,
    };
    match &mut canon_nodes_deep(&[dummy]).pop() {
        Some(SNode::Try { catches: c, .. }) => std::mem::take(c),
        _ => Vec::new(),
    }
}

pub(in crate::folds) fn parse_try_region_tag(text: &str) -> Option<(u32, bool)> {
    let rest = text.strip_prefix("try region ")?;
    let colon = rest.find(':')?;
    let rid = rest[..colon].trim().parse::<u32>().ok()?;
    let is_split_wrapper = rest.contains("wrapper #");
    Some((rid, is_split_wrapper))
}

pub(in crate::folds) fn extract_try_region_info(node: &SNode) -> Option<(u32, bool)> {
    let SNode::Try { body, note, .. } = node else {
        return None;
    };
    let mut region_id: Option<u32> = None;
    let mut is_wrapper = false;
    if let Some(n) = note.as_deref()
        && let Some((rid, w)) = parse_try_region_tag(n)
    {
        region_id = Some(rid);
        is_wrapper |= w;
    }
    for child in body {
        let SNode::Honest(h) = child else {
            break;
        };
        if let Some((rid, w)) = parse_try_region_tag(h) {
            if region_id.is_none() {
                region_id = Some(rid);
            }
            if region_id == Some(rid) {
                is_wrapper |= w;
            }
        }
    }
    region_id.map(|rid| (rid, is_wrapper))
}

pub(in crate::folds) fn extract_try_region_info_at(
    seq: &[SNode],
    idx: usize,
) -> Option<(u32, bool)> {
    let mut info = extract_try_region_info(seq.get(idx)?);
    let mut back = idx;
    while back > 0 {
        back -= 1;
        let SNode::Honest(h) = &seq[back] else {
            break;
        };
        if let Some((rid, w)) = parse_try_region_tag(h) {
            if let Some((existing_r, ref mut existing_w)) = info {
                if existing_r == rid {
                    *existing_w |= w;
                }
            } else {
                info = Some((rid, w));
            }
        }
    }
    info
}

fn body_has_no_executable_stmts(nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                n if is_non_marker_honest(n) => {}
                SNode::Stmts(ls) if ls.iter().all(is_set_gen_state_leaf) => {}
                SNode::Block(b) => stack.push(b),
                _ => return false,
            }
        }
    }
    true
}

pub(in crate::folds) fn nodes_use_name_anywhere(nodes: &[SNode], target_name: &str) -> bool {
    let target_slice = [target_name.to_string()];
    crate::folds::loops::nodes_use_any(nodes, &target_slice)
}

pub(in crate::folds) fn extract_phi_decls_from_nodes(nodes: &[SNode]) -> Vec<Leaf> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l
            && seen.insert(name.clone())
        {
            out.push(Leaf::Raw(Stmt::PhiDecl {
                name: name.clone(),
                value_id: *value_id,
            }));
        }
    });
    out
}

pub(in crate::folds) fn extract_phi_decls_from_catches(
    catches: &[crate::structure::CatchClause],
) -> Vec<Leaf> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for c in catches {
        walk_leaves(&c.body, &mut |l| {
            if let Leaf::Raw(Stmt::PhiDecl { name, value_id }) = l
                && seen.insert(name.clone())
            {
                out.push(Leaf::Raw(Stmt::PhiDecl {
                    name: name.clone(),
                    value_id: *value_id,
                }));
            }
        });
    }
    out
}

fn collect_declared_names_in_nodes(nodes: &[SNode], out: &mut BTreeSet<String>) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { name, .. }
                                | Stmt::Declare { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => {
                                out.insert(name.clone());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                out.insert(rest.clone());
                                for (_, target) in keys {
                                    out.insert(target.clone());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    out.insert(target.clone());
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
                    out.insert(binding.clone());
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
                        if let Some(b) = &c.binding {
                            out.insert(b.clone());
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

fn merge_missing_phi_decls_into_catches(
    dst: &mut [crate::structure::CatchClause],
    extra_decls: Vec<Leaf>,
) {
    if dst.is_empty() || extra_decls.is_empty() {
        return;
    }
    let mut existing = BTreeSet::new();
    for c in dst.iter() {
        if let Some(b) = &c.binding {
            existing.insert(b.clone());
        }
        collect_declared_names_in_nodes(&c.body, &mut existing);
    }
    let mut missing = Vec::new();
    for l in extra_decls {
        if let Leaf::Raw(Stmt::PhiDecl { ref name, .. }) = l
            && existing.insert(name.clone())
        {
            missing.push(l);
        }
    }
    if missing.is_empty() {
        return;
    }
    if let Some(SNode::Stmts(first_run)) = dst[0].body.first_mut() {
        let insert_at = usize::from(matches!(
            first_run.first(),
            Some(Leaf::Raw(Stmt::CatchBind { .. }))
        ));
        first_run.splice(insert_at..insert_at, missing);
    } else {
        dst[0].body.insert(0, SNode::Stmts(missing));
    }
}

/// Function-wide strict-mode invariant (#147): every
/// `Stmt::PhiAssign { target, .. }` in `nodes` must be covered by a function-wide
/// binding (`params`, any function-scoped `Stmt::PhiDecl`, or a root-level
/// `Declare`/`Decl` anywhere in `nodes`'s top-level `SNode::Stmts` runs — never a
/// block-scoped `const`/`let` inside a nested `If`/`Block`/`Try`/loop); any
/// uncovered target receives a function-top `Stmt::PhiDecl`.
pub(crate) fn ensure_all_phi_assign_targets_declared(nodes: &mut Vec<SNode>, params: &[String]) {
    let mut declared: BTreeSet<String> = params.iter().cloned().collect();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiDecl { name, .. }) = l {
            declared.insert(name.clone());
        }
    });
    for n in nodes.iter() {
        if let SNode::Stmts(leaves) = n {
            for l in leaves {
                match l {
                    Leaf::Raw(Stmt::Declare { name, .. }) | Leaf::Decl { name, .. } => {
                        declared.insert(name.clone());
                    }
                    _ => {}
                }
            }
        }
    }
    let mut missing: Vec<Leaf> = Vec::new();
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::PhiAssign { target, .. }) = l
            && declared.insert(target.clone())
        {
            missing.push(Leaf::Raw(Stmt::PhiDecl {
                name: target.clone(),
                value_id: ValueId::new(u32::MAX),
            }));
        }
    });
    if missing.is_empty() {
        return;
    }
    let first_non_honest = nodes
        .iter()
        .position(|n| !is_non_marker_honest(n))
        .unwrap_or(0);
    if let Some(SNode::Stmts(first_run)) = nodes.get_mut(first_non_honest) {
        first_run.splice(0..0, missing);
    } else {
        nodes.insert(first_non_honest, SNode::Stmts(missing));
    }
}

fn dissolve_empty_trys_in_seq_with_counts(
    seq: &mut Vec<SNode>,
    mut global_expr_read_counts: Option<&mut BTreeMap<String, usize>>,
) {
    let old = std::mem::take(seq);
    let mut out = Vec::with_capacity(old.len());
    for node in old {
        let dissolve = matches!(
            &node,
            SNode::Try {
                body,
                finally: None,
                ..
            } if body_has_no_executable_stmts(body)
        );
        if dissolve {
            if let Some(counts) = global_expr_read_counts.as_deref_mut() {
                adjust_expr_read_counts_for_nodes(std::slice::from_ref(&node), counts, false);
            }
            if let SNode::Try { body, catches, .. } = &node {
                let mut decls = extract_phi_decls_from_nodes(body);
                let mut seen: BTreeSet<String> = decls
                    .iter()
                    .filter_map(|l| match l {
                        Leaf::Raw(Stmt::PhiDecl { name, .. }) => Some(name.clone()),
                        _ => None,
                    })
                    .collect();
                for l in extract_phi_decls_from_catches(catches) {
                    if let Leaf::Raw(Stmt::PhiDecl { ref name, .. }) = l
                        && seen.insert(name.clone())
                    {
                        decls.push(l);
                    }
                }
                if !decls.is_empty() {
                    out.push(SNode::Stmts(decls));
                }
            }
        } else {
            out.push(node);
        }
    }
    *seq = out;
}

/// Iteratively count `SNode::Try` nodes in `nodes`, stopping early once `count >= limit`.
fn tree_count_trys_up_to(nodes: &[SNode], limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    count += 1;
                    if count >= limit {
                        return count;
                    }
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        stack.push(&c.body);
                    }
                    stack.push(body);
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
    count
}

/// Lazily collect up to `need` clean [`FTok`]s from `nodes` without flattening
/// or cloning any trailing siblings past `need` (#147).
fn ft_collect_clean_prefix<'a>(
    nodes: impl IntoIterator<Item = &'a SNode>,
    need: usize,
    out: &mut Vec<FTok>,
) {
    if out.len() >= need {
        return;
    }
    for n in nodes {
        if out.len() >= need {
            break;
        }
        match n {
            h if is_ignorable_honest_or_prov_marker(h) => {}
            SNode::Stmts(leaves) => {
                for l in leaves {
                    if !is_set_gen_state_leaf(l) {
                        out.push(FTok::Leaf(l.clone()));
                        if out.len() >= need {
                            break;
                        }
                    }
                }
            }
            other => out.push(FTok::Node(other.clone())),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceTransmit {
    None,
    Full,
    PureLiteralReturnAtEnd,
}

struct CoalesceFrame {
    seq: Vec<SNode>,
    idx: usize,
    next_slot: usize,
    child_transmits_after: CoalesceTransmit,
}

fn take_coalesce_child(
    node: &mut SNode,
    slot: usize,
    allow_try_finally_lit_return: bool,
) -> Option<(Vec<SNode>, CoalesceTransmit)> {
    match node {
        SNode::If {
            then, otherwise, ..
        } => match slot {
            0 => Some((std::mem::take(then), CoalesceTransmit::Full)),
            1 => Some((std::mem::take(otherwise), CoalesceTransmit::Full)),
            _ => None,
        },
        SNode::Block(body) => (slot == 0).then(|| (std::mem::take(body), CoalesceTransmit::Full)),
        SNode::While { body, .. }
        | SNode::DoWhile { body, .. }
        | SNode::Labeled { body, .. }
        | SNode::ForOf { body, .. }
        | SNode::ForIn { body, .. } => {
            (slot == 0).then(|| (std::mem::take(body), CoalesceTransmit::None))
        }
        SNode::Try {
            body,
            catches,
            finally,
            ..
        } => {
            // `Try.catches` and `Try.finally` NEVER transmit
            // the outer post-`Try` continuation, and `Try.body` NEVER transmits across
            // an outer `catch` (`!catches.is_empty()`). Only `Try { catches: [], finally: Some(_) }.body`
            // outside `FunctionKind::AsyncGenerator` (`allow_try_finally_lit_return == true`)
            // may transmit a single pure literal/void `Return` at the very end of `Try.body`
            // (ECMA-262 §14.15 `TryStatement`; in `async function*`, `return 1` awaits `1`
            // before completing `try` and running `finally`; #147).
            if slot == 0 {
                let tx = if allow_try_finally_lit_return && catches.is_empty() && finally.is_some()
                {
                    CoalesceTransmit::PureLiteralReturnAtEnd
                } else {
                    CoalesceTransmit::None
                };
                Some((std::mem::take(body), tx))
            } else if slot <= catches.len() {
                Some((
                    std::mem::take(&mut catches[slot - 1].body),
                    CoalesceTransmit::None,
                ))
            } else if slot == catches.len() + 1 {
                finally
                    .as_mut()
                    .map(|f| (std::mem::take(f), CoalesceTransmit::None))
            } else {
                None
            }
        }
        SNode::Switch { cases, .. } => cases
            .get_mut(slot)
            .map(|c| (std::mem::take(&mut c.body), CoalesceTransmit::None)),
        SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => None,
    }
}

fn put_coalesce_child(node: &mut SNode, slot: usize, child: Vec<SNode>) {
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

/// Coalesce adjacent `SNode::Try { finally: None, .. }` siblings in `seq` when:
/// 1. `canon_catches_deep` matches AND (all catch bodies end abruptly OR both
///    `Try` nodes are Stage-B split wrappers of the same bytecode `TryRegion`
///    with pure phi-join fallthrough catches), OR
/// 2. Tail-aware abrupt prefix match (`Try_a` has `catch (e1) { P; Tail }`,
///    `Try_b` has `catch (e2) { P }`, and `seq[j + 1..]` begins with a diverging
///    `Tail_after` canonically identical to `Tail` where `e1` is not referenced
///    in `Tail`).
fn coalesce_adjacent_trys_in_seq_with_prov(
    seq: &mut Vec<SNode>,
    try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    if !seq
        .iter()
        .any(|n| matches!(n, SNode::Try { .. } | SNode::Labeled { .. }))
    {
        return;
    }
    let mut counts = BTreeMap::new();
    adjust_expr_read_counts_for_nodes(seq, &mut counts, true);
    coalesce_adjacent_trys_in_seq_with_ancestors(seq, &[], &mut counts, try_prov);
}

fn is_pure_catch_param_shim(catch: &crate::structure::CatchClause) -> bool {
    let binding = catch.binding.as_deref();
    catch.body.iter().all(|n| match n {
        n if is_non_marker_honest(n) => true,
        SNode::Stmts(ls) => ls.iter().all(|l| match l {
            l if is_set_gen_state_leaf(l) => true,
            Leaf::Raw(Stmt::PhiDecl { .. } | Stmt::CatchBind { .. }) => true,
            Leaf::Raw(Stmt::PhiAssign {
                exceptional: true,
                value,
                ..
            }) => {
                crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                    || binding.is_some_and(|b| temp_name(value) == Some(b))
            }
            Leaf::Raw(
                Stmt::Declare { value, .. }
                | Stmt::LexStore {
                    level: 0,
                    own: true,
                    value,
                    ..
                },
            )
            | Leaf::Decl {
                value: Some(value), ..
            } => binding.is_some_and(|b| temp_name(value) == Some(b)),
            _ => false,
        }),
        _ => false,
    })
}

fn seq_is_non_throwing_phi_plumbing(nodes: &[SNode]) -> bool {
    nodes.iter().all(|n| match n {
        n if is_non_marker_honest(n) => true,
        SNode::Stmts(ls) => ls.iter().all(|l| match l {
            l if is_set_gen_state_leaf(l) => true,
            Leaf::Raw(Stmt::PhiDecl { .. }) => true,
            Leaf::Raw(Stmt::PhiAssign { value, .. } | Stmt::Declare { value, .. }) => {
                matches!(value, Expr::Lit(_) | Expr::Temp { .. })
            }
            _ => false,
        }),
        _ => false,
    })
}

fn expr_cannot_throw(root: &Expr) -> bool {
    expr_cannot_throw_with_locals(root, &BTreeSet::new())
}

fn expr_cannot_throw_with_locals(root: &Expr, lexical_locals: &BTreeSet<String>) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        let ok = match cur {
            Expr::Lit(_) | Expr::Temp { .. } | Expr::NewTarget | Expr::GlobalThis => true,
            Expr::Ident(s) => {
                matches!(s.as_str(), "this" | "arguments" | "undefined")
                    || lexical_locals.contains(s)
            }
            Expr::Unary {
                op:
                    UnOp::TypeOf
                    | UnOp::LogicalNot
                    | UnOp::Void
                    | UnOp::IsTrue
                    | UnOp::IsFalse
                    | UnOp::JumpEqz
                    | UnOp::JumpNez,
                ..
            } => true,
            Expr::Compare {
                op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                ..
            } => true,
            Expr::Compare {
                op: CmpOp::Eq | CmpOp::NotEq,
                left,
                right,
            } => {
                crate::expr::is_nullish_lit(left)
                    || crate::expr::is_nullish_lit(right)
                    || (crate::expr::is_primitive_lit(left) && crate::expr::is_primitive_lit(right))
            }
            Expr::Logical { .. } | Expr::Conditional { .. } => true,
            _ => false,
        };
        if !ok {
            return false;
        }
        stack.extend(expr_children(cur));
    }
    true
}

fn seq_cannot_throw_with_opts(nodes: &[SNode], allow_unawaited_return: bool) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Honest(_) | SNode::Break { .. } | SNode::Continue { .. } => {}
                SNode::Stmts(ls) => {
                    for l in ls {
                        let ok = match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. }
                                | Stmt::CatchBind { .. }
                                | Stmt::Unreachable
                                | Stmt::Elided { .. }
                                | Stmt::ScopePush { .. }
                                | Stmt::ScopePop,
                            ) => true,
                            Leaf::Raw(Stmt::Return(opt)) => opt.as_ref().is_none_or(|e| {
                                if allow_unawaited_return {
                                    expr_cannot_throw(e)
                                } else {
                                    crate::expr::is_primitive_lit(e)
                                }
                            }),
                            Leaf::Raw(
                                Stmt::Declare { value, .. }
                                | Stmt::PhiAssign { value, .. }
                                | Stmt::Expr(value)
                                | Stmt::LexStore { value, .. },
                            )
                            | Leaf::Assign { value, .. } => expr_cannot_throw(value),
                            Leaf::Decl { value, .. } => {
                                value.as_ref().is_none_or(expr_cannot_throw)
                            }
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if !expr_cannot_throw(cond) {
                        return false;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Switch { disc, cases } => {
                    if !expr_cannot_throw(disc)
                        || !cases.iter().all(|c| c.tests.iter().all(expr_cannot_throw))
                    {
                        return false;
                    }
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::While { cond, body, .. } => {
                    if !cond.as_ref().is_none_or(expr_cannot_throw) {
                        return false;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if !expr_cannot_throw(cond) {
                        return false;
                    }
                    stack.push(body);
                }
                SNode::ForOf { .. } | SNode::ForIn { .. } | SNode::Try { .. } => return false,
            }
        }
    }
    true
}

fn collect_catch_phi_write_targets(catches: &[crate::structure::CatchClause]) -> Vec<String> {
    let mut out = Vec::new();
    for c in catches {
        walk_leaves(&c.body, &mut |l| {
            if let Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. } = l {
                out.push(target.clone());
            }
        });
    }
    out
}

fn collect_differing_catch_phi_writes(
    ca: &[crate::structure::CatchClause],
    cb: &[crate::structure::CatchClause],
) -> Vec<String> {
    let wa = collect_catch_phi_write_targets(ca);
    let wb = collect_catch_phi_write_targets(cb);
    if wa == wb {
        return Vec::new();
    }
    let mut diff = BTreeSet::new();
    let max_len = wa.len().max(wb.len());
    for k in 0..max_len {
        match (wa.get(k), wb.get(k)) {
            (Some(a), Some(b)) if a == b => {}
            (a_opt, b_opt) => {
                if let Some(a) = a_opt {
                    diff.insert(a.clone());
                }
                if let Some(b) = b_opt {
                    diff.insert(b.clone());
                }
            }
        }
    }
    diff.into_iter().collect()
}

fn nodes_read_any_expr_name(nodes: &[SNode], targets: &[String]) -> bool {
    if targets.is_empty() {
        return false;
    }
    let expr_hits = |e: &Expr| targets.iter().any(|t| expr_uses_name(e, t));
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        if leaf_exprs(l).into_iter().any(expr_hits) {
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
                    if cond.as_ref().is_some_and(expr_hits) {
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
                SNode::ForOf { iter, body, .. } => {
                    if expr_hits(iter) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_hits(obj) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_hits(disc) {
                        return true;
                    }
                    for c in cases.iter().rev() {
                        if c.tests.iter().any(expr_hits) {
                            return true;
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
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn adjust_expr_read_counts_for_expr(
    root: &Expr,
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Temp { name, .. } | Expr::Ident(name) = cur {
            if increment {
                *counts.entry(name.clone()).or_insert(0) += 1;
            } else if let Some(entry) = counts.get_mut(name) {
                *entry = entry.saturating_sub(1);
                if *entry == 0 {
                    counts.remove(name);
                }
            }
        }
        for c in expr_children(cur) {
            stack.push(c);
        }
    }
}

fn adjust_expr_read_counts_for_nodes(
    nodes: &[SNode],
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        for e in leaf_exprs(l) {
                            adjust_expr_read_counts_for_expr(e, counts, increment);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    adjust_expr_read_counts_for_expr(cond, counts, increment);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        adjust_expr_read_counts_for_expr(c, counts, increment);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    adjust_expr_read_counts_for_expr(cond, counts, increment);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    adjust_expr_read_counts_for_expr(iter, counts, increment);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    adjust_expr_read_counts_for_expr(obj, counts, increment);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    adjust_expr_read_counts_for_expr(disc, counts, increment);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            adjust_expr_read_counts_for_expr(t, counts, increment);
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

fn adjust_expr_read_counts_for_catches(
    catches: &[crate::structure::CatchClause],
    counts: &mut BTreeMap<String, usize>,
    increment: bool,
) {
    for c in catches {
        adjust_expr_read_counts_for_nodes(&c.body, counts, increment);
    }
}

fn extract_try_region_with_preceding_honest<'a>(
    node: &SNode,
    preceding_rev: impl IntoIterator<Item = &'a SNode>,
) -> Option<(u32, bool)> {
    let mut info = extract_try_region_info(node);
    for prev in preceding_rev {
        let SNode::Honest(h) = prev else {
            break;
        };
        if let Some((rid, w)) = parse_try_region_tag(h) {
            match &mut info {
                None => info = Some((rid, w)),
                Some((erid, ew)) if *erid == rid => *ew |= w,
                Some(_) => {}
            }
        }
    }
    info
}

fn differing_catch_phis_dead_outside_cached(
    diff: &[String],
    ca_reads: &BTreeMap<String, usize>,
    cb: &[crate::structure::CatchClause],
    global_expr_read_counts: &BTreeMap<String, usize>,
) -> bool {
    if diff.is_empty() {
        return true;
    }
    let mut cb_reads = BTreeMap::new();
    adjust_expr_read_counts_for_catches(cb, &mut cb_reads, true);
    diff.iter().all(|nm| {
        let total = global_expr_read_counts.get(nm).copied().unwrap_or(0);
        let inside =
            ca_reads.get(nm).copied().unwrap_or(0) + cb_reads.get(nm).copied().unwrap_or(0);
        total <= inside
    })
}

fn hoist_single_try_labeled_blocks_in_seq(
    seq: &mut Vec<SNode>,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    if !seq.iter().any(|n| matches!(n, SNode::Labeled { .. })) {
        return;
    }
    let old = std::mem::take(seq);
    let mut out = Vec::with_capacity(old.len());
    for mut node in old {
        let SNode::Labeled { label, body } = &mut node else {
            out.push(node);
            continue;
        };
        let sig_pos: Vec<usize> = body
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
            .collect();
        let can_hoist = !sig_pos.is_empty()
            && sig_pos[1..]
                .iter()
                .all(|&idx| matches!(&body[idx], SNode::Break { label: Some(bl) } if bl == label))
            && matches!(
                &body[sig_pos[0]],
                SNode::Try {
                    catches,
                    finally: None,
                    ..
                } if !catches.is_empty()
                    && !catches.iter().any(|c| ys_label_has_break(&c.body, label))
            );
        if !can_hoist {
            out.push(node);
            continue;
        }
        let lbl = std::mem::take(label);
        let mut owned_body = std::mem::take(body);
        let try_pos = sig_pos[0];
        let mut trailing: Vec<SNode> = owned_body.drain(try_pos + 1..).collect();
        trailing.retain(|n| !matches!(n, SNode::Break { label: Some(bl) } if bl == &lbl));
        let mut try_node = owned_body.pop().unwrap_or(SNode::Honest(String::new()));
        let SNode::Try {
            body: inner_tb,
            catches,
            note,
            finally: None,
        } = &mut try_node
        else {
            owned_body.push(try_node);
            owned_body.extend(trailing);
            out.push(SNode::Labeled {
                label: lbl,
                body: owned_body,
            });
            continue;
        };
        let taken_tb = std::mem::take(inner_tb);
        let taken_catches = std::mem::take(catches);
        let mut taken_note = note.take();
        if let Some(arena) = try_prov.as_deref_mut()
            && let Some(inner) = crate::folds::extract_prov_try_handle(&taken_note)
        {
            let hid = arena.push(crate::folds::TryProvOp::HoistOutOfLabeled { inner });
            crate::folds::set_prov_try_handle_on_note(&mut taken_note, hid);
        }
        // `owned_body` now holds `owned_body[..try_pos]` (leading region-marker honest comments).
        out.extend(owned_body);
        out.push(SNode::Try {
            body: vec![SNode::Labeled {
                label: lbl,
                body: taken_tb,
            }],
            catches: taken_catches,
            note: taken_note,
            finally: None,
        });
        out.extend(trailing);
    }
    *seq = out;
}

fn coalesce_adjacent_trys_in_seq_with_ancestors(
    seq: &mut Vec<SNode>,
    ancestors: &[CoalesceFrame],
    global_expr_read_counts: &mut BTreeMap<String, usize>,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    hoist_single_try_labeled_blocks_in_seq(seq, try_prov.as_deref_mut());
    if !seq.iter().any(|n| matches!(n, SNode::Try { .. })) {
        return;
    }
    dissolve_empty_trys_in_seq_with_counts(seq, Some(global_expr_read_counts));
    let mut pending = std::mem::take(seq);
    pending.reverse();
    let mut out = Vec::with_capacity(pending.len());

    while let Some(mut cur) = pending.pop() {
        if !matches!(
            &cur,
            SNode::Try {
                catches,
                finally: None,
                ..
            } if !catches.is_empty()
        ) {
            out.push(cur);
            continue;
        }

        let mut cached_ca_canon: Option<Vec<crate::structure::CatchClause>> = None;
        let mut cached_ca_reads: Option<BTreeMap<String, usize>> = None;
        let mut cached_ca_abrupt: Option<bool> = None;
        let mut cached_ca_pure_phi: Option<bool> = None;
        let mut cached_ba_plumbing: Option<bool> = None;

        loop {
            let mut k = pending.len();
            while k > 0 && is_non_marker_honest(&pending[k - 1]) {
                k -= 1;
            }
            if k == 0 {
                break;
            }
            let next_node = &pending[k - 1];
            let SNode::Try {
                catches: cb,
                finally: None,
                ..
            } = next_node
            else {
                break;
            };
            if cb.is_empty() {
                break;
            }

            let SNode::Try {
                body: ba,
                catches: ca,
                finally: None,
                ..
            } = &cur
            else {
                break;
            };

            let ca_canon = cached_ca_canon.get_or_insert_with(|| canon_catches_deep(ca));
            let can_merge_exact = if *ca_canon == canon_catches_deep(cb) {
                let all_abrupt = *cached_ca_abrupt.get_or_insert_with(|| {
                    ca.iter()
                        .all(|c| crate::folds::machines::async_fn::seq_ends_abruptly(&c.body))
                });
                let same_split_region = match (
                    extract_try_region_with_preceding_honest(&cur, out.iter().rev()),
                    extract_try_region_with_preceding_honest(next_node, pending[k..].iter()),
                ) {
                    (Some((ra, wa)), Some((rb, wb))) => ra == rb && (wa || wb),
                    _ => false,
                };
                // Fallthrough catches may merge across split wrappers only
                // when they are pure phi-join shims (`err_phi = e` / phi join) or
                // when `ba` is pure non-throwing SSA phi/literal plumbing (so `Try[i]`
                // can never throw and merging cannot skip `Try[j]`; #147).
                let pure_phi_fallthrough = *cached_ca_pure_phi.get_or_insert_with(|| {
                    ca.len() == 1
                        && (extract_err_phi_catch(&ca[0]).is_some()
                            || extract_pure_phi_join_catch(&ca[0]).is_some()
                            || is_pure_catch_param_shim(&ca[0]))
                });
                let diff_phis = collect_differing_catch_phi_writes(ca, cb);
                let dead_outside = if diff_phis.is_empty() {
                    true
                } else {
                    let ca_reads = cached_ca_reads.get_or_insert_with(|| {
                        let mut r = BTreeMap::new();
                        adjust_expr_read_counts_for_catches(ca, &mut r, true);
                        r
                    });
                    differing_catch_phis_dead_outside_cached(
                        &diff_phis,
                        ca_reads,
                        cb,
                        global_expr_read_counts,
                    )
                };
                dead_outside
                    && (all_abrupt
                        || (same_split_region
                            && (pure_phi_fallthrough
                                || *cached_ba_plumbing
                                    .get_or_insert_with(|| seq_is_non_throwing_phi_plumbing(ba)))))
            } else {
                false
            };

            if can_merge_exact {
                let honest_cnt = pending.len() - k;
                let mut skipped_honest = Vec::with_capacity(honest_cnt);
                for _ in 0..honest_cnt {
                    if let Some(h) = pending.pop() {
                        skipped_honest.push(h);
                    }
                }
                let Some(mut node_b) = pending.pop() else {
                    break;
                };
                let SNode::Try {
                    body: body_b,
                    catches: catches_b,
                    note: note_b,
                    ..
                } = &mut node_b
                else {
                    break;
                };
                adjust_expr_read_counts_for_catches(catches_b, global_expr_read_counts, false);
                let mut body_b = std::mem::take(body_b);
                let note_b = note_b.take();
                let extra_phi_decls = extract_phi_decls_from_catches(catches_b);
                if let SNode::Try {
                    body: body_a,
                    catches: catches_a,
                    note: note_a,
                    ..
                } = &mut cur
                {
                    if let Some(arena) = try_prov.as_deref_mut()
                        && let (Some(left), Some(right)) = (
                            crate::folds::extract_prov_try_handle(note_a).filter(|h| h.0 != 0),
                            crate::folds::extract_prov_try_handle(&note_b).filter(|h| h.0 != 0),
                        )
                    {
                        let new_hid = arena.push(crate::folds::TryProvOp::Coalesce {
                            left,
                            right,
                            keep_right_catches: false,
                        });
                        crate::folds::set_prov_try_handle_on_note(note_a, new_hid);
                    }
                    if let Some(p) = &mut cached_ba_plumbing {
                        *p = *p && seq_is_non_throwing_phi_plumbing(&body_b);
                    }
                    if !extra_phi_decls.is_empty() {
                        merge_missing_phi_decls_into_catches(catches_a, extra_phi_decls);
                        cached_ca_canon = None;
                    }
                    body_a.extend(skipped_honest);
                    body_a.append(&mut body_b);
                }
                continue;
            }

            // Tail-aware abrupt prefix match (Hermes v96 multi-fragment `try` before
            // diverging post-try tail), computing at most `suffix_len` after-tokens lazily (#147).
            let can_merge_tail = if ca.len() == 1 && cb.len() == 1 {
                let tok_a = ft_flatten_clean(&ca[0].body);
                let tok_b = ft_flatten_clean(&cb[0].body);
                if !tok_b.is_empty() && tok_a.len() > tok_b.len() {
                    let prefix_a = ft_regroup(tok_a[..tok_b.len()].to_vec());
                    let suffix_a = ft_regroup(tok_a[tok_b.len()..].to_vec());
                    let body_b = ft_regroup(tok_b);
                    let ca_pref = crate::structure::CatchClause {
                        binding: ca[0].binding.clone(),
                        type_classes: ca[0].type_classes.clone(),
                        body: prefix_a,
                    };
                    let cb_pref = crate::structure::CatchClause {
                        binding: cb[0].binding.clone(),
                        type_classes: cb[0].type_classes.clone(),
                        body: body_b,
                    };
                    let binding_free = ca[0]
                        .binding
                        .as_deref()
                        .is_none_or(|b| !nodes_use_name_anywhere(&suffix_a, b));
                    let diff_phis = collect_differing_catch_phi_writes(
                        std::slice::from_ref(&ca_pref),
                        std::slice::from_ref(&cb_pref),
                    );
                    let suffix_toks = ft_flatten_clean(&suffix_a);
                    let suffix_len = suffix_toks.len();
                    let is_prim_lit = |lit: &Lit| {
                        !matches!(lit, Lit::Array(_) | Lit::Object(_) | Lit::MethodRef(_))
                    };
                    let suffix_is_pure_lit_return = match suffix_toks.as_slice() {
                        [FTok::Leaf(Leaf::Raw(Stmt::Return(None)))] => true,
                        [FTok::Leaf(Leaf::Raw(Stmt::Return(Some(Expr::Lit(lit)))))] => {
                            is_prim_lit(lit)
                        }
                        [
                            FTok::Leaf(Leaf::Raw(Stmt::Declare {
                                name: n1,
                                value: Expr::Lit(lit),
                                ..
                            })),
                            FTok::Leaf(Leaf::Raw(Stmt::Return(Some(Expr::Temp {
                                name: n2, ..
                            })))),
                        ] => n1 == n2 && is_prim_lit(lit),
                        _ => false,
                    };
                    let dead_outside = if diff_phis.is_empty() {
                        true
                    } else {
                        let ca_reads = cached_ca_reads.get_or_insert_with(|| {
                            let mut r = BTreeMap::new();
                            adjust_expr_read_counts_for_catches(ca, &mut r, true);
                            r
                        });
                        differing_catch_phis_dead_outside_cached(
                            &diff_phis,
                            ca_reads,
                            cb,
                            global_expr_read_counts,
                        )
                    };
                    if binding_free
                        && dead_outside
                        && !nodes_read_any_expr_name(&suffix_a, &diff_phis)
                        && suffix_len > 0
                        && canon_catches_deep(&[ca_pref]) == canon_catches_deep(&[cb_pref])
                    {
                        let mut after_toks = Vec::with_capacity(suffix_len);
                        ft_collect_clean_prefix(
                            pending[..k - 1].iter().rev(),
                            suffix_len,
                            &mut after_toks,
                        );
                        if after_toks.len() < suffix_len {
                            for anc in ancestors.iter().rev() {
                                match anc.child_transmits_after {
                                    CoalesceTransmit::None => break,
                                    CoalesceTransmit::PureLiteralReturnAtEnd => {
                                        if !after_toks.is_empty() || !suffix_is_pure_lit_return {
                                            break;
                                        }
                                    }
                                    CoalesceTransmit::Full => {}
                                }
                                ft_collect_clean_prefix(
                                    &anc.seq[anc.idx + 1..],
                                    suffix_len,
                                    &mut after_toks,
                                );
                                if after_toks.len() >= suffix_len {
                                    break;
                                }
                            }
                        }
                        if after_toks.len() >= suffix_len {
                            let after_pref = ft_regroup(after_toks[..suffix_len].to_vec());
                            canon_nodes_deep(&suffix_a) == canon_nodes_deep(&after_pref)
                                && crate::folds::machines::async_fn::seq_ends_abruptly(&after_pref)
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if can_merge_tail {
                let honest_cnt = pending.len() - k;
                let mut skipped_honest = Vec::with_capacity(honest_cnt);
                for _ in 0..honest_cnt {
                    if let Some(h) = pending.pop() {
                        skipped_honest.push(h);
                    }
                }
                let Some(mut node_b) = pending.pop() else {
                    break;
                };
                let SNode::Try {
                    body: body_b,
                    catches: catches_b,
                    note: note_b,
                    ..
                } = &mut node_b
                else {
                    break;
                };
                let mut body_b = std::mem::take(body_b);
                let mut catches_b = std::mem::take(catches_b);
                let note_b = note_b.take();
                if let SNode::Try {
                    body: body_a,
                    catches: catches_a,
                    note: note_a,
                    ..
                } = &mut cur
                {
                    if let Some(arena) = try_prov.as_deref_mut()
                        && let (Some(left), Some(right)) = (
                            crate::folds::extract_prov_try_handle(note_a).filter(|h| h.0 != 0),
                            crate::folds::extract_prov_try_handle(&note_b).filter(|h| h.0 != 0),
                        )
                    {
                        let new_hid = arena.push(crate::folds::TryProvOp::Coalesce {
                            left,
                            right,
                            keep_right_catches: true,
                        });
                        crate::folds::set_prov_try_handle_on_note(note_a, new_hid);
                    }
                    adjust_expr_read_counts_for_catches(catches_a, global_expr_read_counts, false);
                    let extra_phi_decls = extract_phi_decls_from_catches(catches_a);
                    merge_missing_phi_decls_into_catches(&mut catches_b, extra_phi_decls);
                    if let Some(p) = &mut cached_ba_plumbing {
                        *p = *p && seq_is_non_throwing_phi_plumbing(&body_b);
                    }
                    body_a.extend(skipped_honest);
                    body_a.append(&mut body_b);
                    *catches_a = catches_b;
                    cached_ca_canon = None;
                    cached_ca_reads = None;
                    cached_ca_abrupt = None;
                    cached_ca_pure_phi = None;
                }
                continue;
            }

            break;
        }

        out.push(cur);
    }

    *seq = out;
}

/// Top-down iterative `Try` coalescing across the whole AST with conservative
/// default (`allow_try_finally_lit_return == false`, safe for `AsyncGenerator`).
#[cfg(test)]
pub(in crate::folds) fn coalesce_split_trys_tree(nodes: &mut Vec<SNode>) {
    coalesce_split_trys_tree_with_opts(nodes, false, None);
}

/// Top-down iterative `Try` coalescing across the whole AST (#147):
/// skips subtrees with fewer than 2 `SNode::Try` nodes in `O(N)` with zero clones
/// and visits every AST node at most once without repeated subtree recounting.
pub(in crate::folds) fn coalesce_split_trys_tree_with_opts(
    nodes: &mut Vec<SNode>,
    allow_try_finally_lit_return: bool,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    if tree_count_trys_up_to(nodes, 2) < 2 {
        return;
    }
    let mut global_expr_read_counts = BTreeMap::new();
    adjust_expr_read_counts_for_nodes(nodes, &mut global_expr_read_counts, true);
    let mut root_seq = std::mem::take(nodes);
    coalesce_adjacent_trys_in_seq_with_ancestors(
        &mut root_seq,
        &[],
        &mut global_expr_read_counts,
        try_prov.as_deref_mut(),
    );
    let mut stack = vec![CoalesceFrame {
        seq: root_seq,
        idx: 0,
        next_slot: 0,
        child_transmits_after: CoalesceTransmit::None,
    }];
    let mut completed_child: Option<Vec<SNode>> = None;

    while let Some(top) = stack.last_mut() {
        if let Some(child_seq) = completed_child.take() {
            put_coalesce_child(&mut top.seq[top.idx], top.next_slot - 1, child_seq);
        }
        if top.idx < top.seq.len() {
            let slot = top.next_slot;
            if let Some((mut child_seq, transmits)) =
                take_coalesce_child(&mut top.seq[top.idx], slot, allow_try_finally_lit_return)
            {
                top.next_slot = slot + 1;
                top.child_transmits_after = transmits;
                coalesce_adjacent_trys_in_seq_with_ancestors(
                    &mut child_seq,
                    &stack,
                    &mut global_expr_read_counts,
                    try_prov.as_deref_mut(),
                );
                stack.push(CoalesceFrame {
                    seq: child_seq,
                    idx: 0,
                    next_slot: 0,
                    child_transmits_after: CoalesceTransmit::None,
                });
            } else {
                top.idx += 1;
                top.next_slot = 0;
            }
            continue;
        }
        let Some(mut done) = stack.pop() else {
            break;
        };
        if done.seq.iter().any(|n| matches!(n, SNode::Labeled { .. })) {
            coalesce_adjacent_trys_in_seq_with_ancestors(
                &mut done.seq,
                &stack,
                &mut global_expr_read_counts,
                try_prov.as_deref_mut(),
            );
        }
        if stack.is_empty() {
            *nodes = done.seq;
            return;
        }
        completed_child = Some(done.seq);
    }
}

fn unwrap_redundant_same_catch_inner_trys_with_opts(
    seq: &mut [SNode],
    allow_unawaited_return: bool,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    let seq_len = seq.len();
    for k in 0..seq_len {
        let outer_reg = extract_try_region_info_at(seq, k).map(|(r, _)| r);
        let (before_k, from_k) = seq.split_at_mut(k);
        let Some((node_k, after_k)) = from_k.split_first_mut() else {
            continue;
        };
        let SNode::Try {
            body,
            catches,
            note: outer_note,
            finally: None,
        } = node_k
        else {
            continue;
        };
        if catches.is_empty()
            || !catches
                .iter()
                .all(|c| crate::folds::machines::async_fn::seq_ends_abruptly(&c.body))
        {
            continue;
        }
        // Never collapse nested user `try/catch` blocks unless both `Try`s are
        // Stage-B split wrappers of the SAME bytecode `TryRegion`, OR every catch
        // ends abruptly with zero explicit/implicit throws (#147). In an
        // `AsyncGenerator` (`!allow_unawaited_return`), `return expr` implicitly
        // awaits `expr` and can reject into an outer catch unless `expr` is void
        // or a primitive literal.
        let outer_abrupt_non_throwing = catches.iter().all(|c| {
            crate::folds::machines::async_fn::seq_ends_abruptly_without_throw(&c.body)
                && seq_cannot_throw_with_opts(&c.body, allow_unawaited_return)
        });
        let outer_canon = canon_catches_deep(catches);
        let mut idx = 0;
        while idx < body.len() {
            let same_split_reg = outer_reg.is_some()
                && extract_try_region_info_at(body, idx)
                    .is_some_and(|(ri, wi)| Some(ri) == outer_reg && wi);
            let matches_outer = (same_split_reg || outer_abrupt_non_throwing)
                && match &body[idx] {
                    SNode::Try {
                        body: ib,
                        catches: ic,
                        finally: None,
                        ..
                    } if canon_catches_deep(ic) == outer_canon => {
                        let diff = collect_differing_catch_phi_writes(catches, ic);
                        diff.is_empty()
                            || (!nodes_read_any_expr_name(before_k, &diff)
                                && !nodes_read_any_expr_name(after_k, &diff)
                                && !nodes_read_any_expr_name(&body[..idx], &diff)
                                && !nodes_read_any_expr_name(&body[idx + 1..], &diff)
                                && !nodes_read_any_expr_name(ib, &diff))
                    }
                    _ => false,
                };
            if matches_outer {
                let mut removed_inner = body.remove(idx);
                let SNode::Try {
                    body: inner_body,
                    catches: inner_catches,
                    note: inner_note,
                    ..
                } = &mut removed_inner
                else {
                    continue;
                };
                if let Some(arena) = try_prov.as_deref_mut()
                    && let Some(unwrapped) = crate::folds::extract_prov_try_handle(inner_note)
                    && let Some(outer) = crate::folds::extract_prov_try_handle(outer_note)
                {
                    let hid = arena.push(crate::folds::TryProvOp::UnwrapInner { outer, unwrapped });
                    crate::folds::set_prov_try_handle_on_note(outer_note, hid);
                }
                let extra_phi_decls = extract_phi_decls_from_catches(inner_catches);
                merge_missing_phi_decls_into_catches(catches, extra_phi_decls);
                let inner_body = std::mem::take(inner_body);
                body.splice(idx..idx, inner_body);
                continue;
            }
            // Hoist `sub_pos` out of an inner fallthrough-catch `Try` ONLY when
            // `sub_pos` is provably a split wrapper of `outer_reg` AND canonically
            // matches `outer_canon` (#147).
            let mut hoisted_phi_decls = Vec::new();
            let hoisted_tail = if outer_reg.is_some()
                && let SNode::Try {
                    body: inner_body,
                    catches: inner_catches,
                    finally: None,
                    ..
                } = &mut body[idx]
                && !inner_catches.is_empty()
                && inner_catches
                    .iter()
                    .any(|c| !crate::folds::machines::async_fn::seq_ends_abruptly(&c.body))
            {
                let sub_pos = (0..inner_body.len()).rposition(|sk| {
                    extract_try_region_info_at(inner_body, sk)
                        .is_some_and(|(rs, ws)| Some(rs) == outer_reg && ws)
                        && matches!(
                            &inner_body[sk],
                            SNode::Try {
                                catches: sc,
                                finally: None,
                                ..
                            } if canon_catches_deep(sc) == outer_canon
                        )
                });
                if let Some(sp) = sub_pos {
                    let after_sub_ok = inner_body[sp + 1..].iter().all(|tn| match tn {
                        n if is_non_marker_honest(n) => true,
                        SNode::Continue { .. } | SNode::Break { .. } => true,
                        SNode::Stmts(ls) => ls.iter().all(|l| {
                            is_set_gen_state_leaf(l)
                                || matches!(l, Leaf::Raw(Stmt::PhiAssign { .. }))
                        }),
                        _ => false,
                    });
                    if after_sub_ok {
                        let mut tail: Vec<SNode> = inner_body.drain(sp..).collect();
                        let mut first = tail.remove(0);
                        if let SNode::Try {
                            body: sub_body,
                            catches: sub_catches,
                            ..
                        } = &mut first
                        {
                            hoisted_phi_decls = extract_phi_decls_from_catches(sub_catches);
                            let mut unpacked = std::mem::take(sub_body);
                            unpacked.extend(tail);
                            Some(unpacked)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if !hoisted_phi_decls.is_empty() {
                merge_missing_phi_decls_into_catches(catches, hoisted_phi_decls);
            }
            if let Some(hoisted) = hoisted_tail {
                body.splice(idx + 1..idx + 1, hoisted);
            }
            idx += 1;
        }
    }
}

fn extract_pure_phi_join_catch(
    catch: &crate::structure::CatchClause,
) -> Option<(erek_ir::BlockId, BTreeSet<String>)> {
    let binding = catch.binding.as_deref().unwrap_or("");
    let mut b_join: Option<erek_ir::BlockId> = None;
    let mut targets: BTreeSet<String> = BTreeSet::new();
    for n in &catch.body {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    match l {
                        l if is_set_gen_state_leaf(l) => {}
                        Leaf::Raw(Stmt::PhiDecl { .. } | Stmt::CatchBind { .. }) => {}
                        Leaf::Raw(Stmt::PhiAssign {
                            target,
                            value,
                            to,
                            exceptional: false,
                        }) => {
                            if !binding.is_empty() && expr_uses_name(value, binding) {
                                return None;
                            }
                            if let Some(prev) = b_join {
                                if prev != *to {
                                    return None;
                                }
                            } else {
                                b_join = Some(*to);
                            }
                            targets.insert(target.clone());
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
    let join = b_join?;
    (!targets.is_empty()).then_some((join, targets))
}

fn leading_phi_decls_cover(nodes: &[SNode], targets: &BTreeSet<String>) -> bool {
    let mut cur = nodes;
    loop {
        let Some(first) = cur.iter().find(|n| !is_non_marker_honest(n)) else {
            return false;
        };
        match first {
            SNode::Stmts(ls) => {
                let mut found: BTreeSet<&str> = BTreeSet::new();
                for l in ls {
                    match l {
                        l if is_set_gen_state_leaf(l) => {}
                        Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                            found.insert(name.as_str());
                        }
                        _ => break,
                    }
                }
                return targets.iter().all(|t| found.contains(t.as_str()));
            }
            SNode::Try {
                body,
                catches,
                finally: None,
                ..
            } => {
                // Allowed only if the wrapper Try's catches do not assign `targets`
                // (e.g. an enclosing `for..of` `IteratorClose` wrapper).
                let catch_touches = catches.iter().any(|c| {
                    let mut touches = false;
                    walk_leaves(&c.body, &mut |l| {
                        if let Leaf::Raw(Stmt::PhiAssign { target, .. }) = l
                            && targets.contains(target)
                        {
                            touches = true;
                        }
                    });
                    touches
                });
                if catch_touches {
                    return false;
                }
                cur = body;
            }
            _ => return false,
        }
    }
}

fn hoist_phi_join_tails_in_seq(
    seq: &mut Vec<SNode>,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    let mut i = 0;
    while i < seq.len() {
        // Only cut/split Stage-B `Try` regions (marked with a `"try region ..."`
        // diagnostic tag) can absorb an unprotected post-try phi join into `Try.body` (#147).
        let has_region_cut_tag = extract_try_region_info_at(seq, i).is_some();
        let hoist = if has_region_cut_tag
            && let SNode::Try {
                body,
                catches,
                note,
                finally: None,
            } = &mut seq[i]
            && catches.len() == 1
            && let Some((b_join, targets)) = extract_pure_phi_join_catch(&catches[0])
        {
            let mut found_tail: Option<Vec<SNode>> = None;
            for split_ni in (0..body.len()).rev() {
                let SNode::Stmts(ls) = &body[split_ni] else {
                    continue;
                };
                // Search inside `ls` or right after `ls` for the end of the
                // `PhiAssign(to: b_join)` block feeding `PhiDecl(targets)`.
                for end_li in (1..=ls.len()).rev() {
                    let mut seen_assigns: BTreeSet<&str> = BTreeSet::new();
                    let mut k = end_li;
                    while k > 0 {
                        match &ls[k - 1] {
                            l if is_set_gen_state_leaf(l) => k -= 1,
                            Leaf::Raw(Stmt::PhiAssign {
                                target,
                                to,
                                exceptional: false,
                                ..
                            }) if *to == b_join && targets.contains(target) => {
                                seen_assigns.insert(target.as_str());
                                k -= 1;
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                exceptional: true,
                                value,
                                ..
                            }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                value,
                            ) =>
                            {
                                k -= 1
                            }
                            _ => break,
                        }
                    }
                    if !targets.iter().all(|t| seen_assigns.contains(t.as_str())) {
                        continue;
                    }
                    let mut cand_tail: Vec<SNode> = Vec::new();
                    if end_li < ls.len() {
                        cand_tail.push(SNode::Stmts(ls[end_li..].to_vec()));
                    }
                    cand_tail.extend_from_slice(&body[split_ni + 1..]);
                    if !cand_tail.is_empty() && leading_phi_decls_cover(&cand_tail, &targets) {
                        if let Some(arena) = try_prov.as_deref_mut()
                            && let Some(old_h) =
                                crate::folds::extract_prov_try_handle(note).filter(|h| h.0 != 0)
                        {
                            let before_split_steps = crate::folds::summarize_snode_tok_range(
                                &body[..split_ni],
                                0,
                                usize::MAX,
                            );
                            let (split_at_empty_pleaf_ord, kept_head_leaves_when_no_tail_split) =
                                if end_li < ls.len() {
                                    let ord = u32::try_from(
                                        ls[..end_li]
                                            .iter()
                                            .filter(|l| crate::folds::leaf_is_empty_pleaf(l))
                                            .count(),
                                    )
                                    .unwrap_or(u32::MAX);
                                    (Some(ord), 0)
                                } else {
                                    (None, u32::try_from(end_li).unwrap_or(u32::MAX))
                                };
                            let new_h = arena.push(crate::folds::TryProvOp::HoistBuriedTail {
                                inner: old_h,
                                target: crate::folds::HoistBuriedTarget::Spine(Vec::new()),
                                before_split_steps,
                                split_at_empty_pleaf_ord,
                                detached_mid_leaves: 0,
                                kept_head_leaves_when_no_tail_split,
                            });
                            crate::folds::set_prov_try_handle_on_note(note, new_h);
                        }
                        if end_li < ls.len() {
                            if let SNode::Stmts(mut_ls) = &mut body[split_ni] {
                                mut_ls.truncate(end_li);
                            }
                            body.truncate(split_ni + 1);
                        } else {
                            body.truncate(split_ni + 1);
                        }
                        found_tail = Some(cand_tail);
                        break;
                    }
                }
                if found_tail.is_some() {
                    break;
                }
            }
            found_tail
        } else {
            None
        };
        if let Some(tail_nodes) = hoist {
            seq.splice(i + 1..i + 1, tail_nodes);
            continue;
        }
        i += 1;
    }
}

fn extract_err_phi_catch(
    catch: &crate::structure::CatchClause,
) -> Option<(String, Option<erek_ir::BlockId>)> {
    let binding = catch.binding.as_deref()?;
    let mut copy_alias: Option<String> = None;
    let mut err_phi: Option<(String, Option<erek_ir::BlockId>)> = None;
    for n in &catch.body {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    match l {
                        l if is_set_gen_state_leaf(l) => {}
                        Leaf::Raw(Stmt::PhiDecl { .. } | Stmt::CatchBind { .. }) => {}
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                            && !expr_uses_name(value, binding) => {}
                        Leaf::Raw(Stmt::Declare { name, value, .. })
                            if copy_alias.is_none()
                                && err_phi.is_none()
                                && temp_name(value) == Some(binding) =>
                        {
                            copy_alias = Some(name.clone());
                        }
                        Leaf::Raw(Stmt::PhiAssign {
                            target,
                            value,
                            to,
                            exceptional: false,
                        }) if err_phi.is_none() => {
                            let src = temp_name(value)?;
                            let matches_b = src == binding || copy_alias.as_deref() == Some(src);
                            if !matches_b || target == binding {
                                return None;
                            }
                            err_phi = Some((target.clone(), Some(*to)));
                        }
                        Leaf::Assign { target, value } if err_phi.is_none() => {
                            let src = temp_name(value)?;
                            let matches_b = src == binding || copy_alias.as_deref() == Some(src);
                            if !matches_b || target == binding {
                                return None;
                            }
                            err_phi = Some((target.clone(), None));
                        }
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
    }
    err_phi
}

struct BuriedSplitRecord {
    before_split_steps: Vec<crate::folds::ProvConsumeStep>,
    split_at_empty_pleaf_ord: Option<u32>,
    detached_mid_leaves: u32,
    kept_head_leaves_when_no_tail_split: u32,
}

fn split_buried_err_phi_tail_in_seq(
    cur_seq: &mut Vec<SNode>,
    err_phi: &str,
    b_join: Option<erek_ir::BlockId>,
    detach_hole_leaf: bool,
    record_prov: bool,
) -> Option<(Vec<Leaf>, Vec<SNode>, Option<BuriedSplitRecord>)> {
    for split_ni in (0..cur_seq.len()).rev() {
        let SNode::Stmts(ls) = &cur_seq[split_ni] else {
            continue;
        };
        for hole_li in (0..ls.len()).rev() {
            let is_hole_assign = match &ls[hole_li] {
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value: Expr::Lit(Lit::Hole),
                    to,
                    exceptional: false,
                }) => target == err_phi && b_join.is_none_or(|bj| bj == *to),
                Leaf::Assign {
                    target,
                    value: Expr::Lit(Lit::Hole),
                } => target == err_phi && b_join.is_none(),
                _ => false,
            };
            if !is_hole_assign {
                continue;
            }
            let mut end_li = hole_li + 1;
            while end_li < ls.len()
                && (is_set_gen_state_leaf(&ls[end_li])
                    || matches!(
                        &ls[end_li],
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                    ))
            {
                end_li += 1;
            }
            let mut cand_tail: Vec<SNode> = Vec::new();
            if end_li < ls.len() {
                cand_tail.push(SNode::Stmts(ls[end_li..].to_vec()));
            }
            cand_tail.extend_from_slice(&cur_seq[split_ni + 1..]);
            let err_set: BTreeSet<String> = [err_phi.to_string()].into_iter().collect();
            if cand_tail.is_empty() || !leading_phi_decls_cover(&cand_tail, &err_set) {
                continue;
            }
            let detached_leaves = if detach_hole_leaf {
                ls[hole_li..end_li].to_vec()
            } else {
                Vec::new()
            };
            let trunc_li = if detach_hole_leaf { hole_li } else { end_li };
            let split_rec = record_prov.then(|| {
                let before_split_steps =
                    crate::folds::summarize_snode_tok_range(&cur_seq[..split_ni], 0, usize::MAX);
                let detached_mid_leaves =
                    u32::try_from(end_li.saturating_sub(trunc_li)).unwrap_or(u32::MAX);
                let (split_at_empty_pleaf_ord, kept_head_leaves_when_no_tail_split) =
                    if end_li < ls.len() {
                        let ord = u32::try_from(
                            ls[..end_li]
                                .iter()
                                .filter(|l| crate::folds::leaf_is_empty_pleaf(l))
                                .count(),
                        )
                        .unwrap_or(u32::MAX);
                        (Some(ord), 0)
                    } else {
                        (None, u32::try_from(trunc_li).unwrap_or(u32::MAX))
                    };
                BuriedSplitRecord {
                    before_split_steps,
                    split_at_empty_pleaf_ord,
                    detached_mid_leaves,
                    kept_head_leaves_when_no_tail_split,
                }
            });
            if let SNode::Stmts(mut_ls) = &mut cur_seq[split_ni] {
                mut_ls.truncate(trunc_li);
                if mut_ls.is_empty() {
                    cur_seq.truncate(split_ni);
                } else {
                    cur_seq.truncate(split_ni + 1);
                }
            }
            return Some((detached_leaves, cand_tail, split_rec));
        }
    }
    None
}

fn hoist_buried_post_try_finally_in_seq(
    seq: &mut Vec<SNode>,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    let mut i = 0;
    while i < seq.len() {
        let hoisted = if let SNode::Try {
            body,
            catches,
            note,
            finally: None,
        } = &mut seq[i]
            && catches.len() == 1
            && let Some((err_phi, b_join)) = extract_err_phi_catch(&catches[0])
        {
            let old_h_opt = if try_prov.is_some() {
                crate::folds::extract_prov_try_handle(note).filter(|h| h.0 != 0)
            } else {
                None
            };
            let record_prov = old_h_opt.is_some();
            // Case A: sole inner `SNode::Try` whose `body` absorbed `err_phi = Hole; var err_phi; ...`
            // (`star-rhs-iter-rtrn-res-value-final.abc`).
            let sig_positions: Vec<usize> = body
                .iter()
                .enumerate()
                .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
                .collect();
            let mut extracted: Option<(
                Vec<SNode>,
                crate::folds::HoistBuriedTarget,
                Option<BuriedSplitRecord>,
            )> = None;
            if let Some(&inner_pos) = sig_positions.last()
                && (sig_positions.len() == 1
                    || extract_try_region_info_at(body, inner_pos).is_some())
            {
                let before_inner_steps = if record_prov {
                    crate::folds::summarize_snode_tok_range(&body[..inner_pos], 0, usize::MAX)
                } else {
                    Vec::new()
                };
                if let SNode::Try {
                    body: inner_body,
                    catches: inner_catches,
                    note: inner_try_note,
                    finally: None,
                } = &mut body[inner_pos]
                    && inner_catches
                        .iter()
                        .all(|c| crate::folds::machines::async_fn::seq_ends_abruptly(&c.body))
                {
                    let inner_hid = if record_prov {
                        crate::folds::extract_prov_try_handle(inner_try_note).filter(|h| h.0 != 0)
                    } else {
                        None
                    };
                    if let Some((detached_leaves, tail, rec)) = split_buried_err_phi_tail_in_seq(
                        inner_body,
                        &err_phi,
                        b_join,
                        true,
                        record_prov,
                    ) && !detached_leaves.is_empty()
                    {
                        body.push(SNode::Stmts(detached_leaves));
                        extracted = Some((
                            tail,
                            crate::folds::HoistBuriedTarget::CaseAInnerTry {
                                before_inner_steps,
                                inner_hid,
                            },
                            rec,
                        ));
                    }
                }
            }
            // Case B: walk down the unique non-diverging normal-completion spine of `body`
            // (`try-finally-following-finally.abc`, `try-finally-within-finally.abc`).
            if extracted.is_none() {
                let mut spine: Vec<crate::folds::BuriedSpineStep> = Vec::new();
                let mut cur: &mut Vec<SNode> = body;
                loop {
                    if let Some((_, tail, rec)) =
                        split_buried_err_phi_tail_in_seq(cur, &err_phi, b_join, false, record_prov)
                    {
                        extracted =
                            Some((tail, crate::folds::HoistBuriedTarget::Spine(spine), rec));
                        break;
                    }
                    let Some(last_pos) = cur.iter().rposition(|n| !is_non_marker_honest(n)) else {
                        break;
                    };
                    let step_opt = match &cur[last_pos] {
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            let t_div = crate::folds::machines::async_fn::seq_ends_abruptly(then);
                            let o_div =
                                crate::folds::machines::async_fn::seq_ends_abruptly(otherwise);
                            if t_div && !o_div {
                                Some(crate::folds::BuriedSpineStep::LastIfArm { take_then: false })
                            } else if o_div && !t_div {
                                Some(crate::folds::BuriedSpineStep::LastIfArm { take_then: true })
                            } else {
                                None
                            }
                        }
                        SNode::Block(_) => Some(crate::folds::BuriedSpineStep::LastBlock),
                        _ => None,
                    };
                    let Some(step) = step_opt else {
                        break;
                    };
                    if record_prov {
                        spine.push(step);
                    }
                    cur = match (&mut cur[last_pos], step) {
                        (
                            SNode::If {
                                then, otherwise, ..
                            },
                            crate::folds::BuriedSpineStep::LastIfArm { take_then },
                        ) => {
                            if take_then {
                                then
                            } else {
                                otherwise
                            }
                        }
                        (SNode::Block(b), crate::folds::BuriedSpineStep::LastBlock) => b,
                        _ => break,
                    };
                }
            }
            extracted.map(|(tail, target, rec_opt)| {
                if let (Some(arena), Some(old_h), Some(rec)) =
                    (try_prov.as_deref_mut(), old_h_opt, rec_opt)
                {
                    let new_h = arena.push(crate::folds::TryProvOp::HoistBuriedTail {
                        inner: old_h,
                        target,
                        before_split_steps: rec.before_split_steps,
                        split_at_empty_pleaf_ord: rec.split_at_empty_pleaf_ord,
                        detached_mid_leaves: rec.detached_mid_leaves,
                        kept_head_leaves_when_no_tail_split: rec
                            .kept_head_leaves_when_no_tail_split,
                    });
                    crate::folds::set_prov_try_handle_on_note(note, new_h);
                }
                tail
            })
        } else {
            None
        };
        if let Some(tail_nodes) = hoisted {
            seq.splice(i + 1..i + 1, tail_nodes);
            continue;
        }
        i += 1;
    }
}

#[cfg(test)]
pub(in crate::folds) fn normalize_trys_in_seq(seq: &mut Vec<SNode>) {
    normalize_trys_in_seq_with_opts(seq, false, None);
}

pub(in crate::folds) fn normalize_trys_in_seq_with_opts(
    seq: &mut Vec<SNode>,
    allow_unawaited_return: bool,
    mut try_prov: Option<&mut crate::folds::TryProvArena>,
) {
    if !seq.iter().any(|n| matches!(n, SNode::Try { .. })) {
        return;
    }
    coalesce_adjacent_trys_in_seq_with_prov(seq, try_prov.as_deref_mut());
    unwrap_redundant_same_catch_inner_trys_with_opts(
        seq,
        allow_unawaited_return,
        try_prov.as_deref_mut(),
    );
    hoist_phi_join_tails_in_seq(seq, try_prov.as_deref_mut());
    hoist_buried_post_try_finally_in_seq(seq, try_prov.as_deref_mut());
    coalesce_adjacent_trys_in_seq_with_prov(seq, try_prov.as_deref_mut());
    unwrap_redundant_same_catch_inner_trys_with_opts(seq, allow_unawaited_return, try_prov);
}

fn match_undefined_guard_cond(cond: &Expr) -> Option<(String, bool)> {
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
    let Expr::Compare { op, left, right } = e else {
        return None;
    };
    let is_eq = match op {
        CmpOp::Eq | CmpOp::StrictEq => true,
        CmpOp::NotEq | CmpOp::StrictNotEq => false,
        _ => return None,
    };
    if !is_eq {
        positive = !positive;
    }
    let name = if matches!(left.as_ref(), Expr::Lit(Lit::Undefined)) {
        temp_name(right)?
    } else if matches!(right.as_ref(), Expr::Lit(Lit::Undefined)) {
        temp_name(left)?
    } else {
        return None;
    };
    Some((name.to_string(), positive))
}

fn match_post_try_rethrow_if(node: &SNode, err_phi: &str) -> Option<(Vec<SNode>, Option<bool>)> {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = node
    else {
        return None;
    };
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
    let Expr::Compare { op, left, right } = e else {
        return None;
    };
    let is_neq = match op {
        CmpOp::NotEq | CmpOp::StrictNotEq => true,
        CmpOp::Eq | CmpOp::StrictEq => false,
        _ => return None,
    };
    if !is_neq {
        positive = !positive;
    }
    let x = if matches!(left.as_ref(), Expr::Lit(Lit::Hole)) {
        temp_name(right)?
    } else if matches!(right.as_ref(), Expr::Lit(Lit::Hole)) {
        temp_name(left)?
    } else {
        return None;
    };
    if x != err_phi {
        return None;
    }
    let (throw_arm, normal_arm) = if positive {
        (then, otherwise)
    } else {
        (otherwise, then)
    };
    let mut saw_throw = false;
    for n in throw_arm {
        match n {
            n if is_non_marker_honest(n) => {}
            SNode::Stmts(ls) => {
                for l in ls {
                    match l {
                        l if is_set_gen_state_leaf(l) => {}
                        Leaf::Raw(Stmt::Unreachable) => {}
                        Leaf::Raw(Stmt::PhiAssign {
                            exceptional: true,
                            value,
                            ..
                        }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value) => {}
                        Leaf::Raw(Stmt::Throw(v))
                            if !saw_throw && temp_name(v) == Some(err_phi) =>
                        {
                            saw_throw = true;
                        }
                        _ => return None,
                    }
                }
            }
            _ => return None,
        }
    }
    if !saw_throw {
        return None;
    }
    let normal_in_then = (!normal_arm.is_empty()).then_some(!positive);
    Some((normal_arm.clone(), normal_in_then))
}

fn match_post_try_rethrow_toks(
    toks: &[FTok],
    err_phi: &str,
) -> Option<(Vec<SNode>, usize, Option<bool>)> {
    let mut idx = 0;
    while idx < toks.len() {
        match &toks[idx] {
            t if is_ftok_noise(t) => idx += 1,
            FTok::Leaf(Leaf::Raw(Stmt::PhiDecl { name, .. })) if name == err_phi => idx += 1,
            _ => break,
        }
    }
    let FTok::Node(if_node @ SNode::If { .. }) = toks.get(idx)? else {
        return None;
    };
    let (mut after, rethrow_normal_arm) = match_post_try_rethrow_if(if_node, err_phi)?;
    if idx + 1 < toks.len() {
        after.extend(ft_regroup(toks[idx + 1..].to_vec()));
    }
    Some((after, idx, rethrow_normal_arm))
}

struct PostTryFinallyTail {
    f_nodes: Vec<SNode>,
    after_nodes: Vec<SNode>,
    guard_temp: Option<String>,
    kept_phi_decls: Vec<Leaf>,
    before_fin: Vec<crate::folds::ProvConsumeStep>,
    layout: crate::folds::PostTryFinallyLayout,
}

fn extract_post_try_finally_tail(
    tail_nodes: &[SNode],
    tail_toks: &[FTok],
    err_phi: &str,
) -> Option<PostTryFinallyTail> {
    let mut cur = 0;
    let mut kept_phi_decls: Vec<Leaf> = Vec::new();
    while cur < tail_toks.len() {
        match &tail_toks[cur] {
            t if is_ftok_noise(t) => cur += 1,
            FTok::Leaf(Leaf::Raw(Stmt::PhiDecl { name, .. })) if name == err_phi => cur += 1,
            FTok::Leaf(l @ Leaf::Raw(Stmt::PhiDecl { .. })) => {
                kept_phi_decls.push(l.clone());
                cur += 1;
            }
            _ => break,
        }
    }
    if cur >= tail_toks.len() {
        return None;
    }
    let before_fin = crate::folds::summarize_snode_tok_range(tail_nodes, 0, cur);
    // Layout A: `if (guard == undefined) { ... }` (either followed by `rethrow_if`
    // or with `rethrow_if` tail-duplicated inside both arms).
    if let FTok::Node(SNode::If {
        cond,
        then,
        otherwise,
    }) = &tail_toks[cur]
        && let Some((guard, positive)) = match_undefined_guard_cond(cond)
    {
        let (run_arm, skip_arm) = if positive {
            (then, otherwise)
        } else {
            (otherwise, then)
        };
        if body_has_no_executable_stmts(skip_arm)
            && let Some((after, rethrow_pre, rethrow_normal_arm)) =
                match_post_try_rethrow_toks(&tail_toks[cur + 1..], err_phi)
        {
            let before_rethrow =
                crate::folds::summarize_snode_tok_range(tail_nodes, cur + 1, rethrow_pre);
            return Some(PostTryFinallyTail {
                f_nodes: run_arm.clone(),
                after_nodes: after,
                guard_temp: Some(guard),
                kept_phi_decls,
                before_fin,
                layout: crate::folds::PostTryFinallyLayout::GuardedIf {
                    take_then: positive,
                    before_rethrow,
                    rethrow_normal_arm,
                },
            });
        }
        // Tail-duplicated `rethrow_if` in both `run_arm` and `skip_arm`.
        let skip_toks = ft_flatten(skip_arm);
        if let Some((after_skip, _, _)) = match_post_try_rethrow_toks(&skip_toks, err_phi) {
            let run_toks = ft_flatten(run_arm);
            for r_idx in 1..run_toks.len() {
                if let Some((after_run, rethrow_pre, rethrow_normal_arm)) =
                    match_post_try_rethrow_toks(&run_toks[r_idx..], err_phi)
                    && canon_nodes_deep(&after_run) == canon_nodes_deep(&after_skip)
                {
                    let f_nodes = ft_regroup(run_toks[..r_idx].to_vec());
                    let fin_steps = crate::folds::summarize_snode_tok_range(run_arm, 0, r_idx);
                    let before_rethrow =
                        crate::folds::summarize_snode_tok_range(run_arm, r_idx, rethrow_pre);
                    let mut after = after_run;
                    if cur + 1 < tail_toks.len() {
                        after.extend(ft_regroup(tail_toks[cur + 1..].to_vec()));
                    }
                    return Some(PostTryFinallyTail {
                        f_nodes,
                        after_nodes: after,
                        guard_temp: Some(guard),
                        kept_phi_decls,
                        before_fin,
                        layout: crate::folds::PostTryFinallyLayout::GuardedIfTailDup {
                            take_then: positive,
                            fin_steps,
                            before_rethrow,
                            rethrow_normal_arm,
                        },
                    });
                }
            }
        }
    }
    // Layout B: `switch (guard) { case undefined: F; break; [default: {}] }` + `rethrow_if`.
    if let FTok::Node(SNode::Switch { disc, cases }) = &tail_toks[cur]
        && let Some(guard) = temp_name(disc)
        && (1..=2).contains(&cases.len())
        && let Some((case_idx, undef_case)) = cases
            .iter()
            .enumerate()
            .find(|(_, c)| c.tests.len() == 1 && matches!(&c.tests[0], Expr::Lit(Lit::Undefined)))
    {
        let other_ok = cases
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != case_idx)
            .all(|(_, c)| {
                c.tests.is_empty()
                    && c.body.iter().all(|n| match n {
                        SNode::Break { label: None } => true,
                        other => body_has_no_executable_stmts(std::slice::from_ref(other)),
                    })
            });
        if other_ok
            && let Some((after, rethrow_pre, rethrow_normal_arm)) =
                match_post_try_rethrow_toks(&tail_toks[cur + 1..], err_phi)
        {
            let mut f_body = undef_case.body.clone();
            let popped_trailing_break =
                if matches!(f_body.last(), Some(SNode::Break { label: None })) {
                    f_body.pop();
                    true
                } else {
                    false
                };
            if !arm_has_loop_break(&f_body) {
                let before_rethrow =
                    crate::folds::summarize_snode_tok_range(tail_nodes, cur + 1, rethrow_pre);
                return Some(PostTryFinallyTail {
                    f_nodes: f_body,
                    after_nodes: after,
                    guard_temp: Some(guard.to_string()),
                    kept_phi_decls,
                    before_fin,
                    layout: crate::folds::PostTryFinallyLayout::GuardedSwitch {
                        case_idx,
                        popped_trailing_break,
                        before_rethrow,
                        rethrow_normal_arm,
                    },
                });
            }
        }
    }
    // Layout C: unguarded `F` tokens directly followed by `rethrow_if`.
    for r_idx in (cur + 1)..tail_toks.len() {
        if matches!(&tail_toks[r_idx], FTok::Node(SNode::If { .. }))
            && let Some((after, _, rethrow_normal_arm)) =
                match_post_try_rethrow_toks(&tail_toks[r_idx..], err_phi)
        {
            let f_nodes = ft_regroup(tail_toks[cur..r_idx].to_vec());
            let fin_steps = crate::folds::summarize_snode_tok_range(tail_nodes, cur, r_idx - cur);
            return Some(PostTryFinallyTail {
                f_nodes,
                after_nodes: after,
                guard_temp: None,
                kept_phi_decls,
                before_fin,
                layout: crate::folds::PostTryFinallyLayout::Unguarded {
                    fin_steps,
                    rethrow_normal_arm,
                },
            });
        }
    }
    None
}

fn guard_is_always_undefined(nodes: &[SNode], try_idx: usize, guard: &str) -> bool {
    let mut saw_undef_init_before = false;
    let mut saw_non_undef_write = false;
    let check_slice = |slice: &[SNode], saw_init: &mut bool, bad: &mut bool| {
        let mut stack: Vec<&[SNode]> = vec![slice];
        while let Some(s) = stack.pop() {
            for n in s {
                match n {
                    SNode::Stmts(ls) => {
                        for l in ls {
                            match l {
                                Leaf::Raw(Stmt::Declare { name, value, .. }) if name == guard => {
                                    if matches!(value, Expr::Lit(Lit::Undefined)) {
                                        *saw_init = true;
                                    } else {
                                        *bad = true;
                                    }
                                }
                                Leaf::Decl { name, value, .. } if name == guard => match value {
                                    Some(Expr::Lit(Lit::Undefined)) => *saw_init = true,
                                    None => {}
                                    Some(_) => *bad = true,
                                },
                                Leaf::Raw(Stmt::PhiAssign { target, value, .. })
                                | Leaf::Assign { target, value }
                                    if target == guard =>
                                {
                                    if matches!(value, Expr::Lit(Lit::Undefined)) {
                                        *saw_init = true;
                                    } else {
                                        *bad = true;
                                    }
                                }
                                Leaf::Raw(Stmt::CatchBind { name }) if name == guard => {
                                    *bad = true;
                                }
                                Leaf::Destructure { keys, rest, .. } => {
                                    if rest == guard || keys.iter().any(|(_, t)| t == guard) {
                                        *bad = true;
                                    }
                                }
                                Leaf::ObjDestructure { keys, .. }
                                    if keys.iter().any(|(_, t)| t == guard) =>
                                {
                                    *bad = true;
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
                    SNode::Block(b)
                    | SNode::Labeled { body: b, .. }
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. } => stack.push(b),
                    SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                        if binding == guard {
                            *bad = true;
                        }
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
                            if c.binding.as_deref() == Some(guard) {
                                *bad = true;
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
    };
    check_slice(
        &nodes[..=try_idx],
        &mut saw_undef_init_before,
        &mut saw_non_undef_write,
    );
    let mut dummy_init = false;
    check_slice(
        &nodes[try_idx + 1..],
        &mut dummy_init,
        &mut saw_non_undef_write,
    );
    saw_undef_init_before && !saw_non_undef_write
}

fn strip_hole_assign_on_normal_exits(nodes: &mut Vec<SNode>, err_phi: &str) -> bool {
    let mut stack: Vec<&mut Vec<SNode>> = vec![nodes];
    while let Some(seq) = stack.pop() {
        if crate::folds::machines::async_fn::seq_ends_abruptly(seq) {
            continue;
        }
        let Some(last_idx) = seq.iter().rposition(|n| !is_non_marker_honest(n)) else {
            return false;
        };
        if matches!(&seq[last_idx], SNode::Stmts(_)) {
            let remove_empty_last = if let SNode::Stmts(ls) = &mut seq[last_idx] {
                let Some(li) = ls.iter().rposition(|l| {
                    !is_set_gen_state_leaf(l)
                        && !matches!(
                            l,
                            Leaf::Raw(Stmt::PhiAssign {
                                exceptional: true,
                                value,
                                ..
                            }) if crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
                        )
                }) else {
                    return false;
                };
                let ok = match &ls[li] {
                    Leaf::Raw(Stmt::PhiAssign {
                        target,
                        value: Expr::Lit(Lit::Hole),
                        exceptional: false,
                        ..
                    })
                    | Leaf::Assign {
                        target,
                        value: Expr::Lit(Lit::Hole),
                    } => target == err_phi,
                    _ => false,
                };
                if !ok {
                    return false;
                }
                ls.remove(li);
                ls.is_empty()
            } else {
                false
            };
            if remove_empty_last {
                seq.remove(last_idx);
            }
            continue;
        }
        match &mut seq[last_idx] {
            SNode::If {
                then, otherwise, ..
            } => {
                if !crate::folds::machines::async_fn::seq_ends_abruptly(otherwise) {
                    stack.push(otherwise);
                }
                if !crate::folds::machines::async_fn::seq_ends_abruptly(then) {
                    stack.push(then);
                }
            }
            SNode::Block(b) => stack.push(b),
            SNode::Labeled { label, body } => {
                if ys_label_has_break(body, label) {
                    return false;
                }
                stack.push(body);
            }
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    if !crate::folds::machines::async_fn::seq_ends_abruptly(fin) {
                        if nodes_use_name_anywhere(fin, err_phi)
                            || seq_writes_phi_target(fin, err_phi)
                        {
                            stack.push(fin);
                        } else {
                            for c in catches.iter_mut().rev() {
                                if !crate::folds::machines::async_fn::seq_ends_abruptly(&c.body) {
                                    stack.push(&mut c.body);
                                }
                            }
                            if !crate::folds::machines::async_fn::seq_ends_abruptly(body) {
                                stack.push(body);
                            }
                        }
                    }
                } else {
                    for c in catches.iter_mut().rev() {
                        if !crate::folds::machines::async_fn::seq_ends_abruptly(&c.body) {
                            stack.push(&mut c.body);
                        }
                    }
                    if !crate::folds::machines::async_fn::seq_ends_abruptly(body) {
                        stack.push(body);
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn ys_label_has_break(nodes: &[SNode], target: &str) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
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
                SNode::Block(b) | SNode::ForOf { body: b, .. } | SNode::ForIn { body: b, .. } => {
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

fn seq_writes_phi_target(nodes: &[SNode], target_name: &str) -> bool {
    let mut found = false;
    walk_leaves(nodes, &mut |l| match l {
        Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. }
            if target == target_name =>
        {
            found = true;
        }
        Leaf::Raw(Stmt::PhiDecl { name, .. } | Stmt::Declare { name, .. })
        | Leaf::Decl { name, .. }
            if name == target_name =>
        {
            found = true;
        }
        _ => {}
    });
    found
}

fn collect_assigned_names_deep(nodes: &[SNode]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    walk_leaves(nodes, &mut |l| match l {
        Leaf::Raw(Stmt::PhiAssign { target, .. }) | Leaf::Assign { target, .. } => {
            out.insert(target.clone());
        }
        Leaf::Raw(
            Stmt::LexStore { name, .. }
            | Stmt::GlobalStore { name, .. }
            | Stmt::Declare { name, .. }
            | Stmt::PhiDecl { name, .. }
            | Stmt::CatchBind { name },
        )
        | Leaf::Decl { name, .. } => {
            out.insert(name.clone());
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
    });
    out
}

fn ft_strip_exits_flat_deep(
    nodes: &mut Vec<SNode>,
    f_tok_len: usize,
    f_canon: &[SNode],
    ctx: FtCtx,
    labels: &[String],
    strips: &mut usize,
    mut removed_nodes: Option<&mut Vec<SNode>>,
) -> Result<(), ()> {
    let raw_toks = ft_flatten(nodes);
    let sig_indices: Vec<usize> = raw_toks
        .iter()
        .enumerate()
        .filter_map(|(idx, t)| (!is_ftok_noise(t)).then_some(idx))
        .collect();
    let mut remove_raw: BTreeSet<usize> = BTreeSet::new();
    let mut min_free_p = 0usize;
    for (p, &raw_j) in sig_indices.iter().enumerate() {
        let needs = match &raw_toks[raw_j] {
            FTok::Leaf(Leaf::Raw(Stmt::Return(_))) => true,
            FTok::Node(SNode::Break { label }) => match label {
                None => ctx.breakables == 0,
                Some(l) => !labels.contains(l),
            },
            FTok::Node(SNode::Continue { label }) => match label {
                None => ctx.loops == 0,
                Some(l) => !labels.contains(l),
            },
            _ => false,
        };
        if !needs {
            continue;
        }
        if p < f_tok_len || p - f_tok_len < min_free_p {
            return Err(());
        }
        let cand_toks: Vec<FTok> = (p - f_tok_len..p)
            .map(|q| raw_toks[sig_indices[q]].clone())
            .collect();
        let cand_nodes = ft_regroup(cand_toks);
        if canon_nodes_deep(&cand_nodes) != f_canon {
            return Err(());
        }
        if let FTok::Leaf(Leaf::Raw(Stmt::Return(Some(v)))) = &raw_toks[raw_j] {
            let assigned = collect_assigned_names_deep(&cand_nodes);
            if assigned.iter().any(|n| expr_uses_name(v, n)) {
                return Err(());
            }
        }
        let first_p = p - f_tok_len;
        let raw_start = sig_indices[first_p];
        let raw_end = sig_indices[p - 1];
        let prev_bound = if first_p > 0 {
            sig_indices[first_p - 1] + 1
        } else {
            0
        };
        let mut actual_start = raw_start;
        let mut back = raw_start;
        while back > prev_bound && is_ftok_noise(&raw_toks[back - 1]) {
            back -= 1;
            if matches!(
                &raw_toks[back],
                FTok::Node(n) if CoroFoldMeta::parse_ys_prov_marker(n).is_some()
            ) {
                actual_start = back;
            }
        }
        for r in actual_start..=raw_end {
            remove_raw.insert(r);
        }
        min_free_p = p + 1;
        *strips += 1;
    }
    if remove_raw.is_empty() {
        return Ok(());
    }
    let mut kept: Vec<FTok> = Vec::with_capacity(raw_toks.len() - remove_raw.len());
    let mut stripped_toks: Vec<FTok> = if removed_nodes.is_some() {
        Vec::with_capacity(remove_raw.len())
    } else {
        Vec::new()
    };
    for (idx, t) in raw_toks.into_iter().enumerate() {
        if remove_raw.contains(&idx) {
            if removed_nodes.is_some() {
                stripped_toks.push(t);
            }
        } else {
            kept.push(t);
        }
    }
    if let Some(out) = removed_nodes.as_mut() {
        out.extend(ft_regroup(stripped_toks));
    }
    *nodes = ft_regroup(kept);
    Ok(())
}

pub(in crate::folds) fn ft_strip_exits_deep_collecting(
    nodes: &mut Vec<SNode>,
    f_tok_len: usize,
    f_canon: &[SNode],
    ctx: FtCtx,
    labels: &mut Vec<String>,
    strips: &mut usize,
    mut removed_nodes: Option<&mut Vec<SNode>>,
) -> Result<(), ()> {
    struct Frame {
        seq: Vec<SNode>,
        idx: usize,
        next_slot: usize,
        has_detached_child: bool,
        ctx: FtCtx,
        pop_label: bool,
    }
    let mut stack = vec![Frame {
        seq: std::mem::take(nodes),
        idx: 0,
        next_slot: 0,
        has_detached_child: false,
        ctx,
        pop_label: false,
    }];
    let mut completed_child: Option<Vec<SNode>> = None;
    while let Some(top) = stack.last_mut() {
        if let Some(child_seq) = completed_child.take() {
            put_ft_child(&mut top.seq[top.idx], top.next_slot - 1, child_seq);
            top.has_detached_child = false;
        }
        if top.idx < top.seq.len() {
            let slot = top.next_slot;
            if let Some((child_seq, child_ctx, push_lbl)) =
                take_ft_child(&mut top.seq[top.idx], slot, top.ctx)
            {
                top.next_slot = slot + 1;
                top.has_detached_child = true;
                let pop_label = push_lbl.is_some();
                if let Some(l) = push_lbl {
                    labels.push(l);
                }
                stack.push(Frame {
                    seq: child_seq,
                    idx: 0,
                    next_slot: 0,
                    has_detached_child: false,
                    ctx: child_ctx,
                    pop_label,
                });
            } else {
                top.idx += 1;
                top.next_slot = 0;
            }
            continue;
        }
        let res = ft_strip_exits_flat_deep(
            &mut top.seq,
            f_tok_len,
            f_canon,
            top.ctx,
            labels,
            strips,
            removed_nodes.as_deref_mut(),
        );
        if res.is_err() {
            while stack.len() > 1 {
                let Some(child_frame) = stack.pop() else {
                    break;
                };
                if child_frame.pop_label {
                    labels.pop();
                }
                if let Some(parent) = stack.last_mut()
                    && parent.has_detached_child
                {
                    put_ft_child(
                        &mut parent.seq[parent.idx],
                        parent.next_slot - 1,
                        child_frame.seq,
                    );
                    parent.has_detached_child = false;
                }
            }
            if let Some(root) = stack.pop() {
                *nodes = root.seq;
            }
            return Err(());
        }
        let Some(done) = stack.pop() else {
            break;
        };
        if done.pop_label {
            labels.pop();
        }
        if stack.is_empty() {
            *nodes = done.seq;
            return Ok(());
        }
        completed_child = Some(done.seq);
    }
    Ok(())
}

fn post_try_fold_at_with_ctx(
    nodes: &[SNode],
    i: usize,
    ctx: FinallyEscapeCtx<'_>,
    try_prov: Option<&mut crate::folds::TryProvArena>,
) -> Option<(Vec<SNode>, Option<String>)> {
    let SNode::Try {
        body,
        catches,
        note: outer_note,
        finally: None,
    } = &nodes[i]
    else {
        return None;
    };
    if catches.len() != 1 || i + 1 >= nodes.len() {
        return None;
    }
    let (err_phi, _) = extract_err_phi_catch(&catches[0])?;
    let tail_nodes = &nodes[i + 1..];
    let tail_toks = ft_flatten(tail_nodes);
    let PostTryFinallyTail {
        mut f_nodes,
        after_nodes,
        guard_temp,
        kept_phi_decls,
        before_fin,
        layout,
    } = extract_post_try_finally_tail(tail_nodes, &tail_toks, &err_phi)?;
    if let Some(guard) = guard_temp.as_deref()
        && !guard_is_always_undefined(nodes, i, guard)
    {
        return None;
    }
    let f_clean_toks = ft_flatten_clean(&f_nodes);
    if f_clean_toks.is_empty() {
        return None;
    }
    let f_canon = canon_nodes_deep(&f_nodes);
    if f_canon.is_empty()
        || nodes_use_name_anywhere(&f_nodes, &err_phi)
        || seq_writes_phi_target(&f_nodes, &err_phi)
    {
        return None;
    }

    let mut stripped_body = body.clone();
    if !strip_hole_assign_on_normal_exits(&mut stripped_body, &err_phi) {
        return None;
    }
    // Also strip any dead pure `exceptional: true` phi assigns targeting `err_phi`.
    walk_stmts_runs_mut(&mut stripped_body, |run| {
        run.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value,
                    exceptional: true,
                    ..
                }) if target == &err_phi
                    && crate::folds::machines::yield_star::ys_is_pure_exc_value(value)
            )
        });
    });

    let mut labels: Vec<String> = Vec::new();
    let mut strips = 0usize;
    let mut stripped_exit_nodes: Vec<SNode> = Vec::new();
    ft_strip_exits_deep_collecting(
        &mut stripped_body,
        f_clean_toks.len(),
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
    let hbc_folded = ctx
        .coro_meta
        .filter(|m| m.hbc_legacy_gen_folded)
        .map(|m| &m.hbc_folded_yield_resumes);
    if try_body_blocks_finally_synthesis(&stripped_body, &f_nodes, hbc_folded, ctx.coro_meta, true)
    {
        return None;
    }

    // Verify `err_phi` has 0 remaining reads or writes in `stripped_body`,
    // `f_nodes`, and `after_nodes`, and that every block-scoped declaration
    // moved into `finally` (or stripped from early exits) has 0 references
    // outside `finally` (#147).
    if nodes_use_name_anywhere(&stripped_body, &err_phi)
        || seq_writes_phi_target(&stripped_body, &err_phi)
        || nodes_use_name_anywhere(&after_nodes, &err_phi)
        || seq_writes_phi_target(&after_nodes, &err_phi)
    {
        return None;
    }
    let mut f_decls = BTreeSet::new();
    collect_block_scoped_decls_in_nodes(&f_nodes, &mut f_decls);
    let mut exit_only_decls = BTreeSet::new();
    collect_block_scoped_decls_in_nodes(&stripped_exit_nodes, &mut exit_only_decls);
    let mut stripped_block_decls = f_decls.clone();
    stripped_block_decls.extend(exit_only_decls.iter().cloned());
    exit_only_decls.retain(|d| !f_decls.contains(d));
    if !stripped_block_decls.is_empty() {
        if nodes_reference_any_in_set(&after_nodes, &stripped_block_decls)
            || nodes_reference_any_in_set(&nodes[..i], &stripped_block_decls)
            || nodes_reference_any_in_set(&stripped_body, &stripped_block_decls)
            || nodes_reference_any_in_set(&f_nodes, &exit_only_decls)
            || ctx.has_reference_outside_seq(&stripped_block_decls)
        {
            return None;
        }
        if let Some(esc) = ctx.escaped {
            let mut internal_esc = crate::emit::escaped_temps(&f_nodes);
            internal_esc.extend(crate::emit::escaped_temps(&stripped_exit_nodes));
            if stripped_block_decls
                .iter()
                .any(|d| esc.contains(d) && !internal_esc.contains(d))
            {
                return None;
            }
        }
    }

    // Unwrap a sole inner `try/catch` (ignoring leading/surrounding diagnostic
    // `Honest` notes) into `try { A } catch { B } finally { F }`.
    let sig_positions: Vec<usize> = stripped_body
        .iter()
        .enumerate()
        .filter_map(|(idx, n)| (!is_non_marker_honest(n)).then_some(idx))
        .collect();
    let outer_hid = crate::folds::extract_prov_try_handle(outer_note);
    if try_prov.is_some()
        && outer_hid.is_some()
        && matches!(
            &layout,
            crate::folds::PostTryFinallyLayout::GuardedIfTailDup { .. }
                | crate::folds::PostTryFinallyLayout::Unguarded { .. }
        )
    {
        crate::folds::strip_top_level_prov_handles(&mut f_nodes);
    }
    let (mut folded_try, inner_hid) = if let [sole_pos] = sig_positions.as_slice()
        && matches!(
            &stripped_body[*sole_pos],
            SNode::Try {
                finally: None,
                catches: ic,
                ..
            } if !ic.is_empty()
        ) {
        let mut prefix_honest: Vec<SNode> = stripped_body.drain(..*sole_pos).collect();
        let mut inner_node = stripped_body.remove(0);
        let SNode::Try {
            body,
            catches,
            note,
            finally: None,
        } = &mut inner_node
        else {
            return None;
        };
        let mut inner_body = std::mem::take(body);
        let inner_catches = std::mem::take(catches);
        let inner_note = note.take();
        let ih = crate::folds::extract_prov_try_handle(&inner_note);
        prefix_honest.append(&mut inner_body);
        prefix_honest.append(&mut stripped_body);
        (
            SNode::Try {
                body: prefix_honest,
                catches: inner_catches,
                note: crate::folds::strip_prov_try_handle_prefix(&inner_note),
                finally: Some(f_nodes),
            },
            ih,
        )
    } else {
        (
            SNode::Try {
                body: stripped_body,
                catches: Vec::new(),
                note: None,
                finally: Some(f_nodes),
            },
            None,
        )
    };
    if let (Some(arena), Some(outer)) = (try_prov, outer_hid) {
        let hid = arena.push(crate::folds::TryProvOp::PostTryFinally {
            outer,
            inner: inner_hid,
            before_fin,
            layout,
        });
        if let SNode::Try { note: fnote, .. } = &mut folded_try {
            crate::folds::set_prov_try_handle_on_note(fnote, hid);
        }
    }

    let mut out = Vec::new();
    let mut all_kept_phi_decls = kept_phi_decls;
    let mut kept_names: BTreeSet<String> = all_kept_phi_decls
        .iter()
        .filter_map(|l| match l {
            Leaf::Raw(Stmt::PhiDecl { name, .. }) => Some(name.clone()),
            _ => None,
        })
        .collect();
    for l in extract_phi_decls_from_catches(catches) {
        if let Leaf::Raw(Stmt::PhiDecl { ref name, .. }) = l
            && name != &err_phi
            && kept_names.insert(name.clone())
        {
            all_kept_phi_decls.push(l);
        }
    }
    if !all_kept_phi_decls.is_empty() {
        out.push(SNode::Stmts(all_kept_phi_decls));
    }
    out.push(SNode::Honest(format!(
        "finally recovered from post-try de-absorbed finally idiom ({strips} inlined early-exit copy/copies folded)"
    )));
    out.push(folded_try);
    out.extend(after_nodes);
    Some((out, guard_temp))
}

fn sweep_unused_undefined_guards(nodes: &mut [SNode], candidates: &BTreeSet<String>) {
    for guard in candidates {
        if nodes_use_name_anywhere(nodes, guard) {
            continue;
        }
        walk_stmts_runs_mut(nodes, |run| {
            run.retain(|l| match l {
                Leaf::Raw(Stmt::Declare {
                    name,
                    value: Expr::Lit(Lit::Undefined),
                    ..
                }) if name == guard => false,
                Leaf::Decl {
                    name,
                    value: Some(Expr::Lit(Lit::Undefined)) | None,
                    ..
                } if name == guard => false,
                Leaf::Raw(Stmt::PhiDecl { name, .. }) if name == guard => false,
                Leaf::Raw(Stmt::PhiAssign {
                    target,
                    value: Expr::Lit(Lit::Undefined),
                    ..
                })
                | Leaf::Assign {
                    target,
                    value: Expr::Lit(Lit::Undefined),
                } if target == guard => false,
                _ => true,
            });
        });
    }
}

/// Check whether `cleanup` is purely an `IteratorClose(it)` sequence on one of
/// the enclosing `ForOf` iterator temp names in `enclosing_iters` (#147).
#[cfg(test)]
pub(in crate::folds) fn cleanup_is_for_of_iterator_close(
    cleanup: &[SNode],
    enclosing_iters: &BTreeSet<String>,
) -> bool {
    cleanup_is_for_of_iterator_close_with_done_flags(
        cleanup,
        enclosing_iters,
        &LoopDoneFlags::default(),
    )
}

#[cfg(test)]
pub(in crate::folds) fn cleanup_is_for_of_iterator_close_with_flags(
    cleanup: &[SNode],
    enclosing_iters: &BTreeSet<String>,
    known_false_flags: &BTreeSet<String>,
) -> bool {
    let flags = LoopDoneFlags {
        exact_false: known_false_flags.clone(),
        falsy: BTreeSet::new(),
    };
    cleanup_is_for_of_iterator_close_with_done_flags(cleanup, enclosing_iters, &flags)
}

#[cfg(test)]
pub(in crate::folds) fn cleanup_is_for_of_iterator_close_with_done_flags(
    cleanup: &[SNode],
    enclosing_iters: &BTreeSet<String>,
    done_flags: &LoopDoneFlags,
) -> bool {
    cleanup_is_for_of_iterator_close_with_options(cleanup, enclosing_iters, done_flags, false)
}

pub(in crate::folds) fn cleanup_is_for_of_iterator_close_with_options(
    cleanup: &[SNode],
    enclosing_iters: &BTreeSet<String>,
    done_flags: &LoopDoneFlags,
    allow_await: bool,
) -> bool {
    if enclosing_iters.is_empty() {
        return false;
    }
    let mut closed_iters: BTreeSet<String> = BTreeSet::new();
    let mut foreign_return_target = false;
    let mut internal_catch_bindings: BTreeSet<String> = BTreeSet::new();
    let mut local_declared_names: BTreeSet<String> = BTreeSet::new();
    let mut write_exprs_by_name: BTreeMap<String, Vec<&Expr>> = BTreeMap::new();
    let mut raw_copy_pairs: Vec<(String, &Expr)> = Vec::new();
    let mut ret_writes: BTreeMap<String, crate::folds::loops::RetVarWrites> = BTreeMap::new();
    let mut disallowed_overwrites: BTreeSet<String> = BTreeSet::new();
    let mut non_catch_overwrites: BTreeSet<String> = BTreeSet::new();

    let mut scan_return_targets = |root: &Expr| {
        let mut estack = vec![root];
        while let Some(e) = estack.pop() {
            let recv_opt = match e {
                Expr::PropName { object, name, .. } if name == "return" => Some(object.as_ref()),
                Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } if matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return") => {
                    Some(object.as_ref())
                }
                Expr::Iter {
                    op: IterOp::Return,
                    obj,
                    ..
                } => Some(obj.as_ref()),
                _ => None,
            };
            if let Some(recv) = recv_opt {
                if let Some(it) = temp_name(recv)
                    && enclosing_iters.contains(it)
                {
                    closed_iters.insert(it.to_string());
                } else {
                    foreign_return_target = true;
                }
            }
            for c in expr_children(e) {
                estack.push(c);
            }
        }
    };

    // Pass 1: single AST pass collecting internal catch bindings, local declarations,
    // write RHS sets, copy edges, and `.return` method / iterator targets (#147).
    let mut stack: Vec<&[SNode]> = vec![cleanup];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        for e in leaf_exprs(l) {
                            scan_return_targets(e);
                        }
                        match l {
                            Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                                local_declared_names.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::CatchBind { name }) => {
                                internal_catch_bindings.insert(name.clone());
                                local_declared_names.insert(name.clone());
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
                    scan_return_targets(cond);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::While { cond, body: b, .. } => {
                    if let Some(c) = cond {
                        scan_return_targets(c);
                    }
                    stack.push(b);
                }
                SNode::DoWhile { body: b, cond, .. } => {
                    scan_return_targets(cond);
                    stack.push(b);
                }
                SNode::ForOf {
                    binding,
                    iter: hdr_e,
                    body: b,
                    ..
                }
                | SNode::ForIn {
                    binding,
                    obj: hdr_e,
                    body: b,
                } => {
                    scan_return_targets(hdr_e);
                    local_declared_names.insert(binding.clone());
                    disallowed_overwrites.insert(binding.clone());
                    non_catch_overwrites.insert(binding.clone());
                    ret_writes
                        .entry(binding.clone())
                        .or_default()
                        .record_disallowed_overwrite();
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
                        if let Some(b) = c.binding.as_deref() {
                            internal_catch_bindings.insert(b.to_string());
                            local_declared_names.insert(b.to_string());
                            disallowed_overwrites.insert(b.to_string());
                            ret_writes
                                .entry(b.to_string())
                                .or_default()
                                .record_disallowed_overwrite();
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    scan_return_targets(disc);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            scan_return_targets(t);
                        }
                        stack.push(&c.body);
                    }
                }
                _ => {}
            }
        }
    }
    if foreign_return_target || closed_iters.len() != 1 {
        return false;
    }
    let Some(target_it) = closed_iters.iter().next() else {
        return false;
    };

    // Transitive copy aliases of internal catch bindings and `.return` method temps in memory.
    let all_catch_param_names: BTreeSet<String> = internal_catch_bindings
        .iter()
        .filter(|cb| !cb.is_empty() && !non_catch_overwrites.contains(*cb))
        .cloned()
        .collect();
    let mut copy_edges: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (dst, val) in &raw_copy_pairs {
        if !non_catch_overwrites.contains(dst)
            && let Some(src) =
                crate::folds::loops::temp_or_catch_param_name(val, &all_catch_param_names)
        {
            copy_edges
                .entry(src.to_string())
                .or_default()
                .push(dst.clone());
        }
    }
    crate::folds::loops::close_copy_set_in_memory(&copy_edges, &mut internal_catch_bindings);
    let return_fn_temps = crate::folds::loops::compute_return_fn_temps(&ret_writes, &closed_iters);

    let classify_return_call = |e: &Expr| -> crate::folds::loops::CloseCallKind {
        match e {
            Expr::Iter {
                op: IterOp::Return,
                obj,
                ..
            } if temp_name(obj) == Some(target_it.as_str()) => {
                crate::folds::loops::CloseCallKind::VmIterReturnOp
            }
            Expr::Call {
                callee,
                this,
                args,
                kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            } => {
                let is_ret = match (callee.as_ref(), this.as_deref()) {
                    (Expr::PropName { object, name, .. }, this_opt) if name == "return" => {
                        temp_name(object) == Some(target_it.as_str())
                            && this_opt.is_none_or(|t| temp_name(t) == Some(target_it.as_str()))
                            && args.is_empty()
                    }
                    (
                        Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key },
                        this_opt,
                    ) if matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return") => {
                        temp_name(object) == Some(target_it.as_str())
                            && this_opt.is_none_or(|t| temp_name(t) == Some(target_it.as_str()))
                            && args.is_empty()
                    }
                    (Expr::Temp { name, .. }, Some(this_e)) => {
                        return_fn_temps.contains(name)
                            && temp_name(this_e) == Some(target_it.as_str())
                            && args.is_empty()
                    }
                    _ => false,
                };
                if is_ret {
                    crate::folds::loops::CloseCallKind::ExplicitCall
                } else {
                    crate::folds::loops::CloseCallKind::None
                }
            }
            _ => crate::folds::loops::CloseCallKind::None,
        }
    };

    // Unshadowed `Expr::Ident("undefined")` denotes the immutable global `undefined` (#147).
    let is_unshadowed_undef_ident = |e: &Expr| -> bool {
        matches!(e, Expr::Ident(id) if id == "undefined" && !local_declared_names.contains("undefined"))
    };

    // Nullish literal temps & `.return()` result temps via `O((V + E) log V)` worklists (#147).
    let (nullish_temps, return_res_temps) =
        crate::folds::loops::compute_nullish_and_return_res_temps(
            &write_exprs_by_name,
            &disallowed_overwrites,
            &local_declared_names,
            allow_await,
            &classify_return_call,
        );

    let is_nullish_side = |e: &Expr| -> bool {
        crate::expr::is_nullish_lit(e)
            || is_unshadowed_undef_ident(e)
            || temp_name(e).is_some_and(|nm| nullish_temps.contains(nm))
    };
    let type_error_temps =
        crate::folds::loops::compute_type_error_temps(cleanup, &local_declared_names);

    // Pass 2: verify every statement and expression inside `cleanup` is pure
    // `IteratorClose(target_it)` machinery with exact protocol cardinality.
    #[derive(Clone, Copy, Default)]
    struct CloseCounts {
        load_count: usize,
        call_count: usize,
        iter_op_return_count: usize,
        await_count: usize,
    }
    let call_expr_ok = |root: &Expr, cnt: &mut CloseCounts, allow_top_return_call: bool| -> bool {
        let mut estack: Vec<(&Expr, bool, bool)> = vec![(root, allow_top_return_call, false)];
        while let Some((e, at_top_call_pos, in_short_circuit)) = estack.pop() {
            match e {
                Expr::Lit(_) | Expr::Temp { .. } | Expr::GlobalThis => {}
                Expr::Ident(id) => {
                    let allowed = matches!(id.as_str(), "undefined" | "Boolean" | "TypeError")
                        || id == target_it.as_str()
                        || local_declared_names.contains(id)
                        || internal_catch_bindings.contains(id);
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
                } => estack.push((operand, false, in_short_circuit)),
                Expr::Compare {
                    op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                    left,
                    right,
                } => {
                    estack.push((right, false, in_short_circuit));
                    estack.push((left, false, in_short_circuit));
                }
                Expr::Compare {
                    op: CmpOp::Eq | CmpOp::NotEq,
                    left,
                    right,
                } => {
                    if !is_nullish_side(left) && !is_nullish_side(right) {
                        return false;
                    }
                    estack.push((right, false, in_short_circuit));
                    estack.push((left, false, in_short_circuit));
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
                Expr::Await { value, .. } => {
                    if !allow_await || !at_top_call_pos || in_short_circuit {
                        return false;
                    }
                    let is_ret_call =
                        classify_return_call(value) != crate::folds::loops::CloseCallKind::None;
                    let is_ret_res =
                        pure_temp_name(value).is_some_and(|nm| return_res_temps.contains(nm));
                    if !is_ret_call && !is_ret_res {
                        return false;
                    }
                    cnt.await_count += 1;
                    estack.push((value, is_ret_call, false));
                }
                Expr::PropName { object, name, .. } => {
                    if name == "return" && temp_name(object) == Some(target_it.as_str()) {
                        if in_short_circuit {
                            return false;
                        }
                        cnt.load_count += 1;
                        estack.push((object, false, false));
                    } else if name == "prototype"
                        && (matches!(object.as_ref(), Expr::Ident(id) if id == "TypeError")
                            || matches!(
                                object.as_ref(),
                                Expr::PropName { object: g, name: gn, .. }
                                    if matches!(g.as_ref(), Expr::GlobalThis) && gn == "TypeError"
                            ))
                    {
                        estack.push((object, false, in_short_circuit));
                    } else if matches!(object.as_ref(), Expr::GlobalThis)
                        && matches!(name.as_str(), "Boolean" | "TypeError")
                    {
                    } else {
                        return false;
                    }
                }
                Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
                    let is_ret = matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == "return")
                        && temp_name(object) == Some(target_it.as_str());
                    if !is_ret || in_short_circuit {
                        return false;
                    }
                    cnt.load_count += 1;
                    estack.push((object, false, false));
                }
                Expr::Iter {
                    op: IterOp::Return,
                    obj,
                    ..
                } => {
                    if !at_top_call_pos
                        || in_short_circuit
                        || temp_name(obj) != Some(target_it.as_str())
                    {
                        return false;
                    }
                    cnt.iter_op_return_count += 1;
                    cnt.call_count += 1;
                    estack.push((obj, false, false));
                }
                Expr::Call {
                    callee,
                    this,
                    args,
                    kind,
                } => {
                    if !in_short_circuit
                        && crate::folds::loops::is_pure_type_error_call(
                            e,
                            &local_declared_names,
                            &type_error_temps.ctor_temps,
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
                        estack.push((&args[0], false, in_short_circuit));
                        continue;
                    }
                    if !at_top_call_pos || in_short_circuit {
                        return false;
                    }
                    match (callee.as_ref(), this.as_deref()) {
                        (Expr::PropName { object, name, .. }, this_opt) if name == "return" => {
                            let ok = temp_name(object) == Some(target_it.as_str())
                                && this_opt
                                    .is_none_or(|t| temp_name(t) == Some(target_it.as_str()))
                                && args.is_empty();
                            if !ok {
                                return false;
                            }
                            cnt.call_count += 1;
                            if let Some(t) = this_opt {
                                estack.push((t, false, false));
                            }
                            estack.push((callee, false, false));
                        }
                        (
                            Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key },
                            this_opt,
                        ) if matches!(
                            key.as_ref(),
                            Expr::Lit(Lit::String(s)) if s == "return"
                        ) =>
                        {
                            let ok = temp_name(object) == Some(target_it.as_str())
                                && this_opt
                                    .is_none_or(|t| temp_name(t) == Some(target_it.as_str()))
                                && args.is_empty();
                            if !ok {
                                return false;
                            }
                            cnt.call_count += 1;
                            if let Some(t) = this_opt {
                                estack.push((t, false, false));
                            }
                            estack.push((callee, false, false));
                        }
                        (Expr::Temp { name, .. }, Some(this_e)) => {
                            let ok = return_fn_temps.contains(name)
                                && temp_name(this_e) == Some(target_it.as_str())
                                && args.is_empty();
                            if !ok {
                                return false;
                            }
                            cnt.call_count += 1;
                            estack.push((this_e, false, false));
                            estack.push((callee, false, false));
                        }
                        _ => return false,
                    }
                }
                _ => return false,
            }
        }
        true
    };

    // Region 0 is the normal-flow `IteratorClose(target_it)` path (`call_count == 1`);
    // each nested `CatchClause` handler gets its own region (`call_count <= 1`, e.g.
    // `es2abc` enclosing `ForOf` exception-rethrow `IteratorClose` handler).
    let rethrow_index = crate::folds::loops::RethrowRegionIndex::build(cleanup, None);
    let empty_root_params = BTreeSet::new();
    let region_rethrow_sets = rethrow_index.resolve_all_structural(&[], &empty_root_params);
    let mut region_counts = vec![CloseCounts::default(); region_rethrow_sets.len()];
    let mut stack: Vec<(&[SNode], usize)> = vec![(cleanup, 0)];
    while let Some((slice, reg_id)) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        match l {
                            Leaf::Raw(
                                Stmt::PhiDecl { .. }
                                | Stmt::CatchBind { .. }
                                | Stmt::Unreachable
                                | Stmt::Elided { .. },
                            ) => {}
                            Leaf::Raw(Stmt::Declare { value, .. })
                            | Leaf::Raw(Stmt::Expr(value)) => {
                                if !call_expr_ok(value, &mut region_counts[reg_id], true) {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::PhiAssign {
                                value, exceptional, ..
                            }) => {
                                if (*exceptional
                                    && !crate::folds::machines::yield_star::ys_is_pure_exc_value(
                                        value,
                                    ))
                                    || !call_expr_ok(
                                        value,
                                        &mut region_counts[reg_id],
                                        !*exceptional,
                                    )
                                {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::ThrowIfNotObject { value, .. }) => {
                                let valid_res = pure_temp_name(value) == Some(target_it.as_str())
                                    || pure_temp_name(value)
                                        .is_some_and(|nm| return_res_temps.contains(nm));
                                if !valid_res
                                    || !call_expr_ok(value, &mut region_counts[reg_id], false)
                                {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::Throw(e)) => {
                                let valid_throw = if reg_id == 0 {
                                    crate::folds::loops::temp_or_catch_param_name(
                                        e,
                                        &all_catch_param_names,
                                    )
                                    .is_some_and(|nm| internal_catch_bindings.contains(nm))
                                        || crate::folds::loops::is_pure_type_error_throw_expr(
                                            e,
                                            &local_declared_names,
                                            &type_error_temps,
                                        )
                                } else {
                                    let (reg_aliases, reg_params) = &region_rethrow_sets[reg_id];
                                    crate::folds::loops::temp_or_catch_param_name(e, reg_params)
                                        .is_some_and(|nm| reg_aliases.contains(nm))
                                };
                                if !valid_throw
                                    || !call_expr_ok(e, &mut region_counts[reg_id], false)
                                {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if !call_expr_ok(cond, &mut region_counts[reg_id], false) {
                        return false;
                    }
                    stack.push((otherwise, reg_id));
                    stack.push((then, reg_id));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push((b, reg_id)),
                SNode::Switch { disc, cases } => {
                    if !call_expr_ok(disc, &mut region_counts[reg_id], false) {
                        return false;
                    }
                    for c in cases.iter().rev() {
                        if c.tests
                            .iter()
                            .any(|t| !call_expr_ok(t, &mut region_counts[reg_id], false))
                        {
                            return false;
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
                    if finally.is_some() {
                        return false;
                    }
                    for c in catches.iter().rev() {
                        let Some(catch_reg) = rethrow_index.catch_reg_id(c) else {
                            return false;
                        };
                        stack.push((&c.body, catch_reg));
                    }
                    stack.push((body, reg_id));
                }
                SNode::Break { .. } | SNode::Honest(_) => {}
                _ => return false,
            }
        }
    }
    let main = &region_counts[0];
    let main_await_ok = if allow_await {
        main.await_count <= main.call_count
    } else {
        main.await_count == 0
    };
    let main_ok = main.call_count == 1
        && main_await_ok
        && ((main.iter_op_return_count == 1 && main.load_count == 0)
            || (main.iter_op_return_count == 0 && main.load_count == 1));
    let catches_ok = region_counts[1..].iter().all(|c| {
        let c_await_ok = if allow_await {
            c.await_count <= c.call_count
        } else {
            c.await_count == 0
        };
        c_await_ok
            && c.call_count <= 1
            && c.load_count <= 1
            && c.iter_op_return_count <= 1
            && (c.load_count + c.iter_op_return_count == c.call_count)
    });
    main_ok
        && catches_ok
        && crate::folds::loops::verify_iterator_close_flow(
            cleanup,
            &crate::folds::loops::IteratorCloseFlowEnv {
                allowed_iters: &closed_iters,
                return_fn_temps: &return_fn_temps,
                return_res_temps: &return_res_temps,
                nullish_temps: &nullish_temps,
                inner_err_phis: &internal_catch_bindings,
                catch_param_names: &all_catch_param_names,
                done_flags,
                allow_await,
                classify_return_call: &classify_return_call,
                mode: crate::folds::loops::CloseCompletionMode::NormalFallthrough,
            },
        )
}

fn expr_return_load_target(e: &Expr) -> Option<&str> {
    crate::folds::loops::expr_direct_return_load_target(e)
}

fn expr_contains_yield_star(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if matches!(e, Expr::YieldStar { .. }) {
            return true;
        }
        for c in expr_children(e) {
            stack.push(c);
        }
    }
    false
}

struct YsSynthNameAlloc {
    used_names: BTreeSet<String>,
    ret_flag_by_cid: BTreeMap<u32, String>,
    next_ret_idx: u32,
    next_arm_idx: u32,
    next_err_idx: u32,
    next_val_idx: u32,
}

impl YsSynthNameAlloc {
    fn new(used_names: BTreeSet<String>) -> Self {
        Self {
            used_names,
            ret_flag_by_cid: BTreeMap::new(),
            next_ret_idx: 0,
            next_arm_idx: 0,
            next_err_idx: 0,
            next_val_idx: 0,
        }
    }

    fn mint_with_prefix(
        used_names: &mut BTreeSet<String>,
        prefix: &str,
        cursor: &mut u32,
    ) -> String {
        loop {
            let idx = *cursor;
            *cursor = cursor.saturating_add(1);
            let cand = format!("{prefix}{idx}");
            if used_names.insert(cand.clone()) {
                return cand;
            }
        }
    }

    fn ret_flag_for(&mut self, cid: u32) -> String {
        if let Some(existing) = self.ret_flag_by_cid.get(&cid) {
            return existing.clone();
        }
        let minted =
            Self::mint_with_prefix(&mut self.used_names, "__ys_ret$", &mut self.next_ret_idx);
        self.ret_flag_by_cid.insert(cid, minted.clone());
        minted
    }

    fn fresh_arm_flag(&mut self) -> String {
        Self::mint_with_prefix(&mut self.used_names, "__ys_arm$", &mut self.next_arm_idx)
    }

    fn fresh_err_binding(&mut self) -> String {
        Self::mint_with_prefix(&mut self.used_names, "__ys_err$", &mut self.next_err_idx)
    }

    fn fresh_val_temp(&mut self) -> String {
        Self::mint_with_prefix(&mut self.used_names, "__ys_val$", &mut self.next_val_idx)
    }
}

fn collect_all_names_in_nodes_into(nodes: &[SNode], out: &mut BTreeSet<String>) {
    let collect_expr_all = |root: &Expr, acc: &mut BTreeSet<String>| {
        let mut estack: Vec<&Expr> = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Temp { name, .. } | Expr::Ident(name) => {
                    acc.insert(name.clone());
                }
                Expr::SelfFunction(name) if !name.is_empty() => {
                    acc.insert(name.clone());
                }
                Expr::GlobalThis => {
                    acc.insert("globalThis".to_string());
                }
                Expr::Closure { name, captures, .. } => {
                    if !name.is_empty() {
                        acc.insert(name.clone());
                    }
                    for (cap_nm, _) in captures {
                        acc.insert(cap_nm.clone());
                    }
                }
                Expr::Class { name, .. } if !name.is_empty() => {
                    acc.insert(name.clone());
                }
                _ => {}
            }
            for ch in expr_children(cur) {
                estack.push(ch);
            }
        }
    };

    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(ls) => {
                    for l in ls {
                        collect_leaf_declared_names(l, out);
                        match l {
                            Leaf::Raw(
                                Stmt::PhiAssign { target, .. }
                                | Stmt::LexStore { name: target, .. }
                                | Stmt::GlobalStore { name: target, .. }
                                | Stmt::ModuleStore { name: target, .. },
                            )
                            | Leaf::Assign { target, .. } => {
                                out.insert(target.clone());
                            }
                            _ => {}
                        }
                        for e in leaf_exprs(l) {
                            collect_expr_all(e, out);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_expr_all(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { label, cond, body } => {
                    if let Some(lbl) = label {
                        out.insert(lbl.clone());
                    }
                    if let Some(c) = cond {
                        collect_expr_all(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { label, body, cond } => {
                    if let Some(lbl) = label {
                        out.insert(lbl.clone());
                    }
                    collect_expr_all(cond, out);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    out.insert(binding.clone());
                    collect_expr_all(iter, out);
                    stack.push(body);
                }
                SNode::ForIn { binding, obj, body } => {
                    out.insert(binding.clone());
                    collect_expr_all(obj, out);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr_all(disc, out);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_expr_all(t, out);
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
                            out.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Labeled { label, body } => {
                    out.insert(label.clone());
                    stack.push(body);
                }
                SNode::Block(b) => stack.push(b),
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn split_ys_leaf_for_try(
    ys_leaf: Leaf,
    name_alloc: &mut YsSynthNameAlloc,
    pre_leaves: &mut Vec<Leaf>,
) -> (Leaf, Option<Leaf>) {
    match ys_leaf {
        Leaf::Raw(Stmt::Declare { name, value, .. }) => {
            pre_leaves.push(Leaf::Decl {
                mutable: true,
                name: name.clone(),
                value: None,
            });
            (
                Leaf::Assign {
                    target: name,
                    value,
                },
                None,
            )
        }
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => {
            pre_leaves.push(Leaf::Decl {
                mutable: true,
                name: name.clone(),
                value: None,
            });
            (
                Leaf::Assign {
                    target: name,
                    value,
                },
                None,
            )
        }
        Leaf::Raw(Stmt::Return(Some(value))) => {
            // Clear `__ys_ret$<k>` / `__ys_arm$<k>` BEFORE returning on
            // normal delegation completion so `.return()` cleanup only runs when
            // `yield*` exits abruptly via external generator `.return()` (#147).
            let val_name = name_alloc.fresh_val_temp();
            pre_leaves.push(Leaf::Decl {
                mutable: true,
                name: val_name.clone(),
                value: None,
            });
            (
                Leaf::Assign {
                    target: val_name.clone(),
                    value,
                },
                Some(Leaf::Raw(Stmt::Return(Some(Expr::Ident(val_name))))),
            )
        }
        other => (other, None),
    }
}

fn wrap_yield_star_with_return_cleanup(
    ys_leaf: Leaf,
    prov_markers: Vec<SNode>,
    mut cleanup: Vec<SNode>,
    id: u32,
    name_alloc: &mut YsSynthNameAlloc,
    allow_try_finally_lit_return: bool,
) -> Vec<SNode> {
    dissolve_rethrow_trys(&mut cleanup, None);
    coalesce_split_trys_tree_with_opts(&mut cleanup, allow_try_finally_lit_return, None);
    let flag_name = name_alloc.ret_flag_for(id);
    let err_name = name_alloc.fresh_err_binding();
    let mut pre_leaves = vec![Leaf::Decl {
        mutable: true,
        name: flag_name.clone(),
        value: Some(Expr::Lit(Lit::Bool(true))),
    }];
    let (try_ys_leaf, post_try_return) =
        split_ys_leaf_for_try(ys_leaf, name_alloc, &mut pre_leaves);
    let clear_flag = Leaf::Assign {
        target: flag_name.clone(),
        value: Expr::Lit(Lit::Bool(false)),
    };
    let mut try_body = prov_markers;
    try_body.push(SNode::Stmts(vec![try_ys_leaf, clear_flag.clone()]));
    let try_node = SNode::Try {
        body: try_body,
        catches: vec![crate::structure::CatchClause {
            binding: Some(err_name.clone()),
            type_classes: Vec::new(),
            body: vec![SNode::Stmts(vec![
                clear_flag,
                Leaf::Raw(Stmt::Throw(Expr::Ident(err_name))),
            ])],
        }],
        note: None,
        finally: Some(vec![SNode::If {
            cond: Expr::Ident(flag_name),
            then: cleanup,
            otherwise: Vec::new(),
        }]),
    };
    let mut out = vec![SNode::Stmts(pre_leaves), try_node];
    if let Some(ret_leaf) = post_try_return {
        out.push(SNode::Stmts(vec![ret_leaf]));
    }
    out
}

fn wrap_yield_star_with_return_arming(
    ys_leaf: Leaf,
    prov_markers: Vec<SNode>,
    id: u32,
    name_alloc: &mut YsSynthNameAlloc,
) -> Vec<SNode> {
    let ret_name = name_alloc.ret_flag_for(id);
    let arm_name = name_alloc.fresh_arm_flag();
    let err_name = name_alloc.fresh_err_binding();
    let mut pre_leaves = vec![Leaf::Decl {
        mutable: true,
        name: arm_name.clone(),
        value: Some(Expr::Lit(Lit::Bool(true))),
    }];
    let (try_ys_leaf, post_try_return) =
        split_ys_leaf_for_try(ys_leaf, name_alloc, &mut pre_leaves);
    let clear_arm = Leaf::Assign {
        target: arm_name.clone(),
        value: Expr::Lit(Lit::Bool(false)),
    };
    let mut try_body = prov_markers;
    try_body.push(SNode::Stmts(vec![try_ys_leaf, clear_arm.clone()]));
    let try_node = SNode::Try {
        body: try_body,
        catches: vec![crate::structure::CatchClause {
            binding: Some(err_name.clone()),
            type_classes: Vec::new(),
            body: vec![SNode::Stmts(vec![
                clear_arm,
                Leaf::Raw(Stmt::Throw(Expr::Ident(err_name))),
            ])],
        }],
        note: None,
        finally: Some(vec![SNode::If {
            cond: Expr::Ident(arm_name),
            then: vec![SNode::Stmts(vec![Leaf::Assign {
                target: ret_name,
                value: Expr::Lit(Lit::Bool(true)),
            }])],
            otherwise: Vec::new(),
        }]),
    };
    let mut out = vec![SNode::Stmts(pre_leaves), try_node];
    if let Some(ret_leaf) = post_try_return {
        out.push(SNode::Stmts(vec![ret_leaf]));
    }
    out
}

fn wrap_scope_node_with_deferred_cleanup(
    inner_nodes: Vec<SNode>,
    mut cleanup: Vec<SNode>,
    id: u32,
    name_alloc: &mut YsSynthNameAlloc,
    allow_try_finally_lit_return: bool,
) -> Vec<SNode> {
    dissolve_rethrow_trys(&mut cleanup, None);
    coalesce_split_trys_tree_with_opts(&mut cleanup, allow_try_finally_lit_return, None);
    let ret_name = name_alloc.ret_flag_for(id);
    vec![
        SNode::Stmts(vec![Leaf::Decl {
            mutable: true,
            name: ret_name.clone(),
            value: Some(Expr::Lit(Lit::Bool(false))),
        }]),
        SNode::Try {
            body: inner_nodes,
            catches: Vec::new(),
            note: None,
            finally: Some(vec![SNode::If {
                cond: Expr::Ident(ret_name),
                then: cleanup,
                otherwise: Vec::new(),
            }]),
        },
    ]
}

enum EnclosingCleanupScope {
    Finally {
        tok_len: usize,
        canon: Vec<SNode>,
    },
    ForOf {
        is_await: bool,
        iters: BTreeSet<String>,
        done_flags: LoopDoneFlags,
    },
}

impl EnclosingCleanupScope {
    fn finally(fin: &[SNode]) -> Self {
        Self::Finally {
            tok_len: ft_flatten_clean(fin).len(),
            canon: canon_nodes_deep(fin),
        }
    }
}

struct DeferredScopeCleanup {
    cid: u32,
    cleanup: Vec<SNode>,
}

struct ActiveCleanupScope {
    kind: EnclosingCleanupScope,
    deferred: Vec<DeferredScopeCleanup>,
}

enum CleanupReconcileOutcome {
    Absorbed,
    Unabsorbed(Vec<SNode>),
    Partial {
        absorbed_scopes: usize,
        rem: Vec<SNode>,
    },
}

fn mk_unattached_ys_cleanup_fallback() -> SNode {
    SNode::Stmts(vec![Leaf::Raw(Stmt::Fallback {
        op: "YieldStarReturnCleanup",
        note: "unattached yield* .return() cleanup",
        loc: None,
    })])
}

fn collect_leaf_declared_names(l: &Leaf, out: &mut BTreeSet<String>) {
    match l {
        Leaf::Raw(
            Stmt::PhiDecl { name, .. } | Stmt::Declare { name, .. } | Stmt::CatchBind { name },
        )
        | Leaf::Decl { name, .. } => {
            out.insert(name.clone());
        }
        Leaf::Destructure { keys, rest, .. } => {
            out.insert(rest.clone());
            for (_, target) in keys {
                out.insert(target.clone());
            }
        }
        Leaf::ObjDestructure { keys, .. } => {
            for (_, target) in keys {
                out.insert(target.clone());
            }
        }
        _ => {}
    }
}

fn collect_ftok_declared_names(tok: &FTok) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    match tok {
        FTok::Leaf(l) => collect_leaf_declared_names(l, &mut out),
        FTok::Node(n) => collect_declared_names_in_nodes(std::slice::from_ref(n), &mut out),
    }
    out
}

fn collect_leaf_used_names(l: &Leaf, out: &mut BTreeSet<String>) {
    match l {
        Leaf::Raw(Stmt::Declare { name, .. } | Stmt::PhiDecl { name, .. }) => {
            out.insert(name.clone());
        }
        Leaf::Raw(Stmt::PhiAssign { target, .. } | Stmt::LexStore { name: target, .. })
        | Leaf::Assign { target, .. } => {
            out.insert(target.clone());
        }
        Leaf::ObjDestructure { keys, .. } => {
            for (_, t) in keys {
                out.insert(t.clone());
            }
        }
        _ => {}
    }
    for e in leaf_exprs(l) {
        collect_expr_names_into(e, out);
    }
}

fn collect_ftok_used_names(tok: &FTok) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    match tok {
        FTok::Leaf(l) => collect_leaf_used_names(l, &mut out),
        FTok::Node(root) => {
            let mut stack: Vec<&[SNode]> = vec![std::slice::from_ref(root)];
            while let Some(slice) = stack.pop() {
                for n in slice {
                    match n {
                        SNode::Stmts(ls) => {
                            for l in ls {
                                collect_leaf_used_names(l, &mut out);
                            }
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            collect_expr_names_into(cond, &mut out);
                            stack.push(otherwise);
                            stack.push(then);
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                collect_expr_names_into(c, &mut out);
                            }
                            stack.push(body);
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            collect_expr_names_into(cond, &mut out);
                            stack.push(body);
                        }
                        SNode::ForOf {
                            binding,
                            iter,
                            body,
                            ..
                        } => {
                            out.insert(binding.clone());
                            collect_expr_names_into(iter, &mut out);
                            stack.push(body);
                        }
                        SNode::ForIn { binding, obj, body } => {
                            out.insert(binding.clone());
                            collect_expr_names_into(obj, &mut out);
                            stack.push(body);
                        }
                        SNode::Switch { disc, cases } => {
                            collect_expr_names_into(disc, &mut out);
                            for c in cases.iter().rev() {
                                for t in &c.tests {
                                    collect_expr_names_into(t, &mut out);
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
                                    out.insert(b.clone());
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
    }
    out
}

fn expr_has_call_or_iter_return(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match e {
            Expr::Call { .. }
            | Expr::Iter {
                op: IterOp::Return, ..
            } => return true,
            _ => {
                for c in expr_children(e) {
                    stack.push(c);
                }
            }
        }
    }
    false
}

fn ftok_is_call_or_compound(tok: &FTok) -> bool {
    match tok {
        FTok::Node(_) => true,
        FTok::Leaf(l) => leaf_exprs(l).into_iter().any(expr_has_call_or_iter_return),
    }
}

fn ftok_is_pure_close_setup_leaf(tok: &FTok) -> bool {
    match tok {
        FTok::Leaf(Leaf::Raw(
            Stmt::PhiDecl { .. } | Stmt::CatchBind { .. } | Stmt::Elided { .. } | Stmt::Unreachable,
        )) => true,
        FTok::Leaf(Leaf::Raw(Stmt::Declare { value, .. } | Stmt::PhiAssign { value, .. })) => {
            matches!(value, Expr::Lit(_) | Expr::Temp { .. })
                || expr_return_load_target(value).is_some()
        }
        _ => false,
    }
}

fn candidate_leading_close_lens(rem_toks: &std::collections::VecDeque<FTok>) -> Vec<usize> {
    let n = rem_toks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut call_idx = None;
    for (idx, tok) in rem_toks.iter().enumerate().take(n.min(17)) {
        if ftok_is_call_or_compound(tok) {
            call_idx = Some(idx);
            break;
        }
        if !ftok_is_pure_close_setup_leaf(tok) {
            return Vec::new();
        }
    }
    let Some(ci) = call_idx else {
        return Vec::new();
    };
    let mut cands = vec![ci + 1];
    if matches!(
        rem_toks.get(ci + 1),
        Some(FTok::Leaf(Leaf::Raw(Stmt::ThrowIfNotObject { .. })))
    ) {
        cands.push(ci + 2);
    }
    if matches!(rem_toks.get(ci), Some(FTok::Node(SNode::Try { .. }))) {
        let mut end = ci + 1;
        while end < n
            && matches!(
                rem_toks.get(end),
                Some(FTok::Leaf(Leaf::Raw(
                    Stmt::PhiDecl { .. } | Stmt::Elided { .. }
                )))
            )
        {
            end += 1;
        }
        if matches!(rem_toks.get(end), Some(FTok::Node(SNode::If { .. }))) {
            end += 1;
            cands.push(end);
        }
        while end < n
            && matches!(
                rem_toks.get(end),
                Some(FTok::Leaf(Leaf::Raw(
                    Stmt::PhiDecl { .. } | Stmt::Elided { .. }
                )))
            )
        {
            end += 1;
        }
        if matches!(
            rem_toks.get(end),
            Some(FTok::Leaf(Leaf::Raw(Stmt::ThrowIfNotObject { .. })))
        ) {
            end += 1;
            cands.push(end);
        }
    }
    if n <= ci + 8 {
        cands.push(n);
    }
    cands.sort_unstable_by(|a, b| b.cmp(a));
    cands.dedup();
    cands
}

fn candidate_trailing_close_starts(rem_toks: &std::collections::VecDeque<FTok>) -> Vec<usize> {
    let n = rem_toks.len();
    if n < 2 {
        return Vec::new();
    }
    let mut cur = n - 1;
    let mut tail_steps = 0usize;
    while cur > 0 && tail_steps < 16 {
        let is_post_tail = matches!(
            &rem_toks[cur],
            FTok::Leaf(Leaf::Raw(
                Stmt::ThrowIfNotObject { .. }
                    | Stmt::PhiDecl { .. }
                    | Stmt::Elided { .. }
                    | Stmt::Unreachable
            ))
        );
        if is_post_tail {
            cur -= 1;
            tail_steps += 1;
            continue;
        }
        break;
    }
    // Step across `If (err != hole) throw err;` + `PhiDecl`s back to a bare `Try` if present.
    if matches!(&rem_toks[cur], FTok::Node(SNode::If { .. })) && cur > 0 {
        let mut back = cur - 1;
        while back > 0
            && matches!(
                &rem_toks[back],
                FTok::Leaf(Leaf::Raw(Stmt::PhiDecl { .. } | Stmt::Elided { .. }))
            )
        {
            back -= 1;
        }
        if matches!(&rem_toks[back], FTok::Node(SNode::Try { .. })) {
            cur = back;
        }
    }
    if !ftok_is_call_or_compound(&rem_toks[cur]) {
        return Vec::new();
    }
    let call_idx = cur;
    let mut setup_start = call_idx;
    let mut setup_steps = 0usize;
    while setup_start > 1
        && setup_steps < 16
        && ftok_is_pure_close_setup_leaf(&rem_toks[setup_start - 1])
    {
        setup_start -= 1;
        setup_steps += 1;
    }
    let mut cands = Vec::new();
    if setup_start >= 1 {
        cands.push(setup_start);
    }
    if call_idx >= 1 && call_idx != setup_start {
        cands.push(call_idx);
    }
    cands.sort_unstable();
    cands.dedup();
    cands
}

struct RemTokTracker {
    toks: std::collections::VecDeque<FTok>,
    used_per_tok: std::collections::VecDeque<BTreeSet<String>>,
    decl_per_tok: std::collections::VecDeque<BTreeSet<String>>,
    total_used_counts: BTreeMap<String, usize>,
    total_decl_counts: BTreeMap<String, usize>,
}

impl RemTokTracker {
    fn new(flat: Vec<FTok>) -> Self {
        let cap = flat.len();
        let mut toks = std::collections::VecDeque::with_capacity(cap);
        let mut used_per_tok = std::collections::VecDeque::with_capacity(cap);
        let mut decl_per_tok = std::collections::VecDeque::with_capacity(cap);
        let mut total_used_counts = BTreeMap::new();
        let mut total_decl_counts = BTreeMap::new();
        for t in flat {
            let u = collect_ftok_used_names(&t);
            let d = collect_ftok_declared_names(&t);
            for nm in &u {
                *total_used_counts.entry(nm.clone()).or_insert(0) += 1;
            }
            for nm in &d {
                *total_decl_counts.entry(nm.clone()).or_insert(0) += 1;
            }
            toks.push_back(t);
            used_per_tok.push_back(u);
            decl_per_tok.push_back(d);
        }
        Self {
            toks,
            used_per_tok,
            decl_per_tok,
            total_used_counts,
            total_decl_counts,
        }
    }

    fn len(&self) -> usize {
        self.toks.len()
    }

    fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    fn clone_prefix_regrouped(&self, len: usize) -> Vec<SNode> {
        ft_regroup(self.toks.iter().take(len).cloned().collect())
    }

    fn clone_suffix_regrouped(&self, start: usize) -> Vec<SNode> {
        ft_regroup(self.toks.iter().skip(start).cloned().collect())
    }

    /// Check in `O(|defs| * len)` time (`BTreeSet` membership per token) whether
    /// any name declared in `toks[..len]` is used in `toks[len..]` (never scanning
    /// or cloning `toks[len..]`).
    fn prefix_defs_disjoint(&self, len: usize) -> bool {
        if len == 0 || len >= self.toks.len() {
            return true;
        }
        let mut pref_decls = BTreeSet::new();
        for decl_set in self.decl_per_tok.iter().take(len) {
            for d in decl_set {
                pref_decls.insert(d.as_str());
            }
        }
        if pref_decls.is_empty() {
            return true;
        }
        for d in pref_decls {
            let total_uses = self.total_used_counts.get(d).copied().unwrap_or(0);
            let mut pref_uses = 0usize;
            for used_set in self.used_per_tok.iter().take(len) {
                if used_set.contains(d) {
                    pref_uses += 1;
                }
            }
            if total_uses > pref_uses {
                return false;
            }
        }
        true
    }

    /// Check in `O(|uses| * (N - start))` time (`BTreeSet` membership per token)
    /// whether any name declared in `toks[..start]` is used in `toks[start..]`
    /// (never scanning or cloning `toks[..start]`).
    fn suffix_uses_disjoint_from_prefix_defs(&self, start: usize) -> bool {
        if start == 0 || start >= self.toks.len() {
            return true;
        }
        let mut suf_uses = BTreeSet::new();
        for used_set in self.used_per_tok.iter().skip(start) {
            for u in used_set {
                suf_uses.insert(u.as_str());
            }
        }
        if suf_uses.is_empty() {
            return true;
        }
        for u in suf_uses {
            let total_decls = self.total_decl_counts.get(u).copied().unwrap_or(0);
            if total_decls == 0 {
                continue;
            }
            let mut suf_decls = 0usize;
            for decl_set in self.decl_per_tok.iter().skip(start) {
                if decl_set.contains(u) {
                    suf_decls += 1;
                }
            }
            if total_decls > suf_decls {
                return false;
            }
        }
        true
    }

    fn pop_front_n(&mut self, count: usize) {
        for _ in 0..count {
            let _ = self.toks.pop_front();
            if let Some(u) = self.used_per_tok.pop_front() {
                for nm in u {
                    if let Some(c) = self.total_used_counts.get_mut(&nm) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            self.total_used_counts.remove(&nm);
                        }
                    }
                }
            }
            if let Some(d) = self.decl_per_tok.pop_front() {
                for nm in d {
                    if let Some(c) = self.total_decl_counts.get_mut(&nm) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            self.total_decl_counts.remove(&nm);
                        }
                    }
                }
            }
        }
    }

    fn truncate_to(&mut self, new_len: usize) {
        while self.toks.len() > new_len {
            let _ = self.toks.pop_back();
            if let Some(u) = self.used_per_tok.pop_back() {
                for nm in u {
                    if let Some(c) = self.total_used_counts.get_mut(&nm) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            self.total_used_counts.remove(&nm);
                        }
                    }
                }
            }
            if let Some(d) = self.decl_per_tok.pop_back() {
                for nm in d {
                    if let Some(c) = self.total_decl_counts.get_mut(&nm) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            self.total_decl_counts.remove(&nm);
                        }
                    }
                }
            }
        }
    }

    fn into_regrouped(self) -> Vec<SNode> {
        ft_regroup(self.toks.into_iter().collect())
    }
}

fn strip_leading_for_of_iterator_close(
    rem: &RemTokTracker,
    is_await: bool,
    loop_iters: &BTreeSet<String>,
    loop_done_flags: &LoopDoneFlags,
) -> Option<usize> {
    if rem.is_empty() || loop_iters.is_empty() {
        return None;
    }
    for len in candidate_leading_close_lens(&rem.toks) {
        let cand = rem.clone_prefix_regrouped(len);
        if !cleanup_is_for_of_iterator_close_with_options(
            &cand,
            loop_iters,
            loop_done_flags,
            is_await,
        ) {
            continue;
        }
        if !rem.prefix_defs_disjoint(len) {
            continue;
        }
        return Some(len);
    }
    None
}

fn strip_trailing_for_of_iterator_close(
    rem: &RemTokTracker,
    is_await: bool,
    loop_iters: &BTreeSet<String>,
    loop_done_flags: &LoopDoneFlags,
) -> Option<usize> {
    if rem.len() < 2 || loop_iters.is_empty() {
        return None;
    }
    for start in candidate_trailing_close_starts(&rem.toks) {
        let cand = rem.clone_suffix_regrouped(start);
        if !cleanup_is_for_of_iterator_close_with_options(
            &cand,
            loop_iters,
            loop_done_flags,
            is_await,
        ) {
            continue;
        }
        if !rem.suffix_uses_disjoint_from_prefix_defs(start) {
            continue;
        }
        return Some(start);
    }
    None
}

fn extract_for_of_cleanup_scope(
    is_await: bool,
    body: &[SNode],
    coro_meta: Option<&CoroFoldMeta>,
) -> EnclosingCleanupScope {
    let (iters, done_flags) = if is_await {
        (BTreeSet::new(), LoopDoneFlags::default())
    } else {
        body.iter()
            .take_while(|bn| is_ignorable_honest_or_prov_marker(bn))
            .find_map(CoroFoldMeta::parse_for_of_marker)
            .and_then(|fid| {
                coro_meta
                    .and_then(|m| m.for_of_by_id.get(&fid))
                    .map(|i| (i.iter_aliases.clone(), i.done_flags.clone()))
            })
            .unwrap_or_default()
    };
    EnclosingCleanupScope::ForOf {
        is_await,
        iters,
        done_flags,
    }
}

/// True iff every scope in `scopes` (ordered outermost-to-innermost, with
/// `scopes[0]` being the proposed `Finally(f_nodes)` around `try_body`) strips
/// in exact innermost-to-outermost contiguous prefix order from `cleanup` (#147).
fn cleanup_absorbs_all_scopes_as_prefix(
    cleanup: &[SNode],
    scopes: &[EnclosingCleanupScope],
) -> bool {
    if scopes.is_empty() {
        return false;
    }
    let mut rem = RemTokTracker::new(ft_flatten_clean(cleanup));
    for scope in scopes.iter().rev() {
        match scope {
            EnclosingCleanupScope::Finally { tok_len, canon } => {
                if *tok_len == 0 || canon.is_empty() || rem.len() < *tok_len {
                    return false;
                }
                let cand = rem.clone_prefix_regrouped(*tok_len);
                if canon_nodes_deep(&cand) != *canon || !rem.prefix_defs_disjoint(*tok_len) {
                    return false;
                }
                rem.pop_front_n(*tok_len);
            }
            EnclosingCleanupScope::ForOf {
                is_await,
                iters,
                done_flags,
            } => {
                let Some(close_len) =
                    strip_leading_for_of_iterator_close(&rem, *is_await, iters, done_flags)
                else {
                    return false;
                };
                rem.pop_front_n(close_len);
            }
        }
    }
    true
}

fn strip_cleanup_against_scopes(
    cleanup: &[SNode],
    scopes: &[ActiveCleanupScope],
) -> (RemTokTracker, usize, usize) {
    // 1. Walk `scopes` strictly innermost-first (#147), stopping immediately
    //    on the first enclosing scope that does not match the front of `rem`.
    let mut rem = RemTokTracker::new(ft_flatten_clean(cleanup));
    let mut front_absorbed = 0usize;
    for scope in scopes.iter().rev() {
        if rem.is_empty() {
            break;
        }
        match &scope.kind {
            EnclosingCleanupScope::Finally { tok_len, canon } => {
                if *tok_len > 0 && !canon.is_empty() && rem.len() >= *tok_len {
                    let cand = rem.clone_prefix_regrouped(*tok_len);
                    if canon_nodes_deep(&cand) == *canon && rem.prefix_defs_disjoint(*tok_len) {
                        rem.pop_front_n(*tok_len);
                        front_absorbed += 1;
                        continue;
                    }
                }
                break;
            }
            EnclosingCleanupScope::ForOf {
                is_await,
                iters,
                done_flags,
            } => {
                if let Some(close_len) =
                    strip_leading_for_of_iterator_close(&rem, *is_await, iters, done_flags)
                {
                    rem.pop_front_n(close_len);
                    front_absorbed += 1;
                    continue;
                }
                break;
            }
        }
    }

    // 2. Strip matching outer enclosing scopes from the BACK (suffix)
    //    of `rem` walking `scopes[..outer_end]` from outermost inward,
    //    keeping at least one unabsorbed inner token in `rem` so outer
    //    `finally` / `ForOf` cleanups never execute twice (#147).
    let outer_end = scopes.len().saturating_sub(front_absorbed);
    let mut back_absorbed = 0usize;
    for scope in &scopes[..outer_end] {
        if rem.len() < 2 {
            break;
        }
        match &scope.kind {
            EnclosingCleanupScope::Finally { tok_len, canon } => {
                if *tok_len > 0 && !canon.is_empty() && rem.len() > *tok_len {
                    let start = rem.len() - *tok_len;
                    let cand = rem.clone_suffix_regrouped(start);
                    if canon_nodes_deep(&cand) == *canon
                        && rem.suffix_uses_disjoint_from_prefix_defs(start)
                    {
                        rem.truncate_to(start);
                        back_absorbed += 1;
                        continue;
                    }
                }
                break;
            }
            EnclosingCleanupScope::ForOf {
                is_await,
                iters,
                done_flags,
            } => {
                if let Some(start) =
                    strip_trailing_for_of_iterator_close(&rem, *is_await, iters, done_flags)
                {
                    rem.truncate_to(start);
                    back_absorbed += 1;
                    continue;
                }
                break;
            }
        }
    }

    (rem, front_absorbed, back_absorbed)
}

fn reconcile_cleanup_slice(
    cleanup: Vec<SNode>,
    scope_stack: &[ActiveCleanupScope],
) -> CleanupReconcileOutcome {
    let (rem, absorbed_scopes, _back_absorbed) =
        strip_cleanup_against_scopes(&cleanup, scope_stack);

    if rem.is_empty() {
        CleanupReconcileOutcome::Absorbed
    } else if absorbed_scopes == 0 {
        CleanupReconcileOutcome::Unabsorbed(rem.into_regrouped())
    } else {
        CleanupReconcileOutcome::Partial {
            absorbed_scopes,
            rem: rem.into_regrouped(),
        }
    }
}

/// Iteratively reconcile all pending `yield*` `.return()` cleanup markers in
/// `nodes` against enclosing folded `SNode::Try { finally: Some(_), .. }` and
/// per-loop `SNode::ForOf` scopes (#147), emitting a
/// return-only `try/finally` soundness floor whenever `<C>` is partially or wholly
/// unabsorbed and emitting an accounted `Stmt::Fallback` if any
/// marker is unattached.
pub(crate) fn reconcile_ys_return_cleanups(nodes: &mut Vec<SNode>, meta: &mut CoroFoldMeta) {
    let mut used_names = meta.param_names.clone();
    collect_all_names_in_nodes_into(nodes, &mut used_names);
    for cleanup in meta.pending_ys_cleanups.values() {
        collect_all_names_in_nodes_into(cleanup, &mut used_names);
    }
    let mut name_alloc = YsSynthNameAlloc::new(used_names);

    enum Task {
        Enter(Vec<SNode>),
        StartSeq,
        PushScope(EnclosingCleanupScope),
        PopScope,
        FinishNode {
            shell: SNode,
            child_count: usize,
            has_scope: bool,
        },
        FinishSeq,
    }
    let mut tasks = vec![Task::Enter(std::mem::take(nodes))];
    let mut scope_stack: Vec<ActiveCleanupScope> = Vec::new();
    let mut completed_scope_wrappers: Vec<Vec<DeferredScopeCleanup>> = Vec::new();
    let mut seq_marks: Vec<usize> = Vec::new();
    let mut done_seqs: Vec<Vec<SNode>> = Vec::new();
    let mut done_nodes: Vec<SNode> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            Task::StartSeq => {
                seq_marks.push(done_nodes.len());
            }
            Task::PushScope(kind) => {
                scope_stack.push(ActiveCleanupScope {
                    kind,
                    deferred: Vec::new(),
                });
            }
            Task::PopScope => {
                let wrappers = scope_stack.pop().map(|s| s.deferred).unwrap_or_default();
                completed_scope_wrappers.push(wrappers);
            }
            Task::Enter(seq) => {
                tasks.push(Task::FinishSeq);
                for mut n in seq.into_iter().rev() {
                    match &mut n {
                        SNode::Stmts(_)
                        | SNode::Break { .. }
                        | SNode::Continue { .. }
                        | SNode::Honest(_) => {
                            tasks.push(Task::FinishNode {
                                shell: n,
                                child_count: 0,
                                has_scope: false,
                            });
                        }
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            let t = std::mem::take(then);
                            let o = std::mem::take(otherwise);
                            tasks.push(Task::FinishNode {
                                shell: n,
                                child_count: 2,
                                has_scope: false,
                            });
                            tasks.push(Task::Enter(o));
                            tasks.push(Task::Enter(t));
                        }
                        SNode::ForOf { is_await, body, .. } => {
                            let for_of_scope =
                                extract_for_of_cleanup_scope(*is_await, body, Some(meta));
                            let b = std::mem::take(body);
                            tasks.push(Task::FinishNode {
                                shell: n,
                                child_count: 1,
                                has_scope: true,
                            });
                            tasks.push(Task::PopScope);
                            tasks.push(Task::Enter(b));
                            tasks.push(Task::PushScope(for_of_scope));
                        }
                        SNode::Block(body)
                        | SNode::While { body, .. }
                        | SNode::DoWhile { body, .. }
                        | SNode::Labeled { body, .. }
                        | SNode::ForIn { body, .. } => {
                            let b = std::mem::take(body);
                            tasks.push(Task::FinishNode {
                                shell: n,
                                child_count: 1,
                                has_scope: false,
                            });
                            tasks.push(Task::Enter(b));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let b = std::mem::take(body);
                            let mut c_seqs: Vec<Vec<SNode>> = catches
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let fin = finally.as_mut().map(std::mem::take);
                            let child_count = 1 + c_seqs.len() + usize::from(fin.is_some());
                            if let Some(fseq) = fin {
                                let fin_scope = EnclosingCleanupScope::finally(&fseq);
                                tasks.push(Task::FinishNode {
                                    shell: n,
                                    child_count,
                                    has_scope: true,
                                });
                                tasks.push(Task::Enter(fseq));
                                tasks.push(Task::PopScope);
                                while let Some(cseq) = c_seqs.pop() {
                                    tasks.push(Task::Enter(cseq));
                                }
                                tasks.push(Task::Enter(b));
                                tasks.push(Task::PushScope(fin_scope));
                            } else {
                                tasks.push(Task::FinishNode {
                                    shell: n,
                                    child_count,
                                    has_scope: false,
                                });
                                while let Some(cseq) = c_seqs.pop() {
                                    tasks.push(Task::Enter(cseq));
                                }
                                tasks.push(Task::Enter(b));
                            }
                        }
                        SNode::Switch { cases, .. } => {
                            let mut c_seqs: Vec<Vec<SNode>> = cases
                                .iter_mut()
                                .map(|c| std::mem::take(&mut c.body))
                                .collect();
                            let child_count = c_seqs.len();
                            tasks.push(Task::FinishNode {
                                shell: n,
                                child_count,
                                has_scope: false,
                            });
                            while let Some(cseq) = c_seqs.pop() {
                                tasks.push(Task::Enter(cseq));
                            }
                        }
                    }
                }
                tasks.push(Task::StartSeq);
            }
            Task::FinishNode {
                mut shell,
                child_count,
                has_scope,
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
                let mut wrapped = vec![shell];
                if has_scope && let Some(wrappers) = completed_scope_wrappers.pop() {
                    for DeferredScopeCleanup { cid, cleanup } in wrappers {
                        wrapped = wrap_scope_node_with_deferred_cleanup(
                            wrapped,
                            cleanup,
                            cid,
                            &mut name_alloc,
                            meta.allow_try_finally_lit_return,
                        );
                    }
                }
                done_nodes.extend(wrapped);
            }
            Task::FinishSeq => {
                let mark = seq_marks.pop().unwrap_or(0);
                let mut seq = done_nodes.split_off(mark);
                let mut k = 0;
                while k < seq.len() {
                    let Some(cid) = CoroFoldMeta::parse_ys_cleanup_marker(&seq[k]) else {
                        k += 1;
                        continue;
                    };
                    seq.remove(k);
                    let Some(cleanup) = meta.pending_ys_cleanups.remove(&cid) else {
                        seq.insert(k, mk_unattached_ys_cleanup_fallback());
                        k += 1;
                        continue;
                    };
                    // Find the immediately following `yield*` leaf in `seq[k..]`,
                    // skipping diagnostic `Honest` and `__erek_ys_prov:*` markers.
                    let mut target_pos: Option<(usize, usize)> = None;
                    for (off, node) in seq[k..].iter().enumerate() {
                        if is_ignorable_honest_or_prov_marker(node) {
                            continue;
                        }
                        if let SNode::Stmts(ls) = node
                            && let Some(li) = ls.iter().position(|l| {
                                leaf_exprs(l).into_iter().any(expr_contains_yield_star)
                            })
                        {
                            target_pos = Some((k + off, li));
                        }
                        break;
                    }
                    let Some((ni, li)) = target_pos else {
                        seq.insert(k, mk_unattached_ys_cleanup_fallback());
                        k += 1;
                        continue;
                    };
                    if !matches!(seq.get(ni), Some(SNode::Stmts(ls)) if li < ls.len()) {
                        seq.insert(k, mk_unattached_ys_cleanup_fallback());
                        k += 1;
                        continue;
                    }
                    let outcome = reconcile_cleanup_slice(cleanup, &scope_stack);
                    match outcome {
                        CleanupReconcileOutcome::Absorbed => {}
                        CleanupReconcileOutcome::Unabsorbed(rem_cleanup) => {
                            let prov_markers: Vec<SNode> = seq.drain(k..ni).collect();
                            let adj_ni = k;
                            let mut removed = seq.remove(adj_ni);
                            let SNode::Stmts(ls_ref) = &mut removed else {
                                seq.insert(adj_ni, removed);
                                seq.splice(adj_ni..adj_ni, prov_markers);
                                seq.insert(adj_ni, mk_unattached_ys_cleanup_fallback());
                                k = adj_ni + 1;
                                continue;
                            };
                            let ls = std::mem::take(ls_ref);
                            let mut iter = ls.into_iter();
                            let before: Vec<Leaf> = iter.by_ref().take(li).collect();
                            let Some(ys_leaf) = iter.next() else {
                                let mut restore = before;
                                restore.extend(iter);
                                seq.insert(adj_ni, SNode::Stmts(restore));
                                seq.splice(adj_ni..adj_ni, prov_markers);
                                seq.insert(adj_ni, mk_unattached_ys_cleanup_fallback());
                                k = adj_ni + 1;
                                continue;
                            };
                            let after: Vec<Leaf> = iter.collect();
                            let mut repl: Vec<SNode> = Vec::new();
                            if !before.is_empty() {
                                repl.push(SNode::Stmts(before));
                            }
                            repl.extend(wrap_yield_star_with_return_cleanup(
                                ys_leaf,
                                prov_markers,
                                rem_cleanup,
                                cid,
                                &mut name_alloc,
                                meta.allow_try_finally_lit_return,
                            ));
                            if !after.is_empty() {
                                repl.push(SNode::Stmts(after));
                            }
                            let repl_len = repl.len();
                            seq.splice(adj_ni..adj_ni, repl);
                            k = adj_ni + repl_len;
                        }
                        CleanupReconcileOutcome::Partial {
                            absorbed_scopes,
                            rem,
                        } => {
                            let Some(target_scope_idx) =
                                scope_stack.len().checked_sub(absorbed_scopes)
                            else {
                                seq.insert(k, mk_unattached_ys_cleanup_fallback());
                                k += 1;
                                continue;
                            };
                            if target_scope_idx >= scope_stack.len() {
                                seq.insert(k, mk_unattached_ys_cleanup_fallback());
                                k += 1;
                                continue;
                            }
                            let prov_markers: Vec<SNode> = seq.drain(k..ni).collect();
                            let adj_ni = k;
                            let mut removed = seq.remove(adj_ni);
                            let SNode::Stmts(ls_ref) = &mut removed else {
                                seq.insert(adj_ni, removed);
                                seq.splice(adj_ni..adj_ni, prov_markers);
                                seq.insert(adj_ni, mk_unattached_ys_cleanup_fallback());
                                k = adj_ni + 1;
                                continue;
                            };
                            let ls = std::mem::take(ls_ref);
                            let mut iter = ls.into_iter();
                            let before: Vec<Leaf> = iter.by_ref().take(li).collect();
                            let Some(ys_leaf) = iter.next() else {
                                let mut restore = before;
                                restore.extend(iter);
                                seq.insert(adj_ni, SNode::Stmts(restore));
                                seq.splice(adj_ni..adj_ni, prov_markers);
                                seq.insert(adj_ni, mk_unattached_ys_cleanup_fallback());
                                k = adj_ni + 1;
                                continue;
                            };
                            scope_stack[target_scope_idx]
                                .deferred
                                .push(DeferredScopeCleanup { cid, cleanup: rem });
                            let after: Vec<Leaf> = iter.collect();
                            let mut repl: Vec<SNode> = Vec::new();
                            if !before.is_empty() {
                                repl.push(SNode::Stmts(before));
                            }
                            repl.extend(wrap_yield_star_with_return_arming(
                                ys_leaf,
                                prov_markers,
                                cid,
                                &mut name_alloc,
                            ));
                            if !after.is_empty() {
                                repl.push(SNode::Stmts(after));
                            }
                            let repl_len = repl.len();
                            seq.splice(adj_ni..adj_ni, repl);
                            k = adj_ni + repl_len;
                        }
                    }
                }
                done_seqs.push(seq);
            }
        }
    }
    let mut final_nodes = done_seqs.pop().unwrap_or_default();
    if !meta.pending_ys_cleanups.is_empty() {
        let orphan_count = meta.pending_ys_cleanups.len();
        meta.pending_ys_cleanups.clear();
        for _ in 0..orphan_count {
            final_nodes.push(mk_unattached_ys_cleanup_fallback());
        }
    }
    *nodes = final_nodes;
}
