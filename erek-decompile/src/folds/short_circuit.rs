//! Stage-B phi-diamond desugaring for nullish coalescing (`??`), optional
//! chaining (`?.`), short-circuit logical (`&&`, `||`), boolean identities, and
//! ternary conditionals (`?:`) (`Issue #35` Wave 2B).
//!
//! All tree traversals, expression classifiers, and optional-chain spine
//! extractors run on explicit heap workstacks (`Vec`) — zero recursion.

use std::collections::{HashMap, HashSet};

use erek_ir::op::{CmpOp, UnOp};

use crate::expr::{Expr, Lit, LogicalOp, OptionalStep};
use crate::folds::{expr_children, fold_snode_vecs_postorder, leaf_exprs};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode, negate};

/// Fold eligible 2-arm `SNode::If` + `Stmt::PhiDecl` diamonds bottom-up into
/// [`Expr::Logical`], [`Expr::OptionalChain`], [`Expr::Conditional`], or
/// boolean conditions.
pub(crate) fn fold_short_circuit_and_optional(nodes: &mut Vec<SNode>) {
    let mut census = DiamondCensus::collect(nodes);
    if census.phi_decl_counts.is_empty() {
        return;
    }
    fold_snode_vecs_postorder(nodes, |seq| {
        fold_diamonds_in_seq(seq, &mut census);
    });
}

struct DiamondCensus {
    phi_decl_counts: HashMap<String, usize>,
    const_decl_counts: HashMap<String, usize>,
    non_const_writes: HashMap<String, usize>,
    read_counts: HashMap<String, usize>,
    captured_names: HashSet<String>,
}

impl DiamondCensus {
    fn collect(nodes: &[SNode]) -> Self {
        let mut out = Self {
            phi_decl_counts: HashMap::new(),
            const_decl_counts: HashMap::new(),
            non_const_writes: HashMap::new(),
            read_counts: HashMap::new(),
            captured_names: HashSet::new(),
        };
        let mut nstack: Vec<&[SNode]> = vec![nodes];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            out.record_leaf(l);
                        }
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        out.record_expr(cond, false);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body, .. } => {
                        if let Some(c) = cond {
                            out.record_expr(c, false);
                        }
                        nstack.push(body);
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        out.record_expr(cond, false);
                        nstack.push(body);
                    }
                    SNode::ForOf {
                        binding,
                        iter,
                        body,
                        ..
                    } => {
                        *out.non_const_writes.entry(binding.clone()).or_insert(0) += 1;
                        out.record_expr(iter, false);
                        nstack.push(body);
                    }
                    SNode::ForIn {
                        binding, obj, body, ..
                    } => {
                        *out.non_const_writes.entry(binding.clone()).or_insert(0) += 1;
                        out.record_expr(obj, false);
                        nstack.push(body);
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(fin) = finally {
                            nstack.push(fin);
                        }
                        for c in catches {
                            if let Some(b) = &c.binding {
                                *out.non_const_writes.entry(b.clone()).or_insert(0) += 1;
                            }
                            nstack.push(&c.body);
                        }
                        nstack.push(body);
                    }
                    SNode::Switch { disc, cases } => {
                        out.record_expr(disc, false);
                        for c in cases {
                            for t in &c.tests {
                                out.record_expr(t, false);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        out
    }

    fn record_leaf(&mut self, l: &Leaf) {
        match l {
            Leaf::Raw(s) => {
                match s {
                    Stmt::PhiDecl { name, .. } => {
                        *self.phi_decl_counts.entry(name.clone()).or_insert(0) += 1;
                    }
                    Stmt::PhiAssign { target, .. } => {
                        *self.non_const_writes.entry(target.clone()).or_insert(0) += 1;
                    }
                    Stmt::Declare {
                        name,
                        mutable: false,
                        ..
                    } => {
                        *self.const_decl_counts.entry(name.clone()).or_insert(0) += 1;
                    }
                    Stmt::Declare {
                        name,
                        mutable: true,
                        ..
                    }
                    | Stmt::CatchBind { name }
                    | Stmt::LexStore { name, .. }
                    | Stmt::GlobalStore { name, .. }
                    | Stmt::ModuleStore { name, .. } => {
                        *self.non_const_writes.entry(name.clone()).or_insert(0) += 1;
                    }
                    _ => {}
                }
                for e in leaf_exprs(l) {
                    self.record_expr(e, false);
                }
            }
            Leaf::Destructure { obj, keys, rest } => {
                *self.non_const_writes.entry(rest.clone()).or_insert(0) += 1;
                for (_, t) in keys {
                    *self.non_const_writes.entry(t.clone()).or_insert(0) += 1;
                }
                self.record_expr(obj, false);
            }
            Leaf::ObjDestructure { obj, keys, .. } => {
                for (_, t) in keys {
                    *self.non_const_writes.entry(t.clone()).or_insert(0) += 1;
                }
                self.record_expr(obj, false);
            }
            Leaf::Decl { name, value, .. } => {
                *self.non_const_writes.entry(name.clone()).or_insert(0) += 1;
                if let Some(v) = value {
                    self.record_expr(v, false);
                }
            }
            Leaf::Assign { target, value } => {
                *self.non_const_writes.entry(target.clone()).or_insert(0) += 1;
                self.record_expr(value, false);
            }
        }
    }

    fn record_expr(&mut self, root: &Expr, in_capture: bool) {
        let mut stack: Vec<(&Expr, bool)> = vec![(root, in_capture)];
        while let Some((cur, cap)) = stack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                    *self.read_counts.entry(n.clone()).or_insert(0) += 1;
                    if cap {
                        self.captured_names.insert(n.clone());
                    }
                }
                Expr::Closure { captures, .. } => {
                    for (_, v) in captures {
                        stack.push((v, true));
                    }
                }
                Expr::Class { heritage, .. } => {
                    if let Some(h) = heritage {
                        stack.push((h, true));
                    }
                }
                Expr::Call {
                    callee,
                    this: Some(t),
                    args,
                    kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
                } if is_member_callee_on(callee, t) => {
                    for a in args {
                        stack.push((a, cap));
                    }
                    stack.push((callee, cap));
                }
                _ => {
                    for c in expr_children(cur) {
                        stack.push((c, cap));
                    }
                }
            }
        }
    }

    fn is_two_arm_only_phi(&self, phi: &str) -> bool {
        self.phi_decl_counts.get(phi) == Some(&1)
            && self.non_const_writes.get(phi) == Some(&2)
            && !self.const_decl_counts.contains_key(phi)
    }

    fn is_arm_private_const(&self, name: &str, arm_reads: usize) -> bool {
        arm_reads > 0
            && self.const_decl_counts.get(name) == Some(&1)
            && !self.non_const_writes.contains_key(name)
            && !self.phi_decl_counts.contains_key(name)
            && !self.captured_names.contains(name)
            && self.read_counts.get(name) == Some(&arm_reads)
    }
}

fn is_member_callee_on(callee: &Expr, this_expr: &Expr) -> bool {
    match callee {
        Expr::PropName { object, .. }
        | Expr::PropIndex { object, .. }
        | Expr::PropDyn { object, .. } => object.as_ref() == this_expr,
        Expr::SuperProp { .. } => matches!(this_expr, Expr::Ident(id) if id == "this"),
        _ => false,
    }
}

fn expr_is_fold_safe(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Closure { .. }
            | Expr::Class { .. }
            | Expr::Yield { .. }
            | Expr::YieldStar { .. }
            | Expr::Fallback { .. }
            | Expr::CreateGenerator { .. }
            | Expr::GeneratorDriver { .. }
            | Expr::AsyncDriver { .. }
            | Expr::AsyncGeneratorResolve { .. }
            | Expr::RestObject { .. }
            | Expr::Iter { .. } => return false,
            _ => stack.extend(expr_children(cur)),
        }
    }
    true
}

fn count_reads_in_arm_leaves(leaves: &[Leaf]) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for l in leaves {
        for e in leaf_exprs(l) {
            let mut stack = vec![e];
            while let Some(cur) = stack.pop() {
                match cur {
                    Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                        *counts.entry(n.clone()).or_insert(0) += 1;
                    }
                    Expr::Call {
                        callee,
                        this: Some(t),
                        args,
                        kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
                    } if is_member_callee_on(callee, t) => {
                        stack.extend(args.iter());
                        stack.push(callee);
                        continue;
                    }
                    _ => {}
                }
                stack.extend(expr_children(cur));
            }
        }
    }
    counts
}

fn try_reduce_phi_arm(arm: &[SNode], phi: &str, census: &DiamondCensus) -> Option<Expr> {
    let owned_leaves: Vec<Leaf>;
    let leaves: &[Leaf] = match arm {
        [SNode::Stmts(ls)] => ls.as_slice(),
        [SNode::Stmts(head), SNode::Stmts(tail)]
            if matches!(tail.as_slice(), [Leaf::Raw(Stmt::PhiAssign { .. })]) =>
        {
            let mut v = Vec::with_capacity(head.len() + tail.len());
            v.extend(head.iter().cloned());
            v.extend(tail.iter().cloned());
            owned_leaves = v;
            owned_leaves.as_slice()
        }
        _ => return None,
    };
    let last = leaves.last()?;
    let Leaf::Raw(Stmt::PhiAssign {
        target,
        value,
        exceptional: false,
        ..
    }) = last
    else {
        return None;
    };
    if target != phi || !expr_is_fold_safe(value) {
        return None;
    }
    if leaves.len() == 1 {
        return Some(value.clone());
    }

    // Multi-leaf arm: every preceding leaf must be an arm-private immutable
    // `Stmt::Declare` whose expression is fold-safe (never drop `Elided` or
    // `Fallback` comments across branch boundaries).
    let arm_reads = count_reads_in_arm_leaves(leaves);
    for l in &leaves[..leaves.len() - 1] {
        let Leaf::Raw(Stmt::Declare {
            name,
            mutable: false,
            value: dval,
            ..
        }) = l
        else {
            return None;
        };
        let rcount = arm_reads.get(name).copied().unwrap_or(0);
        if !census.is_arm_private_const(name, rcount) || !expr_is_fold_safe(dval) {
            return None;
        }
    }

    let mut scratch = vec![SNode::Stmts(leaves.to_vec())];
    crate::folds::calls_and_this::fold_calls_and_leftmost_temps(&mut scratch);
    let [SNode::Stmts(folded_leaves)] = scratch.as_slice() else {
        return None;
    };
    if folded_leaves.len() != 1 {
        return None;
    }
    match &folded_leaves[0] {
        Leaf::Raw(Stmt::PhiAssign {
            target: ft,
            value: fv,
            exceptional: false,
            ..
        }) if ft == phi && expr_is_fold_safe(fv) => Some(fv.clone()),
        _ => None,
    }
}

fn fold_diamonds_in_seq(seq: &mut Vec<SNode>, census: &mut DiamondCensus) {
    if seq.len() < 2 {
        return;
    }
    let mut i = 0usize;
    while i + 1 < seq.len() {
        let matched = match (&seq[i], &seq[i + 1]) {
            (
                SNode::If {
                    cond,
                    then,
                    otherwise,
                },
                SNode::Stmts(next_leaves),
            ) if !then.is_empty() && !otherwise.is_empty() && expr_is_fold_safe(cond) => {
                match next_leaves.first() {
                    Some(Leaf::Raw(Stmt::PhiDecl {
                        name: phi,
                        value_id,
                    })) if census.is_two_arm_only_phi(phi) => {
                        if let Some(then_val) = try_reduce_phi_arm(then, phi, census)
                            && let Some(else_val) = try_reduce_phi_arm(otherwise, phi, census)
                        {
                            let folded = classify_phi_diamond(cond, &then_val, &else_val);
                            Some((phi.clone(), *value_id, folded))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        if let Some((phi_name, phi_vid, folded_expr)) = matched {
            unrecord_if_node_in_census(&seq[i], census);
            census.record_expr(&folded_expr, false);
            if let SNode::Stmts(next_leaves) = &mut seq[i + 1]
                && !next_leaves.is_empty()
            {
                next_leaves[0] = Leaf::Raw(Stmt::Declare {
                    name: phi_name.clone(),
                    mutable: false,
                    value: folded_expr,
                    value_id: phi_vid,
                });
            }
            census.phi_decl_counts.remove(&phi_name);
            census.non_const_writes.remove(&phi_name);
            census.const_decl_counts.insert(phi_name, 1);
            seq.remove(i);
            if i > 0
                && matches!(seq.get(i - 1), Some(SNode::Stmts(_)))
                && matches!(seq.get(i), Some(SNode::Stmts(_)))
            {
                let mut removed = seq.remove(i);
                if let (SNode::Stmts(tail_leaves), Some(SNode::Stmts(head_leaves))) =
                    (&mut removed, seq.get_mut(i - 1))
                {
                    head_leaves.append(tail_leaves);
                }
            }
            i = i.saturating_sub(1);
            continue;
        }
        i += 1;
    }
}

fn unrecord_expr_reads(root: &Expr, read_counts: &mut HashMap<String, usize>) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                if let Some(c) = read_counts.get_mut(n) {
                    *c = c.saturating_sub(1);
                }
            }
            Expr::Call {
                callee,
                this: Some(t),
                args,
                kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            } if is_member_callee_on(callee, t) => {
                stack.extend(args.iter());
                stack.push(callee);
                continue;
            }
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
}

fn unrecord_if_node_in_census(node: &SNode, census: &mut DiamondCensus) {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = node
    else {
        return;
    };
    unrecord_expr_reads(cond, &mut census.read_counts);
    for arm in [then, otherwise] {
        for n in arm {
            if let SNode::Stmts(leaves) = n {
                for l in leaves {
                    if let Leaf::Raw(Stmt::Declare {
                        name,
                        mutable: false,
                        ..
                    }) = l
                    {
                        census.const_decl_counts.remove(name);
                    }
                    for e in leaf_exprs(l) {
                        unrecord_expr_reads(e, &mut census.read_counts);
                    }
                }
            }
        }
    }
}

fn peel_truthiness(mut e: &Expr) -> &Expr {
    while let Expr::Unary {
        op: UnOp::IsTrue | UnOp::JumpNez,
        operand,
    } = e
    {
        e = operand;
    }
    e
}

fn clean_condition_expr(raw: &Expr) -> Expr {
    let peeled = peel_truthiness(raw);
    match peeled {
        Expr::Unary {
            op: UnOp::IsFalse | UnOp::JumpEqz,
            operand,
        } => negate(peel_truthiness(operand)),
        _ => peeled.clone(),
    }
}

fn is_pure_atom(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Lit(_)
            | Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::NewTarget
            | Expr::GlobalThis
            | Expr::Arguments
    )
}

fn is_boolean_valued(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(Lit::Bool(_))
            | Expr::Compare { .. }
            | Expr::PrivateTest { .. }
            | Expr::Delete { .. }
            | Expr::Unary {
                op: UnOp::LogicalNot | UnOp::IsTrue | UnOp::IsFalse | UnOp::JumpNez | UnOp::JumpEqz,
                ..
            } => {}
            Expr::Logical {
                op: LogicalOp::And | LogicalOp::Or,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            _ => return false,
        }
    }
    true
}

/// Produce a value-safe boolean (`true`/`false`) expression equal to `!!raw`
/// (`invert == false`) or `!raw` (`invert == true`) without unwrapping
/// `UnOp::LogicalNot(inner)` unless `inner` is itself boolean-valued, and never
/// inverting IEEE-754 NaN-sensitive relational comparisons (`<`, `<=`, `>`, `>=`).
fn boolean_value_expr(raw: &Expr, invert: bool) -> Expr {
    let mut cur = raw;
    let mut neg = invert;
    loop {
        match cur {
            Expr::Unary {
                op: UnOp::IsTrue | UnOp::JumpNez,
                operand,
            } => {
                cur = operand;
            }
            Expr::Unary {
                op: UnOp::IsFalse | UnOp::JumpEqz | UnOp::LogicalNot,
                operand,
            } => {
                neg = !neg;
                cur = operand;
            }
            _ => break,
        }
    }
    if neg {
        if let Expr::Compare { op, left, right } = cur {
            let flipped = match op {
                CmpOp::Eq => Some(CmpOp::NotEq),
                CmpOp::NotEq => Some(CmpOp::Eq),
                CmpOp::StrictEq => Some(CmpOp::StrictNotEq),
                CmpOp::StrictNotEq => Some(CmpOp::StrictEq),
                CmpOp::Less
                | CmpOp::GreaterEq
                | CmpOp::Greater
                | CmpOp::LessEq
                | CmpOp::In
                | CmpOp::InstanceOf => None,
            };
            if let Some(fop) = flipped {
                return Expr::Compare {
                    op: fop,
                    left: left.clone(),
                    right: right.clone(),
                };
            }
        }
        Expr::Unary {
            op: UnOp::LogicalNot,
            operand: Box::new(cur.clone()),
        }
    } else if is_boolean_valued(cur) {
        cur.clone()
    } else {
        Expr::Unary {
            op: UnOp::LogicalNot,
            operand: Box::new(Expr::Unary {
                op: UnOp::LogicalNot,
                operand: Box::new(cur.clone()),
            }),
        }
    }
}

fn is_null_or_undef_lit(e: &Expr) -> Option<bool> {
    match e {
        Expr::Lit(Lit::Null) => Some(true),
        Expr::Lit(Lit::Undefined) => Some(false),
        Expr::Ident(s) if s == "undefined" => Some(false),
        _ => None,
    }
}

fn match_strict_null_or_undef_cmp(e: &Expr) -> Option<(&Expr, bool, bool)> {
    let Expr::Compare { op, left, right } = peel_truthiness(e) else {
        return None;
    };
    let is_eq = match op {
        CmpOp::StrictEq => true,
        CmpOp::StrictNotEq => false,
        _ => return None,
    };
    if let Some(is_null) = is_null_or_undef_lit(right)
        && is_pure_atom(left)
    {
        return Some((left, is_null, is_eq));
    }
    if let Some(is_null) = is_null_or_undef_lit(left)
        && is_pure_atom(right)
    {
        return Some((right, is_null, is_eq));
    }
    None
}

fn match_loose_nullish_cmp(e: &Expr) -> Option<(&Expr, bool)> {
    let Expr::Compare { op, left, right } = peel_truthiness(e) else {
        return None;
    };
    let is_eq = match op {
        CmpOp::Eq => true,
        CmpOp::NotEq => false,
        _ => return None,
    };
    if is_null_or_undef_lit(right).is_some() && is_pure_atom(left) {
        return Some((left, is_eq));
    }
    if is_null_or_undef_lit(left).is_some() && is_pure_atom(right) {
        return Some((right, is_eq));
    }
    None
}

enum FallbackMatch<'a> {
    Expr(&'a Expr),
    Bool(bool),
}

impl FallbackMatch<'_> {
    fn matches_expr(&self, other: &Expr) -> bool {
        match self {
            FallbackMatch::Expr(e) => *e == other,
            FallbackMatch::Bool(b) => matches!(other, Expr::Lit(Lit::Bool(ob)) if ob == b),
        }
    }
}

fn match_inner_strict_half<'a>(
    branch: &'a Expr,
    x: &Expr,
    want_is_null: bool,
) -> Option<(FallbackMatch<'a>, &'a Expr)> {
    match branch {
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            let (cx, is_null, is_eq) = match_strict_null_or_undef_cmp(cond)?;
            if cx != x || is_null != want_is_null {
                return None;
            }
            if is_eq {
                Some((FallbackMatch::Expr(then_expr), else_expr))
            } else {
                Some((FallbackMatch::Expr(else_expr), then_expr))
            }
        }
        Expr::Logical {
            op: LogicalOp::And,
            left,
            right,
        } => {
            let (cx, is_null, is_eq) = match_strict_null_or_undef_cmp(left)?;
            if cx == x && is_null == want_is_null && !is_eq {
                Some((FallbackMatch::Bool(false), right))
            } else {
                None
            }
        }
        Expr::Logical {
            op: LogicalOp::Or,
            left,
            right,
        } => {
            let (cx, is_null, is_eq) = match_strict_null_or_undef_cmp(left)?;
            if cx == x && is_null == want_is_null && is_eq {
                Some((FallbackMatch::Bool(true), right))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_nullish_diamond(
    raw_cond: &Expr,
    then_val: &Expr,
    else_val: &Expr,
) -> Option<(Expr, Expr, Expr)> {
    let mut cond = peel_truthiness(raw_cond);
    let mut t_val = then_val;
    let mut f_val = else_val;
    while let Expr::Unary {
        op: UnOp::LogicalNot | UnOp::IsFalse | UnOp::JumpEqz,
        operand,
    } = cond
    {
        cond = peel_truthiness(operand);
        std::mem::swap(&mut t_val, &mut f_val);
    }

    if let Some((x, is_eq)) = match_loose_nullish_cmp(cond) {
        return if is_eq {
            Some((x.clone(), t_val.clone(), f_val.clone()))
        } else {
            Some((x.clone(), f_val.clone(), t_val.clone()))
        };
    }

    if let Expr::Logical { op, left, right } = cond
        && let (Some((x1, n1, eq1)), Some((x2, n2, eq2))) = (
            match_strict_null_or_undef_cmp(left),
            match_strict_null_or_undef_cmp(right),
        )
        && x1 == x2
        && n1 != n2
    {
        match (op, eq1, eq2) {
            (LogicalOp::Or, true, true) => {
                return Some((x1.clone(), t_val.clone(), f_val.clone()));
            }
            (LogicalOp::And, false, false) => {
                return Some((x1.clone(), f_val.clone(), t_val.clone()));
            }
            _ => {}
        }
    }

    if let Some((x, is_null, is_eq)) = match_strict_null_or_undef_cmp(cond) {
        if is_eq {
            if let Some((fb2, non_null)) = match_inner_strict_half(f_val, x, !is_null)
                && fb2.matches_expr(t_val)
            {
                return Some((x.clone(), t_val.clone(), non_null.clone()));
            }
        } else if let Some((fb2, non_null)) = match_inner_strict_half(t_val, x, !is_null)
            && fb2.matches_expr(f_val)
        {
            return Some((x.clone(), f_val.clone(), non_null.clone()));
        }
    }

    None
}

fn extract_optional_chain_from(base_atom: &Expr, expr: &Expr) -> Option<Vec<OptionalStep>> {
    let mut rev_steps: Vec<OptionalStep> = Vec::new();
    let mut cur = expr;
    loop {
        if cur == base_atom {
            if rev_steps.is_empty() {
                return None;
            }
            rev_steps.reverse();
            rev_steps[0].set_optional_true();
            return Some(rev_steps);
        }
        match cur {
            Expr::PropName {
                object,
                name,
                dot_legal,
            } => {
                rev_steps.push(OptionalStep::PropName {
                    optional: false,
                    name: name.clone(),
                    dot_legal: *dot_legal,
                });
                cur = object;
            }
            Expr::PropIndex { object, index: k } | Expr::PropDyn { object, key: k } => {
                rev_steps.push(OptionalStep::PropDyn {
                    optional: false,
                    key: k.clone(),
                });
                cur = object;
            }
            Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            } => {
                if crate::folds::expr_is_property_ref(callee) {
                    return None;
                }
                rev_steps.push(OptionalStep::Call {
                    optional: false,
                    args: args.clone(),
                });
                cur = callee;
            }
            Expr::Call {
                callee,
                this: Some(t),
                args,
                kind: erek_ir::op::CallKind::Direct | erek_ir::op::CallKind::Dynamic,
            } => match callee.as_ref() {
                Expr::PropName {
                    object,
                    name,
                    dot_legal,
                } if object.as_ref() == t.as_ref() => {
                    rev_steps.push(OptionalStep::Call {
                        optional: false,
                        args: args.clone(),
                    });
                    rev_steps.push(OptionalStep::PropName {
                        optional: false,
                        name: name.clone(),
                        dot_legal: *dot_legal,
                    });
                    cur = object;
                }
                Expr::PropIndex { object, index: k } | Expr::PropDyn { object, key: k }
                    if object.as_ref() == t.as_ref() =>
                {
                    rev_steps.push(OptionalStep::Call {
                        optional: false,
                        args: args.clone(),
                    });
                    rev_steps.push(OptionalStep::PropDyn {
                        optional: false,
                        key: k.clone(),
                    });
                    cur = object;
                }
                _ => return None,
            },
            Expr::OptionalChain { base, steps } => {
                if !rev_steps.is_empty()
                    || (matches!(steps.first(), Some(OptionalStep::Call { .. }))
                        && crate::folds::expr_is_property_ref(base))
                {
                    return None;
                }
                for st in steps.iter().rev() {
                    rev_steps.push(st.clone());
                }
                cur = base;
            }
            _ => return None,
        }
    }
}

impl OptionalStep {
    fn set_optional_true(&mut self) {
        match self {
            OptionalStep::PropName { optional, .. }
            | OptionalStep::PropDyn { optional, .. }
            | OptionalStep::Call { optional, .. } => *optional = true,
        }
    }
}

fn classify_phi_diamond(raw_cond: &Expr, then_val: &Expr, else_val: &Expr) -> Expr {
    if let Some((x, nullish_val, non_nullish_val)) =
        match_nullish_diamond(raw_cond, then_val, else_val)
    {
        if non_nullish_val == x {
            return Expr::Logical {
                op: LogicalOp::Nullish,
                left: Box::new(x),
                right: Box::new(nullish_val),
            };
        }
        if matches!(nullish_val, Expr::Lit(Lit::Undefined))
            && let Some(steps) = extract_optional_chain_from(&x, &non_nullish_val)
        {
            return Expr::OptionalChain {
                base: Box::new(x),
                steps,
            };
        }
    }

    let peeled = peel_truthiness(raw_cond);
    let cond_is_bool = is_boolean_valued(peeled);

    if cond_is_bool {
        if matches!(then_val, Expr::Lit(Lit::Bool(true)))
            && matches!(else_val, Expr::Lit(Lit::Bool(false)))
        {
            return boolean_value_expr(raw_cond, false);
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(false)))
            && matches!(else_val, Expr::Lit(Lit::Bool(true)))
        {
            return boolean_value_expr(raw_cond, true);
        }
    }

    {
        let mut pos_cond = peeled;
        let mut t_arm = then_val;
        let mut f_arm = else_val;
        while let Expr::Unary {
            op: UnOp::LogicalNot | UnOp::IsFalse | UnOp::JumpEqz,
            operand,
        } = pos_cond
        {
            pos_cond = peel_truthiness(operand);
            std::mem::swap(&mut t_arm, &mut f_arm);
        }
        if is_pure_atom(pos_cond) {
            if f_arm == pos_cond {
                return Expr::Logical {
                    op: LogicalOp::And,
                    left: Box::new(pos_cond.clone()),
                    right: Box::new(t_arm.clone()),
                };
            }
            if t_arm == pos_cond {
                return Expr::Logical {
                    op: LogicalOp::Or,
                    left: Box::new(pos_cond.clone()),
                    right: Box::new(f_arm.clone()),
                };
            }
        }
    }

    if cond_is_bool {
        if matches!(else_val, Expr::Lit(Lit::Bool(false))) {
            return Expr::Logical {
                op: LogicalOp::And,
                left: Box::new(boolean_value_expr(raw_cond, false)),
                right: Box::new(then_val.clone()),
            };
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(true))) {
            return Expr::Logical {
                op: LogicalOp::Or,
                left: Box::new(boolean_value_expr(raw_cond, false)),
                right: Box::new(else_val.clone()),
            };
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(false))) {
            return Expr::Logical {
                op: LogicalOp::And,
                left: Box::new(boolean_value_expr(raw_cond, true)),
                right: Box::new(else_val.clone()),
            };
        }
        if matches!(else_val, Expr::Lit(Lit::Bool(true))) {
            return Expr::Logical {
                op: LogicalOp::Or,
                left: Box::new(boolean_value_expr(raw_cond, true)),
                right: Box::new(then_val.clone()),
            };
        }
    }

    Expr::Conditional {
        cond: Box::new(clean_condition_expr(raw_cond)),
        then_expr: Box::new(then_val.clone()),
        else_expr: Box::new(else_val.clone()),
    }
}
