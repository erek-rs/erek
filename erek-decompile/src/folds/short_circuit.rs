//! Stage-B phi-diamond desugaring for nullish coalescing (`??`), optional
//! chaining (`?.`), short-circuit logical (`&&`, `||`), boolean identities, and
//! ternary conditionals (`?:`) (`Issue #35` Wave 2B).
//!
//! All tree traversals, expression classifiers, and optional-chain spine
//! extractors run on explicit heap workstacks (`Vec`) — zero recursion.

use std::collections::{HashMap, HashSet};

use erek_ir::id::ValueId;
use erek_ir::op::{CmpOp, UnOp};

use crate::expr::{Expr, Lit, LogicalOp, OptionalStep};
use crate::folds::{TryProvArena, fold_snode_vecs_postorder, leaf_exprs, push_expr_children};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode, negate};

fn count_sc_ops(root: &Expr) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if matches!(
            e,
            Expr::Logical { .. } | Expr::Conditional { .. } | Expr::OptionalChain { .. }
        ) {
            count += 1;
        }
        push_expr_children(e, &mut stack);
    }
    count
}

/// Fold eligible 2-arm `SNode::If` + `Stmt::PhiDecl` diamonds bottom-up into
/// [`Expr::Logical`], [`Expr::OptionalChain`], [`Expr::Conditional`], or
/// boolean conditions.
pub(crate) fn fold_short_circuit_and_optional(nodes: &mut Vec<SNode>) {
    fold_short_circuit_and_optional_with_prov(nodes, None);
}

pub(crate) fn fold_short_circuit_and_optional_with_prov(
    nodes: &mut Vec<SNode>,
    mut try_prov: Option<&mut TryProvArena>,
) {
    if let Some(tp) = try_prov.as_deref_mut() {
        tp.has_short_circuit_prov = true;
    }
    let mut census = DiamondCensus::collect(nodes);
    if census.phi_decl_counts.is_empty() {
        return;
    }
    fold_snode_vecs_postorder(nodes, |seq| {
        fold_diamonds_in_seq(
            seq,
            &mut census,
            try_prov
                .as_deref_mut()
                .map(|tp| &mut tp.folded_phi_diamond_sc_delta),
        );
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
        let mut ch_buf: Vec<&Expr> = Vec::new();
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
                    ch_buf.clear();
                    push_expr_children(cur, &mut ch_buf);
                    for &c in &ch_buf {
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
            _ => push_expr_children(cur, &mut stack),
        }
    }
    true
}

fn count_reads_in_arm_leaves(leaves: &[Leaf]) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut stack = Vec::new();
    for l in leaves {
        for e in leaf_exprs(l) {
            stack.clear();
            stack.push(e);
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
                push_expr_children(cur, &mut stack);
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

fn fold_diamonds_in_seq(
    seq: &mut Vec<SNode>,
    census: &mut DiamondCensus,
    mut folded_phi_deltas: Option<&mut HashMap<ValueId, isize>>,
) {
    if seq.len() < 2 {
        return;
    }
    let mut out: Vec<SNode> = Vec::with_capacity(seq.len());
    let mut iter = std::mem::take(seq).into_iter().peekable();
    while let Some(cur) = iter.next() {
        let matched = match (&cur, iter.peek()) {
            (
                SNode::If {
                    cond,
                    then,
                    otherwise,
                },
                Some(SNode::Stmts(next_leaves)),
            ) if !then.is_empty() && !otherwise.is_empty() && expr_is_fold_safe(cond) => {
                match next_leaves.first() {
                    Some(Leaf::Raw(Stmt::PhiDecl {
                        name: phi,
                        value_id,
                    })) if census.is_two_arm_only_phi(phi) => {
                        if let Some(then_val) = try_reduce_phi_arm(then, phi, census)
                            && let Some(else_val) = try_reduce_phi_arm(otherwise, phi, census)
                        {
                            let (folded, delta) = classify_phi_diamond(cond, &then_val, &else_val);
                            Some((phi.clone(), *value_id, folded, delta))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        if let Some((phi_name, phi_vid, folded_expr, sc_delta)) = matched {
            if let Some(deltas) = folded_phi_deltas.as_deref_mut() {
                deltas.insert(phi_vid, sc_delta);
            }
            unrecord_if_node_in_census(&cur, census);
            census.record_expr(&folded_expr, false);
            census.phi_decl_counts.remove(&phi_name);
            census.non_const_writes.remove(&phi_name);
            census.const_decl_counts.insert(phi_name.clone(), 1);
            if let Some(mut next_node) = iter.next()
                && let SNode::Stmts(next_leaves) = &mut next_node
            {
                if !next_leaves.is_empty() {
                    next_leaves[0] = Leaf::Raw(Stmt::Declare {
                        name: phi_name,
                        mutable: false,
                        value: folded_expr,
                        value_id: phi_vid,
                    });
                }
                if let Some(SNode::Stmts(head_leaves)) = out.last_mut() {
                    head_leaves.append(next_leaves);
                } else {
                    out.push(next_node);
                }
            }
            continue;
        }

        out.push(cur);
    }
    *seq = out;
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
        push_expr_children(cur, &mut stack);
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
) -> Option<(Expr, Expr, Expr, usize)> {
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
            Some((x.clone(), t_val.clone(), f_val.clone(), 0))
        } else {
            Some((x.clone(), f_val.clone(), t_val.clone(), 0))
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
                return Some((x1.clone(), t_val.clone(), f_val.clone(), 1));
            }
            (LogicalOp::And, false, false) => {
                return Some((x1.clone(), f_val.clone(), t_val.clone(), 1));
            }
            _ => {}
        }
    }

    if let Some((x, is_null, is_eq)) = match_strict_null_or_undef_cmp(cond) {
        if is_eq {
            if let Some((fb2, non_null)) = match_inner_strict_half(f_val, x, !is_null)
                && fb2.matches_expr(t_val)
            {
                let absorbed = 1 + match fb2 {
                    FallbackMatch::Expr(_) => count_sc_ops(t_val),
                    FallbackMatch::Bool(_) => 0,
                };
                return Some((x.clone(), t_val.clone(), non_null.clone(), absorbed));
            }
        } else if let Some((fb2, non_null)) = match_inner_strict_half(t_val, x, !is_null)
            && fb2.matches_expr(f_val)
        {
            let absorbed = 1 + match fb2 {
                FallbackMatch::Expr(_) => count_sc_ops(f_val),
                FallbackMatch::Bool(_) => 0,
            };
            return Some((x.clone(), f_val.clone(), non_null.clone(), absorbed));
        }
    }

    None
}

fn extract_optional_chain_from(
    base_atom: &Expr,
    expr: &Expr,
) -> Option<(Vec<OptionalStep>, usize)> {
    let mut rev_steps: Vec<OptionalStep> = Vec::new();
    let mut absorbed_sc = 0usize;
    let mut cur = expr;
    loop {
        if cur == base_atom {
            if rev_steps.is_empty() {
                return None;
            }
            rev_steps.reverse();
            rev_steps[0].set_optional_true();
            return Some((rev_steps, absorbed_sc));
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
                    absorbed_sc += count_sc_ops(t);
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
                    absorbed_sc += count_sc_ops(t);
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
                absorbed_sc += 1;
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

/// Classify a 2-arm phi diamond into its folded surface expression and net
/// short-circuit/conditional operator delta.
///
/// The shallow operator-delta arithmetic itself is `O(1)` (`1 - absorbed_sc`,
/// `0`, or `1`), without rescanning surviving pass-through child subtrees;
/// `count_sc_ops` is traversed only on absorbed duplicate nullish fallbacks
/// (`FallbackMatch::Expr`) or duplicated method-call receivers (`this: Some(t)`).
fn classify_phi_diamond(raw_cond: &Expr, then_val: &Expr, else_val: &Expr) -> (Expr, isize) {
    if let Some((x, nullish_val, non_nullish_val, absorbed_sc)) =
        match_nullish_diamond(raw_cond, then_val, else_val)
    {
        if non_nullish_val == x {
            return (
                Expr::Logical {
                    op: LogicalOp::Nullish,
                    left: Box::new(x),
                    right: Box::new(nullish_val),
                },
                1 - (absorbed_sc as isize),
            );
        }
        if matches!(nullish_val, Expr::Lit(Lit::Undefined))
            && let Some((steps, chain_absorbed_sc)) =
                extract_optional_chain_from(&x, &non_nullish_val)
        {
            return (
                Expr::OptionalChain {
                    base: Box::new(x),
                    steps,
                },
                1 - ((absorbed_sc + chain_absorbed_sc) as isize),
            );
        }
    }

    let peeled = peel_truthiness(raw_cond);
    let cond_is_bool = is_boolean_valued(peeled);

    if cond_is_bool {
        if matches!(then_val, Expr::Lit(Lit::Bool(true)))
            && matches!(else_val, Expr::Lit(Lit::Bool(false)))
        {
            return (boolean_value_expr(raw_cond, false), 0);
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(false)))
            && matches!(else_val, Expr::Lit(Lit::Bool(true)))
        {
            return (boolean_value_expr(raw_cond, true), 0);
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
                return (
                    Expr::Logical {
                        op: LogicalOp::And,
                        left: Box::new(pos_cond.clone()),
                        right: Box::new(t_arm.clone()),
                    },
                    1,
                );
            }
            if t_arm == pos_cond {
                return (
                    Expr::Logical {
                        op: LogicalOp::Or,
                        left: Box::new(pos_cond.clone()),
                        right: Box::new(f_arm.clone()),
                    },
                    1,
                );
            }
        }
    }

    if cond_is_bool {
        if matches!(else_val, Expr::Lit(Lit::Bool(false))) {
            return (
                Expr::Logical {
                    op: LogicalOp::And,
                    left: Box::new(boolean_value_expr(raw_cond, false)),
                    right: Box::new(then_val.clone()),
                },
                1,
            );
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(true))) {
            return (
                Expr::Logical {
                    op: LogicalOp::Or,
                    left: Box::new(boolean_value_expr(raw_cond, false)),
                    right: Box::new(else_val.clone()),
                },
                1,
            );
        }
        if matches!(then_val, Expr::Lit(Lit::Bool(false))) {
            return (
                Expr::Logical {
                    op: LogicalOp::And,
                    left: Box::new(boolean_value_expr(raw_cond, true)),
                    right: Box::new(else_val.clone()),
                },
                1,
            );
        }
        if matches!(else_val, Expr::Lit(Lit::Bool(true))) {
            return (
                Expr::Logical {
                    op: LogicalOp::Or,
                    left: Box::new(boolean_value_expr(raw_cond, true)),
                    right: Box::new(then_val.clone()),
                },
                1,
            );
        }
    }

    (
        Expr::Conditional {
            cond: Box::new(clean_condition_expr(raw_cond)),
            then_expr: Box::new(then_val.clone()),
            else_expr: Box::new(else_val.clone()),
        },
        1,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_ir::op::CallKind;

    fn assert_exact_sc_delta(cond: &Expr, then_val: &Expr, else_val: &Expr) -> Expr {
        let pre = count_sc_ops(cond) + count_sc_ops(then_val) + count_sc_ops(else_val);
        let (folded, delta) = classify_phi_diamond(cond, then_val, else_val);
        let post = count_sc_ops(&folded);
        assert_eq!(
            delta,
            (post as isize) - (pre as isize),
            "shallow sc delta mismatch on cond={cond:?}, then={then_val:?}, else={else_val:?} -> folded={folded:?}"
        );
        folded
    }

    #[test]
    fn shallow_phi_diamond_sc_delta_matches_exact_tree_count_across_all_branches() {
        let x = Expr::Ident("x".to_string());
        let y = Expr::Ident("y".to_string());
        let z = Expr::Ident("z".to_string());
        let sc_rhs = Expr::Logical {
            op: LogicalOp::Or,
            left: Box::new(y.clone()),
            right: Box::new(z.clone()),
        };

        // 1. Loose nullish `x == null ? (y || z) : x` -> `x ?? (y || z)` (`delta == 1`).
        let loose_cond = Expr::Compare {
            op: CmpOp::Eq,
            left: Box::new(x.clone()),
            right: Box::new(Expr::Lit(Lit::Null)),
        };
        let _ = assert_exact_sc_delta(&loose_cond, &sc_rhs, &x);

        // 2. Compound strict nullish `(x === null || x === undefined) ? (y || z) : x` (`delta == 0`).
        let strict_null = Expr::Compare {
            op: CmpOp::StrictEq,
            left: Box::new(x.clone()),
            right: Box::new(Expr::Lit(Lit::Null)),
        };
        let strict_undef = Expr::Compare {
            op: CmpOp::StrictEq,
            left: Box::new(x.clone()),
            right: Box::new(Expr::Lit(Lit::Undefined)),
        };
        let compound_nullish = Expr::Logical {
            op: LogicalOp::Or,
            left: Box::new(strict_null.clone()),
            right: Box::new(strict_undef.clone()),
        };
        let _ = assert_exact_sc_delta(&compound_nullish, &sc_rhs, &x);

        // 3. Nested 2-stage strict nullish absorbing duplicate fallback `(y || z)` (`delta == -1`).
        let inner_half = Expr::Conditional {
            cond: Box::new(strict_undef.clone()),
            then_expr: Box::new(sc_rhs.clone()),
            else_expr: Box::new(x.clone()),
        };
        let _ = assert_exact_sc_delta(&strict_null, &sc_rhs, &inner_half);

        // 4. Chained optional chain `x?.a?.b` + method call with duplicated `this: Some(t)` containing ternary arg.
        let inner_opt = Expr::OptionalChain {
            base: Box::new(Expr::PropName {
                object: Box::new(x.clone()),
                name: "a".to_string(),
                dot_legal: true,
            }),
            steps: vec![OptionalStep::PropName {
                optional: true,
                name: "b".to_string(),
                dot_legal: true,
            }],
        };
        // Note: `inner_opt` has base `x.a`; test merging `OptionalChain { base: x, steps: [.a, ?.b] }` directly:
        let direct_inner_opt = Expr::OptionalChain {
            base: Box::new(x.clone()),
            steps: vec![
                OptionalStep::PropName {
                    optional: true,
                    name: "a".to_string(),
                    dot_legal: true,
                },
                OptionalStep::PropName {
                    optional: false,
                    name: "b".to_string(),
                    dot_legal: true,
                },
            ],
        };
        let _ = inner_opt;
        let _ = assert_exact_sc_delta(&loose_cond, &Expr::Lit(Lit::Undefined), &direct_inner_opt);

        let tern_arg = Expr::Conditional {
            cond: Box::new(y.clone()),
            then_expr: Box::new(Expr::Lit(Lit::Int64(1))),
            else_expr: Box::new(Expr::Lit(Lit::Int64(2))),
        };
        let recv_with_sc = Expr::Call {
            callee: Box::new(Expr::PropName {
                object: Box::new(x.clone()),
                name: "foo".to_string(),
                dot_legal: true,
            }),
            this: Some(Box::new(x.clone())),
            args: vec![tern_arg],
            kind: CallKind::Direct,
        };
        let chained_method = Expr::Call {
            callee: Box::new(Expr::PropName {
                object: Box::new(recv_with_sc.clone()),
                name: "bar".to_string(),
                dot_legal: true,
            }),
            this: Some(Box::new(recv_with_sc)),
            args: Vec::new(),
            kind: CallKind::Direct,
        };
        let _ = assert_exact_sc_delta(&loose_cond, &Expr::Lit(Lit::Undefined), &chained_method);

        // 5. Boolean identity, pure-atom `&&`/`||`, boolean-cond `&&`/`||`, and fallback ternary.
        let cmp_cond = Expr::Compare {
            op: CmpOp::Less,
            left: Box::new(y.clone()),
            right: Box::new(z.clone()),
        };
        let _ = assert_exact_sc_delta(
            &cmp_cond,
            &Expr::Lit(Lit::Bool(true)),
            &Expr::Lit(Lit::Bool(false)),
        );
        let _ = assert_exact_sc_delta(
            &cmp_cond,
            &Expr::Lit(Lit::Bool(false)),
            &Expr::Lit(Lit::Bool(true)),
        );
        let _ = assert_exact_sc_delta(&x, &sc_rhs, &x);
        let _ = assert_exact_sc_delta(&x, &x, &sc_rhs);
        let _ = assert_exact_sc_delta(&cmp_cond, &sc_rhs, &Expr::Lit(Lit::Bool(false)));
        let _ = assert_exact_sc_delta(&cmp_cond, &Expr::Lit(Lit::Bool(true)), &sc_rhs);
        let _ = assert_exact_sc_delta(&cmp_cond, &y, &z);

        // 6. 512-deep nested phi-diamond sequence folds in linear time with exact per-phi deltas.
        let depth = 512u32;
        let join_bid = erek_ir::id::BlockId::new(0);
        let mut leaf_expr = Expr::Ident("seed".to_string());
        let mut seq: Vec<SNode> = Vec::new();
        for k in 0..depth {
            let pname = format!("p{k}");
            let vid = ValueId::new(10_000 + k);
            seq.push(SNode::If {
                cond: Expr::Ident(format!("c{k}")),
                then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: pname.clone(),
                    to: join_bid,
                    value: leaf_expr,
                    exceptional: false,
                })])],
                otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: pname.clone(),
                    to: join_bid,
                    value: Expr::Lit(Lit::Int64(i64::from(k))),
                    exceptional: false,
                })])],
            });
            seq.push(SNode::Stmts(vec![Leaf::Raw(Stmt::PhiDecl {
                name: pname.clone(),
                value_id: vid,
            })]));
            leaf_expr = Expr::Ident(pname);
        }
        let mut tp = TryProvArena::default();
        fold_short_circuit_and_optional_with_prov(&mut seq, Some(&mut tp));
        assert_eq!(tp.folded_phi_diamond_sc_delta.len(), depth as usize);
        assert!(tp.folded_phi_diamond_sc_delta.values().all(|&d| d == 1));
    }

    #[test]
    fn sequential_512_phi_diamonds_stream_fold_into_single_stmts_run() {
        let count = 512u32;
        let join_bid = erek_ir::id::BlockId::new(0);
        let mut prev_expr = Expr::Ident("seed".to_string());
        let mut seq: Vec<SNode> = Vec::with_capacity((count as usize) * 2);
        for k in 0..count {
            let pname = format!("seq_phi_{k}");
            let vid = ValueId::new(20_000 + k);
            seq.push(SNode::If {
                cond: Expr::Ident(format!("cond_{k}")),
                then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: pname.clone(),
                    to: join_bid,
                    value: prev_expr,
                    exceptional: false,
                })])],
                otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::PhiAssign {
                    target: pname.clone(),
                    to: join_bid,
                    value: Expr::Lit(Lit::Int64(i64::from(k))),
                    exceptional: false,
                })])],
            });
            seq.push(SNode::Stmts(vec![Leaf::Raw(Stmt::PhiDecl {
                name: pname.clone(),
                value_id: vid,
            })]));
            prev_expr = Expr::Ident(pname);
        }
        let mut tp = TryProvArena::default();
        fold_short_circuit_and_optional_with_prov(&mut seq, Some(&mut tp));
        assert_eq!(seq.len(), 1);
        let SNode::Stmts(leaves) = &seq[0] else {
            panic!("expected single merged SNode::Stmts, got {seq:?}");
        };
        assert_eq!(leaves.len(), count as usize);
        assert!(
            leaves
                .iter()
                .all(|l| matches!(l, Leaf::Raw(Stmt::Declare { mutable: false, .. })))
        );
        assert_eq!(tp.folded_phi_diamond_sc_delta.len(), count as usize);
        assert!(tp.folded_phi_diamond_sc_delta.values().all(|&d| d == 1));
    }
}
