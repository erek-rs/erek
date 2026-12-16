//! Stage-B method `.call`/`.bind` desugaring, single-use leftmost temporary
//! chain folding, dead `new.target` slot elimination, and lexical-`this` arrow
//! closure recovery (`Issue #35` Wave 2A).
//!
//! Every AST and call-graph traversal in this module uses explicit heap
//! workstacks (`Vec`) with cycle guards — zero direct or mutual recursion.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::id::FuncId;
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{CallKind, UnOp};

use crate::consts::ConstMethodRefCache;
use crate::emit::{PreparedFunc, stmt_exprs};
use crate::expr::{ArrayElem, Expr, Lit, ObjEntry};
use crate::folds::{expr_children, expr_children_mut, leaf_exprs, temp_name, walk_stmts_runs_mut};
use crate::legalize::sanitize;
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode};

/// Run per-function Stage-B method `.call`/`.bind` folding and single-use
/// leftmost temporary chain inlining across all `SNode::Stmts` runs in `nodes`.
pub(crate) fn fold_calls_and_leftmost_temps(nodes: &mut [SNode]) {
    fold_calls_and_leftmost_temps_with_params(nodes, &[]);
}

/// Run per-function Stage-B method `.call`/`.bind` folding and single-use
/// leftmost temporary chain inlining with formal parameter names `params`.
pub(crate) fn fold_calls_and_leftmost_temps_with_params(nodes: &mut [SNode], params: &[String]) {
    let mut census = BodyUseCensus::collect(nodes, params);
    if census.total_const_declares == 0 {
        return;
    }
    let max_iters = census.total_const_declares.saturating_add(2);
    for _ in 0..max_iters {
        let mut changed = false;
        walk_stmts_runs_mut(nodes, |leaves| {
            if fold_method_calls_and_binds_in_run(leaves, &mut census) {
                changed = true;
            }
            if fold_leftmost_temps_in_run(leaves, &mut census) {
                changed = true;
            }
        });
        if !changed {
            break;
        }
    }
}

struct BodyUseCensus {
    total_const_declares: usize,
    const_decl_counts: HashMap<String, usize>,
    read_counts: HashMap<String, usize>,
    written_names: HashSet<String>,
    param_names: HashSet<String>,
    local_decl_counts: HashMap<String, usize>,
    non_decl_writes: HashSet<String>,
    closure_or_class_captures: HashSet<String>,
    has_any_closure_or_class: bool,
}

impl BodyUseCensus {
    fn collect(nodes: &[SNode], params: &[String]) -> Self {
        let mut param_names = HashSet::new();
        for p in params {
            let raw = p.strip_prefix("...").unwrap_or(p);
            let clean = sanitize(raw);
            if clean != "this" && !clean.is_empty() {
                param_names.insert(clean);
            }
            if raw != "this" && !raw.is_empty() {
                param_names.insert(raw.to_string());
            }
        }
        let mut out = Self {
            total_const_declares: 0,
            const_decl_counts: HashMap::new(),
            read_counts: HashMap::new(),
            written_names: HashSet::new(),
            param_names,
            local_decl_counts: HashMap::new(),
            non_decl_writes: HashSet::new(),
            closure_or_class_captures: HashSet::new(),
            has_any_closure_or_class: false,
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
                        out.written_names.insert(binding.clone());
                        out.non_decl_writes.insert(binding.clone());
                        out.record_expr(iter, false);
                        nstack.push(body);
                    }
                    SNode::ForIn {
                        binding, obj, body, ..
                    } => {
                        out.written_names.insert(binding.clone());
                        out.non_decl_writes.insert(binding.clone());
                        out.record_expr(obj, false);
                        nstack.push(body);
                    }
                    SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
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
                                out.written_names.insert(b.clone());
                                *out.local_decl_counts.entry(b.clone()).or_insert(0) += 1;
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
                    Stmt::Declare { name, mutable, .. } => {
                        if *mutable {
                            self.written_names.insert(name.clone());
                            *self.local_decl_counts.entry(name.clone()).or_insert(0) += 1;
                        } else {
                            self.total_const_declares += 1;
                            *self.const_decl_counts.entry(name.clone()).or_insert(0) += 1;
                        }
                    }
                    Stmt::CatchBind { name } => {
                        self.written_names.insert(name.clone());
                        *self.local_decl_counts.entry(name.clone()).or_insert(0) += 1;
                    }
                    Stmt::PhiDecl { name, .. } => {
                        self.written_names.insert(name.clone());
                        self.non_decl_writes.insert(name.clone());
                    }
                    Stmt::PhiAssign { target, .. } => {
                        self.written_names.insert(target.clone());
                        self.non_decl_writes.insert(target.clone());
                    }
                    Stmt::LexStore { name, .. } => {
                        self.written_names.insert(name.clone());
                        self.written_names.insert(sanitize(name));
                        self.non_decl_writes.insert(name.clone());
                        self.non_decl_writes.insert(sanitize(name));
                    }
                    Stmt::GlobalStore { name, .. } | Stmt::ModuleStore { name, .. } => {
                        self.written_names.insert(name.clone());
                        self.non_decl_writes.insert(name.clone());
                    }
                    _ => {}
                }
                for e in stmt_exprs(s) {
                    self.record_expr(e, false);
                }
            }
            Leaf::Destructure { obj, keys, rest } => {
                self.written_names.insert(rest.clone());
                *self.local_decl_counts.entry(rest.clone()).or_insert(0) += 1;
                for (_, t) in keys {
                    self.written_names.insert(t.clone());
                    *self.local_decl_counts.entry(t.clone()).or_insert(0) += 1;
                }
                self.record_expr(obj, false);
            }
            Leaf::ObjDestructure { obj, keys, .. } => {
                for (_, t) in keys {
                    self.written_names.insert(t.clone());
                    *self.local_decl_counts.entry(t.clone()).or_insert(0) += 1;
                }
                self.record_expr(obj, false);
            }
            Leaf::Decl { name, value, .. } => {
                self.written_names.insert(name.clone());
                *self.local_decl_counts.entry(name.clone()).or_insert(0) += 1;
                if let Some(v) = value {
                    self.record_expr(v, false);
                }
            }
            Leaf::Assign { target, value } => {
                self.written_names.insert(target.clone());
                self.non_decl_writes.insert(target.clone());
                self.record_expr(value, false);
            }
        }
    }

    /// Count emitted identifier/temp reads in `root`, skipping the duplicate
    /// `Call.this` mirror when `Call` prints as a member call `obj.prop(...)`.
    fn record_expr(&mut self, root: &Expr, in_capture: bool) {
        let mut stack: Vec<(&Expr, bool)> = vec![(root, in_capture)];
        while let Some((cur, cap)) = stack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                    *self.read_counts.entry(n.clone()).or_insert(0) += 1;
                    if cap {
                        self.closure_or_class_captures.insert(n.clone());
                    }
                }
                Expr::Closure { captures, .. } => {
                    self.has_any_closure_or_class = true;
                    for (_, v) in captures {
                        stack.push((v, true));
                    }
                }
                Expr::Class { heritage, .. } => {
                    self.has_any_closure_or_class = true;
                    if let Some(h) = heritage {
                        stack.push((h, true));
                    }
                }
                Expr::Call {
                    callee,
                    this: Some(t),
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } if is_matching_member_callee(callee, t) => {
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

    fn is_single_use_temp(&self, name: &str) -> bool {
        self.const_decl_counts.get(name) == Some(&1)
            && self.read_counts.get(name) == Some(&1)
            && !self.written_names.contains(name)
            && !self.closure_or_class_captures.contains(name)
    }

    /// Whether `name` is provably an unmutated local binding of the current
    /// function (immutable SSA `Declare`, non-reassigned formal parameter, or
    /// single-definition local declaration when no child closure/class exists
    /// to write lexical slots) — never true for free/global/module identifiers.
    fn is_unmutated_local_ident(&self, name: &str) -> bool {
        if self.const_decl_counts.get(name) == Some(&1)
            && !self.written_names.contains(name)
            && !self.closure_or_class_captures.contains(name)
        {
            return true;
        }
        if self.param_names.contains(name)
            && !self.const_decl_counts.contains_key(name)
            && !self.written_names.contains(name)
            && !self.closure_or_class_captures.contains(name)
        {
            return true;
        }
        !self.param_names.contains(name)
            && self.local_decl_counts.get(name) == Some(&1)
            && !self.const_decl_counts.contains_key(name)
            && !self.non_decl_writes.contains(name)
            && !self.has_any_closure_or_class
    }

    fn decrement_read(&mut self, name: &str) {
        if let Some(c) = self.read_counts.get_mut(name) {
            *c = c.saturating_sub(1);
        }
    }
}

fn is_matching_member_callee(callee: &Expr, this_expr: &Expr) -> bool {
    match callee {
        Expr::PropName { object, .. }
        | Expr::PropIndex { object, .. }
        | Expr::PropDyn { object, .. } => object.as_ref() == this_expr,
        Expr::SuperProp { .. } => matches!(this_expr, Expr::Ident(id) if id == "this"),
        _ => false,
    }
}

fn is_pure_expr(root: &Expr, census: &BodyUseCensus) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_)
            | Expr::Temp { .. }
            | Expr::RegExp { .. }
            | Expr::ObjectLit { .. }
            | Expr::ArrayLit { .. }
            | Expr::Closure { .. }
            | Expr::NewTarget
            | Expr::GlobalThis
            | Expr::SelfFunction(_)
            | Expr::Arguments
            | Expr::ModuleNamespace { .. }
            | Expr::SuperMarker => {}
            Expr::Ident(n) if n == "this" || census.is_unmutated_local_ident(n) => {}
            Expr::ObjectBuild { entries } => {
                for en in entries {
                    match en {
                        ObjEntry::KeyValue(_, v) => stack.push(v),
                        _ => return false,
                    }
                }
            }
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    match el {
                        ArrayElem::Item(v) => stack.push(v),
                        ArrayElem::Spread(_) => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn expr_may_invoke_closure(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_)
            | Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::RegExp { .. }
            | Expr::ObjectLit { .. }
            | Expr::ArrayLit { .. }
            | Expr::Closure { .. }
            | Expr::NewTarget
            | Expr::GlobalThis
            | Expr::SelfFunction(_)
            | Expr::Arguments
            | Expr::ModuleNamespace { .. }
            | Expr::SuperMarker => {}
            Expr::Unary {
                op:
                    UnOp::LogicalNot
                    | UnOp::Void
                    | UnOp::TypeOf
                    | UnOp::IsTrue
                    | UnOp::IsFalse
                    | UnOp::JumpNez
                    | UnOp::JumpEqz,
                operand,
            } => stack.push(operand),
            Expr::Compare {
                op: erek_ir::op::CmpOp::StrictEq | erek_ir::op::CmpOp::StrictNotEq,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::ObjectBuild { entries } => {
                for en in entries {
                    match en {
                        ObjEntry::KeyValue(_, v) => stack.push(v),
                        _ => return true,
                    }
                }
            }
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    match el {
                        ArrayElem::Item(v) => stack.push(v),
                        ArrayElem::Spread(_) => return true,
                    }
                }
            }
            _ => return true,
        }
    }
    false
}

fn is_inlinable_rhs(root: &Expr) -> bool {
    if matches!(root, Expr::Closure { .. } | Expr::Class { .. }) {
        return false;
    }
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

fn stmt_contains_closure_or_class(s: &Stmt) -> bool {
    let mut stack: Vec<&Expr> = stmt_exprs(s);
    while let Some(cur) = stack.pop() {
        if matches!(cur, Expr::Closure { .. } | Expr::Class { .. }) {
            return true;
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn is_unmutated_store_object(obj: &Expr, rhs: &Expr, census: &BodyUseCensus) -> bool {
    match obj {
        Expr::Temp { name, .. } => !census.written_names.contains(name),
        Expr::Ident(name) => {
            if name == "this" || census.is_unmutated_local_ident(name) {
                return true;
            }
            if census.written_names.contains(name) {
                return false;
            }
            !expr_may_invoke_closure(rhs)
        }
        _ => false,
    }
}

fn is_unmutated_call_receiver(
    recv: &Expr,
    census: &BodyUseCensus,
    has_intervening_non_pure: bool,
) -> bool {
    match recv {
        Expr::Temp { name, .. } => !census.written_names.contains(name),
        Expr::Ident(name) => {
            if name == "this" || census.is_unmutated_local_ident(name) {
                return true;
            }
            if census.written_names.contains(name) {
                return false;
            }
            !has_intervening_non_pure
        }
        _ => false,
    }
}

/// Extract `(receiver_opt, is_valid_member)` for `const m = recv.prop` /
/// `recv[k]` / `super.prop` when keys (if any) are pure.
fn classify_member_load<'a>(val: &'a Expr, census: &BodyUseCensus) -> Option<Option<&'a Expr>> {
    match val {
        Expr::PropName { object, .. } => Some(Some(object.as_ref())),
        Expr::PropIndex { object, index: k } | Expr::PropDyn { object, key: k }
            if is_pure_expr(k, census) =>
        {
            Some(Some(object.as_ref()))
        }
        Expr::SuperProp {
            name: Some(_),
            key: None,
        } => Some(None),
        Expr::SuperProp {
            name: None,
            key: Some(k),
        } if is_pure_expr(k, census) => Some(None),
        _ => None,
    }
}

fn match_intervening_arg_temps(
    leaves: &[Leaf],
    start: usize,
    end: usize,
    call_args: &[Expr],
    census: &BodyUseCensus,
) -> Option<Vec<(usize, usize)>> {
    let mut non_pure_temps: Vec<(usize, String)> = Vec::new();
    for (offset, leaf) in leaves[start..end].iter().enumerate() {
        let k = start + offset;
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {}
            Leaf::Raw(Stmt::Declare {
                name,
                mutable: false,
                value,
                ..
            }) => {
                if is_pure_expr(value, census) {
                    continue;
                }
                if !census.is_single_use_temp(name) || !is_inlinable_rhs(value) {
                    return None;
                }
                non_pure_temps.push((k, name.clone()));
            }
            Leaf::Decl {
                value: Some(value), ..
            } if is_pure_expr(value, census) => {}
            Leaf::Decl { value: None, .. } => {}
            _ => return None,
        }
    }
    if non_pure_temps.is_empty() {
        return Some(Vec::new());
    }
    let mut placements: Vec<(usize, usize)> = Vec::with_capacity(non_pure_temps.len());
    let mut search_from = 0usize;
    for (leaf_idx, tname) in &non_pure_temps {
        let mut found_arg: Option<usize> = None;
        for (ai, arg) in call_args.iter().enumerate().skip(search_from) {
            if temp_name(arg) == Some(tname.as_str()) {
                found_arg = Some(ai);
                break;
            }
            if !is_pure_expr(arg, census) {
                return None;
            }
        }
        let arg_idx = found_arg?;
        placements.push((*leaf_idx, arg_idx));
        search_from = arg_idx + 1;
    }
    Some(placements)
}

fn is_direct_or_prop_call_on(cur: &Expr, callee_name: &str) -> bool {
    let Expr::Call {
        callee,
        this,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    } = cur
    else {
        return false;
    };
    if temp_name(callee) == Some(callee_name) {
        return true;
    }
    matches!(
        callee.as_ref(),
        Expr::PropName {
            object,
            name,
            dot_legal: true,
        } if name == "call" && temp_name(object) == Some(callee_name)
    ) && this
        .as_deref()
        .is_none_or(|t| temp_name(t) == Some(callee_name))
}

fn find_leftmost_call_in_stmt<'a>(
    stmt: &'a Stmt,
    callee_name: &str,
    census: &BodyUseCensus,
) -> Option<&'a Expr> {
    let mut cur: &Expr = match stmt {
        Stmt::Expr(e)
        | Stmt::Return(Some(e))
        | Stmt::Throw(e)
        | Stmt::Declare { value: e, .. }
        | Stmt::PhiAssign {
            value: e,
            exceptional: false,
            ..
        }
        | Stmt::LexStore { value: e, .. }
        | Stmt::ModuleStore { value: e, .. }
        | Stmt::GlobalStore { value: e, .. } => e,
        Stmt::StoreProp { object, value, .. } => {
            if crate::folds::expr_uses_name(object, callee_name) {
                object
            } else if matches!(object, Expr::Temp { name, .. } if !census.written_names.contains(name))
                || matches!(object, Expr::Ident(n) if n == "this" || census.is_unmutated_local_ident(n))
            {
                value
            } else {
                return None;
            }
        }
        _ => return None,
    };
    loop {
        if is_direct_or_prop_call_on(cur, callee_name) {
            return Some(cur);
        }
        match cur {
            Expr::PropName { object, .. }
            | Expr::PropIndex { object, .. }
            | Expr::PropDyn { object, .. }
            | Expr::PrivateLoad { object, .. } => cur = object,
            Expr::Delete { target } => cur = target,
            Expr::Unary { op, operand } if !matches!(op, UnOp::Inc | UnOp::Dec | UnOp::TypeOf) => {
                cur = operand;
            }
            Expr::Await { value, .. } => cur = value,
            Expr::Binary { left, .. } | Expr::Compare { left, .. } | Expr::Logical { left, .. } => {
                cur = left
            }
            Expr::Conditional { cond, .. } => cur = cond,
            Expr::OptionalChain { base, .. } => cur = base,
            Expr::Call {
                callee,
                this: None,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => cur = callee,
            Expr::Call {
                callee,
                this: Some(t),
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } if is_matching_member_callee(callee, t) => match callee.as_ref() {
                Expr::PropName { object, .. }
                | Expr::PropIndex { object, .. }
                | Expr::PropDyn { object, .. } => cur = object,
                _ => return None,
            },
            _ => return None,
        }
    }
}

fn resync_member_calls_along_spine(root: &mut Expr, matched: &[bool]) {
    for target_k in (0..matched.len()).rev() {
        if !matched[target_k] {
            continue;
        }
        let mut cur: &mut Expr = root;
        let mut k = 0usize;
        loop {
            match cur {
                Expr::PropName { object, .. }
                | Expr::PropIndex { object, .. }
                | Expr::PropDyn { object, .. }
                | Expr::PrivateLoad { object, .. } => cur = object.as_mut(),
                Expr::Delete { target } => cur = target.as_mut(),
                Expr::Unary { operand, .. } => cur = operand.as_mut(),
                Expr::Await { value, .. } => cur = value.as_mut(),
                Expr::Binary { left, .. }
                | Expr::Compare { left, .. }
                | Expr::Logical { left, .. } => cur = left.as_mut(),
                Expr::Conditional { cond, .. } => cur = cond.as_mut(),
                Expr::OptionalChain { base, .. } => cur = base.as_mut(),
                Expr::Call {
                    callee,
                    this,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } => {
                    let was_member = matched[k];
                    if k == target_k {
                        if let Expr::PropName { object, .. }
                        | Expr::PropIndex { object, .. }
                        | Expr::PropDyn { object, .. } = callee.as_ref()
                        {
                            *this = Some(object.clone());
                        }
                        break;
                    }
                    k += 1;
                    if was_member {
                        match callee.as_mut() {
                            Expr::PropName { object, .. }
                            | Expr::PropIndex { object, .. }
                            | Expr::PropDyn { object, .. } => cur = object.as_mut(),
                            _ => break,
                        }
                    } else {
                        cur = callee.as_mut();
                    }
                }
                _ => break,
            }
        }
    }
}

fn resync_member_calls_in_stmt(stmt: &mut Stmt, in_store_prop_obj: bool, matched: &[bool]) {
    if matched.is_empty() || !matched.iter().any(|&m| m) {
        return;
    }
    let expr: &mut Expr = match stmt {
        Stmt::Expr(e)
        | Stmt::Return(Some(e))
        | Stmt::Throw(e)
        | Stmt::Declare { value: e, .. }
        | Stmt::PhiAssign {
            value: e,
            exceptional: false,
            ..
        }
        | Stmt::LexStore { value: e, .. }
        | Stmt::ModuleStore { value: e, .. }
        | Stmt::GlobalStore { value: e, .. } => e,
        Stmt::StoreProp { object, value, .. } => {
            if in_store_prop_obj {
                object
            } else {
                value
            }
        }
        _ => return,
    };
    resync_member_calls_along_spine(expr, matched);
}

fn find_leftmost_call_in_stmt_mut<'a>(
    stmt: &'a mut Stmt,
    callee_name: &str,
    census: &BodyUseCensus,
    spine_member_calls: &mut Vec<bool>,
) -> Option<(&'a mut Expr, bool)> {
    spine_member_calls.clear();
    let mut in_store_prop_obj = false;
    let mut cur: &mut Expr = match stmt {
        Stmt::Expr(e)
        | Stmt::Return(Some(e))
        | Stmt::Throw(e)
        | Stmt::Declare { value: e, .. }
        | Stmt::PhiAssign {
            value: e,
            exceptional: false,
            ..
        }
        | Stmt::LexStore { value: e, .. }
        | Stmt::ModuleStore { value: e, .. }
        | Stmt::GlobalStore { value: e, .. } => e,
        Stmt::StoreProp { object, value, .. } => {
            if crate::folds::expr_uses_name(object, callee_name) {
                in_store_prop_obj = true;
                object
            } else if matches!(object, Expr::Temp { name, .. } if !census.written_names.contains(name))
                || matches!(object, Expr::Ident(n) if n == "this" || census.is_unmutated_local_ident(n))
            {
                value
            } else {
                return None;
            }
        }
        _ => return None,
    };
    loop {
        if is_direct_or_prop_call_on(cur, callee_name) {
            return Some((cur, in_store_prop_obj));
        }
        match cur {
            Expr::PropName { object, .. }
            | Expr::PropIndex { object, .. }
            | Expr::PropDyn { object, .. }
            | Expr::PrivateLoad { object, .. } => cur = object.as_mut(),
            Expr::Delete { target } => cur = target.as_mut(),
            Expr::Unary { op, operand } if !matches!(op, UnOp::Inc | UnOp::Dec | UnOp::TypeOf) => {
                cur = operand.as_mut();
            }
            Expr::Await { value, .. } => cur = value.as_mut(),
            Expr::Binary { left, .. } | Expr::Compare { left, .. } | Expr::Logical { left, .. } => {
                cur = left.as_mut()
            }
            Expr::Conditional { cond, .. } => cur = cond.as_mut(),
            Expr::OptionalChain { base, .. } => cur = base.as_mut(),
            Expr::Call {
                callee,
                this: None,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                spine_member_calls.push(false);
                cur = callee.as_mut();
            }
            Expr::Call {
                callee,
                this,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                let was_member = this
                    .as_deref()
                    .is_some_and(|tb| is_matching_member_callee(callee, tb));
                spine_member_calls.push(was_member);
                *this = None;
                match callee.as_mut() {
                    Expr::PropName { object, .. }
                    | Expr::PropIndex { object, .. }
                    | Expr::PropDyn { object, .. } => cur = object.as_mut(),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

fn take_declare_leaf(leaf: &mut Leaf) -> Option<(String, Expr)> {
    let Leaf::Raw(Stmt::Declare { name, value, .. }) = leaf else {
        return None;
    };
    let taken_name = std::mem::take(name);
    let taken_val = std::mem::replace(value, Expr::Lit(Lit::Undefined));
    Some((taken_name, taken_val))
}

fn fold_method_calls_and_binds_in_run(leaves: &mut Vec<Leaf>, census: &mut BodyUseCensus) -> bool {
    if leaves.len() < 2 {
        return false;
    }
    let mut any_folded = false;
    let mut i = 0usize;
    while i + 1 < leaves.len() {
        let Some((m_name, recv_clone, is_super)) = (match &leaves[i] {
            Leaf::Raw(Stmt::Declare {
                name,
                mutable: false,
                value,
                ..
            }) if census.is_single_use_temp(name) => classify_member_load(value, census)
                .map(|recv_opt| (name.clone(), recv_opt.cloned(), recv_opt.is_none())),
            _ => None,
        }) else {
            i += 1;
            continue;
        };

        // Locate the single subsequent leaf `j` in this run that references `m_name`.
        let Some(j_rel) = leaves[i + 1..]
            .iter()
            .position(|l| crate::folds::leaf_uses_name(l, &m_name))
        else {
            i += 1;
            continue;
        };
        let j = i + 1 + j_rel;

        // 4a-1: Direct `m.call(recv, args...)` (both `Call { callee: m, this: Some(recv) }`
        // and explicit `Call { callee: m.call, args: [recv, ...] }`) at leaf `j`.
        let direct_match: Option<(bool, Vec<(usize, usize)>)> = match &leaves[j] {
            Leaf::Raw(stmt_j) => {
                find_leftmost_call_in_stmt(stmt_j, &m_name, census).and_then(|call_expr| {
                    match call_expr {
                        Expr::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } => {
                            let (explicit_prop_call, call_this, call_args) =
                                if temp_name(callee) == Some(m_name.as_str()) {
                                    (false, this.as_deref()?, &args[..])
                                } else {
                                    let first = args.first()?;
                                    (true, first, &args[1..])
                                };
                            let this_matches = match (&recv_clone, is_super) {
                                (Some(recv), false) => call_this == recv,
                                (None, true) => {
                                    matches!(call_this, Expr::Ident(id) if id == "this")
                                }
                                _ => false,
                            };
                            if !this_matches {
                                return None;
                            }
                            let placements =
                                match_intervening_arg_temps(leaves, i + 1, j, call_args, census)?;
                            if let Some(recv) = &recv_clone
                                && !is_unmutated_call_receiver(recv, census, !placements.is_empty())
                            {
                                return None;
                            }
                            Some((explicit_prop_call, placements))
                        }
                        _ => None,
                    }
                })
            }
            _ => None,
        };

        if let Some((explicit_prop_call, placements)) = direct_match {
            let mut dead = vec![false; leaves.len()];
            dead[i] = true;
            let mut absorbed_exprs: Vec<(usize, Expr)> = Vec::with_capacity(placements.len());
            for (leaf_idx, arg_idx) in placements {
                if let Some((t_name, t_expr)) = take_declare_leaf(&mut leaves[leaf_idx]) {
                    census.decrement_read(&t_name);
                    dead[leaf_idx] = true;
                    absorbed_exprs.push((arg_idx, t_expr));
                }
            }
            let mut spine_calls = Vec::new();
            if let Some((_, member_expr)) = take_declare_leaf(&mut leaves[i])
                && let Leaf::Raw(stmt_j) = &mut leaves[j]
                && let Some((
                    Expr::Call {
                        callee, this, args, ..
                    },
                    in_store_prop_obj,
                )) = find_leftmost_call_in_stmt_mut(stmt_j, &m_name, census, &mut spine_calls)
            {
                let arg_offset = usize::from(explicit_prop_call);
                for (arg_idx, t_expr) in absorbed_exprs {
                    if let Some(slot) = args.get_mut(arg_idx + arg_offset) {
                        *slot = t_expr;
                    }
                }
                if explicit_prop_call && !args.is_empty() {
                    let recv_expr = args.remove(0);
                    *this = Some(Box::new(recv_expr));
                }
                **callee = member_expr;
                resync_member_calls_in_stmt(stmt_j, in_store_prop_obj, &spine_calls);
                census.decrement_read(&m_name);
                if let Some(recv) = &recv_clone
                    && let Some(rname) = temp_name(recv)
                {
                    census.decrement_read(rname);
                }
                let mut idx = 0usize;
                leaves.retain(|_| {
                    let keep = !dead[idx];
                    idx += 1;
                    keep
                });
                any_folded = true;
                continue;
            }
        }

        // 4a-2: `const f = recv.prop; const b = f.bind(recv); b(args...)` -> `recv.prop(args...)`.
        struct BindCallMatch {
            bind_idx: usize,
            bound_name: String,
            call_idx: usize,
            placements: Vec<(usize, usize)>,
        }
        let bind_match: Option<BindCallMatch> = if let Some(recv) = &recv_clone
            && is_unmutated_call_receiver(recv, census, false)
            && match_intervening_arg_temps(leaves, i + 1, j, &[], census)
                .is_some_and(|v| v.is_empty())
        {
            match &leaves[j] {
                Leaf::Raw(Stmt::Declare {
                    name: b_name,
                    mutable: false,
                    value:
                        Expr::Call {
                            callee: bind_callee,
                            this: bind_this,
                            args: bind_args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        },
                    ..
                }) if census.is_single_use_temp(b_name)
                    && bind_args.len() == 1
                    && &bind_args[0] == recv
                    && matches!(
                        bind_callee.as_ref(),
                        Expr::PropName { object, name: bprop, .. }
                            if bprop == "bind"
                                && temp_name(object) == Some(m_name.as_str())
                                && bind_this.as_deref().is_none_or(|t| t == object.as_ref())
                    ) =>
                {
                    leaves[j + 1..]
                        .iter()
                        .position(|l| crate::folds::leaf_uses_name(l, b_name))
                        .and_then(|c_rel| {
                            let c_idx = j + 1 + c_rel;
                            let Leaf::Raw(stmt_c) = &leaves[c_idx] else {
                                return None;
                            };
                            let Expr::Call {
                                this: None,
                                args: call_args,
                                kind: CallKind::Direct | CallKind::Dynamic,
                                ..
                            } = find_leftmost_call_in_stmt(stmt_c, b_name, census)?
                            else {
                                return None;
                            };
                            let placements = match_intervening_arg_temps(
                                leaves,
                                j + 1,
                                c_idx,
                                call_args,
                                census,
                            )?;
                            if !is_unmutated_call_receiver(recv, census, !placements.is_empty()) {
                                return None;
                            }
                            Some(BindCallMatch {
                                bind_idx: j,
                                bound_name: b_name.clone(),
                                call_idx: c_idx,
                                placements,
                            })
                        })
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some(BindCallMatch {
            bind_idx: b_idx,
            bound_name: b_name,
            call_idx: c_idx,
            placements,
        }) = bind_match
            && let Some(recv) = recv_clone
        {
            let mut dead = vec![false; leaves.len()];
            dead[i] = true;
            dead[b_idx] = true;
            let mut absorbed_exprs: Vec<(usize, Expr)> = Vec::with_capacity(placements.len());
            for (leaf_idx, arg_idx) in placements {
                if let Some((t_name, t_expr)) = take_declare_leaf(&mut leaves[leaf_idx]) {
                    census.decrement_read(&t_name);
                    dead[leaf_idx] = true;
                    absorbed_exprs.push((arg_idx, t_expr));
                }
            }
            let mut spine_calls = Vec::new();
            if let Some((_, member_expr)) = take_declare_leaf(&mut leaves[i])
                && let Leaf::Raw(stmt_c) = &mut leaves[c_idx]
                && let Some((
                    Expr::Call {
                        callee, this, args, ..
                    },
                    in_store_prop_obj,
                )) = find_leftmost_call_in_stmt_mut(stmt_c, &b_name, census, &mut spine_calls)
            {
                for (arg_idx, t_expr) in absorbed_exprs {
                    if let Some(slot) = args.get_mut(arg_idx) {
                        *slot = t_expr;
                    }
                }
                **callee = member_expr;
                *this = Some(Box::new(recv.clone()));
                resync_member_calls_in_stmt(stmt_c, in_store_prop_obj, &spine_calls);
                census.decrement_read(&m_name);
                census.decrement_read(&b_name);
                if let Some(rname) = temp_name(&recv) {
                    census.decrement_read(rname);
                }
                let mut idx = 0usize;
                leaves.retain(|_| {
                    let keep = !dead[idx];
                    idx += 1;
                    keep
                });
                any_folded = true;
                continue;
            }
        }

        i += 1;
    }
    any_folded
}

fn can_inline_leftmost_in_expr(root: &Expr, t: &str, rhs: &Expr) -> bool {
    let mut cur = root;
    loop {
        if temp_name(cur) == Some(t) {
            return true;
        }
        match cur {
            Expr::PropName {
                object, dot_legal, ..
            } => {
                if *dot_legal
                    && temp_name(object) == Some(t)
                    && matches!(rhs, Expr::Lit(Lit::Int64(_) | Lit::UInt64(_)))
                {
                    return false;
                }
                cur = object;
            }
            Expr::PropIndex { object, .. }
            | Expr::PropDyn { object, .. }
            | Expr::PrivateLoad { object, .. } => {
                cur = object;
            }
            Expr::Delete { target } => {
                if temp_name(target) == Some(t) {
                    return false;
                }
                cur = target;
            }
            Expr::Unary { op, operand } => {
                if matches!(op, UnOp::Inc | UnOp::Dec) && temp_name(operand) == Some(t) {
                    return false;
                }
                if *op == UnOp::TypeOf
                    && temp_name(operand) == Some(t)
                    && matches!(rhs, Expr::Ident(_))
                {
                    return false;
                }
                cur = operand;
            }
            Expr::Await { value, .. } => {
                cur = value;
            }
            Expr::Binary { left, .. } | Expr::Compare { left, .. } | Expr::Logical { left, .. } => {
                cur = left;
            }
            Expr::Conditional { cond, .. } => {
                cur = cond;
            }
            Expr::OptionalChain { base, steps } => {
                if matches!(steps.first(), Some(crate::expr::OptionalStep::Call { .. }))
                    && temp_name(base) == Some(t)
                {
                    return !crate::folds::expr_is_property_ref(rhs);
                }
                cur = base;
            }
            Expr::Call {
                callee,
                this: None,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                if temp_name(callee) == Some(t) {
                    return !crate::folds::expr_is_property_ref(rhs);
                }
                cur = callee;
            }
            Expr::Call {
                callee,
                this: Some(this_box),
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => match callee.as_ref() {
                Expr::PropName {
                    object, dot_legal, ..
                } if object.as_ref() == this_box.as_ref() => {
                    if *dot_legal
                        && temp_name(object) == Some(t)
                        && matches!(rhs, Expr::Lit(Lit::Int64(_) | Lit::UInt64(_)))
                    {
                        return false;
                    }
                    cur = object;
                }
                Expr::PropIndex { object, .. } | Expr::PropDyn { object, .. }
                    if object.as_ref() == this_box.as_ref() =>
                {
                    cur = object;
                }
                _ => return false,
            },
            _ => return false,
        }
    }
}

fn can_inline_leftmost_in_stmt(stmt: &Stmt, t: &str, rhs: &Expr, census: &BodyUseCensus) -> bool {
    match stmt {
        Stmt::Expr(e)
        | Stmt::Return(Some(e))
        | Stmt::Throw(e)
        | Stmt::Declare { value: e, .. }
        | Stmt::PhiAssign {
            value: e,
            exceptional: false,
            ..
        }
        | Stmt::LexStore { value: e, .. }
        | Stmt::ModuleStore { value: e, .. }
        | Stmt::GlobalStore { value: e, .. } => can_inline_leftmost_in_expr(e, t, rhs),
        Stmt::StoreProp { object, value, .. } => {
            if crate::folds::expr_uses_name(object, t) {
                can_inline_leftmost_in_expr(object, t, rhs)
            } else if is_unmutated_store_object(object, rhs, census) {
                can_inline_leftmost_in_expr(value, t, rhs)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn apply_inline_leftmost_in_expr(root: &mut Expr, t: &str, rhs: Expr) -> bool {
    let mut spine_member_calls: Vec<bool> = Vec::new();
    let replaced = {
        let mut cur: &mut Expr = root;
        loop {
            if temp_name(cur) == Some(t) {
                *cur = rhs;
                break true;
            }
            match cur {
                Expr::PropName { object, .. }
                | Expr::PropIndex { object, .. }
                | Expr::PropDyn { object, .. }
                | Expr::PrivateLoad { object, .. } => cur = object.as_mut(),
                Expr::Delete { target } => cur = target.as_mut(),
                Expr::Unary { operand, .. } => cur = operand.as_mut(),
                Expr::Await { value, .. } => cur = value.as_mut(),
                Expr::Binary { left, .. }
                | Expr::Compare { left, .. }
                | Expr::Logical { left, .. } => {
                    cur = left.as_mut();
                }
                Expr::Conditional { cond, .. } => cur = cond.as_mut(),
                Expr::OptionalChain { base, .. } => cur = base.as_mut(),
                Expr::Call {
                    callee,
                    this: None,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } => {
                    spine_member_calls.push(false);
                    cur = callee.as_mut();
                }
                Expr::Call {
                    callee,
                    this,
                    kind: CallKind::Direct | CallKind::Dynamic,
                    ..
                } => {
                    let was_member = this
                        .as_deref()
                        .is_some_and(|tb| is_matching_member_callee(callee, tb));
                    spine_member_calls.push(was_member);
                    *this = None;
                    match callee.as_mut() {
                        Expr::PropName { object, .. }
                        | Expr::PropIndex { object, .. }
                        | Expr::PropDyn { object, .. } => cur = object.as_mut(),
                        _ => break false,
                    }
                }
                _ => break false,
            }
        }
    };
    resync_member_calls_along_spine(root, &spine_member_calls);
    replaced
}

fn apply_inline_leftmost_in_stmt(stmt: &mut Stmt, t: &str, rhs: Expr) -> bool {
    match stmt {
        Stmt::Expr(e)
        | Stmt::Return(Some(e))
        | Stmt::Throw(e)
        | Stmt::Declare { value: e, .. }
        | Stmt::PhiAssign {
            value: e,
            exceptional: false,
            ..
        }
        | Stmt::LexStore { value: e, .. }
        | Stmt::ModuleStore { value: e, .. }
        | Stmt::GlobalStore { value: e, .. } => apply_inline_leftmost_in_expr(e, t, rhs),
        Stmt::StoreProp { object, value, .. } => {
            if crate::folds::expr_uses_name(object, t) {
                apply_inline_leftmost_in_expr(object, t, rhs)
            } else {
                apply_inline_leftmost_in_expr(value, t, rhs)
            }
        }
        _ => false,
    }
}

fn fold_leftmost_temps_in_run(leaves: &mut Vec<Leaf>, census: &mut BodyUseCensus) -> bool {
    if leaves.len() < 2 {
        return false;
    }
    let mut any_folded = false;
    let mut i = 0usize;
    while i + 1 < leaves.len() {
        let mut next_idx = i + 1;
        while next_idx < leaves.len() && matches!(leaves[next_idx], Leaf::Raw(Stmt::Elided { .. }))
        {
            next_idx += 1;
        }
        if next_idx >= leaves.len() {
            break;
        }
        let ok = match (&leaves[i], &leaves[next_idx]) {
            (
                Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value: rhs,
                    ..
                }),
                Leaf::Raw(next_stmt),
            ) => {
                census.is_single_use_temp(name)
                    && is_inlinable_rhs(rhs)
                    && !stmt_contains_closure_or_class(next_stmt)
                    && can_inline_leftmost_in_stmt(next_stmt, name, rhs, census)
            }
            _ => false,
        };
        if ok {
            let removed = leaves.remove(i);
            let target_idx = next_idx - 1;
            if let (
                Leaf::Raw(Stmt::Declare {
                    name: t_name,
                    value: rhs,
                    ..
                }),
                Leaf::Raw(next_stmt),
            ) = (removed, &mut leaves[target_idx])
            {
                let _ = apply_inline_leftmost_in_stmt(next_stmt, &t_name, rhs);
                census.decrement_read(&t_name);
                any_folded = true;
                i = i.saturating_sub(1);
                continue;
            }
        }
        i += 1;
    }
    any_folded
}

// ── 4c: Dead `new.target` slot & lexical-`this` arrow closure recovery ──────

/// Across a prepared [`PreparedFunc`] batch, eliminate dead `new.target`
/// lexical slots, recover lexical-`this` captures (`let v = this;`) in methods,
/// constructors (including derived `super(...)` constructors), and arrow /
/// compiler-anonymous child closures, and strip any resulting empty
/// `ScopePush`/`ScopePop` markers in deterministic [`FuncId`] order (`N20`).
pub(crate) fn desugar_lexical_this_and_new_target(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
) {
    if batch.is_empty() {
        return;
    }
    let graph = BatchInlineGraph::build(method_refs, batch);
    let mut touched_funcs: BTreeSet<FuncId> = BTreeSet::new();

    // 4c-1: Remove dead `new.target` slots (`0` reads in function + descendants).
    let all_fids: Vec<FuncId> = batch.keys().copied().collect();
    for fid in &all_fids {
        let Some(desc) = graph.complete_descendants(*fid, batch) else {
            continue;
        };
        let candidates = {
            let Some(prep) = batch.get(fid) else {
                continue;
            };
            find_dead_new_target_slots(prep, &desc, batch)
        };
        if !candidates.is_empty()
            && let Some(prep) = batch.get_mut(fid)
            && remove_new_target_slots(&mut prep.body, &candidates)
        {
            touched_funcs.insert(*fid);
        }
    }

    // 4c-2: Recover lexical-`this` slots and arrow closures bottom-up.
    let bottom_up = graph.bottom_up_order(&all_fids);
    for fid in bottom_up {
        let Some(desc) = graph.complete_descendants(fid, batch) else {
            continue;
        };
        if recover_this_slot_for_func(module, fid, &desc, &graph, batch) {
            touched_funcs.insert(fid);
        }
    }

    // Drop any `ScopePush` / `ScopePop` markers whose slots are now completely dead,
    // and prune empty `SNode::Stmts` runs.
    for fid in touched_funcs {
        if let Some(desc) = graph.complete_descendants(fid, batch) {
            prune_dead_scope_markers(fid, &desc, batch);
        }
        if let Some(prep) = batch.get_mut(&fid) {
            prune_empty_stmt_runs(&mut prep.body);
        }
    }
}

struct BatchInlineGraph {
    children: BTreeMap<FuncId, BTreeSet<FuncId>>,
    non_arrow_funcs: HashSet<FuncId>,
}

impl BatchInlineGraph {
    fn build(method_refs: &ConstMethodRefCache, batch: &BTreeMap<FuncId, PreparedFunc>) -> Self {
        let mut children: BTreeMap<FuncId, BTreeSet<FuncId>> = BTreeMap::new();
        let mut non_arrow_funcs: HashSet<FuncId> = HashSet::new();
        let mut closure_parents: HashMap<FuncId, HashSet<FuncId>> = HashMap::new();
        let mut var_to_closures: HashMap<String, Vec<FuncId>> = HashMap::new();
        let mut ctor_or_proto_vars: HashSet<String> = HashSet::new();

        for (&fid, prep) in batch {
            let child_set = children.entry(fid).or_default();
            let mut nstack: Vec<&[SNode]> = vec![&prep.body];
            while let Some(slice) = nstack.pop() {
                for n in slice {
                    match n {
                        SNode::Stmts(leaves) => {
                            for l in leaves {
                                scan_leaf_graph(
                                    fid,
                                    l,
                                    method_refs,
                                    child_set,
                                    &mut non_arrow_funcs,
                                    &mut closure_parents,
                                    &mut var_to_closures,
                                    &mut ctor_or_proto_vars,
                                );
                            }
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            scan_expr_graph(
                                fid,
                                cond,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut closure_parents,
                                &mut ctor_or_proto_vars,
                            );
                            nstack.push(otherwise);
                            nstack.push(then);
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                scan_expr_graph(
                                    fid,
                                    c,
                                    method_refs,
                                    child_set,
                                    &mut non_arrow_funcs,
                                    &mut closure_parents,
                                    &mut ctor_or_proto_vars,
                                );
                            }
                            nstack.push(body);
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            scan_expr_graph(
                                fid,
                                cond,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut closure_parents,
                                &mut ctor_or_proto_vars,
                            );
                            nstack.push(body);
                        }
                        SNode::ForOf { iter, body, .. } => {
                            scan_expr_graph(
                                fid,
                                iter,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut closure_parents,
                                &mut ctor_or_proto_vars,
                            );
                            nstack.push(body);
                        }
                        SNode::ForIn { obj, body, .. } => {
                            scan_expr_graph(
                                fid,
                                obj,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut closure_parents,
                                &mut ctor_or_proto_vars,
                            );
                            nstack.push(body);
                        }
                        SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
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
                                nstack.push(&c.body);
                            }
                            nstack.push(body);
                        }
                        SNode::Switch { disc, cases } => {
                            scan_expr_graph(
                                fid,
                                disc,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut closure_parents,
                                &mut ctor_or_proto_vars,
                            );
                            for c in cases {
                                for t in &c.tests {
                                    scan_expr_graph(
                                        fid,
                                        t,
                                        method_refs,
                                        child_set,
                                        &mut non_arrow_funcs,
                                        &mut closure_parents,
                                        &mut ctor_or_proto_vars,
                                    );
                                }
                                nstack.push(&c.body);
                            }
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                    }
                }
            }
        }

        for (cfid, parents) in closure_parents {
            if parents.len() > 1 {
                non_arrow_funcs.insert(cfid);
            }
        }
        for vname in ctor_or_proto_vars {
            if let Some(cfids) = var_to_closures.get(&vname) {
                for &cfid in cfids {
                    non_arrow_funcs.insert(cfid);
                }
            }
        }

        Self {
            children,
            non_arrow_funcs,
        }
    }

    fn complete_descendants(
        &self,
        root: FuncId,
        batch: &BTreeMap<FuncId, PreparedFunc>,
    ) -> Option<Vec<FuncId>> {
        let mut out = Vec::new();
        let mut visited: HashSet<FuncId> = HashSet::new();
        visited.insert(root);
        let mut stack: Vec<FuncId> = self
            .children
            .get(&root)
            .map(|s| s.iter().copied().rev().collect())
            .unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if !batch.contains_key(&cur) {
                return None;
            }
            out.push(cur);
            if let Some(ch) = self.children.get(&cur) {
                for &c in ch.iter().rev() {
                    if !visited.contains(&c) {
                        stack.push(c);
                    }
                }
            }
        }
        Some(out)
    }

    fn bottom_up_order(&self, fids: &[FuncId]) -> Vec<FuncId> {
        let mut state: HashMap<FuncId, u8> = HashMap::with_capacity(fids.len());
        let mut order: Vec<FuncId> = Vec::with_capacity(fids.len());
        let mut work: Vec<(FuncId, bool)> = Vec::new();
        for &start in fids {
            if state.contains_key(&start) {
                continue;
            }
            work.push((start, false));
            while let Some((cur, expanded)) = work.pop() {
                if expanded {
                    state.insert(cur, 2);
                    order.push(cur);
                    continue;
                }
                if state.contains_key(&cur) {
                    continue;
                }
                state.insert(cur, 1);
                work.push((cur, true));
                if let Some(ch) = self.children.get(&cur) {
                    for &c in ch.iter().rev() {
                        if !state.contains_key(&c) {
                            work.push((c, false));
                        }
                    }
                }
            }
        }
        order
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "inline function graph scanner collects children, non-arrow exclusions, and var bindings in one pass"
)]
fn scan_leaf_graph(
    owner: FuncId,
    leaf: &Leaf,
    method_refs: &ConstMethodRefCache,
    child_set: &mut BTreeSet<FuncId>,
    non_arrow_funcs: &mut HashSet<FuncId>,
    closure_parents: &mut HashMap<FuncId, HashSet<FuncId>>,
    var_to_closures: &mut HashMap<String, Vec<FuncId>>,
    ctor_or_proto_vars: &mut HashSet<String>,
) {
    match leaf {
        Leaf::Decl {
            name,
            value: Some(Expr::Closure { body, .. }),
            ..
        }
        | Leaf::Assign {
            target: name,
            value: Expr::Closure { body, .. },
        } => {
            var_to_closures
                .entry(sanitize(name))
                .or_default()
                .push(*body);
        }
        Leaf::Raw(Stmt::Declare {
            name,
            value: Expr::Closure { body, .. },
            ..
        })
        | Leaf::Raw(Stmt::LexStore {
            name,
            value: Expr::Closure { body, .. },
            ..
        })
        | Leaf::Raw(Stmt::ModuleStore {
            name,
            value: Expr::Closure { body, .. },
            ..
        })
        | Leaf::Raw(Stmt::GlobalStore {
            name,
            value: Expr::Closure { body, .. },
            ..
        }) => {
            var_to_closures
                .entry(sanitize(name))
                .or_default()
                .push(*body);
        }
        Leaf::Raw(Stmt::DefineMethod {
            func: Expr::Closure { body, .. },
            ..
        }) => {
            non_arrow_funcs.insert(*body);
        }
        Leaf::Raw(Stmt::StoreProp { object, name, .. }) if name == "prototype" => {
            if let Some(vname) = temp_name(object) {
                ctor_or_proto_vars.insert(sanitize(vname));
            }
            if let Expr::Closure { body, .. } = object {
                non_arrow_funcs.insert(*body);
            }
        }
        _ => {}
    }
    for e in leaf_exprs(leaf) {
        scan_expr_graph(
            owner,
            e,
            method_refs,
            child_set,
            non_arrow_funcs,
            closure_parents,
            ctor_or_proto_vars,
        );
    }
}

fn scan_lit_method_refs(
    root: &Lit,
    child_set: &mut BTreeSet<FuncId>,
    non_arrow_funcs: &mut HashSet<FuncId>,
) {
    let mut stack: Vec<&Lit> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Lit::MethodRef(mf) => {
                child_set.insert(*mf);
                non_arrow_funcs.insert(*mf);
            }
            Lit::Array(items) => stack.extend(items.iter()),
            Lit::Object(entries) => {
                for (k, v) in entries {
                    stack.push(k);
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
}

fn scan_expr_graph(
    owner: FuncId,
    root: &Expr,
    method_refs: &ConstMethodRefCache,
    child_set: &mut BTreeSet<FuncId>,
    non_arrow_funcs: &mut HashSet<FuncId>,
    closure_parents: &mut HashMap<FuncId, HashSet<FuncId>>,
    ctor_or_proto_vars: &mut HashSet<String>,
) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Closure { body, .. } => {
                child_set.insert(*body);
                closure_parents.entry(*body).or_default().insert(owner);
            }
            Expr::Class {
                ctor,
                member_buffer,
                members,
                ..
            } => {
                child_set.insert(*ctor);
                non_arrow_funcs.insert(*ctor);
                for m in members {
                    child_set.insert(m.func);
                    non_arrow_funcs.insert(m.func);
                }
                for &m in method_refs.get(*member_buffer) {
                    child_set.insert(m);
                    non_arrow_funcs.insert(m);
                }
            }
            Expr::Lit(lit) => {
                scan_lit_method_refs(lit, child_set, non_arrow_funcs);
            }
            Expr::ObjectLit { entries } => {
                for (k, v) in entries {
                    scan_lit_method_refs(k, child_set, non_arrow_funcs);
                    scan_lit_method_refs(v, child_set, non_arrow_funcs);
                }
            }
            Expr::ArrayLit { elements } => {
                for el in elements {
                    scan_lit_method_refs(el, child_set, non_arrow_funcs);
                }
            }
            Expr::ObjectBuild { entries } => {
                for en in entries {
                    if let ObjEntry::Method(_, f) | ObjEntry::Getter(_, f) | ObjEntry::Setter(_, f) =
                        en
                        && let Expr::Closure { body, .. } = f
                    {
                        non_arrow_funcs.insert(*body);
                    }
                }
            }
            Expr::DefineGetterSetter { getter, setter, .. } => {
                if let Expr::Closure { body, .. } = getter.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
                if let Expr::Closure { body, .. } = setter.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            Expr::Call {
                callee,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            } => {
                if let Some(vname) = temp_name(callee) {
                    ctor_or_proto_vars.insert(sanitize(vname));
                }
                if let Expr::Closure { body, .. } = callee.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            Expr::PropName { object, name, .. } if name == "prototype" => {
                if let Some(vname) = temp_name(object) {
                    ctor_or_proto_vars.insert(sanitize(vname));
                }
                if let Expr::Closure { body, .. } = object.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
}

fn count_reads_and_writes_in_nodes(nodes: &[SNode], target: &str) -> (usize, usize) {
    let mut reads = 0usize;
    let mut writes = 0usize;
    let count_expr = |root: &Expr, reads: &mut usize| {
        let mut estack: Vec<&Expr> = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } if sanitize(n) == target => {
                    *reads += 1;
                }
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
    };

    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, value, .. } => {
                                if sanitize(name) == target {
                                    writes += 1;
                                }
                                if let Some(v) = value {
                                    count_expr(v, &mut reads);
                                }
                            }
                            Leaf::Assign {
                                target: lname,
                                value,
                            } => {
                                if sanitize(lname) == target {
                                    writes += 1;
                                }
                                count_expr(value, &mut reads);
                            }
                            Leaf::Destructure { obj, keys, rest } => {
                                if sanitize(rest) == target
                                    || keys.iter().any(|(_, k)| sanitize(k) == target)
                                {
                                    writes += 1;
                                }
                                count_expr(obj, &mut reads);
                            }
                            Leaf::ObjDestructure { obj, keys, .. } => {
                                if keys.iter().any(|(_, k)| sanitize(k) == target) {
                                    writes += 1;
                                }
                                count_expr(obj, &mut reads);
                            }
                            Leaf::Raw(s) => {
                                match s {
                                    Stmt::Declare { name, .. }
                                    | Stmt::PhiDecl { name, .. }
                                    | Stmt::CatchBind { name }
                                    | Stmt::LexStore { name, .. }
                                    | Stmt::GlobalStore { name, .. }
                                    | Stmt::ModuleStore { name, .. }
                                        if sanitize(name) == target =>
                                    {
                                        writes += 1;
                                    }
                                    Stmt::PhiAssign { target: pn, .. }
                                        if sanitize(pn) == target =>
                                    {
                                        writes += 1;
                                    }
                                    _ => {}
                                }
                                for e in stmt_exprs(s) {
                                    count_expr(e, &mut reads);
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
                    count_expr(cond, &mut reads);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        count_expr(c, &mut reads);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    count_expr(cond, &mut reads);
                    nstack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    if sanitize(binding) == target {
                        writes += 1;
                    }
                    count_expr(iter, &mut reads);
                    nstack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    if sanitize(binding) == target {
                        writes += 1;
                    }
                    count_expr(obj, &mut reads);
                    nstack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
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
                        if let Some(b) = &c.binding
                            && sanitize(b) == target
                        {
                            writes += 1;
                        }
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    count_expr(disc, &mut reads);
                    for c in cases {
                        for t in &c.tests {
                            count_expr(t, &mut reads);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    (reads, writes)
}

fn find_dead_new_target_slots(
    prep: &PreparedFunc,
    desc: &[FuncId],
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> BTreeSet<String> {
    let mut cands = BTreeSet::new();
    let mut nstack: Vec<&[SNode]> = vec![&prep.body];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        let maybe_name = match l {
                            Leaf::Decl {
                                name,
                                value: Some(Expr::NewTarget),
                                ..
                            }
                            | Leaf::Raw(Stmt::LexStore {
                                own: true,
                                name,
                                value: Expr::NewTarget,
                                ..
                            })
                            | Leaf::Raw(Stmt::Declare {
                                name,
                                value: Expr::NewTarget,
                                ..
                            }) => Some(sanitize(name)),
                            _ => None,
                        };
                        if let Some(clean) = maybe_name
                            && !prep.rf.params.contains(&clean)
                        {
                            cands.insert(clean);
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => nstack.push(b),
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
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    cands.retain(|nt_var| {
        let (own_reads, own_writes) = count_reads_and_writes_in_nodes(&prep.body, nt_var);
        if own_reads != 0 || own_writes != 1 {
            return false;
        }
        desc.iter().all(|dfid| {
            batch.get(dfid).is_some_and(|dp| {
                let (r, w) = count_reads_and_writes_in_nodes(&dp.body, nt_var);
                r == 0 && w == 0
            })
        })
    });
    cands
}

fn remove_new_target_slots(nodes: &mut [SNode], dead_slots: &BTreeSet<String>) -> bool {
    let mut removed = false;
    walk_stmts_runs_mut(nodes, |leaves| {
        let before = leaves.len();
        leaves.retain(|l| match l {
            Leaf::Decl {
                name,
                value: Some(Expr::NewTarget),
                ..
            }
            | Leaf::Raw(Stmt::LexStore {
                own: true,
                name,
                value: Expr::NewTarget,
                ..
            })
            | Leaf::Raw(Stmt::Declare {
                name,
                value: Expr::NewTarget,
                ..
            }) => !dead_slots.contains(&sanitize(name)),
            _ => true,
        });
        if leaves.len() != before {
            removed = true;
        }
    });
    removed
}

fn is_super_call_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Call {
            kind: CallKind::Super | CallKind::SuperSpread | CallKind::SuperForwardAllArgs,
            ..
        }
    )
}

fn is_derived_ctor_func(module: &Module, fid: FuncId, body: &[SNode]) -> bool {
    if let Some(fd) = module.func(fid) {
        for &bid in &fd.blocks {
            if let Some(bl) = module.block(bid) {
                for &iid in &bl.insts {
                    if let Some(inst) = module.inst(iid)
                        && matches!(
                            inst.op,
                            erek_ir::Op::ThrowIfSuperNotCalled { .. }
                                | erek_ir::Op::Call {
                                    kind: CallKind::Super
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs,
                                    ..
                                }
                        )
                    {
                        return true;
                    }
                }
            }
        }
    }
    let mut nstack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if matches!(
                            l,
                            Leaf::Raw(Stmt::Elided {
                                op: "ThrowIfSuperNotCalled",
                                ..
                            })
                        ) {
                            return true;
                        }
                        for e in leaf_exprs(l) {
                            let mut estack = vec![e];
                            while let Some(cur) = estack.pop() {
                                if is_super_call_expr(cur) {
                                    return true;
                                }
                                estack.extend(expr_children(cur));
                            }
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => nstack.push(b),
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
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

enum DerivedSuperMatch {
    DirectAssign {
        root_idx: usize,
        leaf_idx: usize,
    },
    TempAssign {
        root_idx: usize,
        decl_idx: usize,
        assign_idx: usize,
        temp_name: String,
    },
}

fn find_derived_super_site(
    prep: &PreparedFunc,
    init_idx: usize,
    this_var: &str,
    desc: &[FuncId],
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> Option<DerivedSuperMatch> {
    // Before `super(...)`, only root `SNode::Stmts` / `SNode::Honest` may appear,
    // with 0 reads of `this_var` and 0 closures whose subtrees read `this_var`.
    for (r_idx, node) in prep.body.iter().enumerate() {
        match node {
            SNode::Honest(_) => continue,
            SNode::Stmts(leaves) => {
                let start = if r_idx == 0 { init_idx + 1 } else { 0 };
                let mut li = start;
                while li < leaves.len() {
                    let leaf = &leaves[li];
                    // Case D1: `this_var = super(...)`
                    if let Leaf::Assign { target, value }
                    | Leaf::Raw(Stmt::LexStore {
                        name: target,
                        value,
                        ..
                    }) = leaf
                        && sanitize(target) == this_var
                    {
                        if !is_super_call_expr(value)
                            || expr_reads_or_closure_reads(value, this_var, desc, batch)
                        {
                            return None;
                        }
                        return Some(DerivedSuperMatch::DirectAssign {
                            root_idx: r_idx,
                            leaf_idx: li,
                        });
                    }
                    // Case D2: `const s = super(...); [Elided*]; this_var = s;`
                    if let Leaf::Raw(Stmt::Declare {
                        name: s_name,
                        mutable: false,
                        value: sup_call,
                        ..
                    }) = leaf
                        && is_super_call_expr(sup_call)
                    {
                        if expr_reads_or_closure_reads(sup_call, this_var, desc, batch) {
                            return None;
                        }
                        let mut next_li = li + 1;
                        while next_li < leaves.len()
                            && matches!(leaves[next_li], Leaf::Raw(Stmt::Elided { .. }))
                        {
                            next_li += 1;
                        }
                        if next_li < leaves.len()
                            && let Leaf::Assign {
                                target,
                                value: s_ref,
                            }
                            | Leaf::Raw(Stmt::LexStore {
                                name: target,
                                value: s_ref,
                                ..
                            }) = &leaves[next_li]
                            && sanitize(target) == this_var
                            && temp_name(s_ref) == Some(s_name.as_str())
                        {
                            let (_, s_writes) = count_reads_and_writes_in_nodes(&prep.body, s_name);
                            let s_clean = s_writes == 1
                                && desc.iter().all(|df| {
                                    batch.get(df).is_some_and(|dp| {
                                        let (r, w) =
                                            count_reads_and_writes_in_nodes(&dp.body, s_name);
                                        r == 0 && w == 0
                                    })
                                });
                            if !s_clean {
                                return None;
                            }
                            return Some(DerivedSuperMatch::TempAssign {
                                root_idx: r_idx,
                                decl_idx: li,
                                assign_idx: next_li,
                                temp_name: s_name.clone(),
                            });
                        }
                    }

                    for e in leaf_exprs(leaf) {
                        if expr_reads_or_closure_reads(e, this_var, desc, batch) {
                            return None;
                        }
                    }
                    li += 1;
                }
            }
            _ => return None,
        }
    }
    None
}

fn expr_reads_or_closure_reads(
    root: &Expr,
    target: &str,
    desc: &[FuncId],
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } if sanitize(n) == target => {
                return true;
            }
            Expr::Closure { body, .. }
                if desc.contains(body)
                    && batch.get(body).is_some_and(|dp| {
                        let (r, _) = count_reads_and_writes_in_nodes(&dp.body, target);
                        r > 0
                    }) =>
            {
                return true;
            }
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn is_synthetic_anon_closure_name(raw_name: &str) -> bool {
    let disp = sanitize(raw_name);
    disp.is_empty() || disp == "_" || disp.starts_with("___")
}

fn func_shadows_name(prep: &PreparedFunc, target: &str) -> bool {
    if prep.rf.params.iter().any(|p| sanitize(p) == target) {
        return true;
    }
    let (_, writes) = count_reads_and_writes_in_nodes(&prep.body, target);
    writes > 0
}

fn can_upgrade_body_to_arrow(prep: &PreparedFunc, raw_closure_name: &str) -> bool {
    if !matches!(prep.rf.kind, FunctionKind::Function | FunctionKind::Async) {
        return false;
    }
    let self_disp = sanitize(raw_closure_name);
    let check_self_ident = !self_disp.is_empty() && self_disp != "_";

    let check_expr = |root: &Expr| -> bool {
        let mut estack: Vec<&Expr> = vec![root];
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Ident(id)
                    if id == "this"
                        || id == "arguments"
                        || (check_self_ident && id == &self_disp) =>
                {
                    return false;
                }
                Expr::Arguments
                | Expr::RestArgs { .. }
                | Expr::NewTarget
                | Expr::SuperProp { .. }
                | Expr::SuperMarker
                | Expr::SelfFunction(_) => return false,
                Expr::Call {
                    kind:
                        CallKind::Super
                        | CallKind::SuperArrow
                        | CallKind::SuperSpread
                        | CallKind::SuperForwardAllArgs,
                    ..
                } => return false,
                _ => {}
            }
            estack.extend(expr_children(cur));
        }
        true
    };

    let mut nstack: Vec<&[SNode]> = vec![&prep.body];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if matches!(
                            l,
                            Leaf::Raw(
                                Stmt::StoreSuper { .. }
                                    | Stmt::Elided {
                                        op: "ThrowIfSuperNotCalled",
                                        ..
                                    }
                            )
                        ) {
                            return false;
                        }
                        for e in leaf_exprs(l) {
                            if !check_expr(e) {
                                return false;
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if !check_expr(cond) {
                        return false;
                    }
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond
                        && !check_expr(c)
                    {
                        return false;
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if !check_expr(cond) {
                        return false;
                    }
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if !check_expr(iter) {
                        return false;
                    }
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if !check_expr(obj) {
                        return false;
                    }
                    nstack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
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
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if !check_expr(disc) {
                        return false;
                    }
                    for c in cases {
                        for t in &c.tests {
                            if !check_expr(t) {
                                return false;
                            }
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    true
}

fn subtree_reads_name(
    root: FuncId,
    target: &str,
    graph: &BatchInlineGraph,
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> bool {
    let mut visited: HashSet<FuncId> = HashSet::new();
    let mut stack: Vec<FuncId> = vec![root];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(prep) = batch.get(&cur) else {
            continue;
        };
        let (reads, _) = count_reads_and_writes_in_nodes(&prep.body, target);
        if reads > 0 {
            return true;
        }
        if let Some(ch) = graph.children.get(&cur) {
            stack.extend(ch.iter().copied());
        }
    }
    false
}

fn replace_reads_in_expr(root: &mut Expr, target: &str) -> bool {
    let mut changed = false;
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        let hit = match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } => sanitize(n) == target,
            _ => false,
        };
        if hit {
            *cur = Expr::Ident("this".to_string());
            changed = true;
            continue;
        }
        stack.extend(expr_children_mut(cur));
    }
    changed
}

fn replace_reads_in_leaf(leaf: &mut Leaf, target: &str) -> bool {
    let mut changed = false;
    match leaf {
        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => {
            changed |= replace_reads_in_expr(v, target);
        }
        Leaf::Decl { value: None, .. } => {}
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            changed |= replace_reads_in_expr(obj, target);
        }
        Leaf::Raw(s) => match s {
            Stmt::Declare { value, .. }
            | Stmt::PhiAssign { value, .. }
            | Stmt::Expr(value)
            | Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. }
            | Stmt::Throw(value)
            | Stmt::ThrowIfNotObject { value, .. }
            | Stmt::Return(Some(value)) => {
                changed |= replace_reads_in_expr(value, target);
            }
            Stmt::StoreProp { object, value, .. }
            | Stmt::StorePrivate { object, value, .. }
            | Stmt::DefineMethod {
                object,
                func: value,
                ..
            } => {
                changed |= replace_reads_in_expr(object, target);
                changed |= replace_reads_in_expr(value, target);
            }
            Stmt::StoreIndex {
                object,
                index: k,
                value,
                ..
            }
            | Stmt::StoreDyn {
                object,
                key: k,
                value,
                ..
            } => {
                changed |= replace_reads_in_expr(object, target);
                changed |= replace_reads_in_expr(k, target);
                changed |= replace_reads_in_expr(value, target);
            }
            Stmt::StoreSuper { key, value, .. } => {
                if let Some(k) = key {
                    changed |= replace_reads_in_expr(k, target);
                }
                changed |= replace_reads_in_expr(value, target);
            }
            Stmt::CondBranch { cond, .. } => {
                changed |= replace_reads_in_expr(cond, target);
            }
            Stmt::Switch { disc, cases, .. } => {
                changed |= replace_reads_in_expr(disc, target);
                for (ce, _) in cases {
                    changed |= replace_reads_in_expr(ce, target);
                }
            }
            _ => {}
        },
    }
    changed
}

fn replace_reads_in_nodes_from(
    nodes: &mut [SNode],
    start_root_idx: usize,
    start_leaf_idx: usize,
    target: &str,
) -> bool {
    let mut changed = false;
    let mut nstack: Vec<&mut [SNode]> = Vec::new();
    for (r_idx, node) in nodes.iter_mut().enumerate().skip(start_root_idx) {
        if r_idx == start_root_idx
            && let SNode::Stmts(leaves) = node
        {
            for l in leaves.iter_mut().skip(start_leaf_idx) {
                changed |= replace_reads_in_leaf(l, target);
            }
            continue;
        }
        nstack.push(std::slice::from_mut(node));
    }
    while let Some(slice) = nstack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            nstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    changed |= replace_reads_in_leaf(l, target);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                changed |= replace_reads_in_expr(cond, target);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    changed |= replace_reads_in_expr(c, target);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                changed |= replace_reads_in_expr(cond, target);
                nstack.push(body);
            }
            SNode::ForOf { iter, body, .. } => {
                changed |= replace_reads_in_expr(iter, target);
                nstack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                changed |= replace_reads_in_expr(obj, target);
                nstack.push(body);
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    nstack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    nstack.push(&mut c.body);
                }
                nstack.push(body);
            }
            SNode::Switch { disc, cases } => {
                changed |= replace_reads_in_expr(disc, target);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        changed |= replace_reads_in_expr(t, target);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
    changed
}

fn collect_arrow_eligible_closures_in_nodes(
    nodes: &[SNode],
    start_root_idx: usize,
    start_leaf_idx: usize,
    this_var: &str,
    graph: &BatchInlineGraph,
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> Vec<(FuncId, FunctionKind)> {
    let mut eligible: BTreeMap<FuncId, Option<FunctionKind>> = BTreeMap::new();
    let check_closure =
        |cfid: FuncId,
         cname: &str,
         ckind: FunctionKind,
         in_method_slot: bool,
         eligible: &mut BTreeMap<FuncId, Option<FunctionKind>>| {
            if !subtree_reads_name(cfid, this_var, graph, batch) {
                return;
            }
            if in_method_slot {
                eligible.insert(cfid, None);
                return;
            }
            let Some(cprep) = batch.get(&cfid) else {
                eligible.insert(cfid, None);
                return;
            };
            if func_shadows_name(cprep, this_var) {
                eligible.insert(cfid, None);
                return;
            }
            let target_kind = match ckind {
                FunctionKind::Arrow if cprep.rf.kind == FunctionKind::Arrow => {
                    Some(FunctionKind::Arrow)
                }
                FunctionKind::AsyncArrow if cprep.rf.kind == FunctionKind::AsyncArrow => {
                    Some(FunctionKind::AsyncArrow)
                }
                FunctionKind::Function
                    if !graph.non_arrow_funcs.contains(&cfid)
                        && is_synthetic_anon_closure_name(cname)
                        && can_upgrade_body_to_arrow(cprep, cname) =>
                {
                    Some(FunctionKind::Arrow)
                }
                FunctionKind::Async
                    if !graph.non_arrow_funcs.contains(&cfid)
                        && is_synthetic_anon_closure_name(cname)
                        && can_upgrade_body_to_arrow(cprep, cname) =>
                {
                    Some(FunctionKind::AsyncArrow)
                }
                _ => None,
            };
            match eligible.get(&cfid) {
                Some(None) => {}
                Some(Some(prev)) if Some(*prev) != target_kind => {
                    eligible.insert(cfid, None);
                }
                _ => {
                    eligible.insert(cfid, target_kind);
                }
            }
        };

    let scan_expr =
        |root: &Expr, root_method: bool, eligible: &mut BTreeMap<FuncId, Option<FunctionKind>>| {
            let mut estack: Vec<(&Expr, bool)> = vec![(root, root_method)];
            while let Some((cur, is_meth)) = estack.pop() {
                match cur {
                    Expr::Closure {
                        body, name, kind, ..
                    } => {
                        check_closure(*body, name, *kind, is_meth, eligible);
                        for c in expr_children(cur) {
                            estack.push((c, false));
                        }
                    }
                    Expr::ObjectBuild { entries } => {
                        for en in entries {
                            match en {
                                ObjEntry::Method(_, f)
                                | ObjEntry::Getter(_, f)
                                | ObjEntry::Setter(_, f) => {
                                    estack.push((f, true));
                                }
                                ObjEntry::KeyValue(_, v)
                                | ObjEntry::Spread(v)
                                | ObjEntry::Proto(v) => estack.push((v, false)),
                                ObjEntry::Computed(k, v) => {
                                    estack.push((k, false));
                                    estack.push((v, false));
                                }
                            }
                        }
                    }
                    Expr::DefineGetterSetter {
                        obj,
                        key,
                        getter,
                        setter,
                    } => {
                        estack.push((obj, false));
                        estack.push((key, false));
                        estack.push((getter, true));
                        estack.push((setter, true));
                    }
                    _ => {
                        for c in expr_children(cur) {
                            estack.push((c, false));
                        }
                    }
                }
            }
        };

    let mut nstack: Vec<&[SNode]> = Vec::new();
    for (r_idx, node) in nodes.iter().enumerate().skip(start_root_idx) {
        if r_idx == start_root_idx
            && let SNode::Stmts(leaves) = node
        {
            for l in leaves.iter().skip(start_leaf_idx) {
                let is_def_method = matches!(l, Leaf::Raw(Stmt::DefineMethod { .. }));
                if let Leaf::Raw(Stmt::DefineMethod { object, func, .. }) = l {
                    scan_expr(object, false, &mut eligible);
                    scan_expr(func, true, &mut eligible);
                } else {
                    let _ = is_def_method;
                    for e in leaf_exprs(l) {
                        scan_expr(e, false, &mut eligible);
                    }
                }
            }
            continue;
        }
        nstack.push(std::slice::from_ref(node));
    }
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(Stmt::DefineMethod { object, func, .. }) = l {
                            scan_expr(object, false, &mut eligible);
                            scan_expr(func, true, &mut eligible);
                        } else {
                            for e in leaf_exprs(l) {
                                scan_expr(e, false, &mut eligible);
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    scan_expr(cond, false, &mut eligible);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        scan_expr(c, false, &mut eligible);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    scan_expr(cond, false, &mut eligible);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    scan_expr(iter, false, &mut eligible);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    scan_expr(obj, false, &mut eligible);
                    nstack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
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
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    scan_expr(disc, false, &mut eligible);
                    for c in cases {
                        for t in &c.tests {
                            scan_expr(t, false, &mut eligible);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    eligible
        .into_iter()
        .filter_map(|(cfid, opt_k)| opt_k.map(|k| (cfid, k)))
        .collect()
}

fn update_closure_kinds_in_nodes(nodes: &mut [SNode], updates: &BTreeMap<FuncId, FunctionKind>) {
    let update_expr = |root: &mut Expr| {
        let mut estack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = estack.pop() {
            if let Expr::Closure { body, kind, .. } = cur
                && let Some(&new_kind) = updates.get(body)
            {
                *kind = new_kind;
            }
            estack.extend(expr_children_mut(cur));
        }
    };
    let mut nstack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            nstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    match l {
                        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => {
                            update_expr(v)
                        }
                        Leaf::Decl { value: None, .. } => {}
                        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
                            update_expr(obj)
                        }
                        Leaf::Raw(s) => match s {
                            Stmt::Declare { value, .. }
                            | Stmt::PhiAssign { value, .. }
                            | Stmt::Expr(value)
                            | Stmt::LexStore { value, .. }
                            | Stmt::GlobalStore { value, .. }
                            | Stmt::ModuleStore { value, .. }
                            | Stmt::Throw(value)
                            | Stmt::ThrowIfNotObject { value, .. }
                            | Stmt::Return(Some(value)) => update_expr(value),
                            Stmt::StoreProp { object, value, .. }
                            | Stmt::StorePrivate { object, value, .. }
                            | Stmt::DefineMethod {
                                object,
                                func: value,
                                ..
                            } => {
                                update_expr(object);
                                update_expr(value);
                            }
                            Stmt::StoreIndex {
                                object,
                                index: k,
                                value,
                                ..
                            }
                            | Stmt::StoreDyn {
                                object,
                                key: k,
                                value,
                                ..
                            } => {
                                update_expr(object);
                                update_expr(k);
                                update_expr(value);
                            }
                            Stmt::StoreSuper { key, value, .. } => {
                                if let Some(k) = key {
                                    update_expr(k);
                                }
                                update_expr(value);
                            }
                            Stmt::CondBranch { cond, .. } => update_expr(cond),
                            Stmt::Switch { disc, cases, .. } => {
                                update_expr(disc);
                                for (ce, _) in cases {
                                    update_expr(ce);
                                }
                            }
                            _ => {}
                        },
                    }
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                update_expr(cond);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    update_expr(c);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                update_expr(cond);
                nstack.push(body);
            }
            SNode::ForOf { iter, body, .. } => {
                update_expr(iter);
                nstack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                update_expr(obj);
                nstack.push(body);
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    nstack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    nstack.push(&mut c.body);
                }
                nstack.push(body);
            }
            SNode::Switch { disc, cases } => {
                update_expr(disc);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        update_expr(t);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

fn recover_this_slot_for_func(
    module: &Module,
    fid: FuncId,
    desc: &[FuncId],
    graph: &BatchInlineGraph,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
) -> bool {
    let (init_idx, this_var, is_derived, derived_site) = {
        let Some(prep) = batch.get(&fid) else {
            return false;
        };
        let Some(SNode::Stmts(first_leaves)) = prep.body.first() else {
            return false;
        };
        let mut found_init: Option<(usize, String)> = None;
        for (li, leaf) in first_leaves.iter().enumerate() {
            match leaf {
                Leaf::Decl {
                    name,
                    value: Some(Expr::Ident(id)),
                    ..
                }
                | Leaf::Raw(Stmt::LexStore {
                    own: true,
                    name,
                    value: Expr::Ident(id),
                    ..
                })
                | Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value: Expr::Ident(id),
                    ..
                }) if id == "this" => {
                    let clean = sanitize(name);
                    if clean != "this" && !prep.rf.params.contains(&clean) {
                        found_init = Some((li, clean));
                        break;
                    }
                }
                Leaf::Raw(
                    Stmt::ScopePush { .. } | Stmt::PrivateNames { .. } | Stmt::Elided { .. },
                ) => {}
                Leaf::Decl { value: Some(v), .. }
                | Leaf::Raw(Stmt::Declare { value: v, .. })
                | Leaf::Raw(Stmt::LexStore { value: v, .. })
                    if !expr_may_invoke_closure(v) => {}
                Leaf::Decl { value: None, .. } => {}
                _ => break,
            }
        }
        let Some((init_idx, this_var)) = found_init else {
            return false;
        };

        // Ensure no descendant ever writes to `this_var`.
        let desc_has_writes = desc.iter().any(|dfid| {
            batch.get(dfid).is_some_and(|dp| {
                let (_, w) = count_reads_and_writes_in_nodes(&dp.body, &this_var);
                w > 0
            })
        });
        if desc_has_writes {
            return false;
        }

        // Ensure zero reads of `this_var` before `init_idx` in `first_leaves`.
        if first_leaves[..init_idx].iter().any(|l| {
            leaf_exprs(l)
                .iter()
                .any(|e| crate::folds::expr_uses_name(e, &this_var))
        }) {
            return false;
        }

        let is_derived = is_derived_ctor_func(module, fid, &prep.body);
        let (_, own_writes) = count_reads_and_writes_in_nodes(&prep.body, &this_var);
        if is_derived {
            if own_writes != 2 {
                return false;
            }
            let Some(site) = find_derived_super_site(prep, init_idx, &this_var, desc, batch) else {
                return false;
            };
            (init_idx, this_var, true, Some(site))
        } else {
            if own_writes != 1 {
                return false;
            }
            (init_idx, this_var, false, None)
        }
    };

    let mut changed = false;
    let mut derived_super_pos: Option<(usize, usize)> = None;
    let (after_root_idx, mut after_leaf_idx) = if is_derived {
        let Some(site) = derived_site else {
            return false;
        };
        let Some(prep_mut) = batch.get_mut(&fid) else {
            return false;
        };
        match site {
            DerivedSuperMatch::DirectAssign { root_idx, leaf_idx } => {
                if let Some(SNode::Stmts(leaves)) = prep_mut.body.get_mut(root_idx)
                    && let Some(leaf) = leaves.get_mut(leaf_idx)
                {
                    let sup_expr = match leaf {
                        Leaf::Assign { value, .. } | Leaf::Raw(Stmt::LexStore { value, .. }) => {
                            Some(std::mem::replace(value, Expr::Lit(Lit::Undefined)))
                        }
                        _ => None,
                    };
                    if let Some(se) = sup_expr {
                        *leaf = Leaf::Raw(Stmt::Expr(se));
                        changed = true;
                    }
                }
                derived_super_pos = Some((root_idx, leaf_idx));
                (root_idx, leaf_idx + 1)
            }
            DerivedSuperMatch::TempAssign {
                root_idx,
                decl_idx,
                assign_idx,
                temp_name: s_name,
            } => {
                if let Some(SNode::Stmts(leaves)) = prep_mut.body.get_mut(root_idx) {
                    leaves.remove(assign_idx);
                    if let Some(Leaf::Raw(Stmt::Declare { value, .. })) = leaves.get_mut(decl_idx) {
                        let sup_expr = std::mem::replace(value, Expr::Lit(Lit::Undefined));
                        leaves[decl_idx] = Leaf::Raw(Stmt::Expr(sup_expr));
                        changed = true;
                    }
                }
                changed |= replace_reads_in_nodes_from(
                    &mut prep_mut.body,
                    root_idx,
                    decl_idx + 1,
                    &s_name,
                );
                derived_super_pos = Some((root_idx, decl_idx));
                (root_idx, decl_idx + 1)
            }
        }
    } else {
        (0, init_idx + 1)
    };

    if let Some(prep_mut) = batch.get_mut(&fid) {
        changed |= replace_reads_in_nodes_from(
            &mut prep_mut.body,
            after_root_idx,
            after_leaf_idx,
            &this_var,
        );
    }

    // Propagate lexical `this` into direct/transitive arrow & upgradable anonymous closures.
    let mut visited_parents: HashSet<FuncId> = HashSet::new();
    let mut queue: Vec<(FuncId, usize, usize)> = vec![(fid, after_root_idx, after_leaf_idx)];
    while let Some((p_fid, s_root, s_leaf)) = queue.pop() {
        if !visited_parents.insert(p_fid) {
            continue;
        }
        let eligible = {
            let Some(p_prep) = batch.get(&p_fid) else {
                continue;
            };
            collect_arrow_eligible_closures_in_nodes(
                &p_prep.body,
                s_root,
                s_leaf,
                &this_var,
                graph,
                batch,
            )
        };
        if eligible.is_empty() {
            continue;
        }
        let updates: BTreeMap<FuncId, FunctionKind> = eligible.iter().copied().collect();
        if let Some(p_prep) = batch.get_mut(&p_fid) {
            update_closure_kinds_in_nodes(&mut p_prep.body, &updates);
        }
        for (cfid, new_kind) in eligible {
            if let Some(c_prep) = batch.get_mut(&cfid) {
                if c_prep.rf.kind != new_kind {
                    c_prep.rf.kind = new_kind;
                    changed = true;
                }
                if replace_reads_in_nodes_from(&mut c_prep.body, 0, 0, &this_var) {
                    propagate_immutable_this_temp_aliases(&mut c_prep.body, &c_prep.rf.params);
                    fold_calls_and_leftmost_temps_with_params(&mut c_prep.body, &c_prep.rf.params);
                    changed = true;
                }
            }
            queue.push((cfid, 0, 0));
        }
    }

    // Remove `let this_var = this;` if 0 reads remain across `fid` and all descendants;
    // otherwise, in a derived constructor, strip the pre-`super()` `= this` TDZ read and
    // restore `this_var = this;` immediately after `super(...)`.
    let zero_reads_remaining = batch.get(&fid).is_some_and(|prep| {
        let (own_reads, _) = count_reads_and_writes_in_nodes(&prep.body, &this_var);
        own_reads == 0
            && desc.iter().all(|dfid| {
                batch.get(dfid).is_some_and(|dp| {
                    let (r, _) = count_reads_and_writes_in_nodes(&dp.body, &this_var);
                    r == 0
                })
            })
    });

    if zero_reads_remaining
        && let Some(prep_mut) = batch.get_mut(&fid)
        && let Some(SNode::Stmts(first_leaves)) = prep_mut.body.first_mut()
    {
        if init_idx < first_leaves.len() {
            first_leaves.remove(init_idx);
            let _ = &mut after_leaf_idx;
            changed = true;
        }
        propagate_immutable_this_temp_aliases(&mut prep_mut.body, &prep_mut.rf.params);
        // Re-run 4a/4b in case replacing `this_var` / `s` with `this` exposed new
        // single-use `this.method.call(this, ...)` or leftmost chains!
        fold_calls_and_leftmost_temps_with_params(&mut prep_mut.body, &prep_mut.rf.params);
    } else if !zero_reads_remaining
        && let Some((sup_root, sup_idx)) = derived_super_pos
        && let Some(prep_mut) = batch.get_mut(&fid)
    {
        let lex_meta = match prep_mut.body.first() {
            Some(SNode::Stmts(first_leaves)) => match first_leaves.get(init_idx) {
                Some(Leaf::Raw(Stmt::LexStore {
                    level,
                    slot,
                    name,
                    own,
                    ..
                })) => Some((*level, *slot, name.clone(), *own)),
                _ => None,
            },
            _ => None,
        };
        let post_super_assign = match &lex_meta {
            Some((level, slot, raw_name, own)) => Leaf::Raw(Stmt::LexStore {
                level: *level,
                slot: *slot,
                name: raw_name.clone(),
                value: Expr::Ident("this".to_string()),
                own: *own,
            }),
            None => Leaf::Assign {
                target: this_var.clone(),
                value: Expr::Ident("this".to_string()),
            },
        };
        if let Some(SNode::Stmts(sup_leaves)) = prep_mut.body.get_mut(sup_root)
            && sup_idx < sup_leaves.len()
        {
            sup_leaves.insert(sup_idx + 1, post_super_assign);
        }
        if let Some(SNode::Stmts(first_leaves)) = prep_mut.body.first_mut()
            && init_idx < first_leaves.len()
        {
            if lex_meta.is_some() {
                first_leaves.remove(init_idx);
            } else {
                first_leaves[init_idx] = Leaf::Decl {
                    name: this_var.clone(),
                    mutable: true,
                    value: None,
                };
            }
            changed = true;
        }
        propagate_immutable_this_temp_aliases(&mut prep_mut.body, &prep_mut.rf.params);
        fold_calls_and_leftmost_temps_with_params(&mut prep_mut.body, &prep_mut.rf.params);
    }

    changed
}

fn propagate_immutable_this_temp_aliases(nodes: &mut [SNode], params: &[String]) {
    let mut aliases: BTreeSet<String> = BTreeSet::new();
    crate::folds::walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(Stmt::Declare {
            name,
            mutable: false,
            value: Expr::Ident(id),
            ..
        }) = l
            && id == "this"
        {
            let clean = sanitize(name);
            if clean != "this" && !params.iter().any(|p| sanitize(p) == clean) {
                aliases.insert(clean);
            }
        }
    });
    aliases.retain(|alias| {
        let (_, writes) = count_reads_and_writes_in_nodes(nodes, alias);
        writes == 1
    });
    if aliases.is_empty() {
        return;
    }
    walk_stmts_runs_mut(nodes, |leaves| {
        leaves.retain(|l| {
            !matches!(
                l,
                Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value: Expr::Ident(id),
                    ..
                }) if id == "this" && aliases.contains(&sanitize(name))
            )
        });
    });
    for alias in &aliases {
        let _ = replace_reads_in_nodes_from(nodes, 0, 0, alias);
    }
}

fn body_has_own_lex_store(nodes: &[SNode]) -> bool {
    let mut found = false;
    crate::folds::walk_leaves(nodes, &mut |l| {
        if matches!(l, Leaf::Raw(Stmt::LexStore { own: true, .. })) {
            found = true;
        }
    });
    found
}

fn body_or_desc_uses_any_fallback_lex(
    prep: &PreparedFunc,
    desc: &[FuncId],
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> bool {
    let check_nodes = |nodes: &[SNode]| -> bool {
        let mut hit = false;
        let check_expr = |root: &Expr| -> bool {
            let mut estack: Vec<&Expr> = vec![root];
            while let Some(cur) = estack.pop() {
                if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur
                    && crate::emit::is_fallback_lexenv_name(&sanitize(n))
                {
                    return true;
                }
                estack.extend(expr_children(cur));
            }
            false
        };
        let mut nstack: Vec<&[SNode]> = vec![nodes];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Decl { name, .. }
                                | Leaf::Assign { target: name, .. }
                                | Leaf::Raw(Stmt::LexStore { name, .. })
                                    if crate::emit::is_fallback_lexenv_name(&sanitize(name)) =>
                                {
                                    return true;
                                }
                                _ => {}
                            }
                            if leaf_exprs(l).iter().any(|e| check_expr(e)) {
                                return true;
                            }
                        }
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        if check_expr(cond) {
                            return true;
                        }
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body, .. } => {
                        if cond.as_ref().is_some_and(check_expr) {
                            return true;
                        }
                        nstack.push(body);
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        if check_expr(cond) {
                            return true;
                        }
                        nstack.push(body);
                    }
                    SNode::ForOf { iter, body, .. } => {
                        if check_expr(iter) {
                            return true;
                        }
                        nstack.push(body);
                    }
                    SNode::ForIn { obj, body, .. } => {
                        if check_expr(obj) {
                            return true;
                        }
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
                            nstack.push(&c.body);
                        }
                        nstack.push(body);
                    }
                    SNode::Switch { disc, cases } => {
                        if check_expr(disc) {
                            return true;
                        }
                        for c in cases {
                            if c.tests.iter().any(check_expr) {
                                return true;
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        let _ = &mut hit;
        false
    };

    check_nodes(&prep.body)
        || desc
            .iter()
            .any(|dfid| batch.get(dfid).is_some_and(|dp| check_nodes(&dp.body)))
}

fn prune_dead_scope_markers(
    fid: FuncId,
    desc: &[FuncId],
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
) {
    let can_prune = {
        let Some(prep) = batch.get(&fid) else {
            return;
        };
        if body_has_own_lex_store(&prep.body) {
            false
        } else {
            let mut has_scope_push = false;
            let mut has_unnamed = false;
            let mut named_slots: Vec<String> = Vec::new();
            crate::folds::walk_leaves(&prep.body, &mut |l| {
                if let Leaf::Raw(Stmt::ScopePush { names }) = l {
                    has_scope_push = true;
                    for slot in names {
                        match slot {
                            Some(n) => named_slots.push(sanitize(n)),
                            None => has_unnamed = true,
                        }
                    }
                }
            });
            has_scope_push
                && (!has_unnamed || !body_or_desc_uses_any_fallback_lex(prep, desc, batch))
                && named_slots.iter().all(|sname| {
                    let (r, w) = count_reads_and_writes_in_nodes(&prep.body, sname);
                    r == 0
                        && w == 0
                        && desc.iter().all(|dfid| {
                            batch.get(dfid).is_some_and(|dp| {
                                let (dr, dw) = count_reads_and_writes_in_nodes(&dp.body, sname);
                                dr == 0 && dw == 0
                            })
                        })
                })
        }
    };
    if can_prune && let Some(prep_mut) = batch.get_mut(&fid) {
        walk_stmts_runs_mut(&mut prep_mut.body, |leaves| {
            leaves.retain(|l| !matches!(l, Leaf::Raw(Stmt::ScopePush { .. } | Stmt::ScopePop)));
        });
    }
}

fn prune_empty_stmt_runs(nodes: &mut Vec<SNode>) {
    crate::folds::fold_snode_vecs_postorder(nodes, |seq| {
        seq.retain(|n| !matches!(n, SNode::Stmts(ls) if ls.is_empty()));
    });
}
