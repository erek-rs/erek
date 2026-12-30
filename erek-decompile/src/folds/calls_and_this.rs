//! Stage-B method `.call`/`.bind` desugaring, single-use leftmost temporary
//! chain folding, dead `new.target` slot elimination, and lexical-`this` arrow
//! closure recovery (`Issue #35` Wave 2A).
//!
//! Every AST and call-graph traversal in this module uses explicit heap
//! workstacks (`Vec`) with cycle guards — zero direct or mutual recursion.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use erek_ir::id::FuncId;
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{CallKind, UnOp};

use crate::consts::ConstMethodRefCache;
use crate::emit::{PreparedFunc, stmt_exprs};
use crate::expr::{ArrayElem, Expr, Lit, ObjEntry};
use crate::folds::{
    expr_children_mut, leaf_exprs, push_expr_children, temp_name, walk_stmts_runs_mut,
};
use crate::ident_set_dag::IdentSetDag;
use crate::legalize::{sanitize, sanitize_cow};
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
        let mut ch_buf: Vec<&Expr> = Vec::new();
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
                    ch_buf.clear();
                    push_expr_children(cur, &mut ch_buf);
                    for &c in &ch_buf {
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
            _ => push_expr_children(cur, &mut stack),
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
        push_expr_children(cur, &mut stack);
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

#[derive(Clone, Copy, Debug, Default)]
struct CachedFuncUsage {
    own_reads_trie: u32,
    own_writes_trie: u32,
    params_or_writes_trie: u32,
    subtree_reads_trie: u32,
    subtree_writes_trie: u32,
    subtree_has_fallback_lex: bool,
}

fn prepared_ast_stmt_weight(prep: &PreparedFunc) -> usize {
    let mut stmts = 0usize;
    let mut exprs = 0usize;
    let mut nstack: Vec<&[SNode]> = vec![&prep.body];
    let mut estack: Vec<&Expr> = Vec::new();
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    stmts = stmts.saturating_add(leaves.len());
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            estack.push(e);
                            while let Some(cur) = estack.pop() {
                                exprs = exprs.saturating_add(1);
                                push_expr_children(cur, &mut estack);
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    stmts = stmts.saturating_add(1);
                    estack.push(cond);
                    while let Some(cur) = estack.pop() {
                        exprs = exprs.saturating_add(1);
                        push_expr_children(cur, &mut estack);
                    }
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    stmts = stmts.saturating_add(1);
                    if let Some(c) = cond {
                        estack.push(c);
                        while let Some(cur) = estack.pop() {
                            exprs = exprs.saturating_add(1);
                            push_expr_children(cur, &mut estack);
                        }
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    stmts = stmts.saturating_add(1);
                    estack.push(cond);
                    while let Some(cur) = estack.pop() {
                        exprs = exprs.saturating_add(1);
                        push_expr_children(cur, &mut estack);
                    }
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. }
                | SNode::ForIn {
                    obj: iter, body, ..
                } => {
                    stmts = stmts.saturating_add(1);
                    estack.push(iter);
                    while let Some(cur) = estack.pop() {
                        exprs = exprs.saturating_add(1);
                        push_expr_children(cur, &mut estack);
                    }
                    nstack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => {
                    stmts = stmts.saturating_add(1);
                    nstack.push(body);
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    stmts = stmts
                        .saturating_add(1)
                        .saturating_add(catches.len())
                        .saturating_add(usize::from(finally.is_some()));
                    if let Some(fin) = finally {
                        nstack.push(fin);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    stmts = stmts.saturating_add(1).saturating_add(cases.len());
                    estack.push(disc);
                    while let Some(cur) = estack.pop() {
                        exprs = exprs.saturating_add(1);
                        push_expr_children(cur, &mut estack);
                    }
                    for c in cases {
                        for t in &c.tests {
                            estack.push(t);
                            while let Some(cur) = estack.pop() {
                                exprs = exprs.saturating_add(1);
                                push_expr_children(cur, &mut estack);
                            }
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                    stmts = stmts.saturating_add(1);
                }
            }
        }
    }
    stmts.saturating_add(exprs / 4).max(1)
}

#[cfg(test)]
#[inline]
pub(crate) fn prepared_ast_stmt_weight_for_test(prep: &PreparedFunc) -> usize {
    prepared_ast_stmt_weight(prep)
}

#[inline]
fn for_each_inst_inline_const(
    module: &Module,
    op: &erek_ir::Op,
    mut visit: impl FnMut(erek_ir::ConstId),
) {
    match op {
        erek_ir::Op::DefineClass(cls) | erek_ir::Op::DefineSendableClass(cls) => {
            visit(cls.members);
        }
        erek_ir::Op::AllocObject { shape }
        | erek_ir::Op::AllocArray { shape: Some(shape) }
        | erek_ir::Op::LoadConst(shape)
        | erek_ir::Op::CreatePrivateNames { names: shape, .. } => {
            visit(*shape);
        }
        _ => {}
    }
    op.for_each_operand(|v| {
        if let Some(erek_ir::ValueDef::Const(cid)) = module.value(v).map(|vd| vd.def) {
            visit(cid);
        }
    });
}

fn collect_func_inline_children_for_ast_cache(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    fid: FuncId,
) -> Vec<FuncId> {
    let n_funcs = module.functions.len();
    let Some(fd) = module.func(fid) else {
        return Vec::new();
    };
    let mut out: Vec<FuncId> = Vec::new();
    for &bid in &fd.blocks {
        let Some(blk) = module.block(bid) else {
            continue;
        };
        for &iid in &blk.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                erek_ir::Op::DefineFunc { body, .. } => {
                    if *body != fid && body.index() < n_funcs {
                        out.push(*body);
                    }
                }
                erek_ir::Op::DefineClass(cls) | erek_ir::Op::DefineSendableClass(cls) => {
                    if cls.ctor != fid && cls.ctor.index() < n_funcs {
                        out.push(cls.ctor);
                    }
                    for &m in method_refs.get(cls.members) {
                        if m != fid && m.index() < n_funcs {
                            out.push(m);
                        }
                    }
                }
                erek_ir::Op::AllocObject { shape } => {
                    for &m in method_refs.get(*shape) {
                        if m != fid && m.index() < n_funcs {
                            out.push(m);
                        }
                    }
                }
                erek_ir::Op::CreatePrivateNames { names, .. } => {
                    crate::names::for_each_private_method_in_const(module, *names, |m| {
                        if m != fid && m.index() < n_funcs {
                            out.push(m);
                        }
                    });
                }
                _ => {}
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Collect all inline and literal-method children of `fid` required for a
/// cross-batch usage summary to be complete (a strict superset of
/// [`collect_func_inline_children_for_ast_cache`] that also includes any
/// [`erek_ir::Const::MethodRef`] inside `AllocArray`, `LoadConst`, or constant
/// instruction operands), while folding constants already present in
/// `ready_consts` in `O(1)` without re-scanning their method lists.
fn collect_func_inline_children_for_summary(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    ready_consts: &HashMap<erek_ir::ConstId, (u32, u32, bool)>,
    fid: FuncId,
) -> (Vec<FuncId>, Vec<(u32, u32, bool)>) {
    let n_funcs = module.functions.len();
    let Some(fd) = module.func(fid) else {
        return (Vec::new(), Vec::new());
    };
    let mut out = collect_func_inline_children_for_ast_cache(module, method_refs, fid);
    let mut ready_const_usages: Vec<(u32, u32, bool)> = Vec::new();
    let mut seen_consts: HashSet<erek_ir::ConstId> = HashSet::new();
    for &bid in &fd.blocks {
        let Some(blk) = module.block(bid) else {
            continue;
        };
        for &iid in &blk.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            for_each_inst_inline_const(module, &inst.op, |cid| {
                if !seen_consts.insert(cid) {
                    return;
                }
                if let Some(&rc) = ready_consts.get(&cid) {
                    ready_const_usages.push(rc);
                } else {
                    for &m in method_refs.get(cid) {
                        if m != fid && m.index() < n_funcs {
                            out.push(m);
                        }
                    }
                }
            });
        }
    }
    out.sort_unstable();
    out.dedup();
    (out, ready_const_usages)
}

/// Bounded cross-batch Pass-2 cache separating:
/// 1. Lightweight [`CachedFuncUsage`] + [`IdentSetDag`] identifier summaries
///    (`summaries` + `ready_consts`), retained until each function's final
///    top-level user (`evict_at_top_ord`), and
/// 2. Heavy [`PreparedFunc`] ASTs (`prepared_funcs`), bounded within the active
///    `BatchLimits` statement budget so peak resident AST memory never scales
///    with total shared inline function count across the module.
#[derive(Debug, Default)]
pub(crate) struct SharedMultiRefCache {
    usage_dag: IdentSetDag,
    has_summary_dense: Vec<bool>,
    has_const_summary_dense: Vec<bool>,
    summaries: HashMap<FuncId, CachedFuncUsage>,
    ready_consts: HashMap<erek_ir::ConstId, (u32, u32, bool)>,
    has_prepared_dense: Vec<bool>,
    has_prepared_const_dense: Vec<bool>,
    prepared_consts: HashSet<erek_ir::ConstId>,
    prepared_funcs: HashMap<FuncId, PreparedFunc>,
    ast_weights: HashMap<FuncId, usize>,
    ast_children: HashMap<FuncId, BTreeSet<FuncId>>,
    ast_parents: HashMap<FuncId, BTreeSet<FuncId>>,
    next_ast_seq: u64,
    ast_seq_of: HashMap<FuncId, u64>,
    all_resident_fifo: BTreeMap<u64, FuncId>,
    root_resident_fifo: BTreeMap<u64, FuncId>,
    resident_ast_stmts: usize,
    peak_resident_ast_stmts: usize,
    #[cfg(test)]
    peak_usage_dag_nodes: usize,
    #[cfg(test)]
    peak_all_resident_fifo_len: usize,
    #[cfg(test)]
    peak_prepared_funcs_len: usize,
}

impl SharedMultiRefCache {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.summaries.is_empty() && self.prepared_funcs.is_empty()
    }

    #[inline]
    pub(crate) fn has_prepared_ast(&self, fid: FuncId) -> bool {
        self.has_prepared_dense
            .get(fid.index())
            .copied()
            .unwrap_or_else(|| self.prepared_funcs.contains_key(&fid))
    }

    #[inline]
    pub(crate) fn has_summary(&self, fid: FuncId) -> bool {
        self.has_summary_dense
            .get(fid.index())
            .copied()
            .unwrap_or_else(|| self.summaries.contains_key(&fid))
    }

    #[inline]
    pub(crate) fn has_const_summary(&self, cid: erek_ir::ConstId) -> bool {
        self.has_const_summary_dense
            .get(cid.index())
            .copied()
            .unwrap_or_else(|| self.ready_consts.contains_key(&cid))
    }

    #[inline]
    pub(crate) fn has_prepared_const(&self, cid: erek_ir::ConstId) -> bool {
        self.has_prepared_const_dense
            .get(cid.index())
            .copied()
            .unwrap_or_else(|| self.prepared_consts.contains(&cid))
    }

    #[inline]
    pub(crate) fn get_prepared(&self, fid: FuncId) -> Option<&PreparedFunc> {
        self.prepared_funcs.get(&fid)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn peak_resident_ast_stmts(&self) -> usize {
        self.peak_resident_ast_stmts
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn peak_usage_dag_nodes(&self) -> usize {
        self.peak_usage_dag_nodes.max(self.usage_dag.node_count())
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn peak_all_resident_fifo_len(&self) -> usize {
        self.peak_all_resident_fifo_len
            .max(self.all_resident_fifo.len())
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn peak_prepared_funcs_len(&self) -> usize {
        self.peak_prepared_funcs_len.max(self.prepared_funcs.len())
    }

    #[cfg(test)]
    fn observe_debug_peaks(&mut self) {
        self.peak_usage_dag_nodes = self.peak_usage_dag_nodes.max(self.usage_dag.node_count());
        self.peak_all_resident_fifo_len = self
            .peak_all_resident_fifo_len
            .max(self.all_resident_fifo.len());
        self.peak_prepared_funcs_len = self.peak_prepared_funcs_len.max(self.prepared_funcs.len());
        assert_eq!(
            self.all_resident_fifo.len(),
            self.prepared_funcs.len(),
            "all_resident_fifo must contain zero stale tombstones"
        );
        assert_eq!(
            self.ast_seq_of.len(),
            self.prepared_funcs.len(),
            "ast_seq_of must match prepared_funcs cardinality"
        );
        assert!(
            self.root_resident_fifo.len() <= self.all_resident_fifo.len(),
            "root_resident_fifo must be a subset of all_resident_fifo"
        );
    }

    #[cfg(test)]
    fn assert_queue_bijection(&self) {
        assert_eq!(self.all_resident_fifo.len(), self.prepared_funcs.len());
        assert_eq!(self.ast_seq_of.len(), self.prepared_funcs.len());
        for (&seq, &fid) in &self.all_resident_fifo {
            assert!(self.prepared_funcs.contains_key(&fid));
            assert!(
                self.has_summary(fid),
                "resident AST fn#{} must have a complete usage summary",
                fid.index()
            );
            assert_eq!(self.ast_seq_of.get(&fid), Some(&seq));
            let is_root = self.ast_parents.get(&fid).is_none_or(BTreeSet::is_empty);
            assert_eq!(self.root_resident_fifo.get(&seq) == Some(&fid), is_root);
        }
        for (&seq, &fid) in &self.root_resident_fifo {
            assert_eq!(self.all_resident_fifo.get(&seq), Some(&fid));
            assert!(self.ast_parents.get(&fid).is_none_or(BTreeSet::is_empty));
        }
    }

    fn refresh_const_summaries_for(
        &mut self,
        index: &crate::names::DecompileIndex,
        newly_summarized: &[FuncId],
    ) {
        let mut candidate_cids: BTreeSet<erek_ir::ConstId> = BTreeSet::new();
        for &fid in newly_summarized {
            for &cid in index.desugar_summary.inline_consts_of(fid) {
                candidate_cids.insert(cid);
            }
        }
        let mut r_tries: Vec<u32> = Vec::new();
        let mut w_tries: Vec<u32> = Vec::new();
        for cid in candidate_cids {
            let methods = index.const_method_refs.get(cid);
            if methods.is_empty() || !methods.iter().all(|m| self.has_summary(*m)) {
                continue;
            }
            r_tries.clear();
            w_tries.clear();
            let mut cfb = false;
            for &m in methods {
                if let Some(u) = self.summaries.get(&m) {
                    if u.subtree_reads_trie != 0 {
                        r_tries.push(u.subtree_reads_trie);
                    }
                    if u.subtree_writes_trie != 0 {
                        w_tries.push(u.subtree_writes_trie);
                    }
                    cfb |= u.subtree_has_fallback_lex;
                }
            }
            let cr = self.usage_dag.union_many(&r_tries);
            let cw = self.usage_dag.union_many(&w_tries);
            let cidx = cid.index();
            if cidx >= self.has_const_summary_dense.len() {
                self.has_const_summary_dense
                    .resize(cidx.saturating_add(1), false);
            }
            self.has_const_summary_dense[cidx] = true;
            self.ready_consts.insert(cid, (cr, cw, cfb));
        }
        #[cfg(test)]
        self.observe_debug_peaks();
    }

    fn refresh_prepared_consts_for(
        &mut self,
        index: &crate::names::DecompileIndex,
        newly_stored: &[FuncId],
    ) {
        let mut candidate_cids: BTreeSet<erek_ir::ConstId> = BTreeSet::new();
        for &fid in newly_stored {
            for &cid in index.desugar_summary.inline_consts_of(fid) {
                candidate_cids.insert(cid);
            }
        }
        for cid in candidate_cids {
            if self.has_prepared_const(cid) {
                continue;
            }
            let methods = index.const_method_refs.get(cid);
            if methods.is_empty() || !methods.iter().all(|m| self.has_prepared_ast(*m)) {
                continue;
            }
            let cidx = cid.index();
            if cidx >= self.has_prepared_const_dense.len() {
                self.has_prepared_const_dense
                    .resize(cidx.saturating_add(1), false);
            }
            self.has_prepared_const_dense[cidx] = true;
            self.prepared_consts.insert(cid);
        }
    }

    fn evict_ast_cascade(&mut self, start_fid: FuncId, index: &crate::names::DecompileIndex) {
        if !self.has_prepared_ast(start_fid) {
            return;
        }
        let mut to_evict: Vec<FuncId> = Vec::new();
        let mut seen: HashSet<FuncId> = HashSet::new();
        let mut work: Vec<FuncId> = vec![start_fid];
        seen.insert(start_fid);
        while let Some(cur) = work.pop() {
            to_evict.push(cur);
            if let Some(parents) = self.ast_parents.get(&cur) {
                for &p in parents {
                    if self.has_prepared_ast(p) && seen.insert(p) {
                        work.push(p);
                    }
                }
            }
            if let Some(children) = self.ast_children.get(&cur) {
                for &c in children {
                    if self.has_prepared_ast(c)
                        && !index.desugar_summary.is_multi_or_non_closure_ref(c)
                        && seen.insert(c)
                    {
                        work.push(c);
                    }
                }
            }
        }
        for ev in to_evict {
            if let Some(slot) = self.has_prepared_dense.get_mut(ev.index()) {
                *slot = false;
            }
            if self.prepared_funcs.remove(&ev).is_some() {
                if let Some(seq) = self.ast_seq_of.remove(&ev) {
                    self.all_resident_fifo.remove(&seq);
                    self.root_resident_fifo.remove(&seq);
                }
                if let Some(w) = self.ast_weights.remove(&ev) {
                    self.resident_ast_stmts = self.resident_ast_stmts.saturating_sub(w);
                }
                if let Some(ch_set) = self.ast_children.remove(&ev) {
                    for c in ch_set {
                        let became_empty = if let Some(pset) = self.ast_parents.get_mut(&c) {
                            pset.remove(&ev);
                            pset.is_empty()
                        } else {
                            false
                        };
                        if became_empty {
                            self.ast_parents.remove(&c);
                            if !seen.contains(&c)
                                && self.has_prepared_ast(c)
                                && let Some(&c_seq) = self.ast_seq_of.get(&c)
                            {
                                self.root_resident_fifo.insert(c_seq, c);
                            }
                        }
                    }
                }
                if let Some(p_set) = self.ast_parents.remove(&ev) {
                    for p in p_set {
                        let became_empty = if let Some(cset) = self.ast_children.get_mut(&p) {
                            cset.remove(&ev);
                            cset.is_empty()
                        } else {
                            false
                        };
                        if became_empty {
                            self.ast_children.remove(&p);
                        }
                    }
                }
                for &cid in index.desugar_summary.inline_consts_of(ev) {
                    if let Some(cslot) = self.has_prepared_const_dense.get_mut(cid.index()) {
                        *cslot = false;
                    }
                    self.prepared_consts.remove(&cid);
                }
            }
        }
        debug_assert_eq!(self.all_resident_fifo.len(), self.prepared_funcs.len());
        #[cfg(test)]
        self.observe_debug_peaks();
    }

    pub(crate) fn store_prepared_batch(
        &mut self,
        module: &Module,
        index: &crate::names::DecompileIndex,
        mut candidates: BTreeMap<FuncId, PreparedFunc>,
        ast_stmt_cap: usize,
    ) {
        candidates.retain(|&fid, _| !self.has_prepared_ast(fid));
        if ast_stmt_cap == 0 || candidates.is_empty() {
            return;
        }
        let cand_fids: Vec<FuncId> = candidates.keys().copied().collect();
        let n_cands = cand_fids.len();
        let mut weights: Vec<usize> = Vec::with_capacity(n_cands);
        let mut all_children: Vec<Vec<FuncId>> = Vec::with_capacity(n_cands);
        let mut local_adj: Vec<Vec<usize>> = vec![Vec::new(); n_cands];

        for (i, &fid) in cand_fids.iter().enumerate() {
            let w = candidates.get(&fid).map_or(1, prepared_ast_stmt_weight);
            weights.push(w);
            if !index.desugar_summary.is_multi_or_non_closure_ref(fid)
                && let Some(p) = index.parent_of(fid)
                && p != fid
                && let Ok(pi) = cand_fids.binary_search(&p)
            {
                local_adj[i].push(pi);
                local_adj[pi].push(i);
            }
            let ch =
                collect_func_inline_children_for_ast_cache(module, &index.const_method_refs, fid);
            for &c in &ch {
                if let Ok(ci) = cand_fids.binary_search(&c) {
                    local_adj[i].push(ci);
                    // Group single-ref inner closures atomically with their owning parent
                    // so arrow/TS-enum desugared subtrees never split across AST caching or eviction.
                    if !index.desugar_summary.is_multi_or_non_closure_ref(c) {
                        local_adj[ci].push(i);
                    }
                }
            }
            all_children.push(ch);
        }
        for row in &mut local_adj {
            row.sort_unstable();
            row.dedup();
        }

        // Iterative Tarjan SCC over `0..n_cands` yields atomic single-ref/cycle units
        // in exact reverse-topological (bottom-up: leaves first, parents after) order.
        let mut disc = vec![0u32; n_cands];
        let mut low = vec![0u32; n_cands];
        let mut on_stack = vec![false; n_cands];
        let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n_cands);
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut timer: u32 = 0;
        let mut units: Vec<Vec<usize>> = Vec::new();

        for start in 0..n_cands {
            if disc[start] != 0 {
                continue;
            }
            timer = timer.saturating_add(1);
            disc[start] = timer;
            low[start] = timer;
            on_stack[start] = true;
            tarjan_stack.push(start);
            dfs_stack.push((start, 0));

            while let Some((u, edge_idx)) = dfs_stack.last_mut() {
                let u_idx = *u;
                if *edge_idx < local_adj[u_idx].len() {
                    let w_idx = local_adj[u_idx][*edge_idx];
                    *edge_idx += 1;
                    if disc[w_idx] == 0 {
                        timer = timer.saturating_add(1);
                        disc[w_idx] = timer;
                        low[w_idx] = timer;
                        on_stack[w_idx] = true;
                        tarjan_stack.push(w_idx);
                        dfs_stack.push((w_idx, 0));
                    } else if on_stack[w_idx] && disc[w_idx] < low[u_idx] {
                        low[u_idx] = disc[w_idx];
                    }
                } else {
                    let finished = u_idx;
                    dfs_stack.pop();
                    if let Some(&(parent, _)) = dfs_stack.last()
                        && low[u_idx] < low[parent]
                    {
                        low[parent] = low[u_idx];
                    }
                    if low[u_idx] == disc[u_idx] {
                        let mut members = Vec::new();
                        while let Some(m) = tarjan_stack.pop() {
                            on_stack[m] = false;
                            members.push(m);
                            if m == finished {
                                break;
                            }
                        }
                        members.sort_unstable();
                        units.push(members);
                    }
                }
            }
        }

        let mut newly_stored: Vec<FuncId> = Vec::new();
        let mut pinned: HashSet<FuncId> = HashSet::new();
        let mut pin_work: Vec<FuncId> = Vec::new();

        for members in units {
            let mut unit_complete = true;
            for &mi in &members {
                let fid = cand_fids[mi];
                if !self.has_summary(fid) || !candidates.contains_key(&fid) {
                    unit_complete = false;
                    break;
                }
                if !index.desugar_summary.is_multi_or_non_closure_ref(fid) {
                    let parent_in_unit = index.parent_of(fid).is_some_and(|p| {
                        p != fid
                            && cand_fids
                                .binary_search(&p)
                                .is_ok_and(|pi| members.binary_search(&pi).is_ok())
                    });
                    if !parent_in_unit {
                        unit_complete = false;
                        break;
                    }
                }
            }
            if !unit_complete {
                continue;
            }

            let mut unit_weight = 0usize;
            for &mi in &members {
                unit_weight = unit_weight.saturating_add(weights[mi]);
            }
            if unit_weight > ast_stmt_cap {
                continue;
            }

            let mut all_ext_children_resident = true;
            let mut direct_ext_children: Vec<FuncId> = Vec::new();
            for &mi in &members {
                for &c in &all_children[mi] {
                    let in_unit = cand_fids
                        .binary_search(&c)
                        .is_ok_and(|ci| members.binary_search(&ci).is_ok());
                    if !in_unit {
                        if !self.has_prepared_ast(c) {
                            all_ext_children_resident = false;
                            break;
                        }
                        direct_ext_children.push(c);
                    }
                }
                if !all_ext_children_resident {
                    break;
                }
            }
            if !all_ext_children_resident {
                continue;
            }

            if self.resident_ast_stmts.saturating_add(unit_weight) > ast_stmt_cap {
                pinned.clear();
                pin_work.clear();
                for c in direct_ext_children {
                    if pinned.insert(c) {
                        pin_work.push(c);
                    }
                }
                while let Some(cur) = pin_work.pop() {
                    if let Some(ch) = self.ast_children.get(&cur) {
                        for &nxt in ch {
                            if self.has_prepared_ast(nxt) && pinned.insert(nxt) {
                                pin_work.push(nxt);
                            }
                        }
                    }
                }
                let mut pinned_weight = 0usize;
                for d in &pinned {
                    pinned_weight =
                        pinned_weight.saturating_add(self.ast_weights.get(d).copied().unwrap_or(0));
                }
                if unit_weight.saturating_add(pinned_weight) > ast_stmt_cap {
                    continue;
                }

                let mut evicted_enough = true;
                while self.resident_ast_stmts.saturating_add(unit_weight) > ast_stmt_cap {
                    let any_victim = self
                        .root_resident_fifo
                        .values()
                        .copied()
                        .find(|v| !pinned.contains(v))
                        .or_else(|| {
                            self.all_resident_fifo
                                .values()
                                .copied()
                                .find(|v| !pinned.contains(v))
                        });
                    if let Some(victim) = any_victim {
                        self.evict_ast_cascade(victim, index);
                    } else {
                        evicted_enough = false;
                        break;
                    }
                }
                if !evicted_enough {
                    continue;
                }
            }

            for &mi in &members {
                let fid = cand_fids[mi];
                let Some(pre) = candidates.remove(&fid) else {
                    continue;
                };
                let idx = fid.index();
                if idx >= self.has_prepared_dense.len() {
                    self.has_prepared_dense.resize(idx.saturating_add(1), false);
                }
                self.has_prepared_dense[idx] = true;
                self.prepared_funcs.insert(fid, pre);
                self.ast_weights.insert(fid, weights[mi]);
                self.resident_ast_stmts = self.resident_ast_stmts.saturating_add(weights[mi]);
                let seq = self.next_ast_seq;
                self.next_ast_seq = self.next_ast_seq.saturating_add(1);
                self.ast_seq_of.insert(fid, seq);
                self.all_resident_fifo.insert(seq, fid);
                if self.ast_parents.get(&fid).is_none_or(BTreeSet::is_empty) {
                    self.root_resident_fifo.insert(seq, fid);
                }
                newly_stored.push(fid);
            }
            for &mi in &members {
                let fid = cand_fids[mi];
                if !self.has_prepared_ast(fid) {
                    continue;
                }
                let mut res_ch: BTreeSet<FuncId> = BTreeSet::new();
                for &c in &all_children[mi] {
                    if c != fid && self.has_prepared_ast(c) {
                        res_ch.insert(c);
                        let pset = self.ast_parents.entry(c).or_default();
                        let was_empty = pset.is_empty();
                        if pset.insert(fid)
                            && was_empty
                            && let Some(&c_seq) = self.ast_seq_of.get(&c)
                        {
                            self.root_resident_fifo.remove(&c_seq);
                        }
                    }
                }
                if !res_ch.is_empty() {
                    self.ast_children.insert(fid, res_ch);
                }
            }
            if self.resident_ast_stmts > self.peak_resident_ast_stmts {
                self.peak_resident_ast_stmts = self.resident_ast_stmts;
            }
            debug_assert!(self.resident_ast_stmts <= ast_stmt_cap);
            debug_assert_eq!(self.all_resident_fifo.len(), self.prepared_funcs.len());
        }

        if !newly_stored.is_empty() {
            self.refresh_prepared_consts_for(index, &newly_stored);
        }
        #[cfg(test)]
        {
            self.observe_debug_peaks();
            self.assert_queue_bijection();
            for &fid in self.prepared_funcs.keys() {
                if !index.desugar_summary.is_multi_or_non_closure_ref(fid) {
                    let parent = index
                        .parent_of(fid)
                        .expect("cached single-ref closure must have an owning parent");
                    assert!(
                        self.has_prepared_ast(parent),
                        "single-ref closure fn#{} cached without owning parent fn#{}",
                        fid.index(),
                        parent.index()
                    );
                }
            }
        }
    }

    pub(crate) fn evict(&mut self, fid: FuncId, index: &crate::names::DecompileIndex) {
        if self.has_prepared_ast(fid) {
            self.evict_ast_cascade(fid, index);
        }
        if let Some(slot) = self.has_summary_dense.get_mut(fid.index()) {
            *slot = false;
        }
        if self.summaries.remove(&fid).is_some() {
            for &cid in index.desugar_summary.inline_consts_of(fid) {
                if let Some(cslot) = self.has_const_summary_dense.get_mut(cid.index()) {
                    *cslot = false;
                }
                self.ready_consts.remove(&cid);
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        #[cfg(test)]
        self.observe_debug_peaks();
        self.usage_dag = IdentSetDag::new();
        self.has_summary_dense.clear();
        self.has_const_summary_dense.clear();
        self.summaries.clear();
        self.ready_consts.clear();
        self.has_prepared_dense.clear();
        self.has_prepared_const_dense.clear();
        self.prepared_consts.clear();
        self.prepared_funcs.clear();
        self.ast_weights.clear();
        self.ast_children.clear();
        self.ast_parents.clear();
        self.next_ast_seq = 0;
        self.ast_seq_of.clear();
        self.all_resident_fifo.clear();
        self.root_resident_fifo.clear();
        self.resident_ast_stmts = 0;
    }

    #[inline]
    pub(crate) fn subtree_reads_or_writes(&self, fid: FuncId, target: &str) -> bool {
        let Some(tid) = self.usage_dag.lookup_id(target) else {
            return false;
        };
        self.summaries.get(&fid).is_some_and(|u| {
            self.usage_dag.contains(u.subtree_reads_trie, tid)
                || self.usage_dag.contains(u.subtree_writes_trie, tid)
        })
    }

    fn record_batch_summaries(
        &mut self,
        module: &Module,
        index: &crate::names::DecompileIndex,
        method_refs: &ConstMethodRefCache,
        graph: &BatchInlineGraph,
        usage: &BatchUsageParts,
        all_fids: &[FuncId],
    ) {
        let mut cand_v: Vec<FuncId> = Vec::new();
        let mut in_cand: HashSet<FuncId> = HashSet::new();
        for &fid in all_fids {
            if index.desugar_summary.is_in_multi_ref_inline_subtree(fid)
                && !self.has_summary(fid)
                && in_cand.insert(fid)
            {
                cand_v.push(fid);
            }
        }
        if cand_v.is_empty() {
            return;
        }

        // Expand downward within `usage.per_func` across all IR + AST inline children
        // (including `AllocArray` / `LoadConst` / constant-operand method refs) so every
        // un-summarized in-batch dependency is verified bottom-up before its parents.
        let mut summary_children: HashMap<FuncId, Vec<FuncId>> =
            HashMap::with_capacity(cand_v.len());
        let mut summary_ready_consts: HashMap<FuncId, Vec<(u32, u32, bool)>> = HashMap::new();
        let mut scan_cursor = 0usize;
        while scan_cursor < cand_v.len() {
            let u = cand_v[scan_cursor];
            scan_cursor += 1;
            let (mut ch, ready_rc) = collect_func_inline_children_for_summary(
                module,
                method_refs,
                &self.ready_consts,
                u,
            );
            if let Some(ast_ch) = graph.children.get(&u) {
                for &c in ast_ch {
                    if c != u {
                        ch.push(c);
                    }
                }
                ch.sort_unstable();
                ch.dedup();
            }
            for &c in &ch {
                if !self.has_summary(c) && usage.per_func.contains_key(&c) && in_cand.insert(c) {
                    cand_v.push(c);
                }
            }
            if !ready_rc.is_empty() {
                summary_ready_consts.insert(u, ready_rc);
            }
            summary_children.insert(u, ch);
        }

        cand_v.sort_unstable();
        let mut cand_idx: HashMap<FuncId, u32> = HashMap::with_capacity(cand_v.len());
        for (i, &fid) in cand_v.iter().enumerate() {
            cand_idx.insert(fid, i as u32);
        }

        // Iterative Tarjan SCC along `parent -> child` edges emits SCCs in exact
        // bottom-up (children/leaves first, parents after) reverse-topological order.
        let cand_idx_ref = &cand_idx;
        let summary_children_ref = &summary_children;
        let sccs = erek_ir::scc::tarjan_scc(cand_v.len(), |u| {
            let u_fid = cand_v[u as usize];
            summary_children_ref
                .get(&u_fid)
                .into_iter()
                .flatten()
                .filter_map(move |cfid| cand_idx_ref.get(cfid).copied())
        });

        let mut new_multi: Vec<FuncId> = Vec::new();
        let mut batch_complete_non_multi: HashMap<FuncId, (u32, u32, bool)> = HashMap::new();
        let mut scc_set: HashSet<FuncId> = HashSet::new();
        let mut r_tries: Vec<u32> = Vec::new();
        let mut w_tries: Vec<u32> = Vec::new();
        let mut pw_tries: Vec<u32> = Vec::new();
        let mut own_entries: Vec<(FuncId, u32, u32, u32, bool)> = Vec::new();

        for scc in sccs {
            scc_set.clear();
            for &u_raw in &scc {
                scc_set.insert(cand_v[u_raw as usize]);
            }

            let mut scc_complete = true;
            for &u_raw in &scc {
                let u = cand_v[u_raw as usize];
                if !usage.per_func.contains_key(&u) || !graph.is_complete_subtree(u) {
                    scc_complete = false;
                    break;
                }
                if let Some(ch) = summary_children.get(&u)
                    && ch.iter().any(|c| {
                        !scc_set.contains(c)
                            && !self.has_summary(*c)
                            && !batch_complete_non_multi.contains_key(c)
                    })
                {
                    scc_complete = false;
                    break;
                }
            }
            if !scc_complete {
                continue;
            }

            own_entries.clear();
            for &u_raw in &scc {
                let u = cand_v[u_raw as usize];
                let mut own_r = 0u32;
                let mut own_w = 0u32;
                let mut own_pw = 0u32;
                let mut own_fb = false;
                if let Some(sum) = usage.per_func.get(&u) {
                    own_fb = sum.has_fallback_lex;
                    r_tries.clear();
                    let mut sr: Vec<&str> = sum.reads.iter().map(String::as_str).collect();
                    sr.sort_unstable();
                    for s in sr {
                        let id = self.usage_dag.intern(s);
                        r_tries.push(self.usage_dag.singleton(id));
                    }
                    own_r = self.usage_dag.union_many(&r_tries);

                    w_tries.clear();
                    let mut sw: Vec<&str> = sum.writes.iter().map(String::as_str).collect();
                    sw.sort_unstable();
                    for s in sw {
                        let id = self.usage_dag.intern(s);
                        w_tries.push(self.usage_dag.singleton(id));
                    }
                    own_w = self.usage_dag.union_many(&w_tries);

                    if index.desugar_summary.is_in_multi_ref_inline_subtree(u) {
                        pw_tries.clear();
                        if own_w != 0 {
                            pw_tries.push(own_w);
                        }
                        let mut sp: Vec<&str> = sum.params.iter().map(String::as_str).collect();
                        sp.sort_unstable();
                        for s in sp {
                            let id = self.usage_dag.intern(s);
                            pw_tries.push(self.usage_dag.singleton(id));
                        }
                        own_pw = self.usage_dag.union_many(&pw_tries);
                    }
                }
                own_entries.push((u, own_r, own_w, own_pw, own_fb));
            }

            r_tries.clear();
            w_tries.clear();
            let mut scc_fb = false;
            for &(u, own_r, own_w, _, own_fb) in &own_entries {
                if own_r != 0 {
                    r_tries.push(own_r);
                }
                if own_w != 0 {
                    w_tries.push(own_w);
                }
                scc_fb |= own_fb;
                if let Some(&er) = usage.ext_desc_reads_trie.get(&u)
                    && er != 0
                {
                    r_tries.push(er);
                }
                if let Some(&ew) = usage.ext_desc_writes_trie.get(&u)
                    && ew != 0
                {
                    w_tries.push(ew);
                }
                if usage.ext_desc_has_fb.contains(&u) {
                    scc_fb = true;
                }
                if let Some(ready_rc) = summary_ready_consts.get(&u) {
                    for &(cr, cw, cfb) in ready_rc {
                        if cr != 0 {
                            r_tries.push(cr);
                        }
                        if cw != 0 {
                            w_tries.push(cw);
                        }
                        scc_fb |= cfb;
                    }
                }
                if let Some(ch) = summary_children.get(&u) {
                    for &cfid in ch {
                        if scc_set.contains(&cfid) {
                            continue;
                        }
                        if let Some(&cu) = self.summaries.get(&cfid) {
                            if cu.subtree_reads_trie != 0 {
                                r_tries.push(cu.subtree_reads_trie);
                            }
                            if cu.subtree_writes_trie != 0 {
                                w_tries.push(cu.subtree_writes_trie);
                            }
                            scc_fb |= cu.subtree_has_fallback_lex;
                        } else if let Some(&(cr, cw, cfb)) = batch_complete_non_multi.get(&cfid) {
                            if cr != 0 {
                                r_tries.push(cr);
                            }
                            if cw != 0 {
                                w_tries.push(cw);
                            }
                            scc_fb |= cfb;
                        }
                    }
                }
            }
            let final_r = self.usage_dag.union_many(&r_tries);
            let final_w = self.usage_dag.union_many(&w_tries);
            for &(u, own_r, own_w, own_pw, _) in &own_entries {
                if index.desugar_summary.is_in_multi_ref_inline_subtree(u) {
                    let fidx = u.index();
                    if fidx >= self.has_summary_dense.len() {
                        self.has_summary_dense.resize(fidx.saturating_add(1), false);
                    }
                    self.has_summary_dense[fidx] = true;
                    self.summaries.insert(
                        u,
                        CachedFuncUsage {
                            own_reads_trie: own_r,
                            own_writes_trie: own_w,
                            params_or_writes_trie: own_pw,
                            subtree_reads_trie: final_r,
                            subtree_writes_trie: final_w,
                            subtree_has_fallback_lex: scc_fb,
                        },
                    );
                    new_multi.push(u);
                } else {
                    batch_complete_non_multi.insert(u, (final_r, final_w, scc_fb));
                }
            }
        }

        if new_multi.is_empty() {
            return;
        }

        // Refresh any already-summarized ancestors reachable upward via `graph.parents_of`.
        let mut v_aff: Vec<FuncId> = Vec::with_capacity(new_multi.len());
        let mut in_v_aff: HashSet<FuncId> = HashSet::with_capacity(new_multi.len());
        for &fid in &new_multi {
            if in_v_aff.insert(fid) {
                v_aff.push(fid);
            }
        }
        let mut cursor = 0usize;
        while cursor < v_aff.len() {
            let cur = v_aff[cursor];
            cursor += 1;
            for &pfid in graph.parents_of(cur) {
                if self.has_summary(pfid) && in_v_aff.insert(pfid) {
                    v_aff.push(pfid);
                }
            }
        }
        if v_aff.len() > new_multi.len() {
            v_aff.sort_unstable();
            let mut v_aff_idx: HashMap<FuncId, u32> = HashMap::with_capacity(v_aff.len());
            for (i, &fid) in v_aff.iter().enumerate() {
                v_aff_idx.insert(fid, i as u32);
            }

            let v_aff_idx_ref = &v_aff_idx;
            let anc_sccs = erek_ir::scc::tarjan_scc(v_aff.len(), |u| {
                let u_fid = v_aff[u as usize];
                graph
                    .children
                    .get(&u_fid)
                    .into_iter()
                    .flatten()
                    .filter_map(move |cfid| {
                        (*cfid != u_fid)
                            .then(|| v_aff_idx_ref.get(cfid).copied())
                            .flatten()
                    })
            });

            for scc in anc_sccs {
                r_tries.clear();
                w_tries.clear();
                let mut scc_fb = false;
                for &u_raw in &scc {
                    let u = v_aff[u_raw as usize];
                    if let Some(&su) = self.summaries.get(&u) {
                        if su.subtree_reads_trie != 0 {
                            r_tries.push(su.subtree_reads_trie);
                        }
                        if su.subtree_writes_trie != 0 {
                            w_tries.push(su.subtree_writes_trie);
                        }
                        scc_fb |= su.subtree_has_fallback_lex;
                    }
                    if let Some(&er) = usage.ext_desc_reads_trie.get(&u)
                        && er != 0
                    {
                        r_tries.push(er);
                    }
                    if let Some(&ew) = usage.ext_desc_writes_trie.get(&u)
                        && ew != 0
                    {
                        w_tries.push(ew);
                    }
                    if usage.ext_desc_has_fb.contains(&u) {
                        scc_fb = true;
                    }
                    if let Some(ch_set) = graph.children.get(&u) {
                        for &cfid in ch_set {
                            if let Some(&cu) = self.summaries.get(&cfid) {
                                if cu.subtree_reads_trie != 0 {
                                    r_tries.push(cu.subtree_reads_trie);
                                }
                                if cu.subtree_writes_trie != 0 {
                                    w_tries.push(cu.subtree_writes_trie);
                                }
                                scc_fb |= cu.subtree_has_fallback_lex;
                            }
                        }
                    }
                }
                let final_r = self.usage_dag.union_many(&r_tries);
                let final_w = self.usage_dag.union_many(&w_tries);
                for &u_raw in &scc {
                    let u = v_aff[u_raw as usize];
                    if let Some(slot) = self.summaries.get_mut(&u) {
                        slot.subtree_reads_trie = final_r;
                        slot.subtree_writes_trie = final_w;
                        slot.subtree_has_fallback_lex = scc_fb;
                    }
                }
            }
        }
        self.refresh_const_summaries_for(index, &v_aff);
        #[cfg(test)]
        self.observe_debug_peaks();
    }
}

/// Across a prepared [`PreparedFunc`] batch, eliminate dead `new.target`
/// lexical slots, recover lexical-`this` captures (`let v = this;`) in methods,
/// constructors (including derived `super(...)` constructors), and arrow /
/// compiler-anonymous child closures, and strip any resulting empty
/// `ScopePush`/`ScopePop` markers in deterministic [`FuncId`] order (`N20`).
#[inline]
pub(crate) fn desugar_lexical_this_and_new_target(
    module: &Module,
    index: Option<&crate::names::DecompileIndex>,
    method_refs: &ConstMethodRefCache,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
) {
    desugar_lexical_this_and_new_target_with_cache(module, index, method_refs, batch, None);
}

pub(crate) fn desugar_lexical_this_and_new_target_with_cache(
    module: &Module,
    index: Option<&crate::names::DecompileIndex>,
    method_refs: &ConstMethodRefCache,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
    mut shared_cache: Option<&mut SharedMultiRefCache>,
) {
    if batch.is_empty() {
        return;
    }
    let graph = BatchInlineGraph::build(module, index, method_refs, batch, shared_cache.as_deref());
    let precomputed_ext =
        compute_ext_cached_usage(module, method_refs, &graph, shared_cache.as_deref_mut());
    let all_fids: Vec<FuncId> = batch.keys().copied().collect();
    let parts = {
        let mut usage =
            BatchUsageIndex::build(batch, &graph, shared_cache.as_deref_mut(), precomputed_ext);
        let mut touched_funcs: BTreeSet<FuncId> = BTreeSet::new();

        // 4c-1: Remove dead `new.target` slots (`0` reads in function + descendants)
        // using `BatchUsageIndex` (`O(log |batch|)` Euler / carrier query per candidate,
        // zero full-subtree enumeration).
        for fid in &all_fids {
            if !graph.is_complete_subtree(*fid) {
                continue;
            }
            let mut candidates = {
                let Some(prep) = batch.get(fid) else {
                    continue;
                };
                collect_local_new_target_slot_candidates(prep)
            };
            if candidates.is_empty() {
                continue;
            }
            candidates.retain(|nt_var| {
                !usage.any_strict_descendant_reads_or_writes(*fid, nt_var, &graph)
            });
            if !candidates.is_empty()
                && let Some(prep) = batch.get_mut(fid)
                && remove_new_target_slots(&mut prep.body, &candidates)
            {
                usage.refresh_func(*fid, prep, &graph);
                touched_funcs.insert(*fid);
            }
        }

        // 4c-2: Recover lexical-`this` slots and arrow closures top-down with dirty
        // re-queueing (uncapped fixed point; `BatchUsageIndex` + Euler intervals
        // touch only the minimal `this_var` carrier cone in O(log |batch|) per level
        // without enumerating full descendant lists).
        let mut top_down = graph.bottom_up_order(&all_fids);
        top_down.reverse();
        let mut work_queue: std::collections::VecDeque<FuncId> = std::collections::VecDeque::new();
        let mut in_queue: HashSet<FuncId> = HashSet::new();
        for &fid in &top_down {
            if graph.is_complete_subtree(fid)
                && batch.get(&fid).is_some_and(has_local_this_slot_candidate)
                && in_queue.insert(fid)
            {
                work_queue.push_back(fid);
            }
        }
        let max_steps = batch
            .values()
            .map(|p| match p.body.first() {
                Some(SNode::Stmts(ls)) => ls.len(),
                _ => 0,
            })
            .sum::<usize>()
            .saturating_mul(4)
            .saturating_add(batch.len().saturating_mul(4))
            .max(64);
        let mut steps = 0usize;
        let mut mutated_children: Vec<FuncId> = Vec::new();
        while let Some(fid) = work_queue.pop_front() {
            in_queue.remove(&fid);
            if steps >= max_steps {
                break;
            }
            if !graph.is_complete_subtree(fid)
                || !batch.get(&fid).is_some_and(has_local_this_slot_candidate)
            {
                continue;
            }
            mutated_children.clear();
            if recover_this_slot_for_func(
                module,
                fid,
                &graph,
                &mut usage,
                batch,
                &mut mutated_children,
            ) {
                steps = steps.saturating_add(1);
                touched_funcs.insert(fid);
                if batch.get(&fid).is_some_and(has_local_this_slot_candidate)
                    && in_queue.insert(fid)
                {
                    work_queue.push_back(fid);
                }
                for &cfid in &mutated_children {
                    if graph.is_complete_subtree(cfid)
                        && batch.get(&cfid).is_some_and(has_local_this_slot_candidate)
                        && in_queue.insert(cfid)
                    {
                        work_queue.push_back(cfid);
                    }
                }
                for &pfid in graph.parents_of(fid) {
                    if graph.is_complete_subtree(pfid)
                        && batch.get(&pfid).is_some_and(has_local_this_slot_candidate)
                        && in_queue.insert(pfid)
                    {
                        work_queue.push_back(pfid);
                    }
                }
            }
        }

        // Drop any `ScopePush` / `ScopePop` markers whose slots are now completely dead,
        // and prune empty `SNode::Stmts` runs in one linear pass via `BatchUsageIndex`.
        for fid in touched_funcs {
            if graph.is_complete_subtree(fid) {
                prune_dead_scope_markers(fid, &graph, &usage, batch);
            }
            if let Some(prep) = batch.get_mut(&fid) {
                prune_empty_stmt_runs(&mut prep.body);
            }
        }
        usage.into_parts()
    };
    if let (Some(sc), Some(ix)) = (shared_cache, index) {
        sc.record_batch_summaries(module, ix, method_refs, &graph, &parts, &all_fids);
    }
}

struct BatchInlineGraph {
    children: BTreeMap<FuncId, BTreeSet<FuncId>>,
    ext_cached_children: BTreeMap<FuncId, Vec<FuncId>>,
    rev_children: HashMap<FuncId, Vec<FuncId>>,
    euler_range: HashMap<FuncId, (u32, u32)>,
    all_complete: bool,
    incomplete_funcs: HashSet<FuncId>,
    non_arrow_funcs: HashSet<FuncId>,
    multi_parent_funcs: HashSet<FuncId>,
}

impl BatchInlineGraph {
    fn build(
        module: &Module,
        index: Option<&crate::names::DecompileIndex>,
        method_refs: &ConstMethodRefCache,
        batch: &BTreeMap<FuncId, PreparedFunc>,
        shared_cache: Option<&SharedMultiRefCache>,
    ) -> Self {
        let summary = index.map(|ix| &ix.desugar_summary);
        let mut children: BTreeMap<FuncId, BTreeSet<FuncId>> = BTreeMap::new();
        let mut non_arrow_funcs: HashSet<FuncId> = HashSet::new();
        let mut multi_parent_funcs: HashSet<FuncId> = HashSet::new();
        let mut closure_parents: HashMap<FuncId, HashSet<FuncId>> = HashMap::new();
        let mut ast_closure_sites: HashMap<FuncId, usize> = HashMap::new();
        let mut per_func_var_closures: Vec<(FuncId, String, FuncId)> = Vec::new();
        let mut per_func_var_aliases: Vec<(FuncId, String, String)> = Vec::new();
        let mut per_func_ctor_vars: Vec<(FuncId, String)> = Vec::new();

        let mut pre_ext_const_parents: HashSet<FuncId> = HashSet::new();
        for (&fid, prep) in batch {
            if let Some(s) = summary {
                if s.is_non_arrow_func(fid) {
                    non_arrow_funcs.insert(fid);
                }
                if s.is_multi_ref_inline(fid) {
                    multi_parent_funcs.insert(fid);
                }
            }
            let mut skip_lit_methods = false;
            if let (Some(sc), Some(_)) = (shared_cache, index)
                && !sc.ready_consts.is_empty()
                && let Some(fd) = module.func(fid)
            {
                let mut any_ready_summary = false;
                let mut any_not_fully_ast_cached = false;
                for &bid in &fd.blocks {
                    if let Some(blk) = module.block(bid) {
                        for &iid in &blk.insts {
                            if let Some(inst) = module.inst(iid) {
                                for_each_inst_inline_const(module, &inst.op, |cid| {
                                    if !method_refs.get(cid).is_empty() {
                                        if sc.has_const_summary(cid) {
                                            any_ready_summary = true;
                                        }
                                        if !sc.has_prepared_const(cid) || !sc.has_const_summary(cid)
                                        {
                                            any_not_fully_ast_cached = true;
                                        }
                                    }
                                });
                            }
                        }
                    }
                }
                if any_ready_summary {
                    pre_ext_const_parents.insert(fid);
                    skip_lit_methods = !any_not_fully_ast_cached;
                }
            }
            let owner_cid = module
                .func(fid)
                .map_or(erek_ir::ClassId::new(0), |fd| fd.class_id);
            let mut child_acc = ChildAcc {
                set: children.entry(fid).or_default(),
                skip_lit_methods,
            };
            let child_set = &mut child_acc;
            let mut nstack: Vec<&[SNode]> = vec![&prep.body];
            while let Some(slice) = nstack.pop() {
                for n in slice {
                    match n {
                        SNode::Stmts(leaves) => {
                            for l in leaves {
                                scan_leaf_graph(
                                    fid,
                                    owner_cid,
                                    l,
                                    summary,
                                    method_refs,
                                    child_set,
                                    &mut non_arrow_funcs,
                                    &mut multi_parent_funcs,
                                    &mut closure_parents,
                                    &mut ast_closure_sites,
                                    &mut per_func_var_closures,
                                    &mut per_func_var_aliases,
                                    &mut per_func_ctor_vars,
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
                                summary,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut multi_parent_funcs,
                                &mut closure_parents,
                                &mut ast_closure_sites,
                                &mut per_func_ctor_vars,
                            );
                            nstack.push(otherwise);
                            nstack.push(then);
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                scan_expr_graph(
                                    fid,
                                    c,
                                    summary,
                                    method_refs,
                                    child_set,
                                    &mut non_arrow_funcs,
                                    &mut multi_parent_funcs,
                                    &mut closure_parents,
                                    &mut ast_closure_sites,
                                    &mut per_func_ctor_vars,
                                );
                            }
                            nstack.push(body);
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            scan_expr_graph(
                                fid,
                                cond,
                                summary,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut multi_parent_funcs,
                                &mut closure_parents,
                                &mut ast_closure_sites,
                                &mut per_func_ctor_vars,
                            );
                            nstack.push(body);
                        }
                        SNode::ForOf { iter, body, .. } => {
                            scan_expr_graph(
                                fid,
                                iter,
                                summary,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut multi_parent_funcs,
                                &mut closure_parents,
                                &mut ast_closure_sites,
                                &mut per_func_ctor_vars,
                            );
                            nstack.push(body);
                        }
                        SNode::ForIn { obj, body, .. } => {
                            scan_expr_graph(
                                fid,
                                obj,
                                summary,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut multi_parent_funcs,
                                &mut closure_parents,
                                &mut ast_closure_sites,
                                &mut per_func_ctor_vars,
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
                                summary,
                                method_refs,
                                child_set,
                                &mut non_arrow_funcs,
                                &mut multi_parent_funcs,
                                &mut closure_parents,
                                &mut ast_closure_sites,
                                &mut per_func_ctor_vars,
                            );
                            for c in cases {
                                for t in &c.tests {
                                    scan_expr_graph(
                                        fid,
                                        t,
                                        summary,
                                        method_refs,
                                        child_set,
                                        &mut non_arrow_funcs,
                                        &mut multi_parent_funcs,
                                        &mut closure_parents,
                                        &mut ast_closure_sites,
                                        &mut per_func_ctor_vars,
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
                multi_parent_funcs.insert(cfid);
            }
        }
        if summary.is_none() && !ast_closure_sites.is_empty() {
            let mut local_ir_refs: HashMap<FuncId, u32> = HashMap::new();
            let mut local_const_sites: HashMap<erek_ir::ConstId, u32> = HashMap::new();
            for fd in &module.functions {
                for &bid in &fd.blocks {
                    let Some(blk) = module.block(bid) else {
                        continue;
                    };
                    for &iid in &blk.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            erek_ir::Op::DefineFunc { body, .. } => {
                                *local_ir_refs.entry(*body).or_insert(0) += 1;
                            }
                            erek_ir::Op::DefineClass(cls)
                            | erek_ir::Op::DefineSendableClass(cls) => {
                                *local_ir_refs.entry(cls.ctor).or_insert(0) += 1;
                                if !method_refs.get(cls.members).is_empty() {
                                    *local_const_sites.entry(cls.members).or_insert(0) += 1;
                                }
                            }
                            erek_ir::Op::AllocObject { shape }
                            | erek_ir::Op::AllocArray { shape: Some(shape) }
                            | erek_ir::Op::LoadConst(shape)
                            | erek_ir::Op::CreatePrivateNames { names: shape, .. }
                                if !method_refs.get(*shape).is_empty() =>
                            {
                                *local_const_sites.entry(*shape).or_insert(0) += 1;
                            }
                            _ => {}
                        }
                    }
                }
            }
            for (cid, count) in local_const_sites {
                for &m in method_refs.get(cid) {
                    let slot = local_ir_refs.entry(m).or_insert(0);
                    *slot = slot.saturating_add(count);
                }
            }
            for (cfid, site_count) in ast_closure_sites {
                let ir_count = local_ir_refs.get(&cfid).copied().unwrap_or(0);
                if ir_count > 1 || (ir_count == 0 && site_count > 1) {
                    non_arrow_funcs.insert(cfid);
                    multi_parent_funcs.insert(cfid);
                }
            }
        }

        let mut in_batch_children: BTreeMap<FuncId, BTreeSet<FuncId>> = BTreeMap::new();
        let mut ext_cached_children: BTreeMap<FuncId, Vec<FuncId>> = BTreeMap::new();
        let mut rev_children: HashMap<FuncId, Vec<FuncId>> = HashMap::new();
        let mut self_loop_funcs: HashSet<FuncId> = HashSet::new();
        let mut non_tree_ext: HashSet<FuncId> = pre_ext_const_parents.clone();
        for &ep in &pre_ext_const_parents {
            ext_cached_children.entry(ep).or_default();
        }
        let mut incomplete_funcs: HashSet<FuncId> = HashSet::new();
        let mut inc_work: Vec<FuncId> = Vec::new();
        for (p, ch_set) in children {
            let mut in_b = BTreeSet::new();
            let mut ext_c = Vec::new();
            for c in ch_set {
                if batch.contains_key(&c) {
                    in_b.insert(c);
                    if c != p {
                        rev_children.entry(c).or_default().push(p);
                    } else {
                        self_loop_funcs.insert(p);
                    }
                } else if shared_cache.is_some_and(|sc| sc.has_summary(c)) {
                    ext_c.push(c);
                    non_tree_ext.insert(p);
                } else if incomplete_funcs.insert(p) {
                    inc_work.push(p);
                }
            }
            if !ext_c.is_empty() {
                ext_cached_children.insert(p, ext_c);
            }
            in_batch_children.insert(p, in_b);
        }
        let children = in_batch_children;
        while let Some(cur) = inc_work.pop() {
            if let Some(parents) = rev_children.get(&cur) {
                for &p in parents {
                    if incomplete_funcs.insert(p) {
                        inc_work.push(p);
                    }
                }
            }
        }
        let all_complete = incomplete_funcs.is_empty();

        // Precompute exact pre/post-order Euler intervals `[tin, tout)` for every
        // function whose reachable subtree in `batch` is a complete, cycle-free,
        // single-parent tree (`O(|batch|)`).
        let mut non_tree: HashSet<FuncId> = incomplete_funcs.clone();
        non_tree.extend(self_loop_funcs);
        non_tree.extend(non_tree_ext);
        for (&c, ps) in &rev_children {
            if ps.len() > 1 {
                non_tree.insert(c);
            }
        }
        let mut nt_work: Vec<FuncId> = non_tree.iter().copied().collect();
        while let Some(cur) = nt_work.pop() {
            if let Some(parents) = rev_children.get(&cur) {
                for &p in parents {
                    if non_tree.insert(p) {
                        nt_work.push(p);
                    }
                }
            }
        }
        let mut euler_range: HashMap<FuncId, (u32, u32)> = HashMap::with_capacity(batch.len());
        let mut clock: u32 = 0;
        let mut euler_stack: Vec<(FuncId, u32, bool)> = Vec::new();
        for &root in batch.keys() {
            if non_tree.contains(&root) || rev_children.get(&root).is_some_and(|ps| !ps.is_empty())
            {
                continue;
            }
            euler_stack.push((root, 0, false));
            while let Some((cur, saved_tin, exiting)) = euler_stack.pop() {
                if exiting {
                    euler_range.insert(cur, (saved_tin, clock));
                    continue;
                }
                let tin = clock;
                clock = clock.saturating_add(1);
                euler_stack.push((cur, tin, true));
                if let Some(ch_set) = children.get(&cur) {
                    for &c in ch_set.iter().rev() {
                        euler_stack.push((c, 0, false));
                    }
                }
            }
        }

        if !per_func_var_closures.is_empty() {
            let mut local_unique_parent: HashMap<FuncId, Option<FuncId>> = HashMap::new();
            let mut local_all_parents: HashMap<FuncId, Vec<FuncId>> = HashMap::new();
            if index.is_none() {
                for (&p, ch_set) in &children {
                    for &c in ch_set {
                        if c == p {
                            continue;
                        }
                        local_all_parents.entry(c).or_default().push(p);
                        local_unique_parent
                            .entry(c)
                            .and_modify(|slot| {
                                if *slot != Some(p) {
                                    *slot = None;
                                }
                            })
                            .or_insert(Some(p));
                    }
                }
            }
            fn resolve_batch_tree_root(
                start: FuncId,
                index: Option<&crate::names::DecompileIndex>,
                local_unique_parent: &HashMap<FuncId, Option<FuncId>>,
                memo: &mut HashMap<FuncId, (FuncId, bool)>,
            ) -> FuncId {
                if let Some(&(r, _)) = memo.get(&start) {
                    return r;
                }
                let mut trail: Vec<FuncId> = Vec::new();
                let mut visited: HashSet<FuncId> = HashSet::new();
                let mut cur = start;
                loop {
                    if let Some(&(cached_r, hits_cycle)) = memo.get(&cur) {
                        if !hits_cycle {
                            for &u in &trail {
                                memo.insert(u, (cached_r, false));
                            }
                            return cached_r;
                        }
                        let mut running = cached_r;
                        for &u in trail.iter().rev() {
                            running = running.min(u);
                            memo.insert(u, (running, true));
                        }
                        return running;
                    }
                    if !visited.insert(cur) {
                        let cycle_pos = trail.iter().position(|&x| x == cur).unwrap_or(0);
                        let cycle_min = trail[cycle_pos..].iter().copied().min().unwrap_or(cur);
                        for &u in &trail[cycle_pos..] {
                            memo.insert(u, (cycle_min, true));
                        }
                        let mut running = cycle_min;
                        for &u in trail[..cycle_pos].iter().rev() {
                            running = running.min(u);
                            memo.insert(u, (running, true));
                        }
                        return running;
                    }
                    trail.push(cur);
                    let next = match index {
                        Some(ix) => {
                            if ix.desugar_summary.is_multi_parent_inline(cur) {
                                None
                            } else {
                                ix.parent_of(cur)
                            }
                        }
                        None => local_unique_parent.get(&cur).copied().flatten(),
                    };
                    match next {
                        Some(p) => cur = p,
                        None => {
                            for &u in &trail {
                                memo.insert(u, (cur, false));
                            }
                            return cur;
                        }
                    }
                }
            }

            enum CtorWorkNode {
                Root(FuncId),
                Const(erek_ir::ConstId),
            }

            let mut var_dag = IdentSetDag::new();
            let mut tree_root_memo: HashMap<FuncId, (FuncId, bool)> = HashMap::new();
            let mut pending_var_closures: Vec<(FuncId, u32, FuncId)> =
                Vec::with_capacity(per_func_var_closures.len());
            let mut aliases_by_root: HashMap<FuncId, (u32, HashMap<u32, Vec<u32>>)> =
                HashMap::new();
            let mut root_ctor_trie: HashMap<FuncId, u32> = HashMap::new();
            let mut const_ctor_trie: HashMap<erek_ir::ConstId, u32> = HashMap::new();
            let mut ctor_work: VecDeque<CtorWorkNode> = VecDeque::new();
            let mut in_root_q: HashSet<FuncId> = HashSet::new();
            let mut in_const_q: HashSet<erek_ir::ConstId> = HashSet::new();
            let mut direct_parent_roots_memo: HashMap<FuncId, Vec<FuncId>> = HashMap::new();

            let enqueue_root = |r: FuncId,
                                add_trie: u32,
                                dag: &mut IdentSetDag,
                                by_root: &mut HashMap<FuncId, u32>,
                                in_q: &mut HashSet<FuncId>,
                                q: &mut VecDeque<CtorWorkNode>| {
                if add_trie == 0 {
                    return;
                }
                let slot = by_root.entry(r).or_insert(0);
                let next = dag.union(*slot, add_trie);
                if next != *slot {
                    *slot = next;
                    if in_q.insert(r) {
                        q.push_back(CtorWorkNode::Root(r));
                    }
                }
            };

            for (owner, vname, body) in per_func_var_closures {
                let vid = var_dag.intern(&vname);
                let root = resolve_batch_tree_root(
                    owner,
                    index,
                    &local_unique_parent,
                    &mut tree_root_memo,
                );
                if summary.is_some_and(|s| s.is_constructed_lex_name(root, &vname)) {
                    non_arrow_funcs.insert(body);
                    let single = var_dag.singleton(vid);
                    enqueue_root(
                        root,
                        single,
                        &mut var_dag,
                        &mut root_ctor_trie,
                        &mut in_root_q,
                        &mut ctor_work,
                    );
                } else {
                    pending_var_closures.push((root, vid, body));
                }
            }

            for (owner, lhs, rhs) in per_func_var_aliases {
                let lhs_id = var_dag.intern(&lhs);
                let rhs_id = var_dag.intern(&rhs);
                let root = resolve_batch_tree_root(
                    owner,
                    index,
                    &local_unique_parent,
                    &mut tree_root_memo,
                );
                let lhs_single = var_dag.singleton(lhs_id);
                if summary.is_some_and(|s| s.is_constructed_lex_name(root, &lhs)) {
                    enqueue_root(
                        root,
                        lhs_single,
                        &mut var_dag,
                        &mut root_ctor_trie,
                        &mut in_root_q,
                        &mut ctor_work,
                    );
                }
                let (unfired_lhs, rhs_map) = aliases_by_root
                    .entry(root)
                    .or_insert_with(|| (0u32, HashMap::new()));
                *unfired_lhs = var_dag.union(*unfired_lhs, lhs_single);
                rhs_map.entry(lhs_id).or_default().push(rhs_id);
            }

            for (owner, vname) in per_func_ctor_vars {
                let Some(vid) = var_dag.lookup_id(&vname) else {
                    continue;
                };
                let start_root = resolve_batch_tree_root(
                    owner,
                    index,
                    &local_unique_parent,
                    &mut tree_root_memo,
                );
                let single = var_dag.singleton(vid);
                enqueue_root(
                    start_root,
                    single,
                    &mut var_dag,
                    &mut root_ctor_trie,
                    &mut in_root_q,
                    &mut ctor_work,
                );
            }

            while let Some(node) = ctor_work.pop_front() {
                match node {
                    CtorWorkNode::Root(cur_root) => {
                        in_root_q.remove(&cur_root);
                        let mut cur_trie = root_ctor_trie.get(&cur_root).copied().unwrap_or(0);
                        if cur_trie == 0 {
                            continue;
                        }
                        if let Some((unfired_lhs, rhs_map)) = aliases_by_root.get_mut(&cur_root) {
                            let mut matched = Vec::new();
                            loop {
                                if *unfired_lhs == 0 || cur_trie == 0 {
                                    break;
                                }
                                matched.clear();
                                var_dag.for_each_intersection(cur_trie, *unfired_lhs, |lhs_id| {
                                    matched.push(lhs_id);
                                });
                                if matched.is_empty() {
                                    break;
                                }
                                for &lhs_id in &matched {
                                    *unfired_lhs = var_dag.remove(*unfired_lhs, lhs_id);
                                    if let Some(rhss) = rhs_map.remove(&lhs_id) {
                                        for rhs_id in rhss {
                                            let s = var_dag.singleton(rhs_id);
                                            cur_trie = var_dag.union(cur_trie, s);
                                        }
                                    }
                                }
                            }
                            root_ctor_trie.insert(cur_root, cur_trie);
                        }
                        let is_multi = match index {
                            Some(ix) => ix.desugar_summary.is_multi_parent_inline(cur_root),
                            None => local_all_parents
                                .get(&cur_root)
                                .is_some_and(|ps| ps.len() > 1),
                        };
                        if is_multi {
                            let direct_prs =
                                direct_parent_roots_memo.entry(cur_root).or_insert_with(|| {
                                    let mut prs: Vec<FuncId> = Vec::new();
                                    let mut seen_pr: HashSet<FuncId> = HashSet::new();
                                    match index {
                                        Some(ix) => {
                                            ix.desugar_summary.for_each_direct_inline_parent(
                                                cur_root,
                                                |p| {
                                                    let r = resolve_batch_tree_root(
                                                        p,
                                                        index,
                                                        &local_unique_parent,
                                                        &mut tree_root_memo,
                                                    );
                                                    if seen_pr.insert(r) {
                                                        prs.push(r);
                                                    }
                                                },
                                            );
                                        }
                                        None => {
                                            if let Some(ps) = local_all_parents.get(&cur_root) {
                                                for &p in ps {
                                                    let r = resolve_batch_tree_root(
                                                        p,
                                                        index,
                                                        &local_unique_parent,
                                                        &mut tree_root_memo,
                                                    );
                                                    if seen_pr.insert(r) {
                                                        prs.push(r);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    prs
                                });
                            for &parent_root in direct_prs.iter() {
                                enqueue_root(
                                    parent_root,
                                    cur_trie,
                                    &mut var_dag,
                                    &mut root_ctor_trie,
                                    &mut in_root_q,
                                    &mut ctor_work,
                                );
                            }
                            if let Some(ix) = index {
                                for &cid in ix.desugar_summary.inline_consts_of(cur_root) {
                                    let cslot = const_ctor_trie.entry(cid).or_insert(0);
                                    let cnext = var_dag.union(*cslot, cur_trie);
                                    if cnext != *cslot {
                                        *cslot = cnext;
                                        if in_const_q.insert(cid) {
                                            ctor_work.push_back(CtorWorkNode::Const(cid));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    CtorWorkNode::Const(cid) => {
                        in_const_q.remove(&cid);
                        let ct = const_ctor_trie.get(&cid).copied().unwrap_or(0);
                        if ct == 0 {
                            continue;
                        }
                        if let Some(ix) = index {
                            for &p in ix.desugar_summary.inline_parents_of_const(cid) {
                                let parent_root = resolve_batch_tree_root(
                                    p,
                                    index,
                                    &local_unique_parent,
                                    &mut tree_root_memo,
                                );
                                enqueue_root(
                                    parent_root,
                                    ct,
                                    &mut var_dag,
                                    &mut root_ctor_trie,
                                    &mut in_root_q,
                                    &mut ctor_work,
                                );
                            }
                        }
                    }
                }
            }

            for (root, vid, body) in pending_var_closures {
                if root_ctor_trie
                    .get(&root)
                    .is_some_and(|&t| var_dag.contains(t, vid))
                {
                    non_arrow_funcs.insert(body);
                }
            }
        }

        Self {
            children,
            ext_cached_children,
            rev_children,
            euler_range,
            all_complete,
            incomplete_funcs,
            non_arrow_funcs,
            multi_parent_funcs,
        }
    }

    #[inline]
    fn is_complete_subtree(&self, root: FuncId) -> bool {
        self.all_complete || !self.incomplete_funcs.contains(&root)
    }

    #[inline]
    fn parents_of(&self, fid: FuncId) -> &[FuncId] {
        self.rev_children.get(&fid).map_or(&[], Vec::as_slice)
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

#[inline]
fn is_prototype_key_expr(e: &Expr) -> bool {
    matches!(e, Expr::Lit(Lit::String(s)) if s == "prototype")
}

struct ChildAcc<'a> {
    set: &'a mut BTreeSet<FuncId>,
    skip_lit_methods: bool,
}

#[allow(
    clippy::too_many_arguments,
    reason = "inline function graph scanner collects children, non-arrow exclusions, and var bindings in one pass"
)]
fn scan_leaf_graph(
    owner: FuncId,
    owner_cid: erek_ir::ClassId,
    leaf: &Leaf,
    summary: Option<&crate::names::ModuleDesugarSummary>,
    method_refs: &ConstMethodRefCache,
    child_set: &mut ChildAcc<'_>,
    non_arrow_funcs: &mut HashSet<FuncId>,
    multi_parent_funcs: &mut HashSet<FuncId>,
    closure_parents: &mut HashMap<FuncId, HashSet<FuncId>>,
    ast_closure_sites: &mut HashMap<FuncId, usize>,
    per_func_var_closures: &mut Vec<(FuncId, String, FuncId)>,
    per_func_var_aliases: &mut Vec<(FuncId, String, String)>,
    per_func_ctor_vars: &mut Vec<(FuncId, String)>,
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
        }
        | Leaf::Raw(Stmt::Declare {
            name,
            value: Expr::Closure { body, .. },
            ..
        })
        | Leaf::Raw(Stmt::LexStore {
            name,
            value: Expr::Closure { body, .. },
            ..
        }) => {
            per_func_var_closures.push((owner, sanitize(name), *body));
        }
        Leaf::Decl {
            name,
            value: Some(rhs),
            ..
        }
        | Leaf::Assign {
            target: name,
            value: rhs,
        }
        | Leaf::Raw(Stmt::Declare {
            name, value: rhs, ..
        })
        | Leaf::Raw(Stmt::LexStore {
            name, value: rhs, ..
        }) => {
            if let Some(rhs_name) = temp_name(rhs) {
                let clean_lhs = sanitize(name);
                let clean_rhs = sanitize(rhs_name);
                if clean_lhs != clean_rhs {
                    per_func_var_aliases.push((owner, clean_lhs, clean_rhs));
                }
            }
        }
        Leaf::Raw(Stmt::ModuleStore { name, value, .. }) => {
            let clean = sanitize(name);
            let is_ctor_slot =
                summary.is_some_and(|s| s.is_constructed_module_name(owner_cid, &clean));
            if let Expr::Closure { body, .. } = value {
                per_func_var_closures.push((owner, clean, *body));
                if is_ctor_slot {
                    non_arrow_funcs.insert(*body);
                }
            } else if let Some(vname) = temp_name(value) {
                let clean_rhs = sanitize(vname);
                if is_ctor_slot {
                    per_func_ctor_vars.push((owner, clean_rhs.clone()));
                }
                if clean != clean_rhs {
                    per_func_var_aliases.push((owner, clean, clean_rhs));
                }
            }
        }
        Leaf::Raw(Stmt::GlobalStore { name, value, .. }) => {
            let clean = sanitize(name);
            let is_ctor_glob = summary.is_some_and(|s| s.is_constructed_global_name(&clean));
            if let Expr::Closure { body, .. } = value {
                per_func_var_closures.push((owner, clean, *body));
                if is_ctor_glob {
                    non_arrow_funcs.insert(*body);
                }
            } else if let Some(vname) = temp_name(value) {
                let clean_rhs = sanitize(vname);
                if is_ctor_glob {
                    per_func_ctor_vars.push((owner, clean_rhs.clone()));
                }
                if clean != clean_rhs {
                    per_func_var_aliases.push((owner, clean, clean_rhs));
                }
            }
        }
        Leaf::Raw(Stmt::DefineMethod {
            func: Expr::Closure { body, .. },
            ..
        }) => {
            non_arrow_funcs.insert(*body);
        }
        Leaf::Raw(Stmt::StoreProp { object, name, .. }) if name == "prototype" => {
            if let Some(vname) = temp_name(object) {
                per_func_ctor_vars.push((owner, sanitize(vname)));
            }
            if let Expr::Closure { body, .. } = object {
                non_arrow_funcs.insert(*body);
            }
        }
        Leaf::Raw(
            Stmt::StoreIndex {
                object, index: key, ..
            }
            | Stmt::StoreDyn { object, key, .. },
        ) if is_prototype_key_expr(key) => {
            if let Some(vname) = temp_name(object) {
                per_func_ctor_vars.push((owner, sanitize(vname)));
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
            summary,
            method_refs,
            child_set,
            non_arrow_funcs,
            multi_parent_funcs,
            closure_parents,
            ast_closure_sites,
            per_func_ctor_vars,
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

#[allow(
    clippy::too_many_arguments,
    reason = "expression graph scanner threads module summary, method-ref cache, and batch accumulators without extra struct churn"
)]
fn scan_expr_graph(
    owner: FuncId,
    root: &Expr,
    summary: Option<&crate::names::ModuleDesugarSummary>,
    method_refs: &ConstMethodRefCache,
    child_acc: &mut ChildAcc<'_>,
    non_arrow_funcs: &mut HashSet<FuncId>,
    multi_parent_funcs: &mut HashSet<FuncId>,
    closure_parents: &mut HashMap<FuncId, HashSet<FuncId>>,
    ast_closure_sites: &mut HashMap<FuncId, usize>,
    per_func_ctor_vars: &mut Vec<(FuncId, String)>,
) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Closure { body, .. } => {
                child_acc.set.insert(*body);
                closure_parents.entry(*body).or_default().insert(owner);
                *ast_closure_sites.entry(*body).or_insert(0) += 1;
                if let Some(s) = summary {
                    if s.is_non_arrow_func(*body) {
                        non_arrow_funcs.insert(*body);
                    }
                    if s.is_multi_ref_inline(*body) {
                        multi_parent_funcs.insert(*body);
                    }
                }
            }
            Expr::Class {
                ctor,
                heritage,
                member_buffer,
                members,
                ..
            } => {
                child_acc.set.insert(*ctor);
                non_arrow_funcs.insert(*ctor);
                for m in members {
                    child_acc.set.insert(m.func);
                    non_arrow_funcs.insert(m.func);
                }
                if !child_acc.skip_lit_methods {
                    for &m in method_refs.get(*member_buffer) {
                        child_acc.set.insert(m);
                        non_arrow_funcs.insert(m);
                    }
                }
                if let Some(h) = heritage {
                    if let Some(vname) = temp_name(h) {
                        per_func_ctor_vars.push((owner, sanitize(vname)));
                    }
                    if let Expr::Closure { body, .. } = h.as_ref() {
                        non_arrow_funcs.insert(*body);
                    }
                }
            }
            Expr::Lit(lit) => {
                if !child_acc.skip_lit_methods {
                    scan_lit_method_refs(lit, child_acc.set, non_arrow_funcs);
                }
            }
            Expr::ObjectLit { entries } => {
                if !child_acc.skip_lit_methods {
                    for (k, v) in entries {
                        scan_lit_method_refs(k, child_acc.set, non_arrow_funcs);
                        scan_lit_method_refs(v, child_acc.set, non_arrow_funcs);
                    }
                }
            }
            Expr::ArrayLit { elements } => {
                if !child_acc.skip_lit_methods {
                    for el in elements {
                        scan_lit_method_refs(el, child_acc.set, non_arrow_funcs);
                    }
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
                callee: target,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            }
            | Expr::Compare {
                op: erek_ir::op::CmpOp::InstanceOf,
                right: target,
                ..
            } => {
                if let Some(vname) = temp_name(target) {
                    per_func_ctor_vars.push((owner, sanitize(vname)));
                }
                if let Expr::Closure { body, .. } = target.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            Expr::PropName { object, name, .. } if name == "prototype" => {
                if let Some(vname) = temp_name(object) {
                    per_func_ctor_vars.push((owner, sanitize(vname)));
                }
                if let Expr::Closure { body, .. } = object.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            Expr::PropIndex { object, index: key } | Expr::PropDyn { object, key }
                if is_prototype_key_expr(key) =>
            {
                if let Some(vname) = temp_name(object) {
                    per_func_ctor_vars.push((owner, sanitize(vname)));
                }
                if let Expr::Closure { body, .. } = object.as_ref() {
                    non_arrow_funcs.insert(*body);
                }
            }
            _ => {}
        }
        push_expr_children(cur, &mut stack);
    }
}

fn count_reads_and_writes_in_nodes<'a>(nodes: &'a [SNode], target: &str) -> (usize, usize) {
    let mut reads = 0usize;
    let mut writes = 0usize;
    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut count_expr = |root: &'a Expr, reads: &mut usize| {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } if sanitize_cow(n) == target => {
                    *reads += 1;
                }
                _ => {}
            }
            push_expr_children(cur, &mut estack);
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
                                if sanitize_cow(name) == target {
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
                                if sanitize_cow(lname) == target {
                                    writes += 1;
                                }
                                count_expr(value, &mut reads);
                            }
                            Leaf::Destructure { obj, keys, rest } => {
                                if sanitize_cow(rest) == target
                                    || keys.iter().any(|(_, k)| sanitize_cow(k) == target)
                                {
                                    writes += 1;
                                }
                                count_expr(obj, &mut reads);
                            }
                            Leaf::ObjDestructure { obj, keys, .. } => {
                                if keys.iter().any(|(_, k)| sanitize_cow(k) == target) {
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
                                        if sanitize_cow(name) == target =>
                                    {
                                        writes += 1;
                                    }
                                    Stmt::PhiAssign { target: pn, .. }
                                        if sanitize_cow(pn) == target =>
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
                    if sanitize_cow(binding) == target {
                        writes += 1;
                    }
                    count_expr(iter, &mut reads);
                    nstack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    if sanitize_cow(binding) == target {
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

#[derive(Default)]
struct FuncIdentSummary {
    reads: HashSet<String>,
    writes: HashSet<String>,
    params: HashSet<String>,
    has_fallback_lex: bool,
}

impl FuncIdentSummary {
    fn collect<'a>(prep: &'a PreparedFunc) -> Self {
        let mut reads = HashSet::new();
        let mut writes = HashSet::new();
        let params: HashSet<String> = prep.rf.params.iter().map(|p| sanitize(p)).collect();
        let mut has_fallback_lex = false;

        let mut estack: Vec<&'a Expr> = Vec::new();
        let mut scan_expr = |root: &'a Expr, reads: &mut HashSet<String>, has_fb: &mut bool| {
            estack.clear();
            estack.push(root);
            while let Some(cur) = estack.pop() {
                if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur {
                    let clean = sanitize_cow(n);
                    if !*has_fb && crate::emit::is_fallback_lexenv_name(&clean) {
                        *has_fb = true;
                    }
                    if !reads.contains(clean.as_ref()) {
                        reads.insert(clean.into_owned());
                    }
                }
                push_expr_children(cur, &mut estack);
            }
        };
        let note_write =
            |raw: &str, check_fb: bool, writes: &mut HashSet<String>, has_fb: &mut bool| {
                let clean = sanitize_cow(raw);
                if check_fb && !*has_fb && crate::emit::is_fallback_lexenv_name(&clean) {
                    *has_fb = true;
                }
                if !writes.contains(clean.as_ref()) {
                    writes.insert(clean.into_owned());
                }
            };

        let mut nstack: Vec<&[SNode]> = vec![&prep.body];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Decl { name, value, .. } => {
                                    note_write(name, true, &mut writes, &mut has_fallback_lex);
                                    if let Some(v) = value {
                                        scan_expr(v, &mut reads, &mut has_fallback_lex);
                                    }
                                }
                                Leaf::Assign {
                                    target: lname,
                                    value,
                                } => {
                                    note_write(lname, true, &mut writes, &mut has_fallback_lex);
                                    scan_expr(value, &mut reads, &mut has_fallback_lex);
                                }
                                Leaf::Destructure { obj, keys, rest } => {
                                    note_write(rest, false, &mut writes, &mut has_fallback_lex);
                                    for (_, k) in keys {
                                        note_write(k, false, &mut writes, &mut has_fallback_lex);
                                    }
                                    scan_expr(obj, &mut reads, &mut has_fallback_lex);
                                }
                                Leaf::ObjDestructure { obj, keys, .. } => {
                                    for (_, k) in keys {
                                        note_write(k, false, &mut writes, &mut has_fallback_lex);
                                    }
                                    scan_expr(obj, &mut reads, &mut has_fallback_lex);
                                }
                                Leaf::Raw(s) => {
                                    match s {
                                        Stmt::LexStore { name, .. } => {
                                            note_write(
                                                name,
                                                true,
                                                &mut writes,
                                                &mut has_fallback_lex,
                                            );
                                        }
                                        Stmt::Declare { name, .. }
                                        | Stmt::PhiDecl { name, .. }
                                        | Stmt::CatchBind { name }
                                        | Stmt::GlobalStore { name, .. }
                                        | Stmt::ModuleStore { name, .. } => {
                                            note_write(
                                                name,
                                                false,
                                                &mut writes,
                                                &mut has_fallback_lex,
                                            );
                                        }
                                        Stmt::PhiAssign { target: pn, .. } => {
                                            note_write(
                                                pn,
                                                false,
                                                &mut writes,
                                                &mut has_fallback_lex,
                                            );
                                        }
                                        _ => {}
                                    }
                                    for e in stmt_exprs(s) {
                                        scan_expr(e, &mut reads, &mut has_fallback_lex);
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
                        scan_expr(cond, &mut reads, &mut has_fallback_lex);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body, .. } => {
                        if let Some(c) = cond {
                            scan_expr(c, &mut reads, &mut has_fallback_lex);
                        }
                        nstack.push(body);
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        scan_expr(cond, &mut reads, &mut has_fallback_lex);
                        nstack.push(body);
                    }
                    SNode::ForOf {
                        binding,
                        iter,
                        body,
                        ..
                    } => {
                        note_write(binding, false, &mut writes, &mut has_fallback_lex);
                        scan_expr(iter, &mut reads, &mut has_fallback_lex);
                        nstack.push(body);
                    }
                    SNode::ForIn {
                        binding, obj, body, ..
                    } => {
                        note_write(binding, false, &mut writes, &mut has_fallback_lex);
                        scan_expr(obj, &mut reads, &mut has_fallback_lex);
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
                                note_write(b, false, &mut writes, &mut has_fallback_lex);
                            }
                            nstack.push(&c.body);
                        }
                        nstack.push(body);
                    }
                    SNode::Switch { disc, cases } => {
                        scan_expr(disc, &mut reads, &mut has_fallback_lex);
                        for c in cases {
                            for t in &c.tests {
                                scan_expr(t, &mut reads, &mut has_fallback_lex);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }

        Self {
            reads,
            writes,
            params,
            has_fallback_lex,
        }
    }
}

#[derive(Default)]
struct PrecomputedExtUsage {
    reads_trie: HashMap<FuncId, u32>,
    writes_trie: HashMap<FuncId, u32>,
    has_fb: HashSet<FuncId>,
}

fn compute_ext_cached_usage(
    module: &Module,
    method_refs: &ConstMethodRefCache,
    graph: &BatchInlineGraph,
    shared_cache: Option<&mut SharedMultiRefCache>,
) -> PrecomputedExtUsage {
    let mut out = PrecomputedExtUsage::default();
    let Some(sc) = shared_cache else {
        return out;
    };
    if graph.ext_cached_children.is_empty() {
        return out;
    }
    let mut covered_consts: Vec<erek_ir::ConstId> = Vec::new();
    let mut seen_consts: HashSet<erek_ir::ConstId> = HashSet::new();
    let mut covered_funcs: HashSet<FuncId> = HashSet::new();
    let mut r_tries: Vec<u32> = Vec::new();
    let mut w_tries: Vec<u32> = Vec::new();
    for (&p, ext_ch) in &graph.ext_cached_children {
        covered_consts.clear();
        seen_consts.clear();
        r_tries.clear();
        w_tries.clear();
        let mut efb = false;
        if let Some(fd) = module.func(p) {
            for &bid in &fd.blocks {
                let Some(blk) = module.block(bid) else {
                    continue;
                };
                for &iid in &blk.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    for_each_inst_inline_const(module, &inst.op, |cid| {
                        if let Some(&(cr, cw, cfb)) = sc.ready_consts.get(&cid)
                            && seen_consts.insert(cid)
                        {
                            if cr != 0 {
                                r_tries.push(cr);
                            }
                            if cw != 0 {
                                w_tries.push(cw);
                            }
                            efb |= cfb;
                            covered_consts.push(cid);
                        }
                    });
                }
            }
        }
        if !ext_ch.is_empty() {
            let use_dense_func_set = covered_consts.len() > 4 && ext_ch.len() > 4;
            if use_dense_func_set {
                covered_funcs.clear();
                for &cid in &covered_consts {
                    covered_funcs.extend(method_refs.get(cid).iter().copied());
                }
            }
            for &c in ext_ch {
                let is_const_covered = if covered_consts.is_empty() {
                    false
                } else if use_dense_func_set {
                    covered_funcs.contains(&c)
                } else {
                    covered_consts
                        .iter()
                        .any(|&cid| method_refs.get(cid).binary_search(&c).is_ok())
                };
                if is_const_covered {
                    continue;
                }
                if let Some(&cu) = sc.summaries.get(&c) {
                    if cu.subtree_reads_trie != 0 {
                        r_tries.push(cu.subtree_reads_trie);
                    }
                    if cu.subtree_writes_trie != 0 {
                        w_tries.push(cu.subtree_writes_trie);
                    }
                    efb |= cu.subtree_has_fallback_lex;
                }
            }
        }
        let er = sc.usage_dag.union_many(&r_tries);
        let ew = sc.usage_dag.union_many(&w_tries);
        if er != 0 {
            out.reads_trie.insert(p, er);
        }
        if ew != 0 {
            out.writes_trie.insert(p, ew);
        }
        if efb {
            out.has_fb.insert(p);
        }
    }
    #[cfg(test)]
    sc.observe_debug_peaks();
    out
}

struct BatchUsageParts {
    per_func: HashMap<FuncId, FuncIdentSummary>,
    ext_desc_reads_trie: HashMap<FuncId, u32>,
    ext_desc_writes_trie: HashMap<FuncId, u32>,
    ext_desc_has_fb: HashSet<FuncId>,
}

struct BatchUsageIndex<'sc> {
    per_func: HashMap<FuncId, FuncIdentSummary>,
    readers_of: HashMap<String, HashSet<FuncId>>,
    writers_of: HashMap<String, HashSet<FuncId>>,
    readers_tin: HashMap<String, BTreeSet<u32>>,
    writers_tin: HashMap<String, BTreeSet<u32>>,
    fallback_lex_funcs: HashSet<FuncId>,
    fallback_lex_tin: BTreeSet<u32>,
    shared_cache: Option<&'sc SharedMultiRefCache>,
    ext_desc_reads_trie: HashMap<FuncId, u32>,
    ext_desc_writes_trie: HashMap<FuncId, u32>,
    ext_desc_has_fb: HashSet<FuncId>,
    subtree_ext_reads_trie: HashMap<FuncId, u32>,
    subtree_ext_writes_trie: HashMap<FuncId, u32>,
    subtree_ext_has_fb: HashSet<FuncId>,
}

impl<'sc> BatchUsageIndex<'sc> {
    fn build(
        batch: &BTreeMap<FuncId, PreparedFunc>,
        graph: &BatchInlineGraph,
        mut shared_cache: Option<&'sc mut SharedMultiRefCache>,
        ext: PrecomputedExtUsage,
    ) -> Self {
        let mut subtree_ext_reads_trie: HashMap<FuncId, u32> = HashMap::new();
        let mut subtree_ext_writes_trie: HashMap<FuncId, u32> = HashMap::new();
        let mut subtree_ext_has_fb: HashSet<FuncId> = HashSet::new();

        if (!ext.reads_trie.is_empty() || !ext.writes_trie.is_empty() || !ext.has_fb.is_empty())
            && let Some(sc) = shared_cache.as_deref_mut()
        {
            let seed_cap = ext
                .reads_trie
                .len()
                .max(ext.writes_trie.len())
                .max(ext.has_fb.len());
            let mut v_ext: Vec<FuncId> = Vec::with_capacity(seed_cap);
            let mut in_v_ext: HashSet<FuncId> = HashSet::with_capacity(seed_cap);
            for &u in ext.reads_trie.keys() {
                if in_v_ext.insert(u) {
                    v_ext.push(u);
                }
            }
            for &u in ext.writes_trie.keys() {
                if in_v_ext.insert(u) {
                    v_ext.push(u);
                }
            }
            for &u in &ext.has_fb {
                if in_v_ext.insert(u) {
                    v_ext.push(u);
                }
            }
            let mut cursor = 0usize;
            while cursor < v_ext.len() {
                let cur = v_ext[cursor];
                cursor += 1;
                for &pfid in graph.parents_of(cur) {
                    if in_v_ext.insert(pfid) {
                        v_ext.push(pfid);
                    }
                }
            }
            v_ext.sort_unstable();
            let mut v_ext_idx: HashMap<FuncId, u32> = HashMap::with_capacity(v_ext.len());
            for (i, &fid) in v_ext.iter().enumerate() {
                v_ext_idx.insert(fid, i as u32);
            }

            let v_ext_idx_ref = &v_ext_idx;
            let sccs = erek_ir::scc::tarjan_scc(v_ext.len(), |u| {
                let u_fid = v_ext[u as usize];
                graph
                    .children
                    .get(&u_fid)
                    .into_iter()
                    .flatten()
                    .filter_map(move |cfid| {
                        (*cfid != u_fid)
                            .then(|| v_ext_idx_ref.get(cfid).copied())
                            .flatten()
                    })
            });

            let mut r_tries: Vec<u32> = Vec::new();
            let mut w_tries: Vec<u32> = Vec::new();
            for scc in sccs {
                r_tries.clear();
                w_tries.clear();
                let mut scc_fb = false;
                for &u_raw in &scc {
                    let u = v_ext[u_raw as usize];
                    if let Some(&er) = ext.reads_trie.get(&u)
                        && er != 0
                    {
                        r_tries.push(er);
                    }
                    if let Some(&ew) = ext.writes_trie.get(&u)
                        && ew != 0
                    {
                        w_tries.push(ew);
                    }
                    if ext.has_fb.contains(&u) {
                        scc_fb = true;
                    }
                    if let Some(ch_set) = graph.children.get(&u) {
                        for &cfid in ch_set {
                            if let Some(&cr) = subtree_ext_reads_trie.get(&cfid)
                                && cr != 0
                            {
                                r_tries.push(cr);
                            }
                            if let Some(&cw) = subtree_ext_writes_trie.get(&cfid)
                                && cw != 0
                            {
                                w_tries.push(cw);
                            }
                            if subtree_ext_has_fb.contains(&cfid) {
                                scc_fb = true;
                            }
                        }
                    }
                }
                let final_r = sc.usage_dag.union_many(&r_tries);
                let final_w = sc.usage_dag.union_many(&w_tries);
                for &u_raw in &scc {
                    let u = v_ext[u_raw as usize];
                    if final_r != 0 {
                        subtree_ext_reads_trie.insert(u, final_r);
                    }
                    if final_w != 0 {
                        subtree_ext_writes_trie.insert(u, final_w);
                    }
                    if scc_fb {
                        subtree_ext_has_fb.insert(u);
                    }
                }
            }
            #[cfg(test)]
            sc.observe_debug_peaks();
        }

        let mut idx = Self {
            per_func: HashMap::with_capacity(batch.len()),
            readers_of: HashMap::new(),
            writers_of: HashMap::new(),
            readers_tin: HashMap::new(),
            writers_tin: HashMap::new(),
            fallback_lex_funcs: HashSet::new(),
            fallback_lex_tin: BTreeSet::new(),
            shared_cache: shared_cache.map(|sc| &*sc),
            ext_desc_reads_trie: ext.reads_trie,
            ext_desc_writes_trie: ext.writes_trie,
            ext_desc_has_fb: ext.has_fb,
            subtree_ext_reads_trie,
            subtree_ext_writes_trie,
            subtree_ext_has_fb,
        };
        for (&fid, prep) in batch {
            idx.insert_summary(fid, FuncIdentSummary::collect(prep), graph);
        }
        idx
    }

    fn into_parts(self) -> BatchUsageParts {
        BatchUsageParts {
            per_func: self.per_func,
            ext_desc_reads_trie: self.ext_desc_reads_trie,
            ext_desc_writes_trie: self.ext_desc_writes_trie,
            ext_desc_has_fb: self.ext_desc_has_fb,
        }
    }

    fn insert_summary(&mut self, fid: FuncId, sum: FuncIdentSummary, graph: &BatchInlineGraph) {
        let maybe_tin = graph.euler_range.get(&fid).map(|&(tin, _)| tin);
        for r in &sum.reads {
            self.readers_of.entry(r.clone()).or_default().insert(fid);
            if let Some(tin) = maybe_tin {
                self.readers_tin.entry(r.clone()).or_default().insert(tin);
            }
        }
        for w in &sum.writes {
            self.writers_of.entry(w.clone()).or_default().insert(fid);
            if let Some(tin) = maybe_tin {
                self.writers_tin.entry(w.clone()).or_default().insert(tin);
            }
        }
        if sum.has_fallback_lex {
            self.fallback_lex_funcs.insert(fid);
            if let Some(tin) = maybe_tin {
                self.fallback_lex_tin.insert(tin);
            }
        }
        self.per_func.insert(fid, sum);
    }

    fn refresh_func(&mut self, fid: FuncId, prep: &PreparedFunc, graph: &BatchInlineGraph) {
        let maybe_tin = graph.euler_range.get(&fid).map(|&(tin, _)| tin);
        if let Some(old) = self.per_func.remove(&fid) {
            for r in &old.reads {
                if let Some(set) = self.readers_of.get_mut(r) {
                    set.remove(&fid);
                }
                if let Some(tin) = maybe_tin
                    && let Some(bt) = self.readers_tin.get_mut(r)
                {
                    bt.remove(&tin);
                }
            }
            for w in &old.writes {
                if let Some(set) = self.writers_of.get_mut(w) {
                    set.remove(&fid);
                }
                if let Some(tin) = maybe_tin
                    && let Some(bt) = self.writers_tin.get_mut(w)
                {
                    bt.remove(&tin);
                }
            }
            if old.has_fallback_lex {
                self.fallback_lex_funcs.remove(&fid);
                if let Some(tin) = maybe_tin {
                    self.fallback_lex_tin.remove(&tin);
                }
            }
        }
        self.insert_summary(fid, FuncIdentSummary::collect(prep), graph);
    }

    #[inline]
    fn func_reads(&self, fid: FuncId, target: &str) -> bool {
        if let Some(s) = self.per_func.get(&fid) {
            return s.reads.contains(target);
        }
        self.shared_cache.is_some_and(|sc| {
            sc.usage_dag.lookup_id(target).is_some_and(|tid| {
                sc.summaries
                    .get(&fid)
                    .is_some_and(|u| sc.usage_dag.contains(u.own_reads_trie, tid))
            })
        })
    }

    #[inline]
    fn func_writes(&self, fid: FuncId, target: &str) -> bool {
        if let Some(s) = self.per_func.get(&fid) {
            return s.writes.contains(target);
        }
        self.shared_cache.is_some_and(|sc| {
            sc.usage_dag.lookup_id(target).is_some_and(|tid| {
                sc.summaries
                    .get(&fid)
                    .is_some_and(|u| sc.usage_dag.contains(u.own_writes_trie, tid))
            })
        })
    }

    #[inline]
    fn func_shadows(&self, fid: FuncId, target: &str) -> bool {
        if let Some(s) = self.per_func.get(&fid) {
            return s.params.contains(target) || s.writes.contains(target);
        }
        self.shared_cache.is_some_and(|sc| {
            sc.usage_dag.lookup_id(target).is_some_and(|tid| {
                sc.summaries
                    .get(&fid)
                    .is_some_and(|u| sc.usage_dag.contains(u.params_or_writes_trie, tid))
            })
        })
    }

    #[inline]
    fn func_has_fallback_lex(&self, fid: FuncId) -> bool {
        self.per_func.get(&fid).is_some_and(|s| s.has_fallback_lex)
    }

    fn any_strict_descendant_in_set(
        &self,
        fid: FuncId,
        hits: Option<&HashSet<FuncId>>,
        hits_tin: Option<&BTreeSet<u32>>,
        graph: &BatchInlineGraph,
    ) -> bool {
        let Some(hset) = hits else {
            return false;
        };
        if hset.is_empty() {
            return false;
        }
        if let Some(&(tin, tout)) = graph.euler_range.get(&fid) {
            return hits_tin.is_some_and(|bt| bt.range((tin + 1)..tout).next().is_some());
        }
        if hset.len() <= 8 {
            let mut visited: HashSet<FuncId> = HashSet::new();
            let mut work: Vec<FuncId> = Vec::new();
            for &h in hset {
                for &p in graph.parents_of(h) {
                    if p == fid {
                        return true;
                    }
                    if visited.insert(p) {
                        work.push(p);
                    }
                }
            }
            while let Some(cur) = work.pop() {
                for &p in graph.parents_of(cur) {
                    if p == fid {
                        return true;
                    }
                    if visited.insert(p) {
                        work.push(p);
                    }
                }
            }
            return false;
        }
        let mut visited: HashSet<FuncId> = HashSet::new();
        visited.insert(fid);
        let mut stack: Vec<FuncId> = graph
            .children
            .get(&fid)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if hset.contains(&cur) {
                return true;
            }
            if let Some(ch) = graph.children.get(&cur) {
                stack.extend(ch.iter().copied());
            }
        }
        false
    }

    fn any_strict_descendant_reads(
        &self,
        fid: FuncId,
        target: &str,
        graph: &BatchInlineGraph,
    ) -> bool {
        if self.any_strict_descendant_in_set(
            fid,
            self.readers_of.get(target),
            self.readers_tin.get(target),
            graph,
        ) {
            return true;
        }
        if let Some(&tr) = self.subtree_ext_reads_trie.get(&fid)
            && let Some(sc) = self.shared_cache
            && let Some(tid) = sc.usage_dag.lookup_id(target)
        {
            return sc.usage_dag.contains(tr, tid);
        }
        false
    }

    fn any_strict_descendant_writes(
        &self,
        fid: FuncId,
        target: &str,
        graph: &BatchInlineGraph,
    ) -> bool {
        if self.any_strict_descendant_in_set(
            fid,
            self.writers_of.get(target),
            self.writers_tin.get(target),
            graph,
        ) {
            return true;
        }
        if let Some(&tr) = self.subtree_ext_writes_trie.get(&fid)
            && let Some(sc) = self.shared_cache
            && let Some(tid) = sc.usage_dag.lookup_id(target)
        {
            return sc.usage_dag.contains(tr, tid);
        }
        false
    }

    #[inline]
    fn any_strict_descendant_reads_or_writes(
        &self,
        fid: FuncId,
        target: &str,
        graph: &BatchInlineGraph,
    ) -> bool {
        self.any_strict_descendant_reads(fid, target, graph)
            || self.any_strict_descendant_writes(fid, target, graph)
    }

    #[inline]
    fn subtree_reads(&self, root: FuncId, target: &str, graph: &BatchInlineGraph) -> bool {
        if !self.per_func.contains_key(&root)
            && let Some(sc) = self.shared_cache
        {
            return sc.usage_dag.lookup_id(target).is_some_and(|tid| {
                sc.summaries
                    .get(&root)
                    .is_some_and(|u| sc.usage_dag.contains(u.subtree_reads_trie, tid))
            });
        }
        self.func_reads(root, target) || self.any_strict_descendant_reads(root, target, graph)
    }

    #[inline]
    fn subtree_reads_or_writes(
        &self,
        root: FuncId,
        target: &str,
        graph: &BatchInlineGraph,
    ) -> bool {
        if !self.per_func.contains_key(&root)
            && let Some(sc) = self.shared_cache
        {
            return sc.subtree_reads_or_writes(root, target);
        }
        self.func_reads(root, target)
            || self.func_writes(root, target)
            || self.any_strict_descendant_reads_or_writes(root, target, graph)
    }

    #[inline]
    fn subtree_has_fallback_lex(&self, root: FuncId, graph: &BatchInlineGraph) -> bool {
        self.func_has_fallback_lex(root)
            || self.subtree_ext_has_fb.contains(&root)
            || self.any_strict_descendant_in_set(
                root,
                Some(&self.fallback_lex_funcs),
                Some(&self.fallback_lex_tin),
                graph,
            )
    }
}

fn collect_local_new_target_slot_candidates(prep: &PreparedFunc) -> BTreeSet<String> {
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
        own_reads == 0 && own_writes == 1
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
                                push_expr_children(cur, &mut estack);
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
    fid: FuncId,
    prep: &PreparedFunc,
    init_idx: usize,
    this_var: &str,
    graph: &BatchInlineGraph,
    usage: &BatchUsageIndex<'_>,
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
                            || expr_reads_or_closure_reads(fid, value, this_var, usage)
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
                        if expr_reads_or_closure_reads(fid, sup_call, this_var, usage) {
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
                                && !usage.any_strict_descendant_reads_or_writes(fid, s_name, graph);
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
                        if expr_reads_or_closure_reads(fid, e, this_var, usage) {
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
    owner_fid: FuncId,
    root: &Expr,
    target: &str,
    usage: &BatchUsageIndex<'_>,
) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } if sanitize_cow(n) == target => {
                return true;
            }
            Expr::Closure { body, .. } if *body != owner_fid && usage.func_reads(*body, target) => {
                return true;
            }
            _ => {}
        }
        push_expr_children(cur, &mut stack);
    }
    false
}

fn is_synthetic_anon_closure_name(raw_name: &str) -> bool {
    let disp = sanitize_cow(raw_name);
    disp.is_empty() || disp == "_" || disp.starts_with("___")
}

fn can_upgrade_body_to_arrow<'a>(prep: &'a PreparedFunc, raw_closure_name: &str) -> bool {
    if !matches!(prep.rf.kind, FunctionKind::Function | FunctionKind::Async) {
        return false;
    }
    let self_disp = sanitize_cow(raw_closure_name);
    let check_self_ident = !self_disp.is_empty() && self_disp != "_";

    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut check_expr = |root: &'a Expr| -> bool {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Ident(id)
                    if id == "this"
                        || id == "arguments"
                        || (check_self_ident && id.as_str() == self_disp.as_ref()) =>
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
            push_expr_children(cur, &mut estack);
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

fn collect_arrow_eligible_closures_in_nodes<'a>(
    nodes: &'a [SNode],
    start_root_idx: usize,
    start_leaf_idx: usize,
    this_var: &str,
    graph: &BatchInlineGraph,
    usage: &BatchUsageIndex<'_>,
    batch: &BTreeMap<FuncId, PreparedFunc>,
) -> Vec<(FuncId, FunctionKind)> {
    let mut eligible: BTreeMap<FuncId, Option<FunctionKind>> = BTreeMap::new();
    let check_closure =
        |cfid: FuncId,
         cname: &str,
         ckind: FunctionKind,
         in_method_slot: bool,
         eligible: &mut BTreeMap<FuncId, Option<FunctionKind>>| {
            if !usage.subtree_reads(cfid, this_var, graph) {
                return;
            }
            if in_method_slot || graph.multi_parent_funcs.contains(&cfid) {
                eligible.insert(cfid, None);
                return;
            }
            let Some(cprep) = batch.get(&cfid) else {
                eligible.insert(cfid, None);
                return;
            };
            if usage.func_shadows(cfid, this_var) {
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

    let mut ch_buf: Vec<&'a Expr> = Vec::new();
    let mut scan_expr =
        |root: &'a Expr,
         root_method: bool,
         eligible: &mut BTreeMap<FuncId, Option<FunctionKind>>| {
            let mut estack: Vec<(&Expr, bool)> = vec![(root, root_method)];
            while let Some((cur, is_meth)) = estack.pop() {
                match cur {
                    Expr::Closure {
                        body, name, kind, ..
                    } => {
                        check_closure(*body, name, *kind, is_meth, eligible);
                        ch_buf.clear();
                        push_expr_children(cur, &mut ch_buf);
                        for &c in &ch_buf {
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
                        ch_buf.clear();
                        push_expr_children(cur, &mut ch_buf);
                        for &c in &ch_buf {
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

fn has_local_this_slot_candidate(prep: &PreparedFunc) -> bool {
    let Some(SNode::Stmts(first_leaves)) = prep.body.first() else {
        return false;
    };
    for leaf in first_leaves {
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
                let clean = sanitize_cow(name);
                return clean != "this" && !prep.rf.params.iter().any(|p| p == clean.as_ref());
            }
            Leaf::Raw(Stmt::ScopePush { .. } | Stmt::PrivateNames { .. } | Stmt::Elided { .. }) => {
            }
            Leaf::Decl { value: Some(v), .. }
            | Leaf::Raw(Stmt::Declare { value: v, .. })
            | Leaf::Raw(Stmt::LexStore { value: v, .. })
                if !expr_may_invoke_closure(v) => {}
            Leaf::Decl { value: None, .. } => {}
            _ => break,
        }
    }
    false
}

fn recover_this_slot_for_func(
    module: &Module,
    fid: FuncId,
    graph: &BatchInlineGraph,
    usage: &mut BatchUsageIndex<'_>,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
    mutated_children: &mut Vec<FuncId>,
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

        // Ensure no descendant ever writes to `this_var` (`O(log |batch|)`).
        if usage.any_strict_descendant_writes(fid, &this_var, graph) {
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
            let Some(site) = find_derived_super_site(fid, prep, init_idx, &this_var, graph, usage)
            else {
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
    let mut fid_body_mutated = false;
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
                        fid_body_mutated = true;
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
                    fid_body_mutated = true;
                }
                if replace_reads_in_nodes_from(&mut prep_mut.body, root_idx, decl_idx + 1, &s_name)
                {
                    changed = true;
                    fid_body_mutated = true;
                }
                derived_super_pos = Some((root_idx, decl_idx));
                (root_idx, decl_idx + 1)
            }
        }
    } else {
        (0, init_idx + 1)
    };

    if let Some(prep_mut) = batch.get_mut(&fid)
        && replace_reads_in_nodes_from(
            &mut prep_mut.body,
            after_root_idx,
            after_leaf_idx,
            &this_var,
        )
    {
        changed = true;
        fid_body_mutated = true;
    }
    if fid_body_mutated && let Some(prep_ref) = batch.get(&fid) {
        usage.refresh_func(fid, prep_ref, graph);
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
                usage,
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
            let mut child_mutated = false;
            let mut child_body_mutated = false;
            if let Some(c_prep) = batch.get_mut(&cfid) {
                if c_prep.rf.kind != new_kind {
                    c_prep.rf.kind = new_kind;
                    changed = true;
                    child_mutated = true;
                }
                if replace_reads_in_nodes_from(&mut c_prep.body, 0, 0, &this_var) {
                    propagate_immutable_this_temp_aliases(&mut c_prep.body, &c_prep.rf.params);
                    fold_calls_and_leftmost_temps_with_params(&mut c_prep.body, &c_prep.rf.params);
                    changed = true;
                    child_mutated = true;
                    child_body_mutated = true;
                }
            }
            if child_body_mutated && let Some(c_prep) = batch.get(&cfid) {
                usage.refresh_func(cfid, c_prep, graph);
            }
            if child_mutated {
                mutated_children.push(cfid);
            }
            queue.push((cfid, 0, 0));
        }
    }

    // Remove `let this_var = this;` if 0 reads remain across `fid` and all descendants;
    // otherwise, in a derived constructor, strip the pre-`super()` `= this` TDZ read and
    // restore `this_var = this;` immediately after `super(...)`.
    let zero_reads_remaining = !usage.func_reads(fid, &this_var)
        && !usage.any_strict_descendant_reads(fid, &this_var, graph);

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
        if let Some(prep_ref) = batch.get(&fid) {
            usage.refresh_func(fid, prep_ref, graph);
        }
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
        if let Some(prep_ref) = batch.get(&fid) {
            usage.refresh_func(fid, prep_ref, graph);
        }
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

fn prune_dead_scope_markers(
    fid: FuncId,
    graph: &BatchInlineGraph,
    usage: &BatchUsageIndex<'_>,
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
                && (!has_unnamed || !usage.subtree_has_fallback_lex(fid, graph))
                && named_slots
                    .iter()
                    .all(|sname| !usage.subtree_reads_or_writes(fid, sname, graph))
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
