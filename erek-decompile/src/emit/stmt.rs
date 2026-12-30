//! Iterative `PrintTask` statement, control-flow, and hoisting emission.

use super::*;

pub(in crate::emit) enum PrintRoot<'a> {
    Nodes(&'a [SNode], usize),
    Node(&'a SNode, usize),
    Leaf(&'a Leaf, usize),
    Stmt(&'a Stmt, usize),
    Expr(&'a Expr, u8),
    ClassMethod {
        pad: &'a str,
        indent: usize,
        name: &'a str,
        func: FuncId,
        attrs: Option<&'a erek_ir::op::MemberAttrs>,
    },
}

#[derive(Clone)]
pub(in crate::emit) struct InlineHeaderStyle {
    pub(in crate::emit) open_paren: bool,
    pub(in crate::emit) drop_ret_ty: bool,
    pub(in crate::emit) arrow: bool,
    pub(in crate::emit) closing: String,
    pub(in crate::emit) header_start: Option<usize>,
}

pub(in crate::emit) enum PrintTask<'b> {
    Raw(&'static str),
    RawOwned(String),
    TrimEndSince(usize),
    MarkInlineHeader,
    FinishAnchor {
        local_start: usize,
        target: crate::anchor::AnchorTarget,
        precision: crate::anchor::AnchorPrecision,
        trim_whitespace: bool,
    },
    Nodes {
        slice: &'b [SNode],
        indent: usize,
    },
    Node {
        node: &'b SNode,
        indent: usize,
    },
    Leaves {
        slice: &'b [Leaf],
        indent: usize,
    },
    Leaf {
        leaf: &'b Leaf,
        indent: usize,
    },
    Stmt {
        stmt: &'b Stmt,
        indent: usize,
    },
    SwitchCases {
        cases: &'b [crate::structure::SwitchCase],
        indent: usize,
    },
    SwitchCaseTests {
        tests: &'b [Expr],
        body: &'b [SNode],
        indent: usize,
    },
    ExtraCatches {
        catches: &'b [crate::structure::CatchClause],
        primary_binding: String,
        indent: usize,
    },
    StaticCatches {
        catches: &'b [crate::structure::CatchClause],
        idx: usize,
        catch_param: String,
        indent: usize,
    },
    Expr {
        expr: &'b Expr,
        prec: u8,
    },
    ExprInner(&'b Expr),
    ObjEntries {
        slice: &'b [ObjEntry],
        first: bool,
    },
    ArrElems {
        slice: &'b [ArrayElem],
        first: bool,
    },
    TaggedParts {
        quasis: &'b [String],
        exprs: &'b [Expr],
        idx: usize,
    },
    CallArgs {
        args: &'b [Expr],
        idx: usize,
        leading_comma: bool,
    },
    OptionalSteps {
        steps: &'b [crate::expr::OptionalStep],
        idx: usize,
    },
    EnterInlineFunc {
        func: FuncId,
        indent: usize,
        closure_key: Option<usize>,
        has_static_captures: bool,
        style: InlineHeaderStyle,
    },
    ExitInlineFunc {
        func: FuncId,
        prev_kind: FunctionKind,
        prev_hoisted: BTreeSet<String>,
        prev_dec_scope: TsDecoratorScope<'b>,
        closing: String,
        pop_cursor: bool,
        prev_inline_instance: u32,
    },
    StartClassBody {
        pad: String,
        indent: usize,
        ctor: FuncId,
        member_buffer: erek_ir::ConstId,
        members: &'b [crate::expr::ClassMember],
        sendable: bool,
        has_heritage: bool,
        decorators: Option<&'b crate::decorators::ClassDecorators>,
    },
    ClassTailItems {
        pad: String,
        indent: usize,
        items: &'b [super::decl::ClassTailItem],
    },
    ClassMethods {
        pad: String,
        indent: usize,
        methods: std::vec::IntoIter<(
            String,
            FuncId,
            Option<&'b erek_ir::op::MemberAttrs>,
            Vec<&'b Expr>,
        )>,
        skipped: usize,
    },
    EmitClassMethod {
        pad: String,
        indent: usize,
        name: String,
        func: FuncId,
        attrs: Option<&'b erek_ir::op::MemberAttrs>,
        decorators: Vec<&'b Expr>,
    },
    CloseClass {
        pad: String,
    },
}

pub(in crate::emit) struct TsDecoratorScope<'b> {
    pub(in crate::emit) map: Option<&'b BTreeMap<String, crate::decorators::ClassDecorators>>,
    pub(in crate::emit) consumed_classes: HashSet<String>,
    pub(in crate::emit) used_names: HashSet<String>,
}

impl<'b> TsDecoratorScope<'b> {
    pub(in crate::emit) fn new(
        map: Option<&'b BTreeMap<String, crate::decorators::ClassDecorators>>,
        nodes: &[SNode],
        params: &[String],
    ) -> Self {
        let mut used_names = HashSet::new();
        if map.is_some() {
            for p in params {
                let raw = p.strip_prefix("...").unwrap_or(p);
                used_names.insert(raw.to_string());
                used_names.insert(sanitize(raw));
            }
            collect_used_names_in_nodes(nodes, &mut used_names);
        }
        Self {
            map,
            consumed_classes: HashSet::new(),
            used_names,
        }
    }

    fn from_root(
        map: Option<&'b BTreeMap<String, crate::decorators::ClassDecorators>>,
        root: &PrintRoot<'_>,
    ) -> Self {
        let mut used_names = HashSet::new();
        if map.is_some() {
            match root {
                PrintRoot::Nodes(s, _) => collect_used_names_in_nodes(s, &mut used_names),
                PrintRoot::Node(n, _) => {
                    collect_used_names_in_nodes(std::slice::from_ref(*n), &mut used_names);
                }
                PrintRoot::Leaf(l, _) => collect_used_names_in_leaf(l, &mut used_names),
                PrintRoot::Stmt(s, _) => collect_used_names_in_stmt(s, &mut used_names),
                PrintRoot::Expr(e, _) => collect_used_names_in_expr(e, &mut used_names),
                PrintRoot::ClassMethod { .. } => {}
            }
        }
        Self {
            map,
            consumed_classes: HashSet::new(),
            used_names,
        }
    }

    pub(in crate::emit) fn take(
        &mut self,
        name: &str,
    ) -> Option<&'b crate::decorators::ClassDecorators> {
        let decs = self.map?.get(name)?;
        if !self.consumed_classes.insert(name.to_string()) {
            return None;
        }
        Some(decs)
    }

    pub(in crate::emit) fn mint_local_class_name(
        &mut self,
        slot_name: &str,
        hoisted: &BTreeSet<String>,
        module_predecls: &BTreeSet<String>,
    ) -> String {
        let base = sanitize(slot_name);
        let first = format!("{base}$cls");
        if !self.used_names.contains(&first)
            && !hoisted.contains(&first)
            && !module_predecls.contains(&first)
        {
            self.used_names.insert(first.clone());
            return first;
        }
        let mut n = 1usize;
        loop {
            let cand = format!("{base}$cls{n}");
            if !self.used_names.contains(&cand)
                && !hoisted.contains(&cand)
                && !module_predecls.contains(&cand)
            {
                self.used_names.insert(cand.clone());
                return cand;
            }
            n += 1;
        }
    }
}

fn collect_used_names_in_expr(root: &Expr, out: &mut HashSet<String>) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur
            && !out.contains(n)
        {
            out.insert(n.clone());
        }
        crate::folds::push_expr_children(cur, &mut stack);
    }
}

fn collect_used_names_in_stmt(s: &Stmt, out: &mut HashSet<String>) {
    match s {
        Stmt::Declare { name, .. } | Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name } => {
            out.insert(name.clone());
        }
        Stmt::PhiAssign { target, .. } => {
            out.insert(target.clone());
        }
        Stmt::LexStore { name, .. }
        | Stmt::GlobalStore { name, .. }
        | Stmt::ModuleStore { name, .. } => {
            out.insert(name.clone());
            out.insert(sanitize(name));
        }
        _ => {}
    }
    for e in stmt_exprs(s) {
        collect_used_names_in_expr(e, out);
    }
}

fn collect_used_names_in_leaf(leaf: &Leaf, out: &mut HashSet<String>) {
    match leaf {
        Leaf::Raw(s) => collect_used_names_in_stmt(s, out),
        Leaf::Destructure { obj, keys, rest } => {
            out.insert(rest.clone());
            for (_, t) in keys {
                out.insert(t.clone());
            }
            collect_used_names_in_expr(obj, out);
        }
        Leaf::ObjDestructure { obj, keys, .. } => {
            for (_, t) in keys {
                out.insert(t.clone());
            }
            collect_used_names_in_expr(obj, out);
        }
        Leaf::Decl { name, value, .. } => {
            out.insert(name.clone());
            if let Some(v) = value {
                collect_used_names_in_expr(v, out);
            }
        }
        Leaf::Assign { target, value } => {
            out.insert(target.clone());
            collect_used_names_in_expr(value, out);
        }
    }
}

fn collect_used_names_in_nodes(nodes: &[SNode], out: &mut HashSet<String>) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        collect_used_names_in_leaf(l, out);
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_used_names_in_expr(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_used_names_in_expr(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_used_names_in_expr(cond, out);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    out.insert(binding.clone());
                    collect_used_names_in_expr(iter, out);
                    stack.push(body);
                }
                SNode::ForIn {
                    binding, obj, body, ..
                } => {
                    out.insert(binding.clone());
                    collect_used_names_in_expr(obj, out);
                    stack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        if let Some(b) = &c.binding {
                            out.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_used_names_in_expr(disc, out);
                    for c in cases {
                        for t in &c.tests {
                            collect_used_names_in_expr(t, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn nodes_mention_ident_name(nodes: &[SNode], target: &str) -> bool {
    let mut names = HashSet::new();
    collect_used_names_in_nodes(nodes, &mut names);
    names.contains(target)
}

fn static_catch_type_names(
    module: &Module,
    static_names: Option<&crate::static_folds::StaticNameTable>,
    static_lambdas: Option<&crate::static_folds::StaticLambdaRegistry>,
    clause: &crate::structure::CatchClause,
    is_trailing: bool,
) -> Option<Vec<String>> {
    if clause.type_classes.is_empty() {
        return None;
    }
    let has_object_catch_all = clause.type_classes.iter().any(|&cid| {
        module
            .class(cid)
            .is_some_and(|c| sym_str(module, c.descriptor) == "Lstd/core/Object;")
    });
    let is_trailing_error_catch_all = is_trailing
        && clause.type_classes.len() == 1
        && module.class(clause.type_classes[0]).is_some_and(|c| {
            matches!(
                sym_str(module, c.descriptor).as_str(),
                "Lstd/core/Error;" | "Lescompat/Error;"
            )
        });
    if has_object_catch_all || is_trailing_error_catch_all {
        return None;
    }
    let mut parts = Vec::with_capacity(clause.type_classes.len());
    for &cid in &clause.type_classes {
        let raw_formatted = match static_names {
            Some(t) => t.format_class_ty(module, cid),
            None => {
                crate::static_folds::format_static_class_ty_for_reg(module, static_lambdas, cid)
            }
        };
        let formatted = crate::static_folds::format_static_instanceof_target_ty(&raw_formatted);
        if !parts.contains(&formatted) {
            parts.push(formatted);
        }
    }
    (!parts.is_empty()).then_some(parts)
}

fn is_ignorable_catch_preamble_leaf(l: &Leaf) -> bool {
    matches!(l, Leaf::Raw(Stmt::Elided { .. } | Stmt::CatchBind { .. }))
}

fn is_positive_binding_instanceof_cond(
    cond: &Expr,
    binding: &str,
    type_names: &[String],
) -> (bool, bool) {
    let mut stack = vec![cond];
    let mut matched_clause_type = false;
    while let Some(raw) = stack.pop() {
        let cur = expr::peel_truthiness(raw);
        match cur {
            Expr::Logical {
                op: crate::expr::LogicalOp::Or,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Compare {
                op: CmpOp::InstanceOf,
                left,
                right,
            } if matches!(left.as_ref(), Expr::Ident(id) | Expr::Temp { name: id, .. } if id == binding) =>
            {
                let Expr::Ident(ty) = right.as_ref() else {
                    return (false, false);
                };
                if type_names.contains(ty) {
                    matched_clause_type = true;
                }
            }
            _ => return (false, false),
        }
    }
    (true, matched_clause_type)
}

fn catch_else_rethrows_binding(else_nodes: &[SNode], binding: &str) -> bool {
    for n in else_nodes {
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    if is_ignorable_catch_preamble_leaf(l) {
                        continue;
                    }
                    return matches!(
                        l,
                        Leaf::Raw(Stmt::Throw(Expr::Ident(id) | Expr::Temp { name: id, .. }))
                            if id == binding
                    );
                }
            }
            _ => return false,
        }
    }
    false
}

fn static_catch_body_has_instanceof_guard(
    body: &[SNode],
    binding: &str,
    type_names: &[String],
) -> bool {
    let mut non_empty = body.iter().filter(|n| match n {
        SNode::Stmts(leaves) => leaves.iter().any(|l| !is_ignorable_catch_preamble_leaf(l)),
        _ => true,
    });
    let Some(SNode::If {
        cond, otherwise, ..
    }) = non_empty.next()
    else {
        return false;
    };
    if non_empty.next().is_some() {
        return false;
    }

    let mut cur_cond = cond;
    let mut cur_else = otherwise.as_slice();
    let mut saw_matching_type = false;
    loop {
        let (ok, matched) = is_positive_binding_instanceof_cond(cur_cond, binding, type_names);
        if !ok {
            return false;
        }
        saw_matching_type |= matched;

        let mut else_non_empty = cur_else.iter().filter(|n| match n {
            SNode::Stmts(leaves) => leaves.iter().any(|l| !is_ignorable_catch_preamble_leaf(l)),
            _ => true,
        });
        let Some(first_else) = else_non_empty.next() else {
            return false;
        };
        if let SNode::If {
            cond: next_cond,
            otherwise: next_else,
            ..
        } = first_else
            && else_non_empty.next().is_none()
        {
            cur_cond = next_cond;
            cur_else = next_else;
            continue;
        }
        return saw_matching_type && catch_else_rethrows_binding(cur_else, binding);
    }
}

fn scan_expr_inline_funcs(
    method_refs: &crate::consts::ConstMethodRefCache,
    root: &Expr,
    out: &mut Vec<FuncId>,
) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Closure { body, .. } => out.push(*body),
            Expr::Class {
                ctor,
                member_buffer,
                members,
                ..
            } => {
                out.push(*ctor);
                for m in members {
                    out.push(m.func);
                }
                out.extend_from_slice(method_refs.get(*member_buffer));
            }
            _ => {}
        }
        crate::folds::push_expr_children(cur, &mut stack);
    }
}

fn scan_stmt_inline_funcs(
    method_refs: &crate::consts::ConstMethodRefCache,
    stmt: &Stmt,
    has_sugar: &dyn Fn(FuncId, &str) -> bool,
    out: &mut Vec<FuncId>,
) {
    if let Stmt::Declare {
        name,
        value: Expr::Class {
            ctor,
            sendable: false,
            ..
        },
        ..
    } = stmt
        && has_sugar(*ctor, name)
    {
        return;
    }
    for e in stmt_exprs(stmt) {
        scan_expr_inline_funcs(method_refs, e, out);
    }
}

fn scan_leaf_inline_funcs(
    method_refs: &crate::consts::ConstMethodRefCache,
    leaf: &Leaf,
    has_sugar: &dyn Fn(FuncId, &str) -> bool,
    out: &mut Vec<FuncId>,
) {
    match leaf {
        Leaf::Raw(s) => scan_stmt_inline_funcs(method_refs, s, has_sugar, out),
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            scan_expr_inline_funcs(method_refs, obj, out);
        }
        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => {
            scan_expr_inline_funcs(method_refs, v, out);
        }
        Leaf::Decl { value: None, .. } => {}
    }
}

pub(in crate::emit) fn scan_nodes_inline_funcs(
    method_refs: &crate::consts::ConstMethodRefCache,
    nodes: &[SNode],
    out: &mut Vec<FuncId>,
) {
    scan_nodes_inline_funcs_with_sugar(method_refs, nodes, &|_, _| false, out);
}

fn scan_nodes_inline_funcs_with_sugar(
    method_refs: &crate::consts::ConstMethodRefCache,
    nodes: &[SNode],
    has_sugar: &dyn Fn(FuncId, &str) -> bool,
    out: &mut Vec<FuncId>,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        scan_leaf_inline_funcs(method_refs, l, has_sugar, out);
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    scan_expr_inline_funcs(method_refs, cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        scan_expr_inline_funcs(method_refs, c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    scan_expr_inline_funcs(method_refs, cond, out);
                    stack.push(body);
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => stack.push(body),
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
                    scan_expr_inline_funcs(method_refs, iter, out);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    scan_expr_inline_funcs(method_refs, obj, out);
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    scan_expr_inline_funcs(method_refs, disc, out);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            scan_expr_inline_funcs(method_refs, t, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

struct PendingStaticClosure {
    parent_inst: u32,
    expr_addr: usize,
    bfid: FuncId,
    captures: Vec<(String, Expr)>,
    depth: usize,
    ancestors: Vec<FuncId>,
}

#[derive(Clone, Copy)]
enum StaticInlinePlan {
    Uncaptured {
        child_instance: u32,
    },
    Substituted {
        child_instance: u32,
        arena_slot: usize,
    },
    BudgetExceeded {
        extra_hidden_params: usize,
    },
}

fn leading_param_captures_count(captures: &[(String, Expr)]) -> usize {
    let mut max_leading = 0usize;
    for (key, _) in captures {
        if let Some(idx_str) = key.strip_prefix("param$")
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_leading = max_leading.max(idx.saturating_add(1));
        }
    }
    max_leading
}

fn count_snodes_iterative(nodes: &[SNode]) -> usize {
    let mut total = 0usize;
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        total = total.saturating_add(seq.len());
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    total = total.saturating_add(leaves.len().saturating_sub(1));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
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
    total
}

fn enqueue_static_closures_in_expr(
    root: &Expr,
    parent_inst: u32,
    depth: usize,
    ancestors: &[FuncId],
    out: &mut std::collections::VecDeque<PendingStaticClosure>,
) {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Closure { body, captures, .. } = cur {
            out.push_back(PendingStaticClosure {
                parent_inst,
                expr_addr: std::ptr::from_ref(cur) as usize,
                bfid: *body,
                captures: captures.clone(),
                depth,
                ancestors: ancestors.to_vec(),
            });
        }
        crate::folds::push_expr_children_rev(cur, &mut stack);
    }
}

fn enqueue_static_closures_in_stmt(
    stmt: &Stmt,
    parent_inst: u32,
    depth: usize,
    ancestors: &[FuncId],
    out: &mut std::collections::VecDeque<PendingStaticClosure>,
) {
    for e in stmt_exprs(stmt) {
        enqueue_static_closures_in_expr(e, parent_inst, depth, ancestors, out);
    }
}

fn enqueue_static_closures_in_leaf(
    leaf: &Leaf,
    parent_inst: u32,
    depth: usize,
    ancestors: &[FuncId],
    out: &mut std::collections::VecDeque<PendingStaticClosure>,
) {
    match leaf {
        Leaf::Raw(s) => enqueue_static_closures_in_stmt(s, parent_inst, depth, ancestors, out),
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            enqueue_static_closures_in_expr(obj, parent_inst, depth, ancestors, out);
        }
        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => {
            enqueue_static_closures_in_expr(v, parent_inst, depth, ancestors, out);
        }
        Leaf::Decl { value: None, .. } => {}
    }
}

fn enqueue_static_closures_in_nodes(
    nodes: &[SNode],
    negated_ifs: &HashMap<*const SNode, Expr>,
    parent_inst: u32,
    depth: usize,
    ancestors: &[FuncId],
    out: &mut std::collections::VecDeque<PendingStaticClosure>,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        let Some((n, rest)) = seq.split_first() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push(rest);
        }
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    enqueue_static_closures_in_leaf(l, parent_inst, depth, ancestors, out);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                let eff_cond = if then.is_empty() && !otherwise.is_empty() {
                    negated_ifs.get(&std::ptr::from_ref(n)).unwrap_or(cond)
                } else {
                    cond
                };
                enqueue_static_closures_in_expr(eff_cond, parent_inst, depth, ancestors, out);
                stack.push(otherwise);
                stack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    enqueue_static_closures_in_expr(c, parent_inst, depth, ancestors, out);
                }
                stack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                enqueue_static_closures_in_expr(cond, parent_inst, depth, ancestors, out);
                stack.push(body);
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => stack.push(body),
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
                enqueue_static_closures_in_expr(iter, parent_inst, depth, ancestors, out);
                stack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                enqueue_static_closures_in_expr(obj, parent_inst, depth, ancestors, out);
                stack.push(body);
            }
            SNode::Switch { disc, cases } => {
                enqueue_static_closures_in_expr(disc, parent_inst, depth, ancestors, out);
                for c in cases.iter().rev() {
                    for t in &c.tests {
                        enqueue_static_closures_in_expr(t, parent_inst, depth, ancestors, out);
                    }
                    stack.push(&c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

fn collect_negated_ifs_in_nodes(
    nodes: &[SNode],
    out: &mut std::collections::HashMap<*const SNode, Expr>,
) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if then.is_empty() && !otherwise.is_empty() {
                        out.insert(std::ptr::from_ref(n), crate::structure::negate(cond));
                    }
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
}

impl<'m> Emitter<'m> {
    // ── Statements & Iterative Printer Driver ────────────────────────

    fn take_or_prepare_inline(&mut self, func: FuncId) -> PreparedFunc {
        if self
            .opts
            .extension
            .as_deref()
            .is_some_and(DecompileExtension::retain_inline_prepared)
            || self
                .index
                .is_some_and(|idx| idx.desugar_summary.is_in_multi_ref_inline_subtree(func))
        {
            return self.peek_prepared(func, false).into_owned();
        }
        let mut pre = match self.prepared.remove(&func) {
            Some(pre) if !pre.top_level => pre,
            Some(other) => {
                self.prepared.insert(func, other);
                prepare_func_ex_with_static_names(
                    self.module,
                    self.index,
                    func,
                    false,
                    self.opts,
                    self.static_names.as_deref(),
                    self.split_mode_override,
                )
            }
            None => prepare_func_ex_with_static_names(
                self.module,
                self.index,
                func,
                false,
                self.opts,
                self.static_names.as_deref(),
                self.split_mode_override,
            ),
        };
        if let Some(ctx) = &self.split_rewrite {
            crate::split_records::rewrite_split_prepared_func(ctx, &mut pre);
        }
        pre
    }

    pub(in crate::emit) fn run_print_tasks(&mut self, root: PrintRoot<'_>, out: &mut String) {
        let owned_cache;
        let method_refs = match self.index {
            Some(idx) => &idx.const_method_refs,
            None => {
                owned_cache = crate::consts::ConstMethodRefCache::build(self.module);
                &owned_cache
            }
        };
        let check_sugar = self.opts.has_sugar_extension() && !self.sugar_components.is_empty();
        let sugar_map = &self.sugar_components;
        let has_sugar = |ctor: FuncId, var_name: &str| -> bool {
            check_sugar && sugar_map.contains_key(&(ctor, var_name.to_string()))
        };
        let mut queue: Vec<FuncId> = Vec::new();
        match &root {
            PrintRoot::Nodes(s, _) => {
                scan_nodes_inline_funcs_with_sugar(method_refs, s, &has_sugar, &mut queue);
            }
            PrintRoot::Node(n, _) => {
                scan_nodes_inline_funcs_with_sugar(
                    method_refs,
                    std::slice::from_ref(*n),
                    &has_sugar,
                    &mut queue,
                );
            }
            PrintRoot::Leaf(l, _) => {
                scan_leaf_inline_funcs(method_refs, l, &has_sugar, &mut queue);
            }
            PrintRoot::Stmt(s, _) => {
                scan_stmt_inline_funcs(method_refs, s, &has_sugar, &mut queue);
            }
            PrintRoot::Expr(e, _) => scan_expr_inline_funcs(method_refs, e, &mut queue),
            PrintRoot::ClassMethod { func, .. } => queue.push(*func),
        }
        for items in self.active_class_tails.values() {
            for item in items {
                match item {
                    super::decl::ClassTailItem::Method { key, func, .. } => {
                        if let super::decl::TailMethodKey::Computed(kexpr) = key {
                            scan_expr_inline_funcs(method_refs, kexpr, &mut queue);
                        }
                        queue.push(*func);
                    }
                    super::decl::ClassTailItem::StaticBlock(init_fid)
                    | super::decl::ClassTailItem::InstanceInit { func: init_fid, .. }
                    | super::decl::ClassTailItem::PrivateMethodBind { func: init_fid, .. } => {
                        queue.push(*init_fid);
                    }
                }
            }
        }

        let mut inline_pool: BTreeMap<FuncId, PreparedFunc> = BTreeMap::new();
        while let Some(fid) = queue.pop() {
            if self.emitting_funcs.contains(&fid)
                || inline_pool.contains_key(&fid)
                || ((self.opts.ts || self.opts.has_sugar_extension())
                    && self.ts_enums.contains_key(&fid))
            {
                continue;
            }
            let pre = self.take_or_prepare_inline(fid);
            scan_nodes_inline_funcs(method_refs, &pre.body, &mut queue);
            inline_pool.insert(fid, pre);
        }

        let mut inline_decorators: BTreeMap<FuncId, crate::decorators::ClassDecoratorPlan> =
            BTreeMap::new();
        if self.opts.ts && !self.opts.has_sugar_extension() {
            for (&fid, pre) in &mut inline_pool {
                let mut plan = crate::decorators::extract_ts_decorators(&pre.body, &[]);
                plan.retain_claimed_in_module_with_index(self.module, self.index, &pre.body);
                if !plan.is_empty() {
                    plan.strip_consumed(&mut pre.body);
                    inline_decorators.insert(fid, plan);
                }
            }
        }

        let mut all_class_tails = std::mem::take(&mut self.active_class_tails);
        if self.current_dialect != erek_ir::Dialect::StaticArkTS && !self.opts.has_sugar_extension()
        {
            for pre in inline_pool.values_mut() {
                let sub = super::decl::extract_class_tails(self.module, self.index, &mut pre.body);
                all_class_tails.extend(sub);
            }
            for (&ctor, items) in &all_class_tails {
                for item in items {
                    let super::decl::ClassTailItem::InstanceInit {
                        ctor_callee_name,
                        func: init_fid,
                    } = item
                    else {
                        continue;
                    };
                    let Some((init_body, wrap_iife, init_struct, init_folds)) =
                        inline_pool.get(init_fid).map(|p| {
                            let (b, w) = super::decl::prepare_static_block_body(&p.body);
                            (b, w, p.struct_stats.clone(), p.fold_stats.clone())
                        })
                    else {
                        continue;
                    };
                    if wrap_iife {
                        continue;
                    }
                    if let Some(ctor_pre) = inline_pool.get_mut(&ctor)
                        && super::decl::inline_instance_init_in_ctor(
                            &mut ctor_pre.body,
                            ctor_callee_name,
                            &init_body,
                        )
                    {
                        self.stats.function_bodies += 1;
                        self.stats.structure = merge_struct_stats(
                            std::mem::take(&mut self.stats.structure),
                            &init_struct,
                        );
                        self.stats.folds =
                            merge_fold_stats(std::mem::take(&mut self.stats.folds), &init_folds);
                    }
                }
            }
        }
        let mut static_block_bodies: HashMap<FuncId, (Box<[SNode]>, bool)> = HashMap::new();
        for items in all_class_tails.values() {
            for item in items {
                if let super::decl::ClassTailItem::StaticBlock(init_fid) = item
                    && !static_block_bodies.contains_key(init_fid)
                    && let Some(pre) = inline_pool.get(init_fid)
                {
                    static_block_bodies
                        .insert(*init_fid, super::decl::prepare_static_block_body(&pre.body));
                }
            }
        }

        let top_decorators = std::mem::take(&mut self.active_ts_decorators);
        let mut dec_scope = TsDecoratorScope::from_root(
            (!top_decorators.is_empty()).then_some(&top_decorators),
            &root,
        );

        let mut negated_ifs: std::collections::HashMap<*const SNode, Expr> =
            std::collections::HashMap::new();
        match &root {
            PrintRoot::Nodes(s, _) => collect_negated_ifs_in_nodes(s, &mut negated_ifs),
            PrintRoot::Node(n, _) => {
                collect_negated_ifs_in_nodes(std::slice::from_ref(*n), &mut negated_ifs);
            }
            _ => {}
        }
        for pre in inline_pool.values() {
            collect_negated_ifs_in_nodes(&pre.body, &mut negated_ifs);
        }
        for (boxed_body, _) in static_block_bodies.values() {
            collect_negated_ifs_in_nodes(boxed_body, &mut negated_ifs);
        }

        // Pre-plan and pre-substitute every `Dialect::StaticArkTS` inline closure
        // occurrence (capturing and uncaptured, keyed by `(parent_instance_id, expr_addr)`)
        // under bounded per-top-level-function expansion budgets before building `tasks`
        // so `EnterInlineFunc` borrows `&[SNode]` with zero recursion, zero diamond-DAG
        // blowup, and zero silent raw-capture leaks.
        const MAX_INLINE_CLOSURE_DEPTH: usize = 32;
        const MAX_INLINE_CLOSURES: usize = 512;
        const MAX_INLINE_SNODES: usize = 32_768;
        struct SubstClosureEntry {
            body: Box<[SNode]>,
            param_override: Option<Vec<String>>,
            cursor: Option<crate::anchor::FuncAnchorCursor>,
        }
        let budget_fallback_body: [SNode; 1] = [SNode::Honest(
            "[erek: fallback: inline closure capture substitution budget exceeded]".to_string(),
        )];
        let mut subst_arena: Vec<SubstClosureEntry> = Vec::new();
        let mut inline_plan_map: HashMap<(u32, usize), StaticInlinePlan> = HashMap::new();
        let mut void_arrow_bodies: HashMap<
            FuncId,
            (Box<[SNode]>, Option<crate::anchor::FuncAnchorCursor>),
        > = HashMap::new();
        if self.current_dialect == erek_ir::Dialect::StaticArkTS && !inline_pool.is_empty() {
            let capture_anchors = self.capturing_anchors();
            let mut root_ancestors: Vec<FuncId> = self.emitting_funcs.iter().copied().collect();
            root_ancestors.sort_unstable();
            if let PrintRoot::ClassMethod { func, .. } = &root
                && !root_ancestors.contains(func)
            {
                root_ancestors.push(*func);
            }
            let mut sorted_pool_fids: Vec<FuncId> = inline_pool.keys().copied().collect();
            sorted_pool_fids.sort_unstable();
            let mut base_body_snodes: HashMap<FuncId, usize> =
                HashMap::with_capacity(sorted_pool_fids.len());
            for bfid in sorted_pool_fids {
                let Some(pre) = inline_pool.get(&bfid) else {
                    continue;
                };
                if matches!(pre.rf.kind, FunctionKind::Arrow)
                    && !crate::static_folds::is_static_async_func_with_reg(
                        self.module,
                        self.index.map(|ix| &ix.static_lambdas),
                        bfid,
                    )
                    && super::static_arkts::is_static_arrow_declared_ret_erased_object(
                        self.module,
                        bfid,
                    )
                    && super::static_arkts::is_static_arrow_body_pure_void(&pre.body)
                {
                    let void_cur = if capture_anchors {
                        pre.provenance.as_ref().map(|p| {
                            let c = p.cursor();
                            crate::anchor::rebuild_cursor_for_void_arrow_returns(&pre.body, &c)
                        })
                    } else {
                        None
                    };
                    let mut cleaned = pre.body.clone();
                    super::static_arkts::rewrite_void_arrow_returns(&mut cleaned);
                    let cost = count_snodes_iterative(&cleaned);
                    let boxed = cleaned.into_boxed_slice();
                    collect_negated_ifs_in_nodes(&boxed, &mut negated_ifs);
                    void_arrow_bodies.insert(bfid, (boxed, void_cur));
                    base_body_snodes.insert(bfid, cost);
                } else {
                    base_body_snodes.insert(bfid, count_snodes_iterative(&pre.body));
                }
            }

            let mut work_q: std::collections::VecDeque<PendingStaticClosure> =
                std::collections::VecDeque::new();
            match &root {
                PrintRoot::Nodes(s, _) => {
                    enqueue_static_closures_in_nodes(
                        s,
                        &negated_ifs,
                        0,
                        0,
                        &root_ancestors,
                        &mut work_q,
                    );
                }
                PrintRoot::Node(n, _) => {
                    enqueue_static_closures_in_nodes(
                        std::slice::from_ref(*n),
                        &negated_ifs,
                        0,
                        0,
                        &root_ancestors,
                        &mut work_q,
                    );
                }
                PrintRoot::Leaf(l, _) => {
                    enqueue_static_closures_in_leaf(l, 0, 0, &root_ancestors, &mut work_q);
                }
                PrintRoot::Stmt(s, _) => {
                    enqueue_static_closures_in_stmt(s, 0, 0, &root_ancestors, &mut work_q);
                }
                PrintRoot::Expr(e, _) => {
                    enqueue_static_closures_in_expr(e, 0, 0, &root_ancestors, &mut work_q);
                }
                PrintRoot::ClassMethod { func, .. } => {
                    if let Some((vb, _)) = void_arrow_bodies.get(func) {
                        enqueue_static_closures_in_nodes(
                            vb.as_ref(),
                            &negated_ifs,
                            0,
                            0,
                            &root_ancestors,
                            &mut work_q,
                        );
                    } else if let Some(pre) = inline_pool.get(func) {
                        enqueue_static_closures_in_nodes(
                            &pre.body,
                            &negated_ifs,
                            0,
                            0,
                            &root_ancestors,
                            &mut work_q,
                        );
                    }
                }
            }

            let mut next_instance_id: u32 = 1;
            let mut expanded_closures = 0usize;
            let mut accumulated_snodes = 0usize;
            while let Some(PendingStaticClosure {
                parent_inst,
                expr_addr,
                bfid,
                captures: caps,
                depth,
                ancestors,
            }) = work_q.pop_front()
            {
                let key = (parent_inst, expr_addr);
                if inline_plan_map.contains_key(&key) || ancestors.contains(&bfid) {
                    continue;
                }
                let (Some(pre), Some(&est_snodes)) =
                    (inline_pool.get(&bfid), base_body_snodes.get(&bfid))
                else {
                    continue;
                };
                let extra_hidden = leading_param_captures_count(&caps);
                if depth > MAX_INLINE_CLOSURE_DEPTH
                    || expanded_closures >= MAX_INLINE_CLOSURES
                    || accumulated_snodes.saturating_add(est_snodes) > MAX_INLINE_SNODES
                    || next_instance_id == u32::MAX
                {
                    inline_plan_map.insert(
                        key,
                        StaticInlinePlan::BudgetExceeded {
                            extra_hidden_params: extra_hidden,
                        },
                    );
                    continue;
                }

                if caps.is_empty() {
                    let child_inst = next_instance_id;
                    next_instance_id += 1;
                    expanded_closures += 1;
                    accumulated_snodes = accumulated_snodes.saturating_add(est_snodes);
                    inline_plan_map.insert(
                        key,
                        StaticInlinePlan::Uncaptured {
                            child_instance: child_inst,
                        },
                    );
                    let mut child_anc = ancestors;
                    child_anc.push(bfid);
                    let uncap_slice = void_arrow_bodies
                        .get(&bfid)
                        .map_or(pre.body.as_slice(), |(vb, _)| vb.as_ref());
                    enqueue_static_closures_in_nodes(
                        uncap_slice,
                        &negated_ifs,
                        child_inst,
                        depth + 1,
                        &child_anc,
                        &mut work_q,
                    );
                    continue;
                }

                let base_cur = if capture_anchors {
                    pre.provenance.as_ref().map(|p| p.cursor())
                } else {
                    None
                };
                let (mut substituted, param_override, mut subst_cur) =
                    crate::static_folds::substitute_static_arrow_captures_with_cursor(
                        &pre.body,
                        &pre.rf.params,
                        pre.rf.hidden_params,
                        &caps,
                        base_cur.as_ref(),
                    );
                if matches!(pre.rf.kind, FunctionKind::Arrow)
                    && !crate::static_folds::is_static_async_func_with_reg(
                        self.module,
                        self.index.map(|ix| &ix.static_lambdas),
                        bfid,
                    )
                    && super::static_arkts::is_static_arrow_declared_ret_erased_object(
                        self.module,
                        bfid,
                    )
                    && super::static_arkts::is_static_arrow_body_pure_void(&substituted)
                {
                    if let Some(ref cur) = subst_cur {
                        subst_cur = Some(crate::anchor::rebuild_cursor_for_void_arrow_returns(
                            &substituted,
                            cur,
                        ));
                    }
                    super::static_arkts::rewrite_void_arrow_returns(&mut substituted);
                }
                let actual_snodes = count_snodes_iterative(&substituted);
                if accumulated_snodes.saturating_add(actual_snodes) > MAX_INLINE_SNODES {
                    inline_plan_map.insert(
                        key,
                        StaticInlinePlan::BudgetExceeded {
                            extra_hidden_params: extra_hidden,
                        },
                    );
                    continue;
                }
                let child_inst = next_instance_id;
                next_instance_id += 1;
                expanded_closures += 1;
                accumulated_snodes = accumulated_snodes.saturating_add(actual_snodes);
                let boxed: Box<[SNode]> = substituted.into_boxed_slice();
                collect_negated_ifs_in_nodes(&boxed, &mut negated_ifs);
                let mut child_anc = ancestors;
                child_anc.push(bfid);
                enqueue_static_closures_in_nodes(
                    &boxed,
                    &negated_ifs,
                    child_inst,
                    depth + 1,
                    &child_anc,
                    &mut work_q,
                );
                let slot = subst_arena.len();
                subst_arena.push(SubstClosureEntry {
                    body: boxed,
                    param_override,
                    cursor: subst_cur,
                });
                inline_plan_map.insert(
                    key,
                    StaticInlinePlan::Substituted {
                        child_instance: child_inst,
                        arena_slot: slot,
                    },
                );
            }
        }

        let borrowed_ext_cursor = if self.capturing_anchors()
            && self.anchor_cursors.is_empty()
            && !matches!(root, PrintRoot::ClassMethod { .. })
        {
            if let Some(ext_cur) = self.pending_ext_cursor.take() {
                self.anchor_cursors.push(ext_cur);
                true
            } else {
                false
            }
        } else {
            false
        };

        let mut tasks: Vec<PrintTask<'_>> = Vec::new();
        match root {
            PrintRoot::Nodes(slice, indent) => tasks.push(PrintTask::Nodes { slice, indent }),
            PrintRoot::Node(node, indent) => tasks.push(PrintTask::Node { node, indent }),
            PrintRoot::Leaf(leaf, indent) => tasks.push(PrintTask::Leaf { leaf, indent }),
            PrintRoot::Stmt(stmt, indent) => tasks.push(PrintTask::Stmt { stmt, indent }),
            PrintRoot::Expr(expr, prec) => tasks.push(PrintTask::Expr { expr, prec }),
            PrintRoot::ClassMethod {
                pad,
                indent,
                name,
                func,
                attrs,
            } => tasks.push(PrintTask::EmitClassMethod {
                pad: pad.to_string(),
                indent,
                name: name.to_string(),
                func,
                attrs,
                decorators: Vec::new(),
            }),
        }

        let mut cur_inline_instance: u32 = 0;
        while let Some(task) = tasks.pop() {
            match task {
                PrintTask::Raw(s) => out.push_str(s),
                PrintTask::RawOwned(s) => out.push_str(&s),
                PrintTask::TrimEndSince(start) => {
                    if start <= out.len() {
                        let trimmed = out[start..].trim_end().len();
                        out.truncate(start + trimmed);
                    }
                }
                PrintTask::MarkInlineHeader => {
                    self.pending_inline_header_starts.push(out.len());
                }
                PrintTask::FinishAnchor {
                    local_start,
                    target,
                    precision,
                    trim_whitespace,
                } => {
                    self.record_anchor_in_buf(
                        out,
                        local_start,
                        out.len(),
                        target,
                        precision,
                        trim_whitespace,
                    );
                }
                PrintTask::Nodes { slice, indent } => {
                    if let Some((first, rest)) = slice.split_first() {
                        if !rest.is_empty() {
                            tasks.push(PrintTask::Nodes {
                                slice: rest,
                                indent,
                            });
                        }
                        tasks.push(PrintTask::Node {
                            node: first,
                            indent,
                        });
                    }
                }
                PrintTask::Node { node, indent } => {
                    self.step_print_node(node, indent, &negated_ifs, &mut tasks, out);
                }
                PrintTask::Leaves { slice, indent } => {
                    if let Some((first, rest)) = slice.split_first() {
                        if !rest.is_empty() {
                            tasks.push(PrintTask::Leaves {
                                slice: rest,
                                indent,
                            });
                        }
                        tasks.push(PrintTask::Leaf {
                            leaf: first,
                            indent,
                        });
                    }
                }
                PrintTask::Leaf { leaf, indent } => {
                    self.step_print_leaf(leaf, indent, &mut dec_scope, &mut tasks, out);
                }
                PrintTask::Stmt { stmt, indent } => {
                    self.step_print_stmt(stmt, indent, &mut dec_scope, &mut tasks, out);
                }
                PrintTask::SwitchCases { cases, indent } => {
                    if let Some((case, rest)) = cases.split_first() {
                        if !rest.is_empty() {
                            tasks.push(PrintTask::SwitchCases {
                                cases: rest,
                                indent,
                            });
                        }
                        let pad = "  ".repeat(indent);
                        if case.tests.is_empty() {
                            out.push_str(&format!("{pad}default: {{\n"));
                            tasks.push(PrintTask::RawOwned(format!("{pad}  }}\n")));
                            tasks.push(PrintTask::Nodes {
                                slice: &case.body,
                                indent: indent + 2,
                            });
                        } else {
                            tasks.push(PrintTask::SwitchCaseTests {
                                tests: &case.tests,
                                body: &case.body,
                                indent,
                            });
                        }
                    }
                }
                PrintTask::SwitchCaseTests {
                    tests,
                    body,
                    indent,
                } => {
                    let pad = "  ".repeat(indent);
                    if let Some((first_test, rest_tests)) = tests.split_first() {
                        if rest_tests.is_empty() {
                            tasks.push(PrintTask::RawOwned(format!("{pad}  }}\n")));
                            tasks.push(PrintTask::Nodes {
                                slice: body,
                                indent: indent + 2,
                            });
                            tasks.push(PrintTask::Raw(": {\n"));
                        } else {
                            tasks.push(PrintTask::SwitchCaseTests {
                                tests: rest_tests,
                                body,
                                indent,
                            });
                            tasks.push(PrintTask::Raw(":\n"));
                        }
                        out.push_str(&format!("{pad}case "));
                        tasks.push(PrintTask::Expr {
                            expr: first_test,
                            prec: 0,
                        });
                    }
                }
                PrintTask::ExtraCatches {
                    catches,
                    primary_binding,
                    indent,
                } => {
                    if let Some((extra, rest)) = catches.split_first() {
                        if !rest.is_empty() {
                            tasks.push(PrintTask::ExtraCatches {
                                catches: rest,
                                primary_binding: primary_binding.clone(),
                                indent,
                            });
                        }
                        let pad = "  ".repeat(indent);
                        out.push_str(&format!(
                            "{pad}  /* additional typed-catch handler (no JS surface) — body merged: */\n"
                        ));
                        if let Some(b) = &extra.binding
                            && *b != primary_binding
                        {
                            if self.hoisted.contains(b) {
                                out.push_str(&format!(
                                    "{pad}  {b} = {primary_binding}; /* merged typed-catch binding */\n"
                                ));
                            } else {
                                out.push_str(&format!(
                                    "{pad}  const {b} = {primary_binding}; /* merged typed-catch binding */\n"
                                ));
                            }
                        }
                        tasks.push(PrintTask::Nodes {
                            slice: &extra.body,
                            indent: indent + 1,
                        });
                    }
                }
                PrintTask::StaticCatches {
                    catches,
                    idx,
                    catch_param,
                    indent,
                } => {
                    self.step_print_static_catches(
                        catches,
                        idx,
                        &catch_param,
                        indent,
                        &mut tasks,
                        out,
                    );
                }
                PrintTask::Expr { expr, prec } => {
                    if expr.precedence() < prec {
                        out.push('(');
                        tasks.push(PrintTask::Raw(")"));
                        tasks.push(PrintTask::ExprInner(expr));
                    } else {
                        tasks.push(PrintTask::ExprInner(expr));
                    }
                }
                PrintTask::ExprInner(expr) => {
                    self.step_print_expr_inner(expr, &mut tasks, out);
                }
                PrintTask::ObjEntries { slice, first } => {
                    self.step_print_obj_entries(slice, first, &mut tasks, out);
                }
                PrintTask::ArrElems { slice, first } => {
                    if let Some((el, rest)) = slice.split_first() {
                        if !first {
                            out.push_str(", ");
                        }
                        if !rest.is_empty() {
                            tasks.push(PrintTask::ArrElems {
                                slice: rest,
                                first: false,
                            });
                        }
                        match el {
                            ArrayElem::Item(x) => tasks.push(PrintTask::Expr { expr: x, prec: 0 }),
                            ArrayElem::Spread(x) => {
                                out.push_str("...");
                                tasks.push(PrintTask::Expr { expr: x, prec: 0 });
                            }
                        }
                    }
                }
                PrintTask::TaggedParts { quasis, exprs, idx } => {
                    debug_assert!(Expr::has_valid_tagged_template_shape(quasis, exprs));
                    if let Some(q) = quasis.get(idx) {
                        out.push_str(q);
                        if idx + 1 < quasis.len() {
                            tasks.push(PrintTask::TaggedParts {
                                quasis,
                                exprs,
                                idx: idx + 1,
                            });
                        }
                        if let Some(arg) = exprs.get(idx) {
                            out.push_str("${");
                            tasks.push(PrintTask::Raw("}"));
                            tasks.push(PrintTask::Expr { expr: arg, prec: 0 });
                        }
                    }
                }
                PrintTask::CallArgs {
                    args,
                    idx,
                    leading_comma,
                } => {
                    if let Some(arg) = args.get(idx) {
                        if leading_comma || idx > 0 {
                            out.push_str(", ");
                        }
                        if idx + 1 < args.len() {
                            tasks.push(PrintTask::CallArgs {
                                args,
                                idx: idx + 1,
                                leading_comma,
                            });
                        }
                        if let Expr::ArraySpread { dst, src, .. } = arg
                            && matches!(dst.as_ref(), Expr::SuperMarker)
                        {
                            out.push_str("...");
                            tasks.push(PrintTask::Expr { expr: src, prec: 2 });
                        } else {
                            tasks.push(PrintTask::Expr { expr: arg, prec: 0 });
                        }
                    }
                }
                PrintTask::OptionalSteps { steps, idx } => {
                    if let Some(st) = steps.get(idx) {
                        if idx + 1 < steps.len() {
                            tasks.push(PrintTask::OptionalSteps {
                                steps,
                                idx: idx + 1,
                            });
                        }
                        match st {
                            crate::expr::OptionalStep::PropName {
                                optional,
                                name,
                                dot_legal,
                            } => {
                                if *dot_legal {
                                    let pfx = if *optional { "?." } else { "." };
                                    out.push_str(&format!("{pfx}{name}"));
                                } else {
                                    let pfx = if *optional { "?.[" } else { "[" };
                                    out.push_str(&format!(
                                        "{pfx}{}]",
                                        render_pool_string(self.module, name)
                                    ));
                                }
                            }
                            crate::expr::OptionalStep::PropDyn { optional, key } => {
                                out.push_str(if *optional { "?.[" } else { "[" });
                                tasks.push(PrintTask::Raw("]"));
                                tasks.push(PrintTask::Expr { expr: key, prec: 0 });
                            }
                            crate::expr::OptionalStep::Call { optional, args } => {
                                out.push_str(if *optional { "?.(" } else { "(" });
                                tasks.push(PrintTask::Raw(")"));
                                tasks.push(PrintTask::CallArgs {
                                    args,
                                    idx: 0,
                                    leading_comma: false,
                                });
                            }
                        }
                    }
                }
                PrintTask::EnterInlineFunc {
                    func,
                    indent,
                    closure_key,
                    has_static_captures,
                    style,
                } => {
                    let is_active_cycle = self.emitting_funcs.contains(&func);
                    let plan_opt = if is_active_cycle {
                        None
                    } else {
                        closure_key
                            .and_then(|addr| inline_plan_map.get(&(cur_inline_instance, addr)))
                            .copied()
                    };
                    let (
                        prev_inline_instance,
                        subst_body,
                        subst_params,
                        subst_cursor,
                        budget_exceeded_fallback,
                        extra_hidden_params,
                    ) = match plan_opt {
                        Some(StaticInlinePlan::Uncaptured { child_instance }) => {
                            let prev = if inline_pool.contains_key(&func) {
                                std::mem::replace(&mut cur_inline_instance, child_instance)
                            } else {
                                cur_inline_instance
                            };
                            let void_entry = void_arrow_bodies.get(&func);
                            (
                                prev,
                                void_entry.map(|(b, _)| &**b),
                                None,
                                void_entry.and_then(|(_, c)| c.clone()),
                                false,
                                0,
                            )
                        }
                        Some(StaticInlinePlan::Substituted {
                            child_instance,
                            arena_slot,
                        }) => {
                            let prev = if inline_pool.contains_key(&func) {
                                std::mem::replace(&mut cur_inline_instance, child_instance)
                            } else {
                                cur_inline_instance
                            };
                            let e = &subst_arena[arena_slot];
                            (
                                prev,
                                Some(&*e.body),
                                e.param_override.as_deref(),
                                e.cursor.clone(),
                                false,
                                0,
                            )
                        }
                        Some(StaticInlinePlan::BudgetExceeded {
                            extra_hidden_params,
                        }) => (
                            cur_inline_instance,
                            Some(budget_fallback_body.as_slice()),
                            None,
                            None,
                            true,
                            extra_hidden_params,
                        ),
                        None if !is_active_cycle && has_static_captures => (
                            cur_inline_instance,
                            Some(budget_fallback_body.as_slice()),
                            None,
                            None,
                            true,
                            0,
                        ),
                        None => {
                            let void_entry = void_arrow_bodies.get(&func);
                            (
                                cur_inline_instance,
                                void_entry.map(|(b, _)| &**b),
                                None,
                                void_entry.and_then(|(_, c)| c.clone()),
                                false,
                                0,
                            )
                        }
                    };
                    self.step_enter_inline_func(
                        func,
                        indent,
                        style,
                        &inline_pool,
                        subst_body,
                        subst_params,
                        subst_cursor,
                        budget_exceeded_fallback,
                        extra_hidden_params,
                        prev_inline_instance,
                        inline_decorators.get(&func),
                        &mut dec_scope,
                        &mut tasks,
                        out,
                    );
                }
                PrintTask::ExitInlineFunc {
                    func,
                    prev_kind,
                    prev_hoisted,
                    prev_dec_scope,
                    closing,
                    pop_cursor,
                    prev_inline_instance,
                } => {
                    self.emitting_funcs.remove(&func);
                    self.sendable_directive_ctors.remove(&func);
                    self.current_kind = prev_kind;
                    self.hoisted = prev_hoisted;
                    dec_scope = prev_dec_scope;
                    cur_inline_instance = prev_inline_instance;
                    if pop_cursor {
                        self.anchor_cursors.pop();
                    }
                    out.push_str(&closing);
                }
                PrintTask::StartClassBody {
                    pad,
                    indent,
                    ctor,
                    member_buffer,
                    members,
                    sendable,
                    has_heritage,
                    decorators,
                } => {
                    self.step_start_class_body(
                        pad,
                        indent,
                        ctor,
                        member_buffer,
                        members,
                        sendable,
                        has_heritage,
                        decorators,
                        all_class_tails.get(&ctor).map(Vec::as_slice),
                        &inline_pool,
                        &mut tasks,
                        out,
                    );
                }
                PrintTask::ClassTailItems { pad, indent, items } => {
                    if let Some((first_item, rest_items)) = items.split_first() {
                        if !rest_items.is_empty() {
                            tasks.push(PrintTask::ClassTailItems {
                                pad: pad.clone(),
                                indent,
                                items: rest_items,
                            });
                        }
                        self.step_emit_class_tail_item(
                            &pad,
                            indent,
                            first_item,
                            &inline_pool,
                            &static_block_bodies,
                            &inline_decorators,
                            &mut dec_scope,
                            &mut tasks,
                            out,
                        );
                    }
                }
                PrintTask::ClassMethods {
                    pad,
                    indent,
                    mut methods,
                    skipped,
                } => {
                    if let Some((mname, f, attrs, decorators)) = methods.next() {
                        tasks.push(PrintTask::ClassMethods {
                            pad: pad.clone(),
                            indent,
                            methods,
                            skipped,
                        });
                        tasks.push(PrintTask::EmitClassMethod {
                            pad,
                            indent,
                            name: mname,
                            func: f,
                            attrs,
                            decorators,
                        });
                    } else if skipped > 0 {
                        out.push_str(&format!(
                            "{pad}  /* {skipped} member-buffer metadata entries skipped (name/method pairs consumed; numeric payloads are runtime metadata) */\n"
                        ));
                    }
                }
                PrintTask::EmitClassMethod {
                    pad,
                    indent,
                    name,
                    func,
                    attrs,
                    decorators,
                } => {
                    self.step_emit_class_method(
                        &pad,
                        indent,
                        &name,
                        func,
                        attrs,
                        &decorators,
                        &inline_pool,
                        &mut tasks,
                        out,
                    );
                }
                PrintTask::CloseClass { pad } => {
                    self.class_depth -= 1;
                    out.push_str(&format!("{pad}}}\n"));
                }
            }
        }
        if borrowed_ext_cursor {
            self.pending_ext_cursor = self.anchor_cursors.pop();
        }
        self.active_ts_decorators = top_decorators;
    }

    /// Emit a slice of structured [`SNode`]s at `indent` (2 spaces per level)
    /// into `out`.
    pub fn emit_nodes(&mut self, nodes: &[SNode], indent: usize, out: &mut String) {
        self.run_print_tasks(PrintRoot::Nodes(nodes, indent), out);
    }

    /// Emit one structured [`SNode`] at `indent` (2 spaces per level) into `out`.
    pub fn emit_node(&mut self, node: &SNode, indent: usize, out: &mut String) {
        self.run_print_tasks(PrintRoot::Node(node, indent), out);
    }

    /// Emit one structured [`Leaf`] statement at `indent` (2 spaces per level)
    /// into `out`.
    pub fn emit_leaf(&mut self, leaf: &Leaf, indent: usize, out: &mut String) {
        self.run_print_tasks(PrintRoot::Leaf(leaf, indent), out);
    }

    /// Emit one Stage-A [`Stmt`] at `indent` (2 spaces per level) into `out`.
    pub fn emit_stmt(&mut self, stmt: &Stmt, indent: usize, out: &mut String) {
        self.run_print_tasks(PrintRoot::Stmt(stmt, indent), out);
    }

    /// Format `expr` at precedence-0 expression context into an owned [`String`].
    pub fn estr(&mut self, expr: &Expr) -> String {
        let mut s = String::new();
        self.anchor_capture_paused += 1;
        self.expr(expr, 0, &mut s);
        self.anchor_capture_paused -= 1;
        s
    }

    fn step_print_node<'b>(
        &mut self,
        n: &'b SNode,
        indent: usize,
        negated_ifs: &'b std::collections::HashMap<*const SNode, Expr>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        let pad = "  ".repeat(indent);
        match n {
            SNode::Stmts(leaves) => {
                tasks.push(PrintTask::Leaves {
                    slice: leaves,
                    indent,
                });
            }
            SNode::Block(body) => {
                out.push_str(&format!("{pad}{{\n"));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                let negated = then.is_empty() && !otherwise.is_empty();
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_cond_branch(negated).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let (cond_ref, then_arm, else_arm) = if negated {
                    let neg = negated_ifs.get(&std::ptr::from_ref(n)).unwrap_or(cond);
                    (expr::peel_truthiness(neg), otherwise, then)
                } else {
                    (expr::peel_truthiness(cond), then, otherwise)
                };
                out.push_str(&format!("{pad}if ("));
                if else_arm.is_empty() {
                    tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: then_arm,
                        indent: indent + 1,
                    });
                    tasks.push(PrintTask::Raw(") {\n"));
                    tasks.push(PrintTask::Expr {
                        expr: cond_ref,
                        prec: 0,
                    });
                } else {
                    tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: else_arm,
                        indent: indent + 1,
                    });
                    tasks.push(PrintTask::RawOwned(format!("{pad}}} else {{\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: then_arm,
                        indent: indent + 1,
                    });
                    tasks.push(PrintTask::Raw(") {\n"));
                    tasks.push(PrintTask::Expr {
                        expr: cond_ref,
                        prec: 0,
                    });
                }
            }
            SNode::While { label, cond, body } => {
                if cond.is_some()
                    && self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_cond_branch(true).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let lbl = label.as_ref().map(|l| format!("{l}: ")).unwrap_or_default();
                out.push_str(&format!("{pad}{lbl}while ("));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
                tasks.push(PrintTask::Raw(") {\n"));
                match cond {
                    Some(c) => tasks.push(PrintTask::Expr {
                        expr: expr::peel_truthiness(c),
                        prec: 0,
                    }),
                    None => tasks.push(PrintTask::Raw("true")),
                }
            }
            SNode::DoWhile { label, body, cond } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_cond_branch(true).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let lbl = label.as_ref().map(|l| format!("{l}: ")).unwrap_or_default();
                out.push_str(&format!("{pad}{lbl}do {{\n"));
                tasks.push(PrintTask::Raw(");\n"));
                tasks.push(PrintTask::Expr {
                    expr: expr::peel_truthiness(cond),
                    prec: 0,
                });
                tasks.push(PrintTask::RawOwned(format!("{pad}}} while (")));
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
            }
            SNode::Break { label } => {
                let l = label.as_ref().map(|l| format!(" {l}")).unwrap_or_default();
                out.push_str(&format!("{pad}break{l};\n"));
            }
            SNode::Continue { label } => {
                let l = label.as_ref().map(|l| format!(" {l}")).unwrap_or_default();
                out.push_str(&format!("{pad}continue{l};\n"));
            }
            SNode::Labeled { label, body } => {
                if self.current_dialect == erek_ir::Dialect::StaticArkTS {
                    out.push_str(&format!("{pad}{label}: do {{\n"));
                    tasks.push(PrintTask::RawOwned(format!("{pad}}} while (false);\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: body,
                        indent: indent + 1,
                    });
                } else {
                    out.push_str(&format!("{pad}{label}: {{\n"));
                    tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: body,
                        indent: indent + 1,
                    });
                }
            }
            SNode::Try {
                body,
                catches,
                note,
                finally,
            } => {
                if let Some(note) = note {
                    out.push_str(&format!("{pad}/* {note} */\n"));
                }
                out.push_str(&format!("{pad}try {{\n"));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                if let Some(fbody) = finally {
                    tasks.push(PrintTask::Nodes {
                        slice: fbody,
                        indent: indent + 1,
                    });
                    tasks.push(PrintTask::RawOwned(format!("{pad}}} finally {{\n")));
                }
                if self.current_dialect == erek_ir::Dialect::StaticArkTS && !catches.is_empty() {
                    let b0 = catches[0]
                        .binding
                        .clone()
                        .unwrap_or_else(|| "e".to_string());
                    let catch_param = if self.hoisted.contains(&b0) {
                        format!("{b0}$catch")
                    } else {
                        b0
                    };
                    tasks.push(PrintTask::StaticCatches {
                        catches,
                        idx: 0,
                        catch_param,
                        indent,
                    });
                } else {
                    match catches.split_first() {
                        Some((first, rest)) => {
                            let binding = first.binding.clone().unwrap_or_else(|| "e".to_string());
                            let catch_param = if self.hoisted.contains(&binding) {
                                format!("{binding}$catch")
                            } else {
                                binding.clone()
                            };
                            if !rest.is_empty() {
                                tasks.push(PrintTask::ExtraCatches {
                                    catches: rest,
                                    primary_binding: catch_param.clone(),
                                    indent,
                                });
                            }
                            tasks.push(PrintTask::Nodes {
                                slice: &first.body,
                                indent: indent + 1,
                            });
                            if self.hoisted.contains(&binding) {
                                tasks.push(PrintTask::RawOwned(format!(
                                    "{pad}}} catch ({catch_param}) {{\n{pad}  {binding} = {catch_param};\n"
                                )));
                            } else {
                                tasks.push(PrintTask::RawOwned(format!(
                                    "{pad}}} catch ({binding}) {{\n"
                                )));
                            }
                        }
                        None => {
                            if finally.is_none() {
                                tasks.push(PrintTask::RawOwned(format!(
                                    "{pad}}} catch (e) {{\n{pad}  /* handler body unavailable */\n"
                                )));
                            }
                        }
                    }
                }
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
            }
            SNode::ForOf {
                is_await,
                binding,
                iter,
                body,
            } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_for_of().map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let kw = if *is_await { "for await" } else { "for" };
                out.push_str(&format!("{pad}{kw} (const {binding} of "));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
                tasks.push(PrintTask::Raw(") {\n"));
                tasks.push(PrintTask::Expr {
                    expr: iter,
                    prec: 0,
                });
            }
            SNode::ForIn { binding, obj, body } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_for_in().map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                out.push_str(&format!("{pad}for (const {binding} in "));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                tasks.push(PrintTask::Nodes {
                    slice: body,
                    indent: indent + 1,
                });
                tasks.push(PrintTask::Raw(") {\n"));
                tasks.push(PrintTask::Expr { expr: obj, prec: 0 });
            }
            SNode::Switch { disc, cases } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_switch().map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                out.push_str(&format!("{pad}switch ("));
                tasks.push(PrintTask::RawOwned(format!("{pad}}}\n")));
                if !cases.is_empty() {
                    tasks.push(PrintTask::SwitchCases { cases, indent });
                }
                tasks.push(PrintTask::Raw(") {\n"));
                tasks.push(PrintTask::Expr {
                    expr: disc,
                    prec: 0,
                });
            }
            SNode::Honest(text) => {
                out.push_str(&format!("{pad}/* {text} */\n"));
            }
        }
    }

    fn step_print_static_catches<'b>(
        &self,
        catches: &'b [crate::structure::CatchClause],
        idx: usize,
        catch_param: &str,
        indent: usize,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        let Some(clause) = catches.get(idx) else {
            return;
        };
        let pad = "  ".repeat(indent);
        if idx == 0 {
            out.push_str(&format!("{pad}}} catch ({catch_param}) {{\n"));
        }

        let binding = clause.binding.clone().unwrap_or_else(|| "e".to_string());
        let is_last = idx + 1 == catches.len();
        let type_names = static_catch_type_names(
            self.module,
            self.static_names.as_deref(),
            self.index.map(|ix| &ix.static_lambdas),
            clause,
            is_last,
        );

        let emit_binding_alias = |body_indent: usize, out: &mut String| {
            let bpad = "  ".repeat(body_indent);
            if self.hoisted.contains(&binding) {
                out.push_str(&format!("{bpad}{binding} = {catch_param};\n"));
            } else if binding != catch_param && nodes_mention_ident_name(&clause.body, &binding) {
                out.push_str(&format!("{bpad}const {binding} = {catch_param};\n"));
            }
        };

        if catches.len() == 1 {
            match type_names {
                Some(tnames)
                    if !static_catch_body_has_instanceof_guard(&clause.body, &binding, &tnames) =>
                {
                    let cond = tnames
                        .iter()
                        .map(|t| format!("{catch_param} instanceof {t}"))
                        .collect::<Vec<_>>()
                        .join(" || ");
                    out.push_str(&format!("{pad}  if ({cond}) {{\n"));
                    emit_binding_alias(indent + 2, out);
                    tasks.push(PrintTask::RawOwned(format!(
                        "{pad}  }} else {{\n{pad}    throw {catch_param};\n{pad}  }}\n"
                    )));
                    tasks.push(PrintTask::Nodes {
                        slice: &clause.body,
                        indent: indent + 2,
                    });
                }
                _ => {
                    emit_binding_alias(indent + 1, out);
                    tasks.push(PrintTask::Nodes {
                        slice: &clause.body,
                        indent: indent + 1,
                    });
                }
            }
            return;
        }

        match type_names {
            Some(tnames) => {
                let cond = tnames
                    .iter()
                    .map(|t| format!("{catch_param} instanceof {t}"))
                    .collect::<Vec<_>>()
                    .join(" || ");
                if idx == 0 {
                    out.push_str(&format!("{pad}  if ({cond}) {{\n"));
                } else {
                    out.push_str(&format!(" else if ({cond}) {{\n"));
                }
                emit_binding_alias(indent + 2, out);
                if !is_last {
                    tasks.push(PrintTask::StaticCatches {
                        catches,
                        idx: idx + 1,
                        catch_param: catch_param.to_string(),
                        indent,
                    });
                    tasks.push(PrintTask::RawOwned(format!("{pad}  }}")));
                } else {
                    tasks.push(PrintTask::RawOwned(format!(
                        "{pad}  }} else {{\n{pad}    throw {catch_param};\n{pad}  }}\n"
                    )));
                }
                tasks.push(PrintTask::Nodes {
                    slice: &clause.body,
                    indent: indent + 2,
                });
            }
            None => {
                if idx == 0 {
                    emit_binding_alias(indent + 1, out);
                    tasks.push(PrintTask::Nodes {
                        slice: &clause.body,
                        indent: indent + 1,
                    });
                } else {
                    out.push_str(" else {\n");
                    emit_binding_alias(indent + 2, out);
                    tasks.push(PrintTask::RawOwned(format!("{pad}  }}\n")));
                    tasks.push(PrintTask::Nodes {
                        slice: &clause.body,
                        indent: indent + 2,
                    });
                }
            }
        }
    }

    fn step_print_leaf<'b>(
        &mut self,
        l: &'b Leaf,
        indent: usize,
        dec_scope: &mut TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        match l {
            Leaf::Raw(s) => tasks.push(PrintTask::Stmt { stmt: s, indent }),
            Leaf::Destructure { obj, keys, rest } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_rest_destructure().map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let pad = "  ".repeat(indent);
                let mut parts: Vec<String> = keys
                    .iter()
                    .map(|(k, t)| {
                        if k == t && is_legal_ident(k) {
                            k.clone()
                        } else if crate::legalize::is_ident_name(k) {
                            format!("{k}: {t}")
                        } else {
                            format!("{}: {t}", render_pool_string(self.module, k))
                        }
                    })
                    .collect();
                parts.push(format!("...{rest}"));
                out.push_str(&format!("{pad}const {{{}}} = ", parts.join(", ")));
                tasks.push(PrintTask::Raw(";\n"));
                tasks.push(PrintTask::Expr { expr: obj, prec: 0 });
            }
            Leaf::ObjDestructure { mutable, keys, obj } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_obj_destructure(obj).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let pad = "  ".repeat(indent);
                let kw = if *mutable { "let" } else { "const" };
                let parts: Vec<String> = keys
                    .iter()
                    .map(|(k, t)| {
                        if k == t && is_legal_ident(k) {
                            k.clone()
                        } else if crate::legalize::is_ident_name(k) {
                            format!("{k}: {t}")
                        } else {
                            format!("{}: {t}", render_pool_string(self.module, k))
                        }
                    })
                    .collect();
                out.push_str(&format!("{pad}{kw} {{ {} }} = ", parts.join(", ")));
                tasks.push(PrintTask::Raw(";\n"));
                tasks.push(PrintTask::Expr { expr: obj, prec: 0 });
            }
            Leaf::Decl {
                name,
                mutable,
                value,
            } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_folded_decl(name).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let pad = "  ".repeat(indent);
                if self.opts.ts
                    && !self.opts.has_sugar_extension()
                    && let Some(Expr::Class {
                        ctor,
                        heritage,
                        member_buffer,
                        members,
                        sendable,
                        ..
                    }) = value
                    && let Some(cls_decs) = dec_scope.take(name)
                {
                    if self.emitting_funcs.len() == 1 && self.module_predecls.contains(name) {
                        self.step_start_assigned_decorated_class(
                            &pad,
                            indent,
                            name,
                            *ctor,
                            heritage.as_deref(),
                            *member_buffer,
                            members,
                            *sendable,
                            cls_decs,
                            dec_scope,
                            tasks,
                            out,
                        );
                    } else {
                        self.step_start_class(
                            &pad,
                            indent,
                            name,
                            false,
                            *ctor,
                            heritage.as_deref(),
                            *member_buffer,
                            members,
                            *sendable,
                            Some(cls_decs),
                            tasks,
                            out,
                        );
                    }
                    return;
                }
                let kw = if *mutable { "let" } else { "const" };
                match value {
                    Some(v) => {
                        out.push_str(&format!("{pad}{kw} {name} = "));
                        tasks.push(PrintTask::Raw(";\n"));
                        if self.is_es2abc_anon_fn_or_class(v) {
                            out.push_str("(0, ");
                            tasks.push(PrintTask::Raw(")"));
                        }
                        tasks.push(PrintTask::Expr { expr: v, prec: 0 });
                    }
                    None => out.push_str(&format!("{pad}{kw} {name};\n")),
                }
            }
            Leaf::Assign { target, value } => {
                if self.capturing_anchors()
                    && let Some((func, orig)) = self
                        .anchor_cursors
                        .last_mut()
                        .and_then(|c| c.pop_folded_assign(target).map(|o| (c.func, o)))
                {
                    tasks.push(PrintTask::FinishAnchor {
                        local_start: out.len(),
                        target: crate::anchor::AnchorTarget::Instruction {
                            func,
                            inst: orig.inst,
                        },
                        precision: orig.precision,
                        trim_whitespace: true,
                    });
                }
                let pad = "  ".repeat(indent);
                if self.opts.ts
                    && !self.opts.has_sugar_extension()
                    && let Expr::Class {
                        ctor,
                        heritage,
                        member_buffer,
                        members,
                        sendable,
                        ..
                    } = value
                    && let Some(cls_decs) = dec_scope.take(target)
                {
                    self.step_start_assigned_decorated_class(
                        &pad,
                        indent,
                        target,
                        *ctor,
                        heritage.as_deref(),
                        *member_buffer,
                        members,
                        *sendable,
                        cls_decs,
                        dec_scope,
                        tasks,
                        out,
                    );
                    return;
                }
                out.push_str(&format!("{pad}{target} = "));
                tasks.push(PrintTask::Raw(";\n"));
                if self.is_es2abc_anon_fn_or_class(value) {
                    out.push_str("(0, ");
                    tasks.push(PrintTask::Raw(")"));
                }
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "decorated class store emission threads pad, indent, target binding, class fields, decorators, scope, tasks, and output"
    )]
    fn step_start_assigned_decorated_class<'b>(
        &mut self,
        pad: &str,
        indent: usize,
        assign_target: &str,
        ctor: FuncId,
        heritage: Option<&'b Expr>,
        member_buffer: erek_ir::ConstId,
        members: &'b [crate::expr::ClassMember],
        sendable: bool,
        cls_decs: &'b crate::decorators::ClassDecorators,
        dec_scope: &mut TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        let local_name =
            dec_scope.mint_local_class_name(assign_target, &self.hoisted, &self.module_predecls);
        tasks.push(PrintTask::RawOwned(format!(
            "{pad}{assign_target} = {local_name};\n"
        )));
        self.step_start_class(
            pad,
            indent,
            &local_name,
            false,
            ctor,
            heritage,
            member_buffer,
            members,
            sendable,
            Some(cls_decs),
            tasks,
            out,
        );
    }

    #[allow(
        clippy::too_many_lines,
        reason = "statement emitter dispatches across all Stage-A Stmt variants"
    )]
    fn step_print_stmt<'b>(
        &mut self,
        s: &'b Stmt,
        indent: usize,
        dec_scope: &mut TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        self.current_stmt_indent = indent;
        let pad = "  ".repeat(indent);
        if let Stmt::Declare { value_id, .. } = s
            && self.opts.line_anchors
            && let Some(anchor) = self.line_anchor(*value_id)
        {
            out.push_str(&format!("{pad}{anchor}\n"));
        }
        if self.capturing_anchors()
            && let Some((func, orig)) = self
                .anchor_cursors
                .last_mut()
                .and_then(|c| c.resolve_stmt(s).map(|o| (c.func, o)))
        {
            tasks.push(PrintTask::FinishAnchor {
                local_start: out.len(),
                target: crate::anchor::AnchorTarget::Instruction {
                    func,
                    inst: orig.inst,
                },
                precision: orig.precision,
                trim_whitespace: true,
            });
        }
        match s {
            Stmt::Declare {
                name,
                mutable,
                value,
                ..
            } => {
                let kw = if *mutable { "let" } else { "const" };
                let hoisted = self.hoisted.contains(name);
                if let Expr::Class {
                    ctor,
                    name: cls_name,
                    heritage,
                    member_buffer,
                    members,
                    sendable,
                } = value
                {
                    let cls_decs = if self.opts.ts && !self.opts.has_sugar_extension() {
                        dec_scope.take(name)
                    } else {
                        None
                    };
                    let has_sugar = !*sendable
                        && self.opts.has_sugar_extension()
                        && self.sugar_components.contains_key(&(*ctor, name.clone()));
                    let same_display = !cls_name.is_empty() && &sanitize(cls_name) == name;
                    if cls_decs.is_some() || has_sugar || same_display {
                        if hoisted && let Some(decs) = cls_decs {
                            self.step_start_assigned_decorated_class(
                                &pad,
                                indent,
                                name,
                                *ctor,
                                heritage.as_deref(),
                                *member_buffer,
                                members,
                                *sendable,
                                decs,
                                dec_scope,
                                tasks,
                                out,
                            );
                        } else {
                            self.step_start_class(
                                &pad,
                                indent,
                                name,
                                false,
                                *ctor,
                                heritage.as_deref(),
                                *member_buffer,
                                members,
                                *sendable,
                                cls_decs,
                                tasks,
                                out,
                            );
                        }
                        return;
                    }
                }
                if hoisted {
                    out.push_str(&format!("{pad}{name} = "));
                } else {
                    out.push_str(&format!("{pad}{kw} {name} = "));
                }
                tasks.push(PrintTask::Raw(";\n"));
                if self.is_es2abc_anon_fn_or_class(value) {
                    out.push_str("(0, ");
                    tasks.push(PrintTask::Raw(")"));
                }
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
            Stmt::PhiDecl { name, value_id } => {
                if self.current_dialect == erek_ir::Dialect::StaticArkTS {
                    if self.hoisted.contains(name) {
                        return;
                    }
                    let ty_annot = self
                        .module
                        .value(*value_id)
                        .map(|v| self.format_static_ty(&v.ty))
                        .filter(|s| s != "void");
                    if let Some(ty_s) = ty_annot {
                        out.push_str(&format!("{pad}let {name}: {ty_s}; /* phi */\n"));
                    } else {
                        out.push_str(&format!("{pad}let {name}; /* phi */\n"));
                    }
                } else {
                    out.push_str(&format!("{pad}var {name}; /* phi */\n"));
                }
            }
            Stmt::PhiAssign { target, value, .. } => {
                out.push_str(&format!("{pad}{target} = "));
                tasks.push(PrintTask::Raw(";\n"));
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
            Stmt::Expr(expr) => {
                if (self.opts.ts || self.opts.has_sugar_extension())
                    && let Some(fid) = crate::ts_enum::match_enum_marker_stmt(s)
                    && let Some(decl) = self.ts_enums.get(&fid)
                    && emit_ts_enum_decl(self.module, decl, &pad, out)
                {
                    return;
                }
                let wrap = expr::expr_needs_stmt_parens(expr);
                out.push_str(&pad);
                if wrap {
                    out.push('(');
                    tasks.push(PrintTask::Raw(");\n"));
                } else {
                    tasks.push(PrintTask::Raw(";\n"));
                }
                tasks.push(PrintTask::Expr { expr, prec: 0 });
            }
            Stmt::StoreProp {
                object,
                name,
                dot_legal,
                value,
                own,
            } => {
                if *own
                    && self.current_dialect != erek_ir::Dialect::StaticArkTS
                    && !self.opts.has_sugar_extension()
                {
                    if name == "length" {
                        out.push_str(&format!(
                            "{pad}((_o, _v) => Array.isArray(_o) ? (_o.length = _v) : Object.defineProperty(_o, \"length\", {{ value: _v, writable: true, enumerable: true, configurable: true }}))("
                        ));
                        tasks.push(PrintTask::Raw("); /*own*/\n"));
                        tasks.push(PrintTask::Expr {
                            expr: value,
                            prec: 0,
                        });
                        tasks.push(PrintTask::Raw(", "));
                        tasks.push(PrintTask::Expr {
                            expr: object,
                            prec: 0,
                        });
                    } else {
                        let enum_lit = if is_class_prototype_receiver(self.module, object) {
                            "false"
                        } else {
                            "true"
                        };
                        let key_lit = render_pool_string(self.module, name);
                        out.push_str(&format!("{pad}Object.defineProperty("));
                        tasks.push(PrintTask::RawOwned(format!(
                            ", writable: true, enumerable: {enum_lit}, configurable: true }}); /*own*/\n"
                        )));
                        tasks.push(PrintTask::Expr {
                            expr: value,
                            prec: 0,
                        });
                        tasks.push(PrintTask::RawOwned(format!(", {key_lit}, {{ value: ")));
                        tasks.push(PrintTask::Expr {
                            expr: object,
                            prec: 0,
                        });
                    }
                } else {
                    let member = if *dot_legal {
                        format!(".{name}")
                    } else {
                        format!("[{}]", render_pool_string(self.module, name))
                    };
                    let tag = if *own { " /*own*/" } else { "" };
                    out.push_str(&pad);
                    tasks.push(PrintTask::RawOwned(format!(";{tag}\n")));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                    tasks.push(PrintTask::RawOwned(format!("{member} = ")));
                    tasks.push(PrintTask::Expr {
                        expr: object,
                        prec: 19,
                    });
                }
            }
            Stmt::StoreIndex {
                object,
                index,
                value,
                own,
            }
            | Stmt::StoreDyn {
                object,
                key: index,
                value,
                own,
            } => {
                if *own
                    && self.current_dialect != erek_ir::Dialect::StaticArkTS
                    && !self.opts.has_sugar_extension()
                {
                    if matches!(index, Expr::Lit(Lit::String(s)) if s == "length") {
                        out.push_str(&format!(
                            "{pad}((_o, _v) => Array.isArray(_o) ? (_o.length = _v) : Object.defineProperty(_o, \"length\", {{ value: _v, writable: true, enumerable: true, configurable: true }}))("
                        ));
                        tasks.push(PrintTask::Raw("); /*own*/\n"));
                        tasks.push(PrintTask::Expr {
                            expr: value,
                            prec: 0,
                        });
                        tasks.push(PrintTask::Raw(", "));
                        tasks.push(PrintTask::Expr {
                            expr: object,
                            prec: 0,
                        });
                    } else {
                        let enum_lit = if is_class_prototype_receiver(self.module, object) {
                            "false"
                        } else {
                            "true"
                        };
                        out.push_str(&format!("{pad}Object.defineProperty("));
                        tasks.push(PrintTask::RawOwned(format!(
                            ", writable: true, enumerable: {enum_lit}, configurable: true }}); /*own*/\n"
                        )));
                        tasks.push(PrintTask::Expr {
                            expr: value,
                            prec: 0,
                        });
                        tasks.push(PrintTask::Raw(", { value: "));
                        tasks.push(PrintTask::Expr {
                            expr: index,
                            prec: 0,
                        });
                        tasks.push(PrintTask::Raw(", "));
                        tasks.push(PrintTask::Expr {
                            expr: object,
                            prec: 0,
                        });
                    }
                } else {
                    let tag = if *own { " /*own*/" } else { "" };
                    out.push_str(&pad);
                    tasks.push(PrintTask::RawOwned(format!(";{tag}\n")));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                    tasks.push(PrintTask::Raw("] = "));
                    tasks.push(PrintTask::Expr {
                        expr: index,
                        prec: 0,
                    });
                    tasks.push(PrintTask::Raw("["));
                    tasks.push(PrintTask::Expr {
                        expr: object,
                        prec: 19,
                    });
                }
            }
            Stmt::DefineMethod {
                object,
                name,
                func,
                length,
            } => {
                let member = if is_legal_ident(name) {
                    format!(".{name}")
                } else {
                    format!("[{}]", render_pool_string(self.module, name))
                };
                out.push_str(&pad);
                tasks.push(PrintTask::RawOwned(format!(
                    "; /*method (length={length})*/\n"
                )));
                tasks.push(PrintTask::Expr {
                    expr: func,
                    prec: 0,
                });
                tasks.push(PrintTask::RawOwned(format!("{member} = ")));
                tasks.push(PrintTask::Expr {
                    expr: object,
                    prec: 19,
                });
            }
            Stmt::StorePrivate {
                object,
                name,
                value,
                define,
            } => {
                out.push_str(&pad);
                if self.class_depth > 0 {
                    let tag = if *define { " /*define*/" } else { "" };
                    let pname = expr::format_private_ident(name);
                    tasks.push(PrintTask::RawOwned(format!(";{tag}\n")));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                    tasks.push(PrintTask::RawOwned(format!(".#{pname} = ")));
                    tasks.push(PrintTask::Expr {
                        expr: object,
                        prec: 19,
                    });
                } else {
                    *self
                        .stats
                        .fallback_comments
                        .entry("StorePrivate(out-of-class)")
                        .or_insert(0) += 1;
                    self.current_fn_has_fallback = true;
                    tasks.push(PrintTask::RawOwned(format!(
                        "; /*private #{name} — out-of-class instance initializer (class-field fold pending)*/\n"
                    )));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                    tasks.push(PrintTask::RawOwned(format!(
                        "[{}] = ",
                        render_pool_string(self.module, name)
                    )));
                    tasks.push(PrintTask::Expr {
                        expr: object,
                        prec: 19,
                    });
                }
            }
            Stmt::StoreSuper { name, key, value } => match (name, key) {
                (Some(n), None) => {
                    out.push_str(&format!("{pad}super.{n} = "));
                    tasks.push(PrintTask::Raw(";\n"));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                }
                (None, Some(k)) => {
                    out.push_str(&format!("{pad}super["));
                    tasks.push(PrintTask::Raw(";\n"));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                    tasks.push(PrintTask::Raw("] = "));
                    tasks.push(PrintTask::Expr { expr: k, prec: 0 });
                }
                _ => {
                    out.push_str(&format!("{pad}super[?] = "));
                    tasks.push(PrintTask::Raw(";\n"));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                }
            },
            Stmt::LexStore { name, value, .. } => {
                let clean = sanitize(name);
                if self.opts.ts
                    && !self.opts.has_sugar_extension()
                    && is_legal_ident(&clean)
                    && let Expr::Class {
                        ctor,
                        heritage,
                        member_buffer,
                        members,
                        sendable,
                        ..
                    } = value
                    && let Some(cls_decs) = dec_scope.take(&clean)
                {
                    self.step_start_assigned_decorated_class(
                        &pad,
                        indent,
                        &clean,
                        *ctor,
                        heritage.as_deref(),
                        *member_buffer,
                        members,
                        *sendable,
                        cls_decs,
                        dec_scope,
                        tasks,
                        out,
                    );
                    return;
                }
                out.push_str(&format!("{pad}{clean} = "));
                tasks.push(PrintTask::Raw(";\n"));
                if self.is_es2abc_anon_fn_or_class(value) {
                    out.push_str("(0, ");
                    tasks.push(PrintTask::Raw(")"));
                }
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
            Stmt::GlobalStore { name, value, .. } => {
                if self.opts.ts
                    && !self.opts.has_sugar_extension()
                    && is_legal_ident(name)
                    && let Expr::Class {
                        ctor,
                        heritage,
                        member_buffer,
                        members,
                        sendable,
                        ..
                    } = value
                    && let Some(cls_decs) = dec_scope.take(name)
                {
                    self.step_start_assigned_decorated_class(
                        &pad,
                        indent,
                        name,
                        *ctor,
                        heritage.as_deref(),
                        *member_buffer,
                        members,
                        *sendable,
                        cls_decs,
                        dec_scope,
                        tasks,
                        out,
                    );
                    return;
                }
                let target = if is_legal_ident(name) {
                    name.clone()
                } else {
                    format!("globalThis[{}]", render_pool_string(self.module, name))
                };
                out.push_str(&format!("{pad}{target} = "));
                tasks.push(PrintTask::Raw(";\n"));
                if self.is_es2abc_anon_fn_or_class(value) {
                    out.push_str("(0, ");
                    tasks.push(PrintTask::Raw(")"));
                }
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
            Stmt::ModuleStore { name, value, .. } => {
                if self.opts.ts
                    && !self.opts.has_sugar_extension()
                    && is_legal_ident(name)
                    && let Expr::Class {
                        ctor,
                        heritage,
                        member_buffer,
                        members,
                        sendable,
                        ..
                    } = value
                    && let Some(cls_decs) = dec_scope.take(name)
                {
                    self.step_start_assigned_decorated_class(
                        &pad,
                        indent,
                        name,
                        *ctor,
                        heritage.as_deref(),
                        *member_buffer,
                        members,
                        *sendable,
                        cls_decs,
                        dec_scope,
                        tasks,
                        out,
                    );
                    return;
                }
                out.push_str(&format!("{pad}{name} = "));
                tasks.push(PrintTask::Raw(";\n"));
                if self.is_es2abc_anon_fn_or_class(value) {
                    out.push_str("(0, ");
                    tasks.push(PrintTask::Raw(")"));
                }
                tasks.push(PrintTask::Expr {
                    expr: value,
                    prec: 0,
                });
            }
            Stmt::ScopePush { names } => {
                let slots: Vec<String> = names
                    .iter()
                    .map(|n| n.clone().unwrap_or_else(|| "<unnamed>".to_string()))
                    .collect();
                out.push_str(&format!(
                    "{pad}/* scope-push [{}] (lexical binding scope not provably reconstructable — plain assignments, d-P8) */\n",
                    slots.join(", ")
                ));
            }
            Stmt::ScopePop => {
                out.push_str(&format!("{pad}/* scope-pop */\n"));
            }
            Stmt::PrivateNames { names } => {
                let ns: Vec<String> = names.iter().map(|n| format!("#{n}")).collect();
                out.push_str(&format!("{pad}/* private names {} */\n", ns.join(", ")));
            }
            Stmt::Throw(v) => {
                out.push_str(&format!("{pad}throw "));
                tasks.push(PrintTask::Raw(";\n"));
                tasks.push(PrintTask::Expr { expr: v, prec: 0 });
            }
            Stmt::ThrowIfNotObject { value, .. } => {
                let single_eval =
                    matches!(value, Expr::Ident(_) | Expr::Temp { .. } | Expr::Lit(_));
                if single_eval {
                    out.push_str(&format!("{pad}if ((typeof "));
                    tasks.push(PrintTask::Raw(
                        " === null) { throw new TypeError(\"Object expected\"); }\n",
                    ));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 11,
                    });
                    tasks.push(PrintTask::Raw(" !== \"function\") || "));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 16,
                    });
                    tasks.push(PrintTask::Raw(" !== \"object\" && typeof "));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 16,
                    });
                } else {
                    out.push_str(&format!("{pad}{{ const $obj = "));
                    tasks.push(PrintTask::Raw(
                        "; if ((typeof $obj !== \"object\" && typeof $obj !== \"function\") || $obj === null) { throw new TypeError(\"Object expected\"); } }\n",
                    ));
                    tasks.push(PrintTask::Expr {
                        expr: value,
                        prec: 0,
                    });
                }
            }
            Stmt::Return(v) => match v {
                Some(v) => {
                    out.push_str(&format!("{pad}return "));
                    tasks.push(PrintTask::Raw(";\n"));
                    tasks.push(PrintTask::Expr { expr: v, prec: 0 });
                }
                None => out.push_str(&format!("{pad}return;\n")),
            },
            Stmt::Branch { dest } => {
                out.push_str(&format!(
                    "{pad}/* branch B{} (structurer residue) */\n",
                    dest.index()
                ));
            }
            Stmt::CondBranch {
                true_dest,
                false_dest,
                ..
            } => {
                out.push_str(&format!(
                    "{pad}/* cond-branch B{}/B{} (structurer residue) */\n",
                    true_dest.index(),
                    false_dest.index()
                ));
            }
            Stmt::Switch { default_dest, .. } => {
                out.push_str(&format!(
                    "{pad}/* switch default B{} (structurer residue) */\n",
                    default_dest.index()
                ));
            }
            Stmt::CatchBind { name } => {
                out.push_str(&format!(
                    "{pad}/* catch-bind {name} (projection residue) */\n"
                ));
            }
            Stmt::Elided { op, reason, loc } => {
                *self.stats.elided_comments.entry(op).or_insert(0) += 1;
                let suppress = self.opts.suppress_elided_comments
                    || self
                        .opts
                        .extension
                        .as_ref()
                        .is_some_and(|e| e.suppress_elided_comments());
                if !suppress {
                    out.push_str(&format!(
                        "{pad}/* elided {op}: {reason}{} */\n",
                        fmt_loc(*loc)
                    ));
                }
            }
            Stmt::Fallback { op, note, loc } => {
                *self.stats.fallback_comments.entry(op).or_insert(0) += 1;
                self.current_fn_has_fallback = true;
                out.push_str(&format!(
                    "{pad}/* fallback {op}: {note}{} */\n",
                    fmt_loc(*loc)
                ));
            }
            Stmt::Unreachable => {
                out.push_str(&format!("{pad}/* unreachable */\n"));
            }
            Stmt::Debugger => {
                out.push_str(&format!("{pad}debugger;\n"));
            }
        }
    }

    fn line_anchor(&self, v: erek_ir::ValueId) -> Option<String> {
        let value = self.module.value(v)?;
        let ValueDef::Inst(iid) = value.def else {
            return None;
        };
        let loc = self.module.inst(iid)?.loc?;
        if loc.line == u32::MAX {
            return None;
        }
        Some(format!("// line {}", loc.line))
    }
}

fn is_defined_class_value(module: &Module, v: erek_ir::ValueId) -> bool {
    let Some(val) = module.value(v) else {
        return false;
    };
    let ValueDef::Inst(iid) = val.def else {
        return false;
    };
    module
        .inst(iid)
        .is_some_and(|inst| matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)))
}

fn is_class_prototype_receiver(module: &Module, e: &Expr) -> bool {
    match e {
        Expr::PropName { object, name, .. } if name == "prototype" => match object.as_ref() {
            Expr::Temp { value, .. } => is_defined_class_value(module, *value),
            _ => false,
        },
        Expr::Temp { value, .. } => {
            let Some(val) = module.value(*value) else {
                return false;
            };
            let ValueDef::Inst(iid) = val.def else {
                return false;
            };
            let Some(inst) = module.inst(iid) else {
                return false;
            };
            match &inst.op {
                Op::LoadProp { object, name } => {
                    sym_str(module, *name) == "prototype" && is_defined_class_value(module, *object)
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Level-0 lexical bindings (`PutLexVar` stores) anywhere in a function
/// body, in first-appearance order — emitted as `let name;` at the
/// function top (d-P4 scope reconstruction v1: declaration placement;
/// the recompile gate needs bindings to exist — es2abc's output is
/// strict-mode, where assigning an undeclared name is a ReferenceError).
/// Level-N>0 stores target ancestor scopes and are declared by the
/// ancestor's own pass. Names already bound as parameters are skipped
/// (a `let` redeclaration of a parameter is a SyntaxError).
pub fn lex_decls(nodes: &[SNode], params: &[String]) -> Vec<String> {
    fn walk(
        root_nodes: &[SNode],
        out: &mut Vec<String>,
        seen: &mut BTreeSet<String>,
        own: usize,
        pushes: &mut usize,
    ) {
        let mut stack: Vec<std::slice::Iter<'_, SNode>> = vec![root_nodes.iter()];
        while let Some(iter) = stack.last_mut() {
            let Some(n) = iter.next() else {
                stack.pop();
                continue;
            };
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::ScopePush { .. }) => *pushes += 1,
                            // Only owned frames are declared locally: a
                            // function without its own lexenv sees its
                            // CREATION-time environment at level 0 —
                            // those names are captures declared by an
                            // ancestor, and a local `let` would SHADOW
                            // the capture (dream gate: local/closure
                            // printed NaN from exactly that shadowing).
                            Leaf::Raw(Stmt::LexStore {
                                level,
                                own: true,
                                name,
                                ..
                            }) if (*level as usize) < own => {
                                let clean = crate::legalize::sanitize_cow(name);
                                if !seen.contains(clean.as_ref()) {
                                    let owned = clean.into_owned();
                                    seen.insert(owned.clone());
                                    out.push(owned);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise.iter());
                    stack.push(then.iter());
                }
                SNode::Block(body)
                | SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Labeled { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => {
                    stack.push(body.iter());
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin.iter());
                    }
                    for c in catches.iter().rev() {
                        stack.push(c.body.iter());
                    }
                    stack.push(body.iter());
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(c.body.iter());
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    // Count own lexenv frames first (the collection order pass).
    let mut pushes = 0usize;
    walk(nodes, &mut Vec::new(), &mut BTreeSet::new(), 0, &mut pushes);
    let mut out = Vec::new();
    let mut seen: BTreeSet<String> = params.iter().cloned().collect();
    walk(nodes, &mut out, &mut seen, pushes, &mut 0);
    out
}

/// All expression nodes directly referenced by `s` (for escape and liveness
/// analysis).
pub fn stmt_exprs(s: &Stmt) -> Vec<&Expr> {
    match s {
        Stmt::Declare { value, .. } => vec![value],
        Stmt::PhiAssign { value, .. } => vec![value],
        Stmt::Expr(e) => vec![e],
        Stmt::StoreProp { object, value, .. } => vec![object, value],
        Stmt::StoreIndex {
            object,
            index,
            value,
            ..
        } => vec![object, index, value],
        Stmt::StoreDyn {
            object, key, value, ..
        } => vec![object, key, value],
        Stmt::DefineMethod { object, func, .. } => vec![object, func],
        Stmt::StorePrivate { object, value, .. } => vec![object, value],
        Stmt::StoreSuper { key, value, .. } => key.iter().chain(std::iter::once(value)).collect(),
        Stmt::LexStore { value, .. }
        | Stmt::GlobalStore { value, .. }
        | Stmt::ModuleStore { value, .. } => vec![value],
        Stmt::Throw(e) | Stmt::ThrowIfNotObject { value: e, .. } => vec![e],
        Stmt::Return(Some(e)) => vec![e],
        Stmt::CondBranch { cond, .. } => vec![cond],
        Stmt::Switch { disc, cases, .. } => std::iter::once(disc)
            .chain(cases.iter().map(|(e, _)| e))
            .collect(),
        _ => Vec::new(),
    }
}

/// Block-escape analysis for one function body: the names of
/// [`Stmt::Declare`] temporaries referenced from OUTSIDE their
/// declaration's visibility region. A `const`/`let`/`class`
/// declaration is visible from its position to the END of its
/// innermost block list (including nested blocks of later siblings) —
/// and nowhere else. Positions are `(block-path, node-index,
/// leaf-index)` triples; node-level expressions (conditions, the
/// for-of iterated value) get `leaf-index = usize::MAX` at their node's
/// position — except the do-while condition, which JS scopes INSIDE
/// the loop body (after its last position).
///
/// (d-P4 dream gate: sibling `try` blocks aliasing to the same scope
/// path hid destructuring's `next` escape — "next is not defined";
/// and an earlier leaf-level model broke do-while's in-scope cond.)
pub fn escaped_temps(nodes: &[SNode]) -> BTreeSet<String> {
    /// A position: `ScopePathTree` node id + node index within it + leaf index.
    type Pos = (u32, usize, usize);
    enum EscapeFrame<'a> {
        EnterNodes {
            nodes: &'a [SNode],
            idx: usize,
        },
        PushPath(usize),
        PushCatchPath {
            step: usize,
            binding: Option<&'a str>,
            extra_binding: Option<&'a str>,
        },
        PopPath,
    }
    fn collect_uses(root: &Expr, pos: Pos, uses: &mut Vec<(String, Pos, bool)>) {
        let mut stack: Vec<&Expr> = vec![root];
        while let Some(e) = stack.pop() {
            match e {
                Expr::Temp { name, .. } => uses.push((name.clone(), pos, true)),
                Expr::Ident(name) => uses.push((name.clone(), pos, false)),
                _ => {}
            }
            crate::folds::push_expr_children_rev(e, &mut stack);
        }
    }
    fn walk(
        root_nodes: &[SNode],
        tree: &mut crate::folds::ScopePathTree,
        decls: &mut BTreeMap<String, Vec<Pos>>,
        catch_scopes: &mut BTreeMap<String, Vec<u32>>,
        uses: &mut Vec<(String, Pos, bool)>,
    ) {
        let mut cur_scope: u32 = 0;
        let mut frames: Vec<EscapeFrame<'_>> = vec![EscapeFrame::EnterNodes {
            nodes: root_nodes,
            idx: 0,
        }];
        while let Some(frame) = frames.pop() {
            match frame {
                EscapeFrame::PushPath(p) => {
                    cur_scope = tree.push_child(cur_scope, p);
                }
                EscapeFrame::PushCatchPath {
                    step,
                    binding,
                    extra_binding,
                } => {
                    cur_scope = tree.push_child(cur_scope, step);
                    if let Some(b) = binding {
                        catch_scopes
                            .entry(b.to_string())
                            .or_default()
                            .push(cur_scope);
                    }
                    if let Some(eb) = extra_binding {
                        catch_scopes
                            .entry(eb.to_string())
                            .or_default()
                            .push(cur_scope);
                    }
                }
                EscapeFrame::PopPath => {
                    cur_scope = tree.finish_child(cur_scope);
                }
                EscapeFrame::EnterNodes { nodes, idx } => {
                    if idx >= nodes.len() {
                        continue;
                    }
                    let i = idx;
                    let n = &nodes[i];
                    frames.push(EscapeFrame::EnterNodes {
                        nodes,
                        idx: idx + 1,
                    });
                    let hdr_pos: Pos = (cur_scope, i, usize::MAX);
                    match n {
                        SNode::Stmts(leaves) => {
                            for (li, l) in leaves.iter().enumerate() {
                                let pos: Pos = (cur_scope, i, li);
                                match l {
                                    Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                        collect_uses(value, pos, uses);
                                        // A name can be declared in several
                                        // disjoint blocks (the cross-arm fold
                                        // duplicates tails) — a use escapes only
                                        // when it escapes ALL of them.
                                        decls.entry(name.clone()).or_default().push(pos);
                                    }
                                    Leaf::Raw(s) => {
                                        for e in stmt_exprs(s) {
                                            collect_uses(e, pos, uses);
                                        }
                                    }
                                    Leaf::Destructure { obj, .. }
                                    | Leaf::ObjDestructure { obj, .. } => {
                                        collect_uses(obj, pos, uses);
                                    }
                                    Leaf::Decl { value: Some(v), .. }
                                    | Leaf::Assign { value: v, .. } => collect_uses(v, pos, uses),
                                    _ => {}
                                }
                            }
                        }
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } => {
                            collect_uses(cond, hdr_pos, uses);
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: otherwise,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(1));
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: then,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(0));
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                collect_uses(c, hdr_pos, uses);
                            }
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: body,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(0));
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            // `D3`: in JS, `while (cond)` in `do { … } while (cond)`
                            // executes in the ENCLOSING scope outside the `{ … }`
                            // body block, so any `const`/`let` declared inside `body`
                            // and referenced in `cond` escapes `body` and hoists to `var`.
                            collect_uses(cond, hdr_pos, uses);
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: body,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(0));
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::Block(body)
                        | SNode::Labeled { body, .. }
                        | SNode::ForOf { body, .. }
                        | SNode::ForIn { body, .. } => {
                            if let SNode::ForOf { iter: head, .. }
                            | SNode::ForIn { obj: head, .. } = n
                            {
                                collect_uses(head, hdr_pos, uses);
                            }
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: body,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let b0 = (catches.len() > 1)
                                .then(|| catches[0].binding.as_deref())
                                .flatten();
                            frames.push(EscapeFrame::PopPath);
                            if let Some(fin) = finally {
                                frames.push(EscapeFrame::PopPath);
                                frames.push(EscapeFrame::EnterNodes { nodes: fin, idx: 0 });
                                frames.push(EscapeFrame::PushPath(1 + catches.len()));
                            }
                            for (k, c) in catches.iter().enumerate().rev() {
                                frames.push(EscapeFrame::PopPath);
                                frames.push(EscapeFrame::EnterNodes {
                                    nodes: &c.body,
                                    idx: 0,
                                });
                                frames.push(EscapeFrame::PushCatchPath {
                                    step: 1 + k,
                                    binding: c.binding.as_deref(),
                                    extra_binding: (k >= 1).then_some(b0).flatten(),
                                });
                            }
                            frames.push(EscapeFrame::PopPath);
                            frames.push(EscapeFrame::EnterNodes {
                                nodes: body,
                                idx: 0,
                            });
                            frames.push(EscapeFrame::PushPath(0));
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::Switch { disc, cases } => {
                            collect_uses(disc, hdr_pos, uses);
                            for t in cases.iter().flat_map(|c| c.tests.iter()) {
                                collect_uses(t, hdr_pos, uses);
                            }
                            frames.push(EscapeFrame::PopPath);
                            for (k, c) in cases.iter().enumerate().rev() {
                                frames.push(EscapeFrame::PopPath);
                                frames.push(EscapeFrame::EnterNodes {
                                    nodes: &c.body,
                                    idx: 0,
                                });
                                frames.push(EscapeFrame::PushPath(k));
                            }
                            frames.push(EscapeFrame::PushPath(i));
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                    }
                }
            }
        }
    }
    let mut tree = crate::folds::ScopePathTree::with_root();
    let mut decls: BTreeMap<String, Vec<Pos>> = BTreeMap::new();
    let mut catch_scopes: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut uses: Vec<(String, Pos, bool)> = Vec::new();
    walk(nodes, &mut tree, &mut decls, &mut catch_scopes, &mut uses);
    let mut out = BTreeSet::new();
    for (name, u, is_temp) in uses {
        // Visible: same block list at a later position, or nested
        // under a LATER sibling of the declaration's list.
        let visible = |&(ds, dn, dl): &Pos| {
            let (us, un, ul) = u;
            if us == ds {
                return (un, ul) > (dn, dl);
            }
            tree.is_prefix(ds, us) && tree.child_step_under(ds, us) > dn
        };
        if is_temp
            && let Some(dpaths) = decls.get(&name)
            && !dpaths.iter().any(visible)
        {
            out.insert(name);
        } else if !decls.contains_key(&name)
            && let Some(cpaths) = catch_scopes.get(&name)
            && !cpaths.iter().any(|&cp| tree.is_prefix(cp, u.0))
        {
            out.insert(name);
        }
    }
    out
}

pub(in crate::emit) fn emit_ts_enum_decl(
    module: &Module,
    decl: &crate::ts_enum::TsEnumDecl,
    pad: &str,
    out: &mut String,
) -> bool {
    let mut rendered_members: Vec<(String, String)> = Vec::with_capacity(decl.members.len());
    for (k, v) in &decl.members {
        let Some(val_str) = try_format_ts_enum_val(module, v) else {
            return false;
        };
        let key_str = if crate::legalize::is_ident_name(k) {
            k.clone()
        } else {
            render_pool_string(module, k)
        };
        rendered_members.push((key_str, val_str));
    }
    out.push_str(&format!("{pad}enum {} {{\n", decl.name));
    for (key_str, val_str) in rendered_members {
        out.push_str(&format!("{pad}  {key_str} = {val_str},\n"));
    }
    out.push_str(&format!("{pad}}}\n"));
    true
}

fn try_format_ts_enum_val(module: &Module, root: &Expr) -> Option<String> {
    enum EnumTask<'a> {
        Raw(&'static str),
        RawOwned(String),
        Expr(&'a Expr, u8),
        ExprInner(&'a Expr),
    }

    if !crate::ts_enum::is_valid_ts_enum_expr(root) {
        return None;
    }

    let mut out = String::new();
    let mut tasks: Vec<EnumTask<'_>> = vec![EnumTask::Expr(root, 0)];
    while let Some(task) = tasks.pop() {
        match task {
            EnumTask::Raw(s) => out.push_str(s),
            EnumTask::RawOwned(s) => out.push_str(&s),
            EnumTask::Expr(e, prec) => {
                if e.precedence() < prec {
                    out.push('(');
                    tasks.push(EnumTask::Raw(")"));
                    tasks.push(EnumTask::ExprInner(e));
                } else {
                    tasks.push(EnumTask::ExprInner(e));
                }
            }
            EnumTask::ExprInner(e) => match e {
                Expr::Lit(Lit::String(s)) => out.push_str(&render_pool_string(module, s)),
                Expr::Lit(lit @ Lit::Utf16(_)) => {
                    out.push_str(&crate::consts::render_lit_ex(lit, true));
                }
                Expr::Lit(Lit::Number(bits)) => {
                    let f = f64::from_bits(*bits);
                    if !f.is_finite() {
                        return None;
                    }
                    let s = crate::ts_enum::exact_f64_i64_str(f)
                        .unwrap_or_else(|| render_lit_m(module, &Lit::Number(*bits)));
                    out.push_str(&s);
                }
                Expr::Lit(Lit::Int64(v)) => out.push_str(&v.to_string()),
                Expr::Lit(Lit::UInt64(v)) => out.push_str(&v.to_string()),
                Expr::Ident(name) => out.push_str(name),
                Expr::PropName {
                    object,
                    name,
                    dot_legal: true,
                } => {
                    tasks.push(EnumTask::RawOwned(format!(".{name}")));
                    tasks.push(EnumTask::Expr(object, 19));
                }
                Expr::Unary { op, operand } => match op {
                    UnOp::Minus => {
                        out.push('-');
                        if expr::is_emitted_unary_lhs(operand) {
                            out.push('(');
                            tasks.push(EnumTask::Raw(")"));
                            tasks.push(EnumTask::ExprInner(operand));
                        } else {
                            tasks.push(EnumTask::Expr(operand, 17));
                        }
                    }
                    UnOp::ToNumber | UnOp::ToNumeric => {
                        out.push('+');
                        if expr::is_emitted_unary_lhs(operand) {
                            out.push('(');
                            tasks.push(EnumTask::Raw(")"));
                            tasks.push(EnumTask::ExprInner(operand));
                        } else {
                            tasks.push(EnumTask::Expr(operand, 17));
                        }
                    }
                    UnOp::BitNot => {
                        out.push('~');
                        tasks.push(EnumTask::Expr(operand, 17));
                    }
                    _ => return None,
                },
                Expr::Binary { op, left, right } => {
                    let prec = e.precedence();
                    let left_prec = if *op == BinOp::Exp { 17 } else { prec };
                    let right_prec = if *op == BinOp::Exp { prec } else { prec + 1 };
                    let force_left_parens = *op == BinOp::Exp && expr::is_emitted_unary_lhs(left);
                    tasks.push(EnumTask::Expr(right, right_prec));
                    tasks.push(EnumTask::RawOwned(format!(" {} ", expr::binop_sym(*op))));
                    if force_left_parens {
                        tasks.push(EnumTask::Raw(")"));
                        tasks.push(EnumTask::ExprInner(left));
                        tasks.push(EnumTask::Raw("("));
                    } else {
                        tasks.push(EnumTask::Expr(left, left_prec));
                    }
                }
                _ => return None,
            },
        }
    }
    Some(out)
}

#[cfg(test)]
mod static_catch_guard_tests {
    use super::*;

    #[test]
    fn single_typed_catch_guard_rejects_negated_or_non_rethrowing_ifs() {
        let tnames = vec!["DomainError".to_string()];
        let e_id = || Expr::Ident("e".to_string());
        let inst_of = |ty: &str| Expr::Compare {
            op: CmpOp::InstanceOf,
            left: Box::new(e_id()),
            right: Box::new(Expr::Ident(ty.to_string())),
        };
        let ret_zero = || {
            SNode::Stmts(vec![Leaf::Raw(Stmt::Return(Some(Expr::Lit(Lit::Int64(
                0,
            )))))])
        };
        let rethrow_e = || SNode::Stmts(vec![Leaf::Raw(Stmt::Throw(e_id()))]);

        // 1. Negated `if (!(e instanceof DomainError))` must NOT suppress outer guard:
        let negated = vec![SNode::If {
            cond: Expr::Unary {
                op: UnOp::LogicalNot,
                operand: Box::new(inst_of("DomainError")),
            },
            then: vec![ret_zero()],
            otherwise: vec![rethrow_e()],
        }];
        assert!(!static_catch_body_has_instanceof_guard(
            &negated, "e", &tnames
        ));

        // 2. Positive `if (e instanceof DomainError)` without `else { throw e; }` must NOT suppress:
        let missing_else = vec![SNode::If {
            cond: inst_of("DomainError"),
            then: vec![ret_zero()],
            otherwise: Vec::new(),
        }];
        assert!(!static_catch_body_has_instanceof_guard(
            &missing_else,
            "e",
            &tnames
        ));

        // 3. Positive `if (e instanceof DomainError)` whose `else` returns instead of rethrowing:
        let non_rethrow_else = vec![SNode::If {
            cond: inst_of("DomainError"),
            then: vec![ret_zero()],
            otherwise: vec![ret_zero()],
        }];
        assert!(!static_catch_body_has_instanceof_guard(
            &non_rethrow_else,
            "e",
            &tnames
        ));

        // 4. Positive `if (e instanceof DomainError) { ... } else { throw e; }` DOES suppress:
        let complete_guard = vec![SNode::If {
            cond: inst_of("DomainError"),
            then: vec![ret_zero()],
            otherwise: vec![rethrow_e()],
        }];
        assert!(static_catch_body_has_instanceof_guard(
            &complete_guard,
            "e",
            &tnames
        ));

        // 5. Multi-arm `if (e instanceof SubError) { ... } else if (e instanceof DomainError) { ... } else { throw e; }`:
        let multi_chain = vec![SNode::If {
            cond: inst_of("SubError"),
            then: vec![ret_zero()],
            otherwise: vec![SNode::If {
                cond: inst_of("DomainError"),
                then: vec![ret_zero()],
                otherwise: vec![rethrow_e()],
            }],
        }];
        assert!(static_catch_body_has_instanceof_guard(
            &multi_chain,
            "e",
            &tnames
        ));
    }
}
