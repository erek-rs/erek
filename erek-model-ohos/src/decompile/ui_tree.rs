//! ArkUI V1 + V2 `observeComponentCreation*` / `observeRecycleComponentCreation` /
//! `observedDeepRender` / `If` / `ForEach` / `Repeat` / custom-child declarative
//! UI tree reconstruction (`0` recursion).

use std::collections::{BTreeMap, BTreeSet};

use erek_decompile::sugar::{
    CatchClause, Emitter, Expr, Leaf, Lit, LogicalOp, ObjEntry, SNode, Stmt, is_legal_ident,
    leaf_exprs, push_expr_children, render_string, sanitize_cow,
};
use erek_ir::FuncId;
use erek_ir::op::CallKind;

use crate::generated::arkui_tables::{
    ARKUI_GESTURE_TYPES, classify_arkui_v1_wrapper, is_arkui_repeat_fluent_method,
    is_builtin_arkui_component, lookup_arkui_component,
};

use super::fields::{
    ArkUiExprCtx, base_ident, clean_component_name, collect_const_bindings, collect_this_aliases,
    expr_reaches_ident_in_env, ident_of, is_method_named, resolve_expr,
    resolve_self_referential_binding, string_lit, walk_ctor_stmts, walk_leaves,
};
use super::raw_ident_of;
use super::ui_emit::{
    format_kv_map, is_this_alias_expr, render_call_args_clean, render_clean_expr,
    render_props_object, render_ui_nodes, rewrite_ob_props_in_nodes, unwrap_foreach_item_gen,
};
use super::ui_node::{RepeatClauseKind, UiNode};

struct OpenComp {
    name: String,
    args: String,
    attrs: Vec<(String, String)>,
    children: Vec<UiNode>,
}

#[derive(Clone, Default)]
struct OpenGestureNode {
    kind: String,
    create_args: String,
    modifiers: Vec<(String, String)>,
    children: Vec<String>,
}

#[derive(Clone)]
struct OpenGestureContainer {
    modifier_name: String,
    mask: Option<String>,
    gestures: Vec<String>,
}

#[derive(Clone, Default)]
struct GestureBuilder {
    container: Option<OpenGestureContainer>,
    node_stack: Vec<OpenGestureNode>,
}

fn const_int_of_expr(e: &Expr, env: &BTreeMap<String, Expr>) -> Option<i64> {
    match resolve_expr(e, env) {
        Expr::Lit(Lit::Number(bits)) => {
            let f = f64::from_bits(*bits);
            if f.is_finite()
                && f.fract() == 0.0
                && f >= f64::from(i32::MIN)
                && f <= f64::from(i32::MAX)
            {
                Some(f as i64)
            } else {
                None
            }
        }
        Expr::Lit(Lit::Int64(n)) => Some(*n),
        Expr::Lit(Lit::UInt64(n)) => i64::try_from(*n).ok(),
        _ => None,
    }
}

fn is_null_or_undef_expr(e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    match resolve_expr(e, env) {
        Expr::Lit(Lit::Null | Lit::Undefined | Lit::Hole) => true,
        Expr::Ident(s) => s == "undefined",
        _ => false,
    }
}

fn classify_gesture_priority_modifier(
    arg: Option<&Expr>,
    env: &BTreeMap<String, Expr>,
) -> &'static str {
    let Some(a) = arg else {
        return "gesture";
    };
    if let Some(n) = const_int_of_expr(a, env) {
        return match n {
            1 => "priorityGesture",
            2 => "parallelGesture",
            _ => "gesture",
        };
    }
    if let Expr::PropName { name, .. } = resolve_expr(a, env) {
        return match name.as_str() {
            "High" => "priorityGesture",
            "Parallel" => "parallelGesture",
            _ => "gesture",
        };
    }
    "gesture"
}

fn render_gesture_mask_arg(
    em: &mut Emitter<'_>,
    args: &[Expr],
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> Option<String> {
    let mask_e = args.get(1)?;
    if is_null_or_undef_expr(mask_e, env) || const_int_of_expr(mask_e, env) == Some(0) {
        return None;
    }
    if let Expr::PropName { object, name, .. } = resolve_expr(mask_e, env)
        && ident_of(object, env).as_deref() == Some("GestureMask")
        && name == "Normal"
    {
        return None;
    }
    let s = render_call_args_clean(em, &args[1..2], env, ctx, false);
    (!s.is_empty()).then_some(s)
}

fn format_gesture_node(node: OpenGestureNode) -> String {
    let mut out = if node.kind == "GestureGroup" {
        let head_args = if !node.create_args.is_empty() && !node.children.is_empty() {
            format!("{}, {}", node.create_args, node.children.join(", "))
        } else if node.create_args.is_empty() {
            node.children.join(", ")
        } else {
            node.create_args
        };
        format!("GestureGroup({head_args})")
    } else {
        format!("{}({})", node.kind, node.create_args)
    };
    for (mname, margs) in node.modifiers {
        out.push_str(&format!(".{mname}({margs})"));
    }
    out
}

impl GestureBuilder {
    fn pop_top_node(&mut self, out_mods: &mut Vec<(String, String)>) {
        let Some(node) = self.node_stack.pop() else {
            return;
        };
        let rendered = format_gesture_node(node);
        if let Some(parent_group) = self.node_stack.last_mut() {
            parent_group.children.push(rendered);
        } else if let Some(cont) = self.container.as_mut() {
            cont.gestures.push(rendered);
        } else {
            out_mods.push(("gesture".to_string(), rendered));
        }
    }

    fn flush_into(&mut self, out_mods: &mut Vec<(String, String)>) {
        while !self.node_stack.is_empty() {
            self.pop_top_node(out_mods);
        }
        if let Some(cont) = self.container.take()
            && !cont.gestures.is_empty()
        {
            let g_expr = cont.gestures.join(", ");
            let full = match cont.mask {
                Some(m) if !m.is_empty() => format!("{g_expr}, {m}"),
                _ => g_expr,
            };
            out_mods.push((cont.modifier_name, full));
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "gesture call handler threads emitter, receiver, method name, args, env, ctx, and output buffer"
    )]
    fn try_handle_call(
        &mut self,
        em: &mut Emitter<'_>,
        recv: &str,
        mname: &str,
        args: &[Expr],
        env: &BTreeMap<String, Expr>,
        ctx: &ArkUiExprCtx,
        out_mods: &mut Vec<(String, String)>,
    ) -> bool {
        if recv == "Gesture" {
            match mname {
                "create" => {
                    self.flush_into(out_mods);
                    let modifier_name =
                        classify_gesture_priority_modifier(args.first(), env).to_string();
                    let mask = render_gesture_mask_arg(em, args, env, ctx);
                    self.container = Some(OpenGestureContainer {
                        modifier_name,
                        mask,
                        gestures: Vec::new(),
                    });
                }
                "pop" => {
                    self.flush_into(out_mods);
                }
                _ => {
                    if let Some(top) = self.node_stack.last_mut() {
                        let margs = render_call_args_clean(em, args, env, ctx, false);
                        top.modifiers.push((mname.to_string(), margs));
                    }
                }
            }
            return true;
        }
        if ARKUI_GESTURE_TYPES.binary_search(&recv).is_ok() {
            match mname {
                "create" => {
                    let create_args = render_call_args_clean(em, args, env, ctx, false);
                    self.node_stack.push(OpenGestureNode {
                        kind: recv.to_string(),
                        create_args,
                        modifiers: Vec::new(),
                        children: Vec::new(),
                    });
                }
                "pop" => {
                    if let Some(pos) = self.node_stack.iter().rposition(|n| n.kind == recv) {
                        while self.node_stack.len() > pos + 1 {
                            self.pop_top_node(out_mods);
                        }
                        self.pop_top_node(out_mods);
                    }
                }
                _ => {
                    let margs = render_call_args_clean(em, args, env, ctx, false);
                    if let Some(pos) = self.node_stack.iter().rposition(|n| n.kind == recv) {
                        self.node_stack[pos]
                            .modifiers
                            .push((mname.to_string(), margs));
                    } else if let Some(top) = self.node_stack.last_mut() {
                        top.modifiers.push((mname.to_string(), margs));
                    }
                }
            }
            return true;
        }
        false
    }
}

fn flush_visual_states(
    visual_states: &mut Vec<(String, Vec<(String, String)>)>,
    attrs: &mut Vec<(String, String)>,
) {
    let mut parts: Vec<String> = Vec::new();
    for (state_name, state_attrs) in std::mem::take(visual_states) {
        if state_attrs.is_empty() {
            continue;
        }
        let key = if is_legal_ident(&state_name) {
            state_name
        } else {
            render_string(&state_name)
        };
        let chain: String = state_attrs
            .into_iter()
            .map(|(aname, aargs)| format!(".{aname}({aargs})"))
            .collect();
        parts.push(format!("{key}: {{ {chain} }}"));
    }
    if !parts.is_empty() {
        attrs.push((
            "stateStyles".to_string(),
            format!("{{ {} }}", parts.join(", ")),
        ));
    }
}

fn attach_attr_to_current_or_last_comp(
    stack: &mut [OpenComp],
    root: &mut [UiNode],
    attr: (String, String),
) {
    if let Some(top) = stack.last_mut() {
        top.attrs.push(attr);
    } else if let Some(UiNode::Component { attrs, .. }) = root.last_mut() {
        attrs.push(attr);
    }
}

pub(super) fn body_has_observe_creation(nodes: &[SNode]) -> bool {
    body_has_observe_creation_with_env(nodes, &BTreeMap::new())
}

pub(super) fn body_has_observe_creation_with_env<'a>(
    nodes: &'a [SNode],
    outer_env: &BTreeMap<String, Expr>,
) -> bool {
    fn expr_has_ui<'a>(
        root: &'a Expr,
        estack: &mut Vec<&'a Expr>,
        env: &BTreeMap<String, Expr>,
    ) -> bool {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            if let Expr::Call { callee, .. } = cur
                && (is_method_named(callee, "observeComponentCreation2", env)
                    || is_method_named(callee, "observeComponentCreation", env)
                    || is_method_named(callee, "observeRecycleComponentCreation", env)
                    || is_method_named(callee, "Repeat", env))
            {
                return true;
            }
            push_expr_children(cur, estack);
        }
        false
    }

    let mut env = outer_env.clone();
    env.extend(collect_const_bindings(nodes));

    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut nstack: Vec<&'a [SNode]> = vec![nodes];
    while let Some(seq) = nstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            if expr_has_ui(e, &mut estack, &env) {
                                return true;
                            }
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_has_ui(cond, &mut estack, &env) {
                        return true;
                    }
                    nstack.push(otherwise);
                    nstack.push(then);
                }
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
                SNode::While { cond, body, .. } => {
                    if cond
                        .as_ref()
                        .is_some_and(|c| expr_has_ui(c, &mut estack, &env))
                    {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_has_ui(cond, &mut estack, &env) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if expr_has_ui(iter, &mut estack, &env) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_has_ui(obj, &mut estack, &env) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_has_ui(disc, &mut estack, &env) {
                        return true;
                    }
                    for c in cases {
                        for t in &c.tests {
                            if expr_has_ui(t, &mut estack, &env) {
                                return true;
                            }
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

enum UiFinishKind {
    Root,
    InlineScope,
    IfThen {
        cond: String,
        otherwise: Vec<SNode>,
    },
    IfElse {
        cond: String,
        then_body: Vec<UiNode>,
    },
    ForEach {
        func_id: FuncId,
        is_lazy: bool,
        arr: String,
        item_param: String,
        idx_param: Option<String>,
        key_gen: Option<String>,
    },
    RepeatBody {
        func_id: FuncId,
        arr: String,
        clauses: Vec<RepeatClauseKind>,
        completed_bodies: Vec<Vec<UiNode>>,
        remaining_callbacks: std::vec::IntoIter<FuncId>,
        outer_env: BTreeMap<String, Expr>,
        outer_ctx: ArkUiExprCtx,
    },
    BranchClosure {
        func_id: FuncId,
    },
    ObserveSubbody {
        func_id: FuncId,
    },
    LazyItemDeepRender {
        func_id: FuncId,
    },
    TryWithRecovery {
        note: Option<String>,
        catches: Vec<CatchClause>,
        finally: Option<Vec<SNode>>,
    },
}

struct UiBuildFrame {
    nodes: std::vec::IntoIter<SNode>,
    pending_leaves: std::vec::IntoIter<Leaf>,
    env: BTreeMap<String, Expr>,
    ctx: ArkUiExprCtx,
    stack: Vec<OpenComp>,
    root: Vec<UiNode>,
    gesture_builder: GestureBuilder,
    skip_reopen_comp: Option<String>,
    finish: UiFinishKind,
}

fn build_child_env(
    parent_env: &BTreeMap<String, Expr>,
    params: &[String],
    body: &[SNode],
) -> BTreeMap<String, Expr> {
    let mut sub_env = parent_env.clone();
    for p in params {
        sub_env.remove(p);
    }
    sub_env.extend(collect_const_bindings(body));
    sub_env
}

fn pop_open_comp_into(mut open: OpenComp, stack: &mut [OpenComp], root: &mut Vec<UiNode>) {
    if open.name == "__Common__" {
        if open.children.len() == 1
            && matches!(
                &open.children[0],
                UiNode::Component { .. } | UiNode::CustomChild { .. }
            )
            && let Some(mut child) = open.children.pop()
        {
            match &mut child {
                UiNode::Component { attrs, .. } => {
                    attrs.extend(open.attrs);
                    push_ui_node(stack, root, child);
                }
                UiNode::CustomChild { name, props } => {
                    if open.attrs.is_empty() {
                        push_ui_node(stack, root, child);
                    } else {
                        let wrapped = UiNode::Component {
                            name: std::mem::take(name),
                            args: props.take().unwrap_or_default(),
                            attrs: open.attrs,
                            children: Vec::new(),
                        };
                        push_ui_node(stack, root, wrapped);
                    }
                }
                _ => {
                    push_ui_node(stack, root, child);
                }
            }
            return;
        }
        if !open.attrs.is_empty() {
            let mut chain = String::new();
            for (aname, aargs) in &open.attrs {
                chain.push('.');
                chain.push_str(aname);
                chain.push('(');
                chain.push_str(&aargs.replace("*/", "* /"));
                chain.push(')');
            }
            push_ui_node(
                stack,
                root,
                UiNode::RawStmt(format!("/* __Common__{chain} */")),
            );
        }
        for child in open.children {
            push_ui_node(stack, root, child);
        }
        return;
    }
    push_ui_node(
        stack,
        root,
        UiNode::Component {
            name: open.name,
            args: open.args,
            attrs: open.attrs,
            children: open.children,
        },
    );
}

fn close_open_comps(
    stack: &mut Vec<OpenComp>,
    root: &mut Vec<UiNode>,
    gesture_builder: &mut GestureBuilder,
) {
    let mut stray_gestures = Vec::new();
    gesture_builder.flush_into(&mut stray_gestures);
    for g in stray_gestures {
        attach_attr_to_current_or_last_comp(stack, root, g);
    }
    while let Some(open) = stack.pop() {
        pop_open_comp_into(open, stack, root);
    }
}

fn note_leaf_binding(
    name: String,
    _mutable: bool,
    value: Expr,
    env: &mut BTreeMap<String, Expr>,
    this_aliases: &mut BTreeSet<String>,
) {
    if is_this_alias_expr(&value, env, this_aliases) {
        let san = sanitize_cow(&name);
        if san.as_ref() != name {
            this_aliases.insert(san.into_owned());
        }
        this_aliases.insert(name.clone());
    }
    if matches!(value, Expr::Lit(Lit::Undefined)) {
        return;
    }
    let san_opt = {
        let san = sanitize_cow(&name);
        (!san.is_empty() && san.as_ref() != name).then(|| san.into_owned())
    };
    let resolved_val = if expr_reaches_ident_in_env(&value, &name, env) {
        let Some(sub) = resolve_self_referential_binding(&name, &value, env) else {
            env.remove(&name);
            if let Some(san) = &san_opt {
                env.remove(san);
            }
            return;
        };
        sub
    } else {
        value
    };
    if let Some(san) = san_opt {
        env.insert(san, resolved_val.clone());
    }
    env.insert(name, resolved_val);
}

pub(super) fn reconstruct_ui_body(
    em: &mut Emitter<'_>,
    nodes: &[SNode],
    ctx: &ArkUiExprCtx,
) -> Vec<UiNode> {
    let env = collect_const_bindings(nodes);
    let mut local_ctx = ctx.clone();
    collect_this_aliases(nodes, &mut local_ctx.this_aliases);

    let root_nodes = nodes.to_vec();
    let mut active_funcs: BTreeSet<FuncId> = BTreeSet::new();
    let mut frames = vec![UiBuildFrame {
        nodes: root_nodes.into_iter(),
        pending_leaves: Vec::new().into_iter(),
        env,
        ctx: local_ctx,
        stack: Vec::new(),
        root: Vec::new(),
        gesture_builder: GestureBuilder::default(),
        skip_reopen_comp: None,
        finish: UiFinishKind::Root,
    }];

    while let Some(top) = frames.last_mut() {
        if let Some(leaf) = top.pending_leaves.next() {
            match leaf {
                Leaf::Decl {
                    name,
                    mutable,
                    value,
                } => {
                    if let Some(v) = value {
                        note_leaf_binding(
                            name,
                            mutable,
                            v,
                            &mut top.env,
                            &mut top.ctx.this_aliases,
                        );
                    }
                }
                Leaf::Assign { target, value } => {
                    note_leaf_binding(target, true, value, &mut top.env, &mut top.ctx.this_aliases);
                }
                Leaf::ObjDestructure { keys, obj, .. } => {
                    for (k, target) in keys {
                        top.env.insert(
                            target,
                            Expr::PropName {
                                object: Box::new(obj.clone()),
                                name: k.clone(),
                                dot_legal: is_legal_ident(&k),
                            },
                        );
                    }
                }
                Leaf::Destructure { .. } => {}
                Leaf::Raw(s) => match s {
                    Stmt::Declare {
                        name,
                        mutable,
                        value,
                        ..
                    } => {
                        note_leaf_binding(
                            name,
                            mutable,
                            value,
                            &mut top.env,
                            &mut top.ctx.this_aliases,
                        );
                    }
                    Stmt::LexStore { name, value, .. } => {
                        note_leaf_binding(
                            name,
                            true,
                            value,
                            &mut top.env,
                            &mut top.ctx.this_aliases,
                        );
                    }
                    Stmt::Return(None) => {}
                    Stmt::Expr(e) => {
                        if let Some(next_frame) = step_ui_expr(em, &e, top, &mut active_funcs) {
                            frames.push(next_frame);
                        }
                    }
                    other => {
                        let mut buf = String::new();
                        em.emit_stmt(&other, 0, &mut buf);
                        let trimmed = buf.trim().to_string();
                        if !trimmed.is_empty() {
                            push_ui_node(&mut top.stack, &mut top.root, UiNode::RawStmt(trimmed));
                        }
                    }
                },
            }
            continue;
        }

        if let Some(mut node) = top.nodes.next() {
            match &mut node {
                SNode::Stmts(leaves) => {
                    top.pending_leaves = std::mem::take(leaves).into_iter();
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => {
                    let mut child_env = top.env.clone();
                    child_env.extend(collect_const_bindings(body));
                    let mut child_ctx = top.ctx.clone();
                    collect_this_aliases(body, &mut child_ctx.this_aliases);
                    let block_nodes = std::mem::take(body);
                    let inherited_stack = std::mem::take(&mut top.stack);
                    let inherited_root = std::mem::take(&mut top.root);
                    let inherited_gestures = std::mem::take(&mut top.gesture_builder);
                    let skip_reopen = top.skip_reopen_comp.clone();
                    frames.push(UiBuildFrame {
                        nodes: block_nodes.into_iter(),
                        pending_leaves: Vec::new().into_iter(),
                        env: child_env,
                        ctx: child_ctx,
                        stack: inherited_stack,
                        root: inherited_root,
                        gesture_builder: inherited_gestures,
                        skip_reopen_comp: skip_reopen,
                        finish: UiFinishKind::InlineScope,
                    });
                }
                SNode::Try {
                    body,
                    catches,
                    note,
                    finally,
                } if body_has_observe_creation_with_env(body, &top.env) => {
                    let can_unwrap = finally.is_none()
                        && (catches.is_empty()
                            || catches.iter().all(|c| {
                                super::is_pure_rethrow_catch_body(&c.body, c.binding.as_deref())
                            }));
                    let mut child_env = top.env.clone();
                    child_env.extend(collect_const_bindings(body));
                    let mut child_ctx = top.ctx.clone();
                    collect_this_aliases(body, &mut child_ctx.this_aliases);
                    let try_nodes = std::mem::take(body);
                    if can_unwrap {
                        let inherited_stack = std::mem::take(&mut top.stack);
                        let inherited_root = std::mem::take(&mut top.root);
                        let inherited_gestures = std::mem::take(&mut top.gesture_builder);
                        let skip_reopen = top.skip_reopen_comp.clone();
                        frames.push(UiBuildFrame {
                            nodes: try_nodes.into_iter(),
                            pending_leaves: Vec::new().into_iter(),
                            env: child_env,
                            ctx: child_ctx,
                            stack: inherited_stack,
                            root: inherited_root,
                            gesture_builder: inherited_gestures,
                            skip_reopen_comp: skip_reopen,
                            finish: UiFinishKind::InlineScope,
                        });
                    } else {
                        flush_self_closing_top(&mut top.stack, &mut top.root);
                        let taken_note = std::mem::take(note);
                        let taken_catches = std::mem::take(catches);
                        let taken_finally = std::mem::take(finally);
                        frames.push(UiBuildFrame {
                            nodes: try_nodes.into_iter(),
                            pending_leaves: Vec::new().into_iter(),
                            env: child_env,
                            ctx: child_ctx,
                            stack: Vec::new(),
                            root: Vec::new(),
                            gesture_builder: GestureBuilder::default(),
                            skip_reopen_comp: None,
                            finish: UiFinishKind::TryWithRecovery {
                                note: taken_note,
                                catches: taken_catches,
                                finally: taken_finally,
                            },
                        });
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if then.is_empty() && otherwise.is_empty() {
                        continue;
                    }
                    let cond_s = render_clean_expr(
                        em,
                        cond,
                        &top.env,
                        &top.ctx.this_aliases,
                        &top.ctx.decorated_names,
                    );
                    let mut child_env = top.env.clone();
                    child_env.extend(collect_const_bindings(then));
                    let mut child_ctx = top.ctx.clone();
                    collect_this_aliases(then, &mut child_ctx.this_aliases);
                    let then_vec = std::mem::take(then);
                    let else_vec = std::mem::take(otherwise);
                    frames.push(UiBuildFrame {
                        nodes: then_vec.into_iter(),
                        pending_leaves: Vec::new().into_iter(),
                        env: child_env,
                        ctx: child_ctx,
                        stack: Vec::new(),
                        root: Vec::new(),
                        gesture_builder: GestureBuilder::default(),
                        skip_reopen_comp: None,
                        finish: UiFinishKind::IfThen {
                            cond: cond_s,
                            otherwise: else_vec,
                        },
                    });
                }
                other => {
                    let mut buf = String::new();
                    em.emit_node(other, 0, &mut buf);
                    let trimmed = buf.trim().to_string();
                    if !trimmed.is_empty() {
                        push_ui_node(&mut top.stack, &mut top.root, UiNode::RawStmt(trimmed));
                    }
                }
            }
            continue;
        }

        let Some(mut done) = frames.pop() else {
            break;
        };
        match done.finish {
            UiFinishKind::Root => {
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                return done.root;
            }
            UiFinishKind::InlineScope => {
                if let Some(parent) = frames.last_mut() {
                    parent.stack = done.stack;
                    parent.root = done.root;
                    parent.gesture_builder = done.gesture_builder;
                }
            }
            UiFinishKind::TryWithRecovery {
                note,
                mut catches,
                mut finally,
            } => {
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                let mut buf = String::new();
                if let Some(n) = &note {
                    buf.push_str(&format!("/* {n} */\n"));
                }
                buf.push_str("try {\n");
                render_ui_nodes(&done.root, 1, &mut buf);
                if catches.is_empty() && finally.is_none() {
                    buf.push_str("} catch {\n");
                } else if catches.len() == 1 {
                    let c = &mut catches[0];
                    if !done.ctx.decorated_names.is_empty() {
                        let c_env = collect_const_bindings(&c.body);
                        rewrite_ob_props_in_nodes(
                            &mut c.body,
                            &c_env,
                            &done.ctx.this_aliases,
                            &done.ctx.decorated_names,
                        );
                    }
                    let hdr = match &c.binding {
                        Some(b) => format!("}} catch ({b}) {{\n"),
                        None => "} catch {\n".to_string(),
                    };
                    buf.push_str(&hdr);
                    em.emit_nodes(&c.body, 1, &mut buf);
                } else if catches.len() > 1 {
                    buf.push_str(&format!(
                        "}} catch ($e) {{ /* {} typed handlers merged */\n",
                        catches.len()
                    ));
                    for (idx, c) in catches.iter_mut().enumerate() {
                        if !done.ctx.decorated_names.is_empty() {
                            let c_env = collect_const_bindings(&c.body);
                            rewrite_ob_props_in_nodes(
                                &mut c.body,
                                &c_env,
                                &done.ctx.this_aliases,
                                &done.ctx.decorated_names,
                            );
                        }
                        buf.push_str(&format!("  /* handler {idx} */ {{\n"));
                        if let Some(b) = &c.binding {
                            buf.push_str(&format!("    const {b} = $e;\n"));
                        }
                        em.emit_nodes(&c.body, 2, &mut buf);
                        buf.push_str("  }\n");
                    }
                }
                if let Some(fin) = &mut finally {
                    if !done.ctx.decorated_names.is_empty() {
                        let f_env = collect_const_bindings(fin);
                        rewrite_ob_props_in_nodes(
                            fin,
                            &f_env,
                            &done.ctx.this_aliases,
                            &done.ctx.decorated_names,
                        );
                    }
                    buf.push_str("} finally {\n");
                    em.emit_nodes(fin, 1, &mut buf);
                }
                buf.push('}');
                if let Some(parent) = frames.last_mut() {
                    push_ui_node(&mut parent.stack, &mut parent.root, UiNode::RawStmt(buf));
                }
            }
            UiFinishKind::IfThen { cond, otherwise } => {
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                let mut else_env = frames.last().map(|p| p.env.clone()).unwrap_or(done.env);
                else_env.extend(collect_const_bindings(&otherwise));
                let mut else_ctx = frames.last().map(|p| p.ctx.clone()).unwrap_or(done.ctx);
                collect_this_aliases(&otherwise, &mut else_ctx.this_aliases);
                frames.push(UiBuildFrame {
                    nodes: otherwise.into_iter(),
                    pending_leaves: Vec::new().into_iter(),
                    env: else_env,
                    ctx: else_ctx,
                    stack: Vec::new(),
                    root: Vec::new(),
                    gesture_builder: GestureBuilder::default(),
                    skip_reopen_comp: None,
                    finish: UiFinishKind::IfElse {
                        cond,
                        then_body: done.root,
                    },
                });
            }
            UiFinishKind::IfElse { cond, then_body } => {
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                if let Some(parent) = frames.last_mut() {
                    push_ui_node(
                        &mut parent.stack,
                        &mut parent.root,
                        UiNode::If {
                            cond,
                            then_body,
                            else_body: done.root,
                        },
                    );
                }
            }
            UiFinishKind::ForEach {
                func_id,
                is_lazy,
                arr,
                item_param,
                idx_param,
                key_gen,
            } => {
                active_funcs.remove(&func_id);
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                if let Some(parent) = frames.last_mut() {
                    push_ui_node(
                        &mut parent.stack,
                        &mut parent.root,
                        UiNode::ForEach {
                            is_lazy,
                            arr,
                            item_param,
                            idx_param,
                            body: done.root,
                            key_gen,
                        },
                    );
                }
            }
            UiFinishKind::RepeatBody {
                func_id,
                arr,
                clauses,
                mut completed_bodies,
                mut remaining_callbacks,
                outer_env,
                outer_ctx,
            } => {
                active_funcs.remove(&func_id);
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                completed_bodies.push(done.root);

                let mut next_valid_fid: Option<FuncId> = None;
                for next_fid in remaining_callbacks.by_ref() {
                    if em.module().func(next_fid).is_some() && active_funcs.insert(next_fid) {
                        next_valid_fid = Some(next_fid);
                        break;
                    }
                    completed_bodies.push(Vec::new());
                }
                if let Some(next_fid) = next_valid_fid {
                    let (rf, cb_body) = em.func_nodes(next_fid, false);
                    let sub_env = build_child_env(&outer_env, &rf.params, &cb_body);
                    let mut sub_ctx = outer_ctx.clone();
                    collect_this_aliases(&cb_body, &mut sub_ctx.this_aliases);
                    frames.push(UiBuildFrame {
                        nodes: cb_body.into_iter(),
                        pending_leaves: Vec::new().into_iter(),
                        env: sub_env,
                        ctx: sub_ctx,
                        stack: Vec::new(),
                        root: Vec::new(),
                        gesture_builder: GestureBuilder::default(),
                        skip_reopen_comp: None,
                        finish: UiFinishKind::RepeatBody {
                            func_id: next_fid,
                            arr,
                            clauses,
                            completed_bodies,
                            remaining_callbacks,
                            outer_env,
                            outer_ctx,
                        },
                    });
                } else if let Some(parent) = frames.last_mut() {
                    push_ui_node(
                        &mut parent.stack,
                        &mut parent.root,
                        UiNode::Repeat {
                            arr,
                            clauses,
                            bodies: completed_bodies,
                        },
                    );
                }
            }
            UiFinishKind::BranchClosure { func_id } => {
                active_funcs.remove(&func_id);
                close_open_comps(&mut done.stack, &mut done.root, &mut done.gesture_builder);
                if let Some(parent) = frames.last_mut() {
                    for c in done.root {
                        push_ui_node(&mut parent.stack, &mut parent.root, c);
                    }
                }
            }
            UiFinishKind::ObserveSubbody { func_id }
            | UiFinishKind::LazyItemDeepRender { func_id } => {
                active_funcs.remove(&func_id);
                let mut stray_gestures = Vec::new();
                done.gesture_builder.flush_into(&mut stray_gestures);
                for g in stray_gestures {
                    attach_attr_to_current_or_last_comp(&mut done.stack, &mut done.root, g);
                }
                if let Some(parent) = frames.last_mut() {
                    parent.stack = done.stack;
                    parent.root = done.root;
                }
            }
        }
    }
    Vec::new()
}

fn push_ui_node(stack: &mut [OpenComp], root: &mut Vec<UiNode>, node: UiNode) {
    if let Some(top) = stack.last_mut() {
        top.children.push(node);
    } else {
        root.push(node);
    }
}

fn flush_self_closing_top(stack: &mut Vec<OpenComp>, root: &mut Vec<UiNode>) {
    if stack
        .last()
        .is_some_and(|c| lookup_arkui_component(&c.name).is_some_and(|spec| spec.atomic))
        && let Some(open) = stack.pop()
    {
        push_ui_node(
            stack,
            root,
            UiNode::Component {
                name: open.name,
                args: open.args,
                attrs: open.attrs,
                children: open.children,
            },
        );
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "ForEach frame builder threads emitter, generator closure, bindings, context, and cycle set"
)]
fn prepare_foreach_frame(
    em: &mut Emitter<'_>,
    gen_expr: &Expr,
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
    is_lazy: bool,
    arr_s: String,
    key_s: Option<String>,
    active_funcs: &mut BTreeSet<FuncId>,
) -> Option<UiBuildFrame> {
    let Expr::Closure { body: fn_id, .. } = resolve_expr(gen_expr, env) else {
        return None;
    };
    let fn_id = *fn_id;
    if em.module().func(fn_id).is_none() || !active_funcs.insert(fn_id) {
        return None;
    }
    let (rf, body) = em.func_nodes(fn_id, false);
    let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
    let item_p = visible
        .first()
        .cloned()
        .unwrap_or_else(|| "item".to_string());
    let idx_p = visible.get(1).cloned();
    let sub_env = build_child_env(env, &rf.params, &body);
    let mut sub_ctx = ctx.clone();
    collect_this_aliases(&body, &mut sub_ctx.this_aliases);
    Some(UiBuildFrame {
        nodes: body.into_iter(),
        pending_leaves: Vec::new().into_iter(),
        env: sub_env,
        ctx: sub_ctx,
        stack: Vec::new(),
        root: Vec::new(),
        gesture_builder: GestureBuilder::default(),
        skip_reopen_comp: None,
        finish: UiFinishKind::ForEach {
            func_id: fn_id,
            is_lazy,
            arr: arr_s,
            item_param: item_p,
            idx_param: idx_p,
            key_gen: key_s,
        },
    })
}

type RepeatFluentStep<'a> = (String, &'a [Expr]);

fn unwind_repeat_chain<'a>(
    root_call: &'a Expr,
    env: &'a BTreeMap<String, Expr>,
) -> Option<(&'a [Expr], Vec<RepeatFluentStep<'a>>)> {
    let mut steps_rev: Vec<RepeatFluentStep<'a>> = Vec::new();
    let mut cur = root_call;
    for _ in 0..32 {
        let Expr::Call { callee, args, .. } = cur else {
            return None;
        };
        let resolved_callee = resolve_expr(callee, env);
        match resolved_callee {
            Expr::Ident(s) | Expr::Temp { name: s, .. } if base_ident(s) == "Repeat" => {
                steps_rev.reverse();
                return Some((args.as_slice(), steps_rev));
            }
            Expr::PropName { name, .. } if name == "Repeat" => {
                steps_rev.reverse();
                return Some((args.as_slice(), steps_rev));
            }
            Expr::PropName { object, name, .. } if is_arkui_repeat_fluent_method(name) => {
                steps_rev.push((name.clone(), args.as_slice()));
                cur = resolve_expr(object, env);
            }
            _ => return None,
        }
    }
    None
}

fn closure_first_param_name(em: &mut Emitter<'_>, fn_id: FuncId, fallback: &str) -> String {
    if em.module().func(fn_id).is_none() {
        return fallback.to_string();
    }
    let pre = em.peek_prepared(fn_id, false);
    let rf = pre.rf();
    let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
    visible
        .first()
        .cloned()
        .unwrap_or_else(|| fallback.to_string())
}

fn try_step_repeat_chain(
    em: &mut Emitter<'_>,
    e: &Expr,
    frame: &mut UiBuildFrame,
    active_funcs: &mut BTreeSet<FuncId>,
) -> Option<Result<Option<UiBuildFrame>, ()>> {
    let (root_args, fluent_steps) = unwind_repeat_chain(e, &frame.env)?;
    let Some(arr_expr) = root_args.first() else {
        return Some(Err(()));
    };
    flush_self_closing_top(&mut frame.stack, &mut frame.root);
    let arr = render_clean_expr(
        em,
        resolve_expr(arr_expr, &frame.env),
        &frame.env,
        &frame.ctx.this_aliases,
        &frame.ctx.decorated_names,
    );

    let mut clauses: Vec<RepeatClauseKind> = Vec::new();
    let mut callbacks: Vec<FuncId> = Vec::new();

    for (mname, sargs) in fluent_steps {
        match mname.as_str() {
            "render" => {}
            "each" => {
                if let Some(cb_arg) = sargs.first()
                    && let Expr::Closure { body: cb_fid, .. } = resolve_expr(cb_arg, &frame.env)
                {
                    let cb_fid = *cb_fid;
                    let param = closure_first_param_name(em, cb_fid, "ri");
                    let body_idx = callbacks.len();
                    callbacks.push(cb_fid);
                    clauses.push(RepeatClauseKind::Each { param, body_idx });
                } else {
                    let args_s = render_call_args_clean(em, sargs, &frame.env, &frame.ctx, false);
                    clauses.push(RepeatClauseKind::Modifier {
                        name: mname,
                        args: args_s,
                    });
                }
            }
            "template" => {
                if sargs.len() >= 2
                    && let Expr::Closure { body: cb_fid, .. } = resolve_expr(&sargs[1], &frame.env)
                {
                    let cb_fid = *cb_fid;
                    let type_arg = render_clean_expr(
                        em,
                        resolve_expr(&sargs[0], &frame.env),
                        &frame.env,
                        &frame.ctx.this_aliases,
                        &frame.ctx.decorated_names,
                    );
                    let param = closure_first_param_name(em, cb_fid, "ri");
                    let opts = sargs.get(2).map(|o| {
                        render_call_args_clean(
                            em,
                            std::slice::from_ref(o),
                            &frame.env,
                            &frame.ctx,
                            false,
                        )
                    });
                    let body_idx = callbacks.len();
                    callbacks.push(cb_fid);
                    clauses.push(RepeatClauseKind::Template {
                        type_arg,
                        param,
                        body_idx,
                        opts,
                    });
                } else {
                    let args_s = render_call_args_clean(em, sargs, &frame.env, &frame.ctx, false);
                    clauses.push(RepeatClauseKind::Modifier {
                        name: mname,
                        args: args_s,
                    });
                }
            }
            _ => {
                let args_s = render_call_args_clean(em, sargs, &frame.env, &frame.ctx, false);
                clauses.push(RepeatClauseKind::Modifier {
                    name: mname,
                    args: args_s,
                });
            }
        }
    }

    let mut cb_iter = callbacks.into_iter();
    let mut completed_bodies: Vec<Vec<UiNode>> = Vec::new();
    while let Some(first_fid) = cb_iter.next() {
        if em.module().func(first_fid).is_some() && active_funcs.insert(first_fid) {
            let (rf, cb_body) = em.func_nodes(first_fid, false);
            let sub_env = build_child_env(&frame.env, &rf.params, &cb_body);
            let mut sub_ctx = frame.ctx.clone();
            collect_this_aliases(&cb_body, &mut sub_ctx.this_aliases);
            return Some(Ok(Some(UiBuildFrame {
                nodes: cb_body.into_iter(),
                pending_leaves: Vec::new().into_iter(),
                env: sub_env,
                ctx: sub_ctx,
                stack: Vec::new(),
                root: Vec::new(),
                gesture_builder: GestureBuilder::default(),
                skip_reopen_comp: None,
                finish: UiFinishKind::RepeatBody {
                    func_id: first_fid,
                    arr,
                    clauses,
                    completed_bodies,
                    remaining_callbacks: cb_iter,
                    outer_env: frame.env.clone(),
                    outer_ctx: frame.ctx.clone(),
                },
            })));
        }
        completed_bodies.push(Vec::new());
    }

    push_ui_node(
        &mut frame.stack,
        &mut frame.root,
        UiNode::Repeat {
            arr,
            clauses,
            bodies: completed_bodies,
        },
    );
    Some(Ok(None))
}

fn step_ui_expr(
    em: &mut Emitter<'_>,
    e: &Expr,
    frame: &mut UiBuildFrame,
    active_funcs: &mut BTreeSet<FuncId>,
) -> Option<UiBuildFrame> {
    let Expr::Call { callee, args, .. } = e else {
        return None;
    };

    // Synthetic `ViewStackProcessor.*`, `If.{create, branchId, pop}`, `Context.animation`,
    // and block-level `Gesture` / `*Gesture` calls.
    if let Some(recv) = receiver_component_name(callee, e, &frame.env)
        && let Some(m) = method_name_of(callee, &frame.env)
    {
        if recv == "ViewStackProcessor"
            && matches!(
                m.as_str(),
                "StartGetAccessRecordingFor"
                    | "StopGetAccessRecording"
                    | "implicitPopBeforeContinue"
                    | "AllocateNewElmtIdForNextComponent"
                    | "GetElmtIdToAccountFor"
                    | "Push"
                    | "Pop"
                    | "visualState"
            )
        {
            return None;
        }
        if recv == "If" && matches!(m.as_str(), "create" | "branchId" | "pop" | "getBranchId") {
            return None;
        }
        if recv == "Context" && m == "animation" {
            if let Some(a0) = args.first()
                && !is_null_or_undef_expr(a0, &frame.env)
            {
                let anim_args = render_call_args_clean(em, args, &frame.env, &frame.ctx, false);
                attach_attr_to_current_or_last_comp(
                    &mut frame.stack,
                    &mut frame.root,
                    ("animation".to_string(), anim_args),
                );
            }
            return None;
        }
        let mut finished_gestures = Vec::new();
        if frame.gesture_builder.try_handle_call(
            em,
            &recv,
            &m,
            args,
            &frame.env,
            &frame.ctx,
            &mut finished_gestures,
        ) {
            for g in finished_gestures {
                attach_attr_to_current_or_last_comp(&mut frame.stack, &mut frame.root, g);
            }
            return None;
        }
    }

    // V2 `Repeat(arr, ...)` fluent chain (`Repeat(...).each(...).render(...)` or without `.render`).
    if let Some(Ok(opt_frame)) = try_step_repeat_chain(em, e, frame, active_funcs) {
        return opt_frame;
    }

    if is_method_named(callee, "observeComponentCreation2", &frame.env)
        || is_method_named(callee, "observeComponentCreation", &frame.env)
    {
        flush_self_closing_top(&mut frame.stack, &mut frame.root);
        if let Some(first) = args.first()
            && let Expr::Closure { body: fn_id, .. } = resolve_expr(first, &frame.env)
        {
            let fn_id = *fn_id;
            let second_meta = args.get(1).map(|a| resolve_expr(a, &frame.env).clone());
            if let Some(skip_comp) = &frame.skip_reopen_comp
                && second_meta
                    .as_ref()
                    .and_then(|m| ident_of(m, &frame.env))
                    .as_deref()
                    == Some(skip_comp.as_str())
            {
                frame.skip_reopen_comp = None;
                return None;
            }
            return step_observe_closure(em, fn_id, second_meta.as_ref(), frame, active_funcs);
        }
    }

    if is_method_named(callee, "observeRecycleComponentCreation", &frame.env) {
        flush_self_closing_top(&mut frame.stack, &mut frame.root);
        if let Some(second) = args.get(1)
            && let Expr::Closure { body: fn_id, .. } = resolve_expr(second, &frame.env)
        {
            let fn_id = *fn_id;
            let first_meta = args.first().map(|a| resolve_expr(a, &frame.env).clone());
            return step_observe_recycle_closure(
                em,
                fn_id,
                first_meta.as_ref(),
                frame,
                active_funcs,
            );
        }
    }

    if is_method_named(callee, "pop", &frame.env) {
        let comp_name = receiver_component_name(callee, e, &frame.env);
        if matches!(
            comp_name.as_deref(),
            Some("If" | "ForEach" | "LazyForEach" | "Repeat" | "ViewStackProcessor" | "Context")
        ) {
            return None;
        }
        flush_self_closing_top(&mut frame.stack, &mut frame.root);
        if let Some(target) = &comp_name {
            if let Some(pos) = frame.stack.iter().rposition(|c| &c.name == target) {
                while frame.stack.len() > pos + 1 {
                    if let Some(inner) = frame.stack.pop() {
                        pop_open_comp_into(inner, &mut frame.stack, &mut frame.root);
                    }
                }
                if let Some(open) = frame.stack.pop() {
                    pop_open_comp_into(open, &mut frame.stack, &mut frame.root);
                }
                return None;
            }
            if is_builtin_arkui_component(target)
                || matches!(
                    target.as_str(),
                    "If" | "ForEach"
                        | "LazyForEach"
                        | "Repeat"
                        | "__Common__"
                        | "ViewStackProcessor"
                        | "Context"
                )
                || ARKUI_GESTURE_TYPES.contains(&target.as_str())
            {
                return None;
            }
        }
    }

    if is_method_named(callee, "create", &frame.env)
        && let Some(comp) = receiver_component_name(callee, e, &frame.env)
        && (comp == "LazyForEach" || comp == "ForEach")
    {
        if comp == "ForEach" && args.is_empty() {
            return None;
        }
        if args.len() >= 4 {
            flush_self_closing_top(&mut frame.stack, &mut frame.root);
            let arr_s = render_clean_expr(
                em,
                resolve_expr(&args[2], &frame.env),
                &frame.env,
                &frame.ctx.this_aliases,
                &frame.ctx.decorated_names,
            );
            let key_s = args.get(4).map(|k| {
                render_clean_expr(
                    em,
                    resolve_expr(k, &frame.env),
                    &frame.env,
                    &frame.ctx.this_aliases,
                    &frame.ctx.decorated_names,
                )
            });
            if let Some(next_frame) = prepare_foreach_frame(
                em,
                &args[3],
                &frame.env,
                &frame.ctx,
                comp == "LazyForEach",
                arr_s,
                key_s,
                active_funcs,
            ) {
                return Some(next_frame);
            }
        }
    }

    if is_method_named(callee, "forEachUpdateFunction", &frame.env) && args.len() >= 3 {
        let arr_s = render_clean_expr(
            em,
            resolve_expr(&args[1], &frame.env),
            &frame.env,
            &frame.ctx.this_aliases,
            &frame.ctx.decorated_names,
        );
        let item_arg = unwrap_foreach_item_gen(&args[2], &frame.env).unwrap_or(&args[2]);
        let key_s = args.get(3).map(|k| {
            render_clean_expr(
                em,
                resolve_expr(k, &frame.env),
                &frame.env,
                &frame.ctx.this_aliases,
                &frame.ctx.decorated_names,
            )
        });
        if let Some(next_frame) = prepare_foreach_frame(
            em,
            item_arg,
            &frame.env,
            &frame.ctx,
            false,
            arr_s,
            key_s,
            active_funcs,
        ) {
            return Some(next_frame);
        }
    }

    if is_method_named(callee, "ifElseBranchUpdateFunction", &frame.env)
        && args.len() >= 2
        && let Expr::Closure { body: br_fn, .. } = resolve_expr(&args[1], &frame.env)
    {
        let br_fn = *br_fn;
        if em.module().func(br_fn).is_some() && active_funcs.insert(br_fn) {
            let (rf, br_body) = em.func_nodes(br_fn, false);
            let sub_env = build_child_env(&frame.env, &rf.params, &br_body);
            let mut sub_ctx = frame.ctx.clone();
            collect_this_aliases(&br_body, &mut sub_ctx.this_aliases);
            return Some(UiBuildFrame {
                nodes: br_body.into_iter(),
                pending_leaves: Vec::new().into_iter(),
                env: sub_env,
                ctx: sub_ctx,
                stack: Vec::new(),
                root: Vec::new(),
                gesture_builder: GestureBuilder::default(),
                skip_reopen_comp: None,
                finish: UiFinishKind::BranchClosure { func_id: br_fn },
            });
        }
        return None;
    }

    // Zero-arg UI closure / `observedDeepRender()` / IIFE unwrapping (plus `skip_reopen_comp`
    // suppression when `deepRenderFunction` re-invokes `itemCreation(elmtId, isInitialRender)`).
    if let Expr::Closure { body: fn_id, .. } = resolve_expr(callee, &frame.env) {
        let fn_id = *fn_id;
        if frame.skip_reopen_comp.is_some() && args.len() == 2 {
            frame.skip_reopen_comp = None;
            return None;
        }
        if args.is_empty()
            && em.module().func(fn_id).is_some()
            && body_has_observe_creation_with_env(em.peek_prepared(fn_id, false).body(), &frame.env)
            && active_funcs.insert(fn_id)
        {
            let (rf, sub_body) = em.func_nodes(fn_id, false);
            let sub_env = build_child_env(&frame.env, &rf.params, &sub_body);
            let mut sub_ctx = frame.ctx.clone();
            collect_this_aliases(&sub_body, &mut sub_ctx.this_aliases);
            return Some(UiBuildFrame {
                nodes: sub_body.into_iter(),
                pending_leaves: Vec::new().into_iter(),
                env: sub_env,
                ctx: sub_ctx,
                stack: std::mem::take(&mut frame.stack),
                root: std::mem::take(&mut frame.root),
                gesture_builder: std::mem::take(&mut frame.gesture_builder),
                skip_reopen_comp: None,
                finish: UiFinishKind::ObserveSubbody { func_id: fn_id },
            });
        }
    }

    let rendered = render_clean_expr(
        em,
        e,
        &frame.env,
        &frame.ctx.this_aliases,
        &frame.ctx.decorated_names,
    );
    if !rendered.is_empty() {
        push_ui_node(
            &mut frame.stack,
            &mut frame.root,
            UiNode::RawStmt(format!("{rendered};")),
        );
    }
    None
}

fn step_observe_recycle_closure(
    em: &mut Emitter<'_>,
    closure_fn: FuncId,
    first_meta: Option<&Expr>,
    parent: &mut UiBuildFrame,
    active_funcs: &mut BTreeSet<FuncId>,
) -> Option<UiBuildFrame> {
    if em.module().func(closure_fn).is_none() || !active_funcs.insert(closure_fn) {
        return None;
    }
    let (rf, body) = em.func_nodes(closure_fn, false);
    let env = build_child_env(&parent.env, &rf.params, &body);
    let mut ctx = parent.ctx.clone();
    collect_this_aliases(&body, &mut ctx.this_aliases);

    let meta_comp = first_meta.and_then(|m| string_lit(Some(m), &env));
    if let Some((child_name, props)) = extract_view_child_from_body(em, &body, &env, &ctx) {
        push_ui_node(
            &mut parent.stack,
            &mut parent.root,
            UiNode::CustomChild {
                name: child_name,
                props,
            },
        );
        active_funcs.remove(&closure_fn);
        return None;
    }
    if let Some(hint_name) = meta_comp
        && !body_has_observe_creation_with_env(&body, &env)
    {
        let props = extract_custom_child_props(em, &body, &env, &ctx);
        push_ui_node(
            &mut parent.stack,
            &mut parent.root,
            UiNode::CustomChild {
                name: clean_component_name(&hint_name),
                props,
            },
        );
        active_funcs.remove(&closure_fn);
        return None;
    }
    if body_has_observe_creation_with_env(&body, &env) {
        return Some(UiBuildFrame {
            nodes: body.into_iter(),
            pending_leaves: Vec::new().into_iter(),
            env,
            ctx,
            stack: std::mem::take(&mut parent.stack),
            root: std::mem::take(&mut parent.root),
            gesture_builder: std::mem::take(&mut parent.gesture_builder),
            skip_reopen_comp: None,
            finish: UiFinishKind::ObserveSubbody {
                func_id: closure_fn,
            },
        });
    }
    active_funcs.remove(&closure_fn);
    None
}

fn step_observe_closure(
    em: &mut Emitter<'_>,
    closure_fn: FuncId,
    second_meta: Option<&Expr>,
    parent: &mut UiBuildFrame,
    active_funcs: &mut BTreeSet<FuncId>,
) -> Option<UiBuildFrame> {
    if em.module().func(closure_fn).is_none() || !active_funcs.insert(closure_fn) {
        return None;
    }
    let (rf, body) = em.func_nodes(closure_fn, false);
    let env = build_child_env(&parent.env, &rf.params, &body);
    let mut ctx = parent.ctx.clone();
    collect_this_aliases(&body, &mut ctx.this_aliases);

    if let Some(meta_name) = custom_child_meta_name(second_meta, &env) {
        let props = extract_custom_child_props(em, &body, &env, &ctx);
        push_ui_node(
            &mut parent.stack,
            &mut parent.root,
            UiNode::CustomChild {
                name: meta_name,
                props,
            },
        );
        active_funcs.remove(&closure_fn);
        return None;
    }
    if let Some((child_name, props)) = extract_view_child_from_body(em, &body, &env, &ctx) {
        push_ui_node(
            &mut parent.stack,
            &mut parent.root,
            UiNode::CustomChild {
                name: child_name,
                props,
            },
        );
        active_funcs.remove(&closure_fn);
        return None;
    }

    let meta_ident = second_meta.and_then(|m| ident_of(m, &env));
    if matches!(
        meta_ident.as_deref(),
        Some("If" | "ForEach" | "LazyForEach" | "Repeat")
    ) || body_calls_comp_create(&body, &env, "If")
    {
        return Some(UiBuildFrame {
            nodes: body.into_iter(),
            pending_leaves: Vec::new().into_iter(),
            env,
            ctx,
            stack: std::mem::take(&mut parent.stack),
            root: std::mem::take(&mut parent.root),
            gesture_builder: std::mem::take(&mut parent.gesture_builder),
            skip_reopen_comp: None,
            finish: UiFinishKind::ObserveSubbody {
                func_id: closure_fn,
            },
        });
    }

    let mut comp_name: Option<String> = meta_ident;
    let mut create_args = String::new();
    let mut attrs: Vec<(String, String)> = Vec::new();
    let mut current_visual_state: Option<String> = None;
    let mut visual_states: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut pending_animation: Option<String> = None;
    let mut gesture_builder = GestureBuilder::default();
    let mut saw_unconditional_pop = false;
    let mut lazy_deep_render_fn: Option<FuncId> = None;

    // Collect bodies to inspect: `body` plus any delegated 2-arg `itemCreation2(elmtId, isInit)` helper closure.
    let mut delegated_bodies: Vec<Vec<SNode>> = Vec::new();
    for n in &body {
        if let SNode::Stmts(leaves) = n {
            for l in leaves {
                if let Leaf::Raw(Stmt::Expr(Expr::Call { callee, args, .. })) = l
                    && args.len() == 2
                    && let Expr::Closure { body: hfid, .. } = resolve_expr(callee, &env)
                    && em.module().func(*hfid).is_some()
                {
                    delegated_bodies.push(em.peek_prepared(*hfid, false).body().to_vec());
                }
            }
        }
    }

    let push_attr = |aname: String,
                     aargs: String,
                     cur_state: &Option<String>,
                     vstates: &mut Vec<(String, Vec<(String, String)>)>,
                     dst_attrs: &mut Vec<(String, String)>| {
        if let Some(st) = cur_state {
            if let Some((_, list)) = vstates.iter_mut().find(|(s, _)| s == st) {
                list.push((aname, aargs));
            } else {
                vstates.push((st.clone(), vec![(aname, aargs)]));
            }
        } else {
            dst_attrs.push((aname, aargs));
        }
    };

    let mut scan_one_body = |em: &mut Emitter<'_>, seq: &[SNode], allow_pop: bool| {
        let mut sstack: Vec<(std::slice::Iter<'_, SNode>, bool)> = vec![(seq.iter(), true)];
        while let Some((iter, unconditional_ref)) = sstack.last_mut() {
            let Some(n) = iter.next() else {
                sstack.pop();
                continue;
            };
            let unconditional = *unconditional_ref;
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        let Leaf::Raw(Stmt::Expr(call_expr @ Expr::Call { callee, args, .. })) = l
                        else {
                            continue;
                        };
                        let Some(mname) = method_name_of(callee, &env) else {
                            continue;
                        };
                        let recv = receiver_component_name(callee, call_expr, &env);
                        if matches!(recv.as_deref(), Some("ViewStackProcessor")) {
                            if mname == "visualState" {
                                let next_state = if args.is_empty()
                                    || args.first().is_some_and(|a| is_null_or_undef_expr(a, &env))
                                {
                                    None
                                } else {
                                    string_lit(args.first(), &env).filter(|s| !s.is_empty())
                                };
                                current_visual_state = next_state;
                                if current_visual_state.is_none() {
                                    if let Some(prev_anim) = pending_animation.take() {
                                        push_attr(
                                            "animation".to_string(),
                                            prev_anim,
                                            &None,
                                            &mut visual_states,
                                            &mut attrs,
                                        );
                                    }
                                    flush_visual_states(&mut visual_states, &mut attrs);
                                }
                            }
                            continue;
                        }
                        if matches!(recv.as_deref(), Some("Context")) {
                            if mname == "animation" {
                                if let Some(prev_anim) = pending_animation.take() {
                                    push_attr(
                                        "animation".to_string(),
                                        prev_anim,
                                        &current_visual_state,
                                        &mut visual_states,
                                        &mut attrs,
                                    );
                                }
                                if let Some(a0) = args.first()
                                    && !is_null_or_undef_expr(a0, &env)
                                {
                                    pending_animation =
                                        Some(render_call_args_clean(em, args, &env, &ctx, false));
                                }
                            }
                            continue;
                        }
                        if let Some(r) = recv.as_deref() {
                            let mut finished_gestures = Vec::new();
                            if gesture_builder.try_handle_call(
                                em,
                                r,
                                &mname,
                                args,
                                &env,
                                &ctx,
                                &mut finished_gestures,
                            ) {
                                for (gmod, gargs) in finished_gestures {
                                    push_attr(
                                        gmod,
                                        gargs,
                                        &current_visual_state,
                                        &mut visual_states,
                                        &mut attrs,
                                    );
                                }
                                continue;
                            }
                        }
                        if comp_name.is_none() {
                            comp_name = recv.clone();
                        }
                        if recv.is_some() && recv == comp_name {
                            match mname.as_str() {
                                "create" | "createWithLabel" | "createWithChild" => {
                                    let effective_args = if matches!(
                                        comp_name.as_deref(),
                                        Some("ListItem" | "GridItem" | "FlowItem" | "StepperItem")
                                    ) && args.len() >= 2
                                        && matches!(
                                            resolve_expr(&args[0], &env),
                                            Expr::Closure { .. }
                                        )
                                        && matches!(
                                            resolve_expr(&args[1], &env),
                                            Expr::Lit(Lit::Bool(_))
                                        ) {
                                        if let Expr::Closure { body: dfid, .. } =
                                            resolve_expr(&args[0], &env)
                                            && em.module().func(*dfid).is_some()
                                            && body_has_observe_creation_with_env(
                                                em.peek_prepared(*dfid, false).body(),
                                                &env,
                                            )
                                        {
                                            lazy_deep_render_fn = Some(*dfid);
                                        }
                                        &args[2..]
                                    } else {
                                        args.as_slice()
                                    };
                                    create_args = render_call_args_clean(
                                        em,
                                        effective_args,
                                        &env,
                                        &ctx,
                                        true,
                                    );
                                }
                                "pop" => {
                                    if allow_pop && unconditional {
                                        saw_unconditional_pop = true;
                                    }
                                }
                                attr => {
                                    let attr_args =
                                        render_call_args_clean(em, args, &env, &ctx, false);
                                    push_attr(
                                        attr.to_string(),
                                        attr_args,
                                        &current_visual_state,
                                        &mut visual_states,
                                        &mut attrs,
                                    );
                                }
                            }
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                    sstack.push((b.iter(), unconditional));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    sstack.push((otherwise.iter(), false));
                    sstack.push((then.iter(), false));
                }
                SNode::Try { body: b, .. } => sstack.push((b.iter(), unconditional)),
                _ => {}
            }
        }
    };

    for dbody in &delegated_bodies {
        scan_one_body(em, dbody, false);
    }
    scan_one_body(em, &body, true);

    {
        let mut trailing_gestures = Vec::new();
        gesture_builder.flush_into(&mut trailing_gestures);
        for (gmod, gargs) in trailing_gestures {
            push_attr(
                gmod,
                gargs,
                &current_visual_state,
                &mut visual_states,
                &mut attrs,
            );
        }
        if let Some(prev_anim) = pending_animation.take() {
            push_attr(
                "animation".to_string(),
                prev_anim,
                &current_visual_state,
                &mut visual_states,
                &mut attrs,
            );
        }
        flush_visual_states(&mut visual_states, &mut attrs);
    }

    if let Some(name) = comp_name {
        if matches!(name.as_str(), "ForEach" | "LazyForEach" | "Repeat") {
            return Some(UiBuildFrame {
                nodes: body.into_iter(),
                pending_leaves: Vec::new().into_iter(),
                env,
                ctx,
                stack: std::mem::take(&mut parent.stack),
                root: std::mem::take(&mut parent.root),
                gesture_builder: std::mem::take(&mut parent.gesture_builder),
                skip_reopen_comp: None,
                finish: UiFinishKind::ObserveSubbody {
                    func_id: closure_fn,
                },
            });
        }
        let open = OpenComp {
            name: name.clone(),
            args: create_args,
            attrs,
            children: Vec::new(),
        };
        if let Some(deep_fid) = lazy_deep_render_fn
            && !saw_unconditional_pop
            && !active_funcs.contains(&deep_fid)
            && active_funcs.insert(deep_fid)
        {
            active_funcs.remove(&closure_fn);
            parent.stack.push(open);
            let (drf, dbody) = em.func_nodes(deep_fid, false);
            let sub_env = build_child_env(&env, &drf.params, &dbody);
            let mut sub_ctx = ctx;
            collect_this_aliases(&dbody, &mut sub_ctx.this_aliases);
            return Some(UiBuildFrame {
                nodes: dbody.into_iter(),
                pending_leaves: Vec::new().into_iter(),
                env: sub_env,
                ctx: sub_ctx,
                stack: std::mem::take(&mut parent.stack),
                root: std::mem::take(&mut parent.root),
                gesture_builder: std::mem::take(&mut parent.gesture_builder),
                skip_reopen_comp: Some(name),
                finish: UiFinishKind::LazyItemDeepRender { func_id: deep_fid },
            });
        }
        if saw_unconditional_pop {
            pop_open_comp_into(open, &mut parent.stack, &mut parent.root);
        } else {
            parent.stack.push(open);
        }
    }
    active_funcs.remove(&closure_fn);
    None
}

pub(super) fn method_name_of(callee: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(callee, env) {
        Expr::PropName { name, .. } => Some(name.clone()),
        Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(base_ident(s).to_string()),
        _ => None,
    }
}

pub(super) fn receiver_component_name(
    callee: &Expr,
    whole_call: &Expr,
    env: &BTreeMap<String, Expr>,
) -> Option<String> {
    if let Expr::PropName { object, .. } = resolve_expr(callee, env)
        && let Some(id) = ident_of(object, env)
    {
        return Some(id);
    }
    if let Expr::Call { this: Some(t), .. } = whole_call
        && let Some(id) = ident_of(t, env)
    {
        return Some(id);
    }
    None
}

fn body_calls_comp_create(nodes: &[SNode], env: &BTreeMap<String, Expr>, comp: &str) -> bool {
    let mut hit = false;
    walk_ctor_stmts(nodes, &mut |s| {
        if let Stmt::Expr(call @ Expr::Call { callee, .. }) = s
            && is_method_named(callee, "create", env)
            && receiver_component_name(callee, call, env).as_deref() == Some(comp)
        {
            hit = true;
        }
    });
    hit
}

fn custom_child_meta_name(meta: Option<&Expr>, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(meta?, env) {
        Expr::ObjectBuild { entries } => {
            for e in entries {
                if let ObjEntry::KeyValue(Lit::String(k), v) = e
                    && k == "name"
                    && let Expr::Lit(Lit::String(s)) = resolve_expr(v, env)
                {
                    return Some(s.clone());
                }
            }
            None
        }
        Expr::ObjectLit { entries } => {
            for (k, v) in entries {
                if let (Lit::String(ks), Lit::String(vs)) = (k, v)
                    && ks == "name"
                {
                    return Some(vs.clone());
                }
            }
            None
        }
        _ => None,
    }
}

fn collect_obj_prop_stores(nodes: &[SNode]) -> BTreeMap<String, Vec<(String, Expr)>> {
    let mut map: BTreeMap<String, Vec<(String, Expr)>> = BTreeMap::new();
    walk_ctor_stmts(nodes, &mut |s| {
        if let Stmt::StoreProp {
            object,
            name,
            value,
            ..
        } = s
            && let Some(ovar) = raw_ident_of(object)
        {
            map.entry(ovar)
                .or_default()
                .push((name.clone(), value.clone()));
        }
    });
    map
}

fn peel_new_child_expr<'a>(
    raw: &'a Expr,
    env: &'a BTreeMap<String, Expr>,
) -> Option<(&'a Expr, &'a [Expr])> {
    let mut stack = vec![resolve_expr(raw, env)];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Call {
                callee,
                args,
                kind: CallKind::New,
                ..
            } => {
                if let Some(cname) = ident_of(callee, env)
                    && classify_arkui_v1_wrapper(&cname).is_none()
                    && !is_builtin_arkui_component(&cname)
                {
                    return Some((callee.as_ref(), args.as_slice()));
                }
            }
            Expr::Conditional {
                then_expr,
                else_expr,
                ..
            } => {
                stack.push(resolve_expr(else_expr, env));
                stack.push(resolve_expr(then_expr, env));
            }
            Expr::Logical {
                op: LogicalOp::Or | LogicalOp::Nullish,
                left,
                right,
            } => {
                stack.push(resolve_expr(right, env));
                stack.push(resolve_expr(left, env));
            }
            _ => {}
        }
    }
    None
}

fn collect_v2_init_param_props(
    em: &mut Emitter<'_>,
    body: &[SNode],
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> Option<String> {
    let mut ordered_keys: Vec<String> = Vec::new();
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    walk_ctor_stmts(body, &mut |s| {
        if let Stmt::Expr(Expr::Call { callee, args, .. }) = s
            && (is_method_named(callee, "initParam", env)
                || is_method_named(callee, "updateParam", env))
            && args.len() >= 2
            && let Some(prop_name) = string_lit(args.first(), env)
        {
            let val_s = render_clean_expr(
                em,
                resolve_expr(&args[1], env),
                env,
                &ctx.this_aliases,
                &ctx.decorated_names,
            );
            if !values.contains_key(&prop_name) {
                ordered_keys.push(prop_name.clone());
            }
            values.insert(prop_name, val_s);
        }
    });
    (!ordered_keys.is_empty()).then(|| format_kv_map(ordered_keys, values))
}

fn extract_custom_child_props(
    em: &mut Emitter<'_>,
    body: &[SNode],
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> Option<String> {
    let obj_stores = collect_obj_prop_stores(body);
    let mut new_props: Option<String> = None;
    let mut update_props: Option<String> = None;
    walk_leaves(body, &mut |leaf| {
        let bound_val = match leaf {
            Leaf::Decl { value: Some(v), .. }
            | Leaf::Assign { value: v, .. }
            | Leaf::Raw(
                Stmt::Declare { value: v, .. }
                | Stmt::LexStore { value: v, .. }
                | Stmt::PhiAssign { value: v, .. },
            ) => Some(v),
            _ => None,
        };
        if let Some(v) = bound_val
            && new_props.is_none()
            && let Some((_, args)) = peel_new_child_expr(v, env)
            && let Some(arg1) = args.get(1)
        {
            new_props = render_props_object(em, arg1, &obj_stores, env, ctx).filter(|p| p != "{}");
        }
        if let Leaf::Raw(Stmt::Expr(Expr::Call { callee, args, .. })) = leaf {
            if new_props.is_none()
                && (is_method_named(callee, "create", env)
                    || is_method_named(callee, "createRecycle", env))
                && let Some(first) = args.first()
                && let Some((_, new_args)) = peel_new_child_expr(first, env)
                && let Some(arg1) = new_args.get(1)
            {
                new_props =
                    render_props_object(em, arg1, &obj_stores, env, ctx).filter(|p| p != "{}");
            }
            if update_props.is_none()
                && (is_method_named(callee, "updateStateVarsOfChildByElmtId", env)
                    || is_method_named(callee, "resetStateVarsOnReuse", env))
                && let Some(arg1) = args.get(1).or_else(|| args.first())
            {
                update_props =
                    render_props_object(em, arg1, &obj_stores, env, ctx).filter(|p| p != "{}");
            }
        }
    });
    new_props
        .or(update_props)
        .or_else(|| collect_v2_init_param_props(em, body, env, ctx))
}

fn extract_view_child_from_body(
    em: &mut Emitter<'_>,
    body: &[SNode],
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> Option<(String, Option<String>)> {
    let obj_stores = collect_obj_prop_stores(body);
    let mut bound_found: Option<(String, Option<String>)> = None;
    let mut create_found: Option<(String, Option<String>)> = None;
    let mut saw_view_create = false;
    walk_leaves(body, &mut |leaf| {
        let bound_val = match leaf {
            Leaf::Decl { value: Some(v), .. }
            | Leaf::Assign { value: v, .. }
            | Leaf::Raw(
                Stmt::Declare { value: v, .. }
                | Stmt::LexStore { value: v, .. }
                | Stmt::PhiAssign { value: v, .. },
            ) => Some(v),
            _ => None,
        };
        if bound_found.is_none()
            && let Some(v) = bound_val
            && let Some((callee, args)) = peel_new_child_expr(v, env)
            && let Some(cname) = ident_of(callee, env)
            && classify_arkui_v1_wrapper(&cname).is_none()
            && cname != "CustomDialogController"
        {
            let props = args
                .get(1)
                .and_then(|a| render_props_object(em, a, &obj_stores, env, ctx))
                .filter(|p| p != "{}");
            bound_found = Some((clean_component_name(&cname), props));
        }
        if let Leaf::Raw(Stmt::Expr(call @ Expr::Call { callee, args, .. })) = leaf
            && (is_method_named(callee, "create", env)
                || is_method_named(callee, "createRecycle", env))
            && matches!(
                receiver_component_name(callee, call, env).as_deref(),
                Some("ViewPU" | "View" | "ViewV2" | "PUV2ViewBase")
            )
        {
            saw_view_create = true;
            if create_found.is_none()
                && let Some(first) = args.first()
                && let Some((new_callee, new_args)) = peel_new_child_expr(first, env)
                && let Some(cname) = ident_of(new_callee, env)
                && classify_arkui_v1_wrapper(&cname).is_none()
                && cname != "CustomDialogController"
            {
                let props = new_args
                    .get(1)
                    .and_then(|a| render_props_object(em, a, &obj_stores, env, ctx))
                    .filter(|p| p != "{}");
                create_found = Some((clean_component_name(&cname), props));
            }
        }
    });
    if !saw_view_create {
        return None;
    }
    let found = create_found.or(bound_found);
    if let Some((cname, None)) = found {
        let init_props = collect_v2_init_param_props(em, body, env, ctx);
        Some((cname, init_props))
    } else {
        found
    }
}
