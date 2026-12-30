//! Declarative ArkTS widget, property-bag, modifier, and expression emission (`0` recursion).

use std::collections::{BTreeMap, BTreeSet};

use erek_decompile::sugar::{
    Emitter, Expr, Leaf, Lit, ObjEntry, SNode, Stmt, is_legal_ident, leaf_exprs, push_expr_children,
};

use super::fields::{ArkUiExprCtx, resolve_expr};
use super::raw_ident_of;
use super::ui_node::{RepeatClauseKind, UiNode};

enum PropValSrc<'a> {
    Lit(&'a Lit),
    Expr(&'a Expr),
}

struct PropFrame<'a> {
    pending: std::vec::IntoIter<(String, PropValSrc<'a>)>,
    ordered_keys: Vec<String>,
    values: BTreeMap<String, String>,
    pop_ident: Option<String>,
    parent_key: Option<String>,
}

fn try_make_prop_frame<'a>(
    raw_e: &'a Expr,
    obj_stores: &'a BTreeMap<String, Vec<(String, Expr)>>,
    env: &'a BTreeMap<String, Expr>,
    active_objs: &mut BTreeSet<String>,
    parent_key: Option<String>,
) -> Option<PropFrame<'a>> {
    let raw_id = raw_ident_of(raw_e);
    if let Some(id) = &raw_id
        && active_objs.contains(id)
    {
        return None;
    }
    let e = resolve_expr(raw_e, env);
    let extra = raw_id.as_ref().and_then(|id| obj_stores.get(id));
    match e {
        Expr::ObjectBuild { entries } => {
            let pop_ident = raw_id.filter(|id| obj_stores.contains_key(id));
            if let Some(id) = &pop_ident {
                active_objs.insert(id.clone());
            }
            let mut items: Vec<(String, PropValSrc<'a>)> = Vec::new();
            for entry in entries {
                if let ObjEntry::KeyValue(Lit::String(k), value) = entry {
                    items.push((k.clone(), PropValSrc::Expr(resolve_expr(value, env))));
                }
            }
            if let Some(stores) = extra {
                for (k, value) in stores {
                    items.push((k.clone(), PropValSrc::Expr(value)));
                }
            }
            Some(PropFrame {
                pending: items.into_iter(),
                ordered_keys: Vec::new(),
                values: BTreeMap::new(),
                pop_ident,
                parent_key,
            })
        }
        Expr::ObjectLit { entries } => {
            let pop_ident = raw_id.filter(|id| obj_stores.contains_key(id));
            if let Some(id) = &pop_ident {
                active_objs.insert(id.clone());
            }
            let mut items: Vec<(String, PropValSrc<'a>)> = Vec::new();
            for (k, v) in entries {
                if let Lit::String(ks) = k {
                    items.push((ks.clone(), PropValSrc::Lit(v)));
                }
            }
            if let Some(stores) = extra {
                for (k, value) in stores {
                    items.push((k.clone(), PropValSrc::Expr(value)));
                }
            }
            Some(PropFrame {
                pending: items.into_iter(),
                ordered_keys: Vec::new(),
                values: BTreeMap::new(),
                pop_ident,
                parent_key,
            })
        }
        _ => None,
    }
}

fn render_leaf_prop_val(
    em: &mut Emitter<'_>,
    rv: &Expr,
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> String {
    if let Expr::PropName { object, name, .. } = rv
        && is_this_alias_expr(object, env, &ctx.this_aliases)
    {
        if !name.starts_with("__ob_")
            && let Some(prop) = name.strip_prefix("__")
            && !prop.is_empty()
            && (ctx.decorated_names.is_empty() || ctx.decorated_names.contains(prop))
        {
            return format!("${prop}");
        }
        if ctx.link_names.contains(name) {
            return format!("${name}");
        }
    }
    render_clean_expr(em, rv, env, &ctx.this_aliases, &ctx.decorated_names)
}

pub(super) fn render_props_object(
    em: &mut Emitter<'_>,
    raw_e: &Expr,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
) -> Option<String> {
    let mut active_objs = BTreeSet::new();
    let Some(root_frame) = try_make_prop_frame(raw_e, obj_stores, env, &mut active_objs, None)
    else {
        let e = resolve_expr(raw_e, env);
        return Some(render_clean_expr(
            em,
            e,
            env,
            &ctx.this_aliases,
            &ctx.decorated_names,
        ));
    };

    let mut frames = vec![root_frame];
    let mut completed: Option<(String, String)> = None;

    while let Some(top) = frames.last_mut() {
        if let Some((k, v_str)) = completed.take() {
            if !top.values.contains_key(&k) {
                top.ordered_keys.push(k.clone());
            }
            top.values.insert(k, v_str);
        }
        if let Some((k, src)) = top.pending.next() {
            match src {
                PropValSrc::Lit(lit) => {
                    let vs = em.render_lit_js(lit);
                    if !top.values.contains_key(&k) {
                        top.ordered_keys.push(k.clone());
                    }
                    top.values.insert(k, vs);
                }
                PropValSrc::Expr(raw_rv) => {
                    let rv = resolve_expr(raw_rv, env);
                    if matches!(rv, Expr::ObjectBuild { .. } | Expr::ObjectLit { .. })
                        && let Some(child_frame) = try_make_prop_frame(
                            raw_rv,
                            obj_stores,
                            env,
                            &mut active_objs,
                            Some(k.clone()),
                        )
                    {
                        frames.push(child_frame);
                    } else {
                        let vs = render_leaf_prop_val(em, rv, env, ctx);
                        if !top.values.contains_key(&k) {
                            top.ordered_keys.push(k.clone());
                        }
                        top.values.insert(k, vs);
                    }
                }
            }
            continue;
        }

        let Some(done) = frames.pop() else {
            break;
        };
        if let Some(id) = done.pop_ident {
            active_objs.remove(&id);
        }
        let formatted = format_kv_map(done.ordered_keys, done.values);
        match done.parent_key {
            None => return Some(formatted),
            Some(pk) => completed = Some((pk, formatted)),
        }
    }
    None
}

pub(super) fn is_this_alias_expr(
    e: &Expr,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> bool {
    match e {
        Expr::Ident(s) | Expr::Temp { name: s, .. } if this_aliases.contains(s) => true,
        _ => match resolve_expr(e, env) {
            Expr::Ident(s) | Expr::Temp { name: s, .. } => this_aliases.contains(s),
            _ => false,
        },
    }
}

pub(super) fn format_kv_map(
    ordered_keys: Vec<String>,
    mut values: BTreeMap<String, String>,
) -> String {
    if ordered_keys.is_empty() {
        return "{}".to_string();
    }
    let parts: Vec<String> = ordered_keys
        .into_iter()
        .filter_map(|k| {
            let v = values.remove(&k)?;
            if is_legal_ident(&k) {
                Some(format!("{k}: {v}"))
            } else {
                Some(format!("{}: {v}", erek_decompile::sugar::render_string(&k)))
            }
        })
        .collect();
    format!("{{ {} }}", parts.join(", "))
}

pub(super) fn unwrap_foreach_item_gen<'a>(
    e: &'a Expr,
    env: &'a BTreeMap<String, Expr>,
) -> Option<&'a Expr> {
    let resolved = resolve_expr(e, env);
    if let Expr::Closure { .. } = resolved {
        return Some(resolved);
    }
    if let Expr::ObjectBuild { entries } = resolved {
        for entry in entries {
            if let ObjEntry::KeyValue(_, value) = entry
                && matches!(resolve_expr(value, env), Expr::Closure { .. })
            {
                return Some(resolve_expr(value, env));
            }
        }
    }
    None
}

pub(super) fn render_call_args_clean(
    em: &mut Emitter<'_>,
    args: &[Expr],
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
    strip_nav_meta: bool,
) -> String {
    let mut rendered = Vec::new();
    for (idx, a) in args.iter().enumerate() {
        let ra = resolve_expr(a, env);
        if strip_nav_meta && idx == 1 && is_navigation_meta_obj(ra) {
            continue;
        }
        if matches!(ra, Expr::ObjectBuild { .. } | Expr::ObjectLit { .. })
            && let Some(obj_s) = render_props_object(em, a, &BTreeMap::new(), env, ctx)
        {
            rendered.push(obj_s);
            continue;
        }
        rendered.push(render_clean_expr(
            em,
            ra,
            env,
            &ctx.this_aliases,
            &ctx.decorated_names,
        ));
    }
    rendered.join(", ")
}

fn is_navigation_meta_obj(e: &Expr) -> bool {
    match e {
        Expr::ObjectBuild { entries } => entries.iter().any(|entry| {
            matches!(
                entry,
                ObjEntry::KeyValue(Lit::String(k), _) if k == "isUserCreateStack" || k == "pagePath"
            )
        }),
        Expr::ObjectLit { entries } => entries.iter().any(
            |(k, _)| matches!(k, Lit::String(ks) if ks == "isUserCreateStack" || ks == "pagePath"),
        ),
        _ => false,
    }
}

fn strip_backing_prefix<'a>(raw: &'a str, decorated_names: &BTreeSet<String>) -> Option<&'a str> {
    if let Some(s) = raw.strip_prefix("__ob_") {
        (!s.is_empty() && (decorated_names.is_empty() || decorated_names.contains(s))).then_some(s)
    } else if let Some(s) = raw.strip_prefix("__") {
        (!s.is_empty() && (decorated_names.is_empty() || decorated_names.contains(s))).then_some(s)
    } else {
        None
    }
}

fn rewrite_arkui_expr_in_place(
    root: &mut Expr,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    decorated_names: &BTreeSet<String>,
) {
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if is_this_alias_expr(cur, env, this_aliases) {
            *cur = Expr::Ident("this".to_string());
            continue;
        }
        // Expand synthetic Stage-A SSA literal/ident temporaries (`Expr::Temp` -> `Expr::Lit`/`Expr::Ident`)
        // so field/UI array, object, and `new Foo()` initializers don't leak `v4` or `Foo$1` SSA temps.
        if let Expr::Temp { name, .. } = cur
            && let Some(bound @ (Expr::Lit(_) | Expr::Ident(_))) = env.get(name)
        {
            *cur = bound.clone();
            continue;
        }
        // Unwrap V1 `this.__prop.get()` (including via a local `const __prop = this.__prop`
        // SSA temporary) into `this.prop`.
        if let Expr::Call { callee, args, .. } = cur
            && args.is_empty()
            && let Expr::PropName {
                object: get_recv,
                name: mname,
                ..
            } = resolve_expr(callee, env)
            && mname == "get"
            && let Expr::PropName {
                object: this_obj,
                name: backing_prop,
                ..
            } = resolve_expr(get_recv, env)
            && is_this_alias_expr(this_obj, env, this_aliases)
            && let Some(stripped) = strip_backing_prefix(backing_prop, decorated_names)
        {
            let clean = stripped.to_string();
            *cur = Expr::PropName {
                object: Box::new(Expr::Ident("this".to_string())),
                dot_legal: is_legal_ident(&clean),
                name: clean,
            };
            continue;
        }
        if let Expr::PropName {
            object,
            name,
            dot_legal,
        } = cur
            && is_this_alias_expr(object, env, this_aliases)
        {
            **object = Expr::Ident("this".to_string());
            if let Some(stripped) = strip_backing_prefix(name, decorated_names) {
                let clean = stripped.to_string();
                *dot_legal = is_legal_ident(&clean);
                *name = clean;
            }
            continue;
        }
        stack.extend(erek_decompile::sugar::expr_children_mut(cur));
    }
}

/// AST-level rewrite of ArkUI `this` capture aliases and observed `__prop` /
/// `__ob_prop` backing accesses BEFORE printing (`#87.6`): string literals and
/// `new.target` are never modified.
fn rewrite_arkui_expr(
    root: &Expr,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    decorated_names: &BTreeSet<String>,
) -> Expr {
    let mut cloned = root.clone();
    rewrite_arkui_expr_in_place(&mut cloned, env, this_aliases, decorated_names);
    cloned
}

/// Return `true` if `nodes` contains any `__ob_<prop>` property read or store
/// for `prop` in `ob_names`.
pub(super) fn nodes_mention_ob_prop<'a>(nodes: &'a [SNode], ob_names: &BTreeSet<String>) -> bool {
    fn expr_mentions<'a>(
        root: &'a Expr,
        estack: &mut Vec<&'a Expr>,
        ob_names: &BTreeSet<String>,
    ) -> bool {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            if let Expr::PropName { name, .. } = cur
                && let Some(s) = name.strip_prefix("__ob_")
                && ob_names.contains(s)
            {
                return true;
            }
            push_expr_children(cur, estack);
        }
        false
    }

    if ob_names.is_empty() {
        return false;
    }
    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut nstack: Vec<&'a [SNode]> = vec![nodes];
    while let Some(seq) = nstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(Stmt::StoreProp { name, .. }) = l
                            && let Some(s) = name.strip_prefix("__ob_")
                            && ob_names.contains(s)
                        {
                            return true;
                        }
                        for e in leaf_exprs(l) {
                            if expr_mentions(e, &mut estack, ob_names) {
                                return true;
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_mentions(cond, &mut estack, ob_names) {
                        return true;
                    }
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond
                        .as_ref()
                        .is_some_and(|c| expr_mentions(c, &mut estack, ob_names))
                    {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_mentions(cond, &mut estack, ob_names) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if expr_mentions(iter, &mut estack, ob_names) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_mentions(obj, &mut estack, ob_names) {
                        return true;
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
                    if expr_mentions(disc, &mut estack, ob_names) {
                        return true;
                    }
                    for c in cases {
                        for t in &c.tests {
                            if expr_mentions(t, &mut estack, ob_names) {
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

/// Iteratively rewrite `this.__ob_<prop>` reads and stores into `this.<prop>`
/// across `nodes` for `prop` in `ob_names`.
pub(super) fn rewrite_ob_props_in_nodes(
    nodes: &mut [SNode],
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    ob_names: &BTreeSet<String>,
) {
    if ob_names.is_empty() {
        return;
    }
    let rewrite_e = |e: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![e];
        while let Some(cur) = stack.pop() {
            if let Expr::PropName {
                object,
                name,
                dot_legal,
            } = cur
                && is_this_alias_expr(object, env, this_aliases)
                && let Some(s) = name.strip_prefix("__ob_")
                && ob_names.contains(s)
            {
                **object = Expr::Ident("this".to_string());
                let clean = s.to_string();
                *dot_legal = is_legal_ident(&clean);
                *name = clean;
                continue;
            }
            stack.extend(erek_decompile::sugar::expr_children_mut(cur));
        }
    };

    let mut nstack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(seq) = nstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { value: Some(v), .. }
                            | Leaf::Assign { value: v, .. }
                            | Leaf::Destructure { obj: v, .. }
                            | Leaf::ObjDestructure { obj: v, .. } => rewrite_e(v),
                            Leaf::Decl { value: None, .. } => {}
                            Leaf::Raw(s) => match s {
                                Stmt::StoreProp {
                                    object,
                                    name,
                                    dot_legal,
                                    value,
                                    ..
                                } => {
                                    rewrite_e(value);
                                    if is_this_alias_expr(object, env, this_aliases)
                                        && let Some(stripped) = name.strip_prefix("__ob_")
                                        && ob_names.contains(stripped)
                                    {
                                        *object = Expr::Ident("this".to_string());
                                        let clean = stripped.to_string();
                                        *dot_legal = is_legal_ident(&clean);
                                        *name = clean;
                                    } else {
                                        rewrite_e(object);
                                    }
                                }
                                Stmt::Declare { value: v, .. }
                                | Stmt::PhiAssign { value: v, .. }
                                | Stmt::Expr(v)
                                | Stmt::LexStore { value: v, .. }
                                | Stmt::GlobalStore { value: v, .. }
                                | Stmt::ModuleStore { value: v, .. }
                                | Stmt::Throw(v)
                                | Stmt::ThrowIfNotObject { value: v, .. }
                                | Stmt::Return(Some(v)) => rewrite_e(v),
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
                                    rewrite_e(object);
                                    rewrite_e(k);
                                    rewrite_e(value);
                                }
                                Stmt::DefineMethod { object, func, .. } => {
                                    rewrite_e(object);
                                    rewrite_e(func);
                                }
                                Stmt::StorePrivate { object, value, .. } => {
                                    rewrite_e(object);
                                    rewrite_e(value);
                                }
                                Stmt::StoreSuper { key, value, .. } => {
                                    if let Some(k) = key {
                                        rewrite_e(k);
                                    }
                                    rewrite_e(value);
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
                    rewrite_e(cond);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        rewrite_e(c);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    rewrite_e(cond);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    rewrite_e(iter);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    rewrite_e(obj);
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
                        nstack.push(&mut c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    rewrite_e(disc);
                    for c in cases {
                        for t in &mut c.tests {
                            rewrite_e(t);
                        }
                        nstack.push(&mut c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

pub(super) fn render_clean_expr(
    em: &mut Emitter<'_>,
    e: &Expr,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    decorated_names: &BTreeSet<String>,
) -> String {
    let rewritten = rewrite_arkui_expr(e, env, this_aliases, decorated_names);
    em.estr(&rewritten)
}

fn indent_multiline(s: &str, line_prefix: &str) -> String {
    let mut lines = s.lines();
    let Some(first) = lines.next() else {
        return String::new();
    };
    let mut out = first.to_string();
    for line in lines {
        out.push('\n');
        out.push_str(line_prefix);
        out.push_str(line);
    }
    out
}

pub(super) fn render_ui_nodes(nodes: &[UiNode], indent: usize, out: &mut String) {
    enum RenderTask<'a> {
        Nodes { slice: &'a [UiNode], indent: usize },
        Raw(String),
    }

    let mut stack = vec![RenderTask::Nodes {
        slice: nodes,
        indent,
    }];
    while let Some(task) = stack.pop() {
        match task {
            RenderTask::Raw(s) => out.push_str(&s),
            RenderTask::Nodes { slice, indent } => {
                let Some((node, rest)) = slice.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    stack.push(RenderTask::Nodes {
                        slice: rest,
                        indent,
                    });
                }
                let pad = "  ".repeat(indent);
                match node {
                    UiNode::Component {
                        name,
                        args,
                        attrs,
                        children,
                    } => {
                        let attr_pad = format!("{pad}  ");
                        if children.is_empty() {
                            out.push_str(&format!("{pad}{name}({args})"));
                            for (aname, aargs) in attrs {
                                out.push_str(&format!(
                                    "\n{pad}  .{aname}({})",
                                    indent_multiline(aargs, &attr_pad)
                                ));
                            }
                            out.push('\n');
                        } else {
                            out.push_str(&format!("{pad}{name}({args}) {{\n"));
                            let mut close = format!("{pad}}}");
                            for (aname, aargs) in attrs {
                                close.push_str(&format!(
                                    "\n{pad}  .{aname}({})",
                                    indent_multiline(aargs, &attr_pad)
                                ));
                            }
                            close.push('\n');
                            stack.push(RenderTask::Raw(close));
                            stack.push(RenderTask::Nodes {
                                slice: children,
                                indent: indent + 1,
                            });
                        }
                    }
                    UiNode::CustomChild { name, props } => match props {
                        Some(p) => out.push_str(&format!("{pad}{name}({p})\n")),
                        None => out.push_str(&format!("{pad}{name}()\n")),
                    },
                    UiNode::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        out.push_str(&format!("{pad}if ({cond}) {{\n"));
                        if else_body.is_empty() {
                            stack.push(RenderTask::Raw(format!("{pad}}}\n")));
                            stack.push(RenderTask::Nodes {
                                slice: then_body,
                                indent: indent + 1,
                            });
                        } else {
                            stack.push(RenderTask::Raw(format!("{pad}}}\n")));
                            stack.push(RenderTask::Nodes {
                                slice: else_body,
                                indent: indent + 1,
                            });
                            stack.push(RenderTask::Raw(format!("{pad}}} else {{\n")));
                            stack.push(RenderTask::Nodes {
                                slice: then_body,
                                indent: indent + 1,
                            });
                        }
                    }
                    UiNode::ForEach {
                        is_lazy,
                        arr,
                        item_param,
                        idx_param,
                        body,
                        key_gen,
                    } => {
                        let kw = if *is_lazy { "LazyForEach" } else { "ForEach" };
                        let params = match idx_param {
                            Some(ix) => format!("({item_param}, {ix})"),
                            None => format!("({item_param})"),
                        };
                        out.push_str(&format!("{pad}{kw}({arr}, {params} => {{\n"));
                        let close = match key_gen {
                            Some(k) => format!("{pad}}}, {})\n", indent_multiline(k, &pad)),
                            None => format!("{pad}}})\n"),
                        };
                        stack.push(RenderTask::Raw(close));
                        stack.push(RenderTask::Nodes {
                            slice: body,
                            indent: indent + 1,
                        });
                    }
                    UiNode::Repeat {
                        arr,
                        clauses,
                        bodies,
                    } => {
                        out.push_str(&format!("{pad}Repeat({arr})"));
                        if clauses.is_empty() {
                            out.push('\n');
                        } else {
                            let clause_pad = format!("{pad}  ");
                            stack.push(RenderTask::Raw("\n".to_string()));
                            for clause in clauses.iter().rev() {
                                match clause {
                                    RepeatClauseKind::Each { param, body_idx } => {
                                        stack.push(RenderTask::Raw(format!("{pad}  }})")));
                                        if let Some(body) = bodies.get(*body_idx) {
                                            stack.push(RenderTask::Nodes {
                                                slice: body,
                                                indent: indent + 2,
                                            });
                                        }
                                        stack.push(RenderTask::Raw(format!(
                                            "\n{pad}  .each(({param}) => {{\n"
                                        )));
                                    }
                                    RepeatClauseKind::Template {
                                        type_arg,
                                        param,
                                        body_idx,
                                        opts,
                                    } => {
                                        let close = match opts {
                                            Some(o) => format!(
                                                "{pad}  }}, {})",
                                                indent_multiline(o, &clause_pad)
                                            ),
                                            None => format!("{pad}  }})"),
                                        };
                                        stack.push(RenderTask::Raw(close));
                                        if let Some(body) = bodies.get(*body_idx) {
                                            stack.push(RenderTask::Nodes {
                                                slice: body,
                                                indent: indent + 2,
                                            });
                                        }
                                        stack.push(RenderTask::Raw(format!(
                                            "\n{pad}  .template({type_arg}, ({param}) => {{\n"
                                        )));
                                    }
                                    RepeatClauseKind::Modifier { name, args } => {
                                        stack.push(RenderTask::Raw(format!(
                                            "\n{pad}  .{name}({})",
                                            indent_multiline(args, &clause_pad)
                                        )));
                                    }
                                }
                            }
                        }
                    }
                    UiNode::RawStmt(text) => {
                        for line in text.lines() {
                            if line.is_empty() {
                                out.push('\n');
                            } else {
                                out.push_str(&format!("{pad}{line}\n"));
                            }
                        }
                    }
                }
            }
        }
    }
}
