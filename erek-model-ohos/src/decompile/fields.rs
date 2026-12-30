//! ArkUI V1 + V2 constructor field, `@Watch`, `@Param`, `@BuilderParam`,
//! `CustomDialogController`, and `@Monitor` recovery (`0` recursion).

use std::collections::{BTreeMap, BTreeSet};

use erek_decompile::sugar::{
    ArrayElem, ClassDecorators, Emitter, Expr, Leaf, Lit, LogicalOp, ObjEntry, SNode, Stmt,
    is_legal_ident, leaf_exprs, push_expr_children, render_string, sanitize, sanitize_cow,
};
use erek_ir::op::{CallKind, CmpOp, UnOp};

use crate::generated::arkui_tables::{
    ArkUiDecoratorKind, ArkUiV1WrapperKind, classify_arkui_decorator_ident,
    classify_arkui_v1_wrapper,
};

use super::raw_ident_of;
use super::ui_emit::{format_kv_map, is_this_alias_expr, render_clean_expr, render_props_object};

#[derive(Clone, Debug)]
pub(super) enum ArkField {
    State {
        name: String,
        init: Option<String>,
        watch: Option<String>,
    },
    Prop {
        name: String,
        require: bool,
        watch: Option<String>,
    },
    Link {
        name: String,
        watch: Option<String>,
    },
    ObjectLink {
        name: String,
        watch: Option<String>,
    },
    Provide {
        alias: String,
        name: String,
        init: Option<String>,
        watch: Option<String>,
    },
    Consume {
        alias: String,
        name: String,
        watch: Option<String>,
    },
    LocalStorageLink {
        key: String,
        name: String,
        init: String,
    },
    LocalStorageProp {
        key: String,
        name: String,
        init: String,
    },
    StorageLink {
        key: String,
        name: String,
        init: String,
    },
    StorageProp {
        key: String,
        name: String,
        init: String,
    },
    Local {
        name: String,
        init: Option<String>,
    },
    Param {
        name: String,
        once: bool,
        require: bool,
        init: Option<String>,
    },
    Event {
        name: String,
        init: Option<String>,
    },
    Provider {
        alias: String,
        name: String,
        init: Option<String>,
    },
    Consumer {
        alias: String,
        name: String,
        init: Option<String>,
    },
    BuilderParam {
        name: String,
        require: bool,
        init: Option<String>,
    },
    Trace {
        name: String,
        init: Option<String>,
    },
    Track {
        name: String,
        init: Option<String>,
    },
    Plain {
        name: String,
        require: bool,
        init: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FieldOwnerKind {
    ViewV1,
    ViewV2,
    ObservedV1,
    ObservedV2,
}

impl FieldOwnerKind {
    #[inline]
    const fn is_observed_model(self) -> bool {
        matches!(self, Self::ObservedV1 | Self::ObservedV2)
    }
}

pub(super) fn clean_component_name(raw: &str) -> String {
    if let Some(pos) = raw.rfind('#')
        && pos + 1 < raw.len()
    {
        let tail = raw[pos + 1..].trim_start_matches('=');
        let cand = sanitize_cow(tail);
        if is_legal_ident(cand.as_ref()) {
            return cand.into_owned();
        }
    }
    let mut s = raw;
    if let Some(rest) = s.strip_prefix("___") {
        let digits_trimmed = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        if let Some(after) = digits_trimmed.strip_prefix("__")
            && !after.is_empty()
            && is_legal_ident(after)
        {
            s = after;
        }
    }
    sanitize(s)
}

pub(super) fn expr_mentions_ident(root: &Expr, target: &str) -> bool {
    let san = sanitize_cow(target);
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(s) | Expr::Temp { name: s, .. } = cur
            && (s == target || (!san.is_empty() && s == san.as_ref()))
        {
            return true;
        }
        push_expr_children(cur, &mut stack);
    }
    false
}

pub(super) fn substitute_ident_in_expr(root: &mut Expr, target: &str, replacement: &Expr) {
    let san = sanitize_cow(target);
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(s) | Expr::Temp { name: s, .. } = cur
            && (s == target || (!san.is_empty() && s == san.as_ref()))
        {
            *cur = replacement.clone();
            continue;
        }
        stack.extend(erek_decompile::sugar::expr_children_mut(cur));
    }
}

pub(super) fn expr_reaches_ident_in_env(
    root: &Expr,
    target: &str,
    env: &BTreeMap<String, Expr>,
) -> bool {
    let san = sanitize_cow(target);
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(s) | Expr::Temp { name: s, .. } = cur {
            if s == target || (!san.is_empty() && s == san.as_ref()) {
                return true;
            }
            if visited.len() < 16 && visited.insert(s.clone()) {
                let s_san = sanitize_cow(s);
                if let Some(next) = env.get(s.as_str()).or_else(|| {
                    (!s_san.is_empty())
                        .then(|| env.get(s_san.as_ref()))
                        .flatten()
                }) && !matches!(next, Expr::Class { .. })
                {
                    stack.push(next);
                }
            }
        }
        push_expr_children(cur, &mut stack);
    }
    false
}

/// Resolve direct or indirect references to `name` inside `v` against `env`
/// before binding `name = v`, returning `None` if `v` still references `name`
/// (preventing self- or multi-hop cycles in `env`).
pub(super) fn resolve_self_referential_binding(
    name: &str,
    v: &Expr,
    env: &BTreeMap<String, Expr>,
) -> Option<Expr> {
    if !expr_reaches_ident_in_env(v, name, env) {
        return Some(v.clone());
    }
    let san = sanitize_cow(name);
    let mut cur = v.clone();
    for _ in 0..8 {
        if expr_mentions_ident(&cur, name) {
            let prev = env
                .get(name)
                .or_else(|| (!san.is_empty()).then(|| env.get(san.as_ref())).flatten())?;
            if matches!(prev, Expr::Class { .. }) || expr_reaches_ident_in_env(prev, name, env) {
                return None;
            }
            substitute_ident_in_expr(&mut cur, name, prev);
        }
        if !expr_reaches_ident_in_env(&cur, name, env) {
            return Some(cur);
        }
        // Inline one hop of any intermediate alias in `cur` that reaches `name`.
        let mut to_inline: Vec<(String, Expr)> = Vec::new();
        let mut seen = BTreeSet::new();
        let mut stack: Vec<&Expr> = vec![&cur];
        while let Some(node) = stack.pop() {
            if let Expr::Ident(s) | Expr::Temp { name: s, .. } = node
                && s != name
                && (san.is_empty() || s != san.as_ref())
                && seen.insert(s.clone())
            {
                let s_san = sanitize_cow(s);
                if let Some(next) = env.get(s.as_str()).or_else(|| {
                    (!s_san.is_empty())
                        .then(|| env.get(s_san.as_ref()))
                        .flatten()
                }) && !matches!(next, Expr::Class { .. })
                    && expr_reaches_ident_in_env(next, name, env)
                {
                    to_inline.push((s.clone(), next.clone()));
                }
            }
            push_expr_children(node, &mut stack);
        }
        if to_inline.is_empty() {
            return None;
        }
        for (alias, repl) in to_inline {
            substitute_ident_in_expr(&mut cur, &alias, &repl);
        }
    }
    (!expr_reaches_ident_in_env(&cur, name, env)).then_some(cur)
}

pub(super) fn bind_in_const_map(
    name: &str,
    mutable: bool,
    v: &Expr,
    map: &mut BTreeMap<String, Expr>,
) {
    let san = sanitize_cow(name);
    if expr_reaches_ident_in_env(v, name, map) {
        if let Some(sub) = resolve_self_referential_binding(name, v, map) {
            map.insert(name.to_string(), sub.clone());
            if !san.is_empty() && san.as_ref() != name {
                map.insert(san.into_owned(), sub);
            }
        }
        return;
    }
    if mutable {
        map.entry(name.to_string()).or_insert_with(|| v.clone());
    } else {
        map.insert(name.to_string(), v.clone());
    }
    if !san.is_empty() && san.as_ref() != name {
        map.entry(san.into_owned()).or_insert_with(|| v.clone());
    }
}

pub(super) fn collect_const_bindings(nodes: &[SNode]) -> BTreeMap<String, Expr> {
    let mut map = BTreeMap::new();
    let mut stack: Vec<std::slice::Iter<'_, SNode>> = vec![nodes.iter()];
    while let Some(iter) = stack.last_mut() {
        let Some(n) = iter.next() else {
            stack.pop();
            continue;
        };
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    match l {
                        Leaf::Decl {
                            name,
                            mutable,
                            value: Some(v),
                        } => {
                            bind_in_const_map(name, *mutable, v, &mut map);
                        }
                        Leaf::Assign { target, value } => {
                            bind_in_const_map(target, true, value, &mut map);
                        }
                        Leaf::ObjDestructure { keys, obj, .. } => {
                            for (k, target) in keys {
                                if !expr_mentions_ident(obj, target) {
                                    map.entry(target.clone()).or_insert_with(|| Expr::PropName {
                                        object: Box::new(obj.clone()),
                                        name: k.clone(),
                                        dot_legal: is_legal_ident(k),
                                    });
                                }
                            }
                        }
                        Leaf::Raw(Stmt::Declare {
                            name,
                            mutable,
                            value,
                            ..
                        }) => {
                            bind_in_const_map(name, *mutable, value, &mut map);
                        }
                        Leaf::Raw(
                            Stmt::LexStore { name, value, .. }
                            | Stmt::ModuleStore { name, value, .. }
                            | Stmt::GlobalStore { name, value, .. },
                        ) => {
                            bind_in_const_map(name, true, value, &mut map);
                        }
                        _ => {}
                    }
                }
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => {
                stack.push(body.iter());
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push(otherwise.iter());
                stack.push(then.iter());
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
            _ => {}
        }
    }
    map
}

pub(super) fn resolve_expr<'a>(mut e: &'a Expr, env: &'a BTreeMap<String, Expr>) -> &'a Expr {
    for _ in 0..16 {
        match e {
            Expr::Temp { name, .. } | Expr::Ident(name) => match env.get(name) {
                Some(next) => e = next,
                None => break,
            },
            _ => break,
        }
    }
    e
}

pub(super) fn ident_of(e: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(e, env) {
        Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(base_ident(s).to_string()),
        _ => None,
    }
}

pub(super) fn base_ident(s: &str) -> &str {
    match s.split_once('$') {
        Some((prefix, suffix)) if suffix.chars().all(|c: char| c.is_ascii_digit()) => prefix,
        _ => s,
    }
}

#[derive(Clone)]
pub(super) struct ArkUiExprCtx {
    pub(super) this_aliases: BTreeSet<String>,
    pub(super) decorated_names: BTreeSet<String>,
    pub(super) link_names: BTreeSet<String>,
}

pub(super) fn walk_leaves(nodes: &[SNode], f: &mut impl FnMut(&Leaf)) {
    let mut stack: Vec<std::slice::Iter<'_, SNode>> = vec![nodes.iter()];
    while let Some(iter) = stack.last_mut() {
        let Some(n) = iter.next() else {
            stack.pop();
            continue;
        };
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    f(l);
                }
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => {
                stack.push(body.iter());
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push(otherwise.iter());
                stack.push(then.iter());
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
            _ => {}
        }
    }
}

pub(super) fn is_pure_hoistable_expr(root: &Expr) -> bool {
    let mut stack: Vec<(&Expr, bool)> = vec![(root, false)];
    while let Some((cur, req_prim)) = stack.pop() {
        match cur {
            Expr::Lit(lit) => {
                let is_prim = match lit {
                    Lit::Undefined
                    | Lit::Null
                    | Lit::Bool(_)
                    | Lit::Number(_)
                    | Lit::Int64(_)
                    | Lit::UInt64(_)
                    | Lit::BigInt(_)
                    | Lit::String(_)
                    | Lit::Utf16(_) => true,
                    Lit::Array(_) | Lit::Object(_) | Lit::MethodRef(_) => false,
                    Lit::Hole | Lit::AccessorPlaceholder => return false,
                };
                if req_prim && !is_prim {
                    return false;
                }
            }
            Expr::Ident(_) | Expr::Temp { .. } | Expr::Closure { .. } => {
                if req_prim {
                    return false;
                }
            }
            Expr::ArrayLit { .. } | Expr::ObjectLit { .. } => {
                if req_prim {
                    return false;
                }
            }
            Expr::ArrayBuild { elements } => {
                if req_prim {
                    return false;
                }
                for elem in elements {
                    match elem {
                        ArrayElem::Item(e) => stack.push((e, false)),
                        ArrayElem::Spread(_) => return false,
                    }
                }
            }
            Expr::ObjectBuild { entries } => {
                if req_prim {
                    return false;
                }
                for entry in entries {
                    match entry {
                        ObjEntry::KeyValue(_, v) | ObjEntry::Method(_, v) => {
                            stack.push((v, false));
                        }
                        _ => return false,
                    }
                }
            }
            Expr::Unary { op, operand } => match op {
                UnOp::LogicalNot | UnOp::Void | UnOp::TypeOf | UnOp::IsTrue | UnOp::IsFalse => {
                    stack.push((operand, false));
                }
                _ => {
                    stack.push((operand, true));
                }
            },
            Expr::Binary { left, right, .. } => {
                stack.push((left, true));
                stack.push((right, true));
            }
            Expr::Compare { op, left, right } => match op {
                CmpOp::StrictEq | CmpOp::StrictNotEq => {
                    stack.push((left, false));
                    stack.push((right, false));
                }
                CmpOp::In | CmpOp::InstanceOf => return false,
                CmpOp::Eq
                | CmpOp::NotEq
                | CmpOp::Less
                | CmpOp::LessEq
                | CmpOp::Greater
                | CmpOp::GreaterEq => {
                    stack.push((left, true));
                    stack.push((right, true));
                }
            },
            Expr::Logical { left, right, .. } => {
                stack.push((left, req_prim));
                stack.push((right, req_prim));
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push((cond, false));
                stack.push((then_expr, req_prim));
                stack.push((else_expr, req_prim));
            }
            _ => return false,
        }
    }
    true
}

#[derive(Default)]
struct CtorHoistScan {
    total_this_prop_stores: BTreeMap<String, usize>,
    has_dyn_this_store: bool,
    local_decl_names: BTreeSet<String>,
    local_write_counts: BTreeMap<String, usize>,
    first_inits: BTreeMap<String, Expr>,
    safe_local_env: BTreeMap<String, Expr>,
    render_env: BTreeMap<String, Expr>,
}

fn scan_ctor_locals_and_props(
    nodes: &[SNode],
    raw_env: &BTreeMap<String, Expr>,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    this_aliases: &BTreeSet<String>,
    ctor_param_names: &BTreeSet<String>,
) -> CtorHoistScan {
    let mut scan = CtorHoistScan::default();
    let mut note_local_write = |raw_name: &str, init: Option<&Expr>, force_multi: bool| {
        if raw_name.is_empty() {
            return;
        }
        let delta = if force_multi { 2 } else { 1 };
        let san = sanitize_cow(raw_name);
        let mut record_key = |key: String| {
            scan.local_decl_names.insert(key.clone());
            let count = scan.local_write_counts.entry(key.clone()).or_insert(0);
            *count += delta;
            if *count == 1
                && let Some(v) = init
            {
                scan.first_inits.insert(key, v.clone());
            } else {
                scan.first_inits.remove(&key);
            }
        };
        record_key(raw_name.to_string());
        if !san.is_empty() && san.as_ref() != raw_name {
            record_key(san.into_owned());
        }
    };

    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, value, .. } => match value {
                                Some(v) => note_local_write(name, Some(v), false),
                                None => note_local_write(name, None, true),
                            },
                            Leaf::Assign { target, value } => {
                                note_local_write(target, Some(value), false);
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                for (_, target) in keys {
                                    note_local_write(target, None, true);
                                }
                                note_local_write(rest, None, true);
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    note_local_write(target, None, true);
                                }
                            }
                            Leaf::Raw(s) => match s {
                                Stmt::Declare { name, value, .. }
                                | Stmt::LexStore { name, value, .. } => {
                                    note_local_write(name, Some(value), false);
                                }
                                Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name, .. } => {
                                    note_local_write(name, None, true);
                                }
                                Stmt::PhiAssign { target, .. } => {
                                    note_local_write(target, None, true);
                                }
                                Stmt::StoreProp { object, name, .. }
                                    if is_this_alias_expr(object, raw_env, this_aliases) =>
                                {
                                    let clean = name.strip_prefix("__ob_").unwrap_or(name);
                                    *scan
                                        .total_this_prop_stores
                                        .entry(clean.to_string())
                                        .or_insert(0) += 1;
                                }
                                Stmt::StoreIndex {
                                    object, index: k, ..
                                }
                                | Stmt::StoreDyn { object, key: k, .. }
                                    if is_this_alias_expr(object, raw_env, this_aliases) =>
                                {
                                    if let Some(ks) = string_lit(Some(k), raw_env) {
                                        let clean = ks.strip_prefix("__ob_").unwrap_or(&ks);
                                        *scan
                                            .total_this_prop_stores
                                            .entry(clean.to_string())
                                            .or_insert(0) += 1;
                                    } else {
                                        scan.has_dyn_this_store = true;
                                    }
                                }
                                _ => {}
                            },
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body: b, .. } | SNode::DoWhile { body: b, .. } => stack.push(b),
                SNode::ForOf {
                    binding, body: b, ..
                }
                | SNode::ForIn {
                    binding, body: b, ..
                } => {
                    note_local_write(binding, None, true);
                    stack.push(b);
                }
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        if let Some(cb) = &c.binding {
                            note_local_write(cb, None, true);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(b);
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

    for (name, v) in &scan.first_inits {
        if scan.local_write_counts.get(name).copied() != Some(1)
            || this_aliases.contains(name)
            || ctor_param_names.contains(name)
            || is_undefined_expr(v)
            || !is_pure_hoistable_expr(v)
            || expr_mentions_ident(v, name)
        {
            continue;
        }
        if !obj_stores.contains_key(name) {
            scan.safe_local_env.insert(name.clone(), v.clone());
            scan.render_env.insert(name.clone(), v.clone());
        } else if matches!(v, Expr::ObjectBuild { .. } | Expr::ObjectLit { .. })
            && obj_stores
                .get(name)
                .is_none_or(|stores| stores.iter().all(|(_, sv)| is_pure_hoistable_expr(sv)))
        {
            scan.render_env.insert(name.clone(), v.clone());
        }
    }

    scan
}

fn is_v1_reactive_backing_init(val: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    match val {
        Expr::Call {
            callee,
            kind: CallKind::New,
            ..
        } => ident_of(callee, env).is_some_and(|w| classify_arkui_v1_wrapper(&w).is_some()),
        Expr::Call { callee, .. } => [
            "initializeConsume",
            "createLocalStorageLink",
            "createLocalStorageProp",
            "setAndLink",
            "createStorageLink",
            "setAndProp",
            "createStorageProp",
        ]
        .iter()
        .any(|m| is_method_named(callee, m, env)),
        _ => false,
    }
}

fn is_known_viewpu_internal_slot(raw_prop: &str) -> bool {
    raw_prop == "__proto__"
        || raw_prop.starts_with("__localStorage_")
        || raw_prop.ends_with("__Internal")
        || raw_prop.starts_with("__erek_")
        || matches!(
            raw_prop,
            "__localStorage"
                | "__parent_"
                | "__rootElmtId_"
                | "__isEntry_"
                | "__variableToElmtId_"
                | "__elmtIdToVariable_"
                | "__updateFuncByElmtId_"
                | "__recycleManager_"
                | "__delayedUpdate_"
                | "__childrenWeakrefMap_"
                | "__parentViewBuildNode_"
                | "__parentViewOfBuild_"
                | "__watchedProps_"
                | "__providedVars_"
                | "__consumedVars_"
        )
}

pub(super) fn walk_ctor_stmts(nodes: &[SNode], f: &mut impl FnMut(&Stmt)) {
    walk_leaves(nodes, &mut |l| {
        if let Leaf::Raw(s) = l {
            f(s);
        }
    });
}

fn is_super_call_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Call {
            kind: CallKind::Super
                | CallKind::SuperArrow
                | CallKind::SuperSpread
                | CallKind::SuperForwardAllArgs,
            ..
        }
    )
}

pub(super) fn collect_this_aliases(nodes: &[SNode], aliases: &mut BTreeSet<String>) {
    let mut grew = true;
    while grew {
        grew = false;
        walk_leaves(nodes, &mut |leaf| {
            let binding = match leaf {
                Leaf::Decl {
                    name,
                    value: Some(v),
                    ..
                } => Some((name.as_str(), v)),
                Leaf::Assign { target, value } => Some((target.as_str(), value)),
                Leaf::Raw(
                    Stmt::Declare { name, value, .. } | Stmt::LexStore { name, value, .. },
                ) => Some((name.as_str(), value)),
                _ => None,
            };
            if let Some((name, value)) = binding {
                let is_alias = match value {
                    Expr::Ident(src) | Expr::Temp { name: src, .. } => {
                        aliases.contains(src) || aliases.contains(sanitize_cow(src).as_ref())
                    }
                    other => is_super_call_expr(other),
                };
                if is_alias {
                    if aliases.insert(name.to_string()) {
                        grew = true;
                    }
                    let san = sanitize_cow(name);
                    if san.as_ref() != name && aliases.insert(san.into_owned()) {
                        grew = true;
                    }
                }
            }
        });
    }
}

pub(super) fn parse_arkui_decorator_expr<'a>(
    e: &'a Expr,
    env: &'a BTreeMap<String, Expr>,
) -> Option<(ArkUiDecoratorKind, Option<&'a [Expr]>)> {
    match resolve_expr(e, env) {
        Expr::Ident(s) | Expr::Temp { name: s, .. } => {
            classify_arkui_decorator_ident(base_ident(s)).map(|(k, _)| (k, None))
        }
        Expr::PropName { name, .. } => classify_arkui_decorator_ident(name).map(|(k, _)| (k, None)),
        Expr::Call {
            callee,
            args,
            kind: CallKind::Direct | CallKind::Dynamic,
            ..
        } => {
            let dname = match resolve_expr(callee, env) {
                Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(base_ident(s)),
                Expr::PropName { name, .. } => Some(name.as_str()),
                _ => None,
            }?;
            classify_arkui_decorator_ident(dname).map(|(k, _)| (k, Some(args.as_slice())))
        }
        _ => None,
    }
}

#[derive(Clone, Default)]
struct FieldDecSpec {
    kinds: Vec<ArkUiDecoratorKind>,
    alias: Option<String>,
    watch: Option<String>,
}

impl FieldDecSpec {
    fn has(&self, k: ArkUiDecoratorKind) -> bool {
        self.kinds.contains(&k)
    }
}

pub(super) fn is_arkui_field_decorator_kind(kind: ArkUiDecoratorKind) -> bool {
    matches!(
        kind,
        ArkUiDecoratorKind::Trace
            | ArkUiDecoratorKind::Track
            | ArkUiDecoratorKind::Local
            | ArkUiDecoratorKind::Param
            | ArkUiDecoratorKind::Once
            | ArkUiDecoratorKind::Require
            | ArkUiDecoratorKind::Event
            | ArkUiDecoratorKind::Provider
            | ArkUiDecoratorKind::Consumer
            | ArkUiDecoratorKind::BuilderParam
            | ArkUiDecoratorKind::State
            | ArkUiDecoratorKind::Prop
            | ArkUiDecoratorKind::Link
            | ArkUiDecoratorKind::ObjectLink
            | ArkUiDecoratorKind::Provide
            | ArkUiDecoratorKind::Consume
            | ArkUiDecoratorKind::StorageLink
            | ArkUiDecoratorKind::StorageProp
            | ArkUiDecoratorKind::LocalStorageLink
            | ArkUiDecoratorKind::LocalStorageProp
            | ArkUiDecoratorKind::Watch
            | ArkUiDecoratorKind::Type
            | ArkUiDecoratorKind::Env
            | ArkUiDecoratorKind::CustomEnv
    )
}

fn collect_field_dec_specs(
    cls_decs: Option<&ClassDecorators>,
    env: &BTreeMap<String, Expr>,
) -> (Vec<String>, BTreeMap<String, FieldDecSpec>) {
    let mut order: Vec<String> = Vec::new();
    let mut specs: BTreeMap<String, FieldDecSpec> = BTreeMap::new();
    let Some(decs) = cls_decs else {
        return (order, specs);
    };
    for (mkey, fdecs) in decs
        .field_decorators
        .iter()
        .chain(decs.method_decorators.iter())
    {
        if mkey.is_static {
            continue;
        }
        let prop = mkey
            .name
            .strip_prefix("__ob_")
            .unwrap_or(&mkey.name)
            .to_string();
        if prop.is_empty() {
            continue;
        }
        let mut parsed_any = false;
        let mut spec = specs.remove(&prop).unwrap_or_default();
        for dec_e in fdecs {
            let Some((dkind, fargs)) = parse_arkui_decorator_expr(dec_e, env) else {
                continue;
            };
            if !is_arkui_field_decorator_kind(dkind) {
                continue;
            }
            parsed_any = true;
            if !spec.kinds.contains(&dkind) {
                spec.kinds.push(dkind);
            }
            if matches!(
                dkind,
                ArkUiDecoratorKind::Provider
                    | ArkUiDecoratorKind::Consumer
                    | ArkUiDecoratorKind::Provide
                    | ArkUiDecoratorKind::Consume
                    | ArkUiDecoratorKind::StorageLink
                    | ArkUiDecoratorKind::StorageProp
                    | ArkUiDecoratorKind::LocalStorageLink
                    | ArkUiDecoratorKind::LocalStorageProp
            ) && let Some(args) = fargs
                && let Some(alias) = string_lit(args.first(), env)
            {
                spec.alias = Some(alias);
            }
            if dkind == ArkUiDecoratorKind::Watch
                && let Some(args) = fargs
                && let Some(w) = string_lit(args.first(), env)
            {
                spec.watch = Some(w);
            }
        }
        if parsed_any {
            if !order.contains(&prop) {
                order.push(prop.clone());
            }
            specs.insert(prop, spec);
        }
    }
    (order, specs)
}

pub(super) fn extract_ctor_monitors(
    ctor_body: &[SNode],
    this_aliases: &BTreeSet<String>,
) -> BTreeMap<String, Vec<String>> {
    let env = collect_const_bindings(ctor_body);
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    walk_leaves(ctor_body, &mut |leaf| {
        let call_opt = match leaf {
            Leaf::Raw(Stmt::Expr(e))
            | Leaf::Raw(Stmt::Declare { value: e, .. })
            | Leaf::Decl { value: Some(e), .. } => Some(e),
            _ => None,
        };
        let Some(Expr::Call { callee, args, .. }) = call_opt else {
            return;
        };
        if !is_method_named(callee, "addMonitor", &env) {
            return;
        }
        let mut paths: Vec<String> = Vec::new();
        let mut method_name: Option<String> = None;
        for arg in args {
            let ra = resolve_expr(arg, &env);
            if is_this_alias_expr(ra, &env, this_aliases) {
                continue;
            }
            match ra {
                Expr::PropName { object, name, .. }
                    if is_this_alias_expr(object, &env, this_aliases) =>
                {
                    method_name = Some(name.clone());
                }
                Expr::Lit(Lit::String(s)) => {
                    paths.push(render_string(s));
                }
                Expr::ArrayLit { elements } => {
                    for el in elements {
                        if let Lit::String(s) = el {
                            paths.push(render_string(s));
                        }
                    }
                }
                Expr::ArrayBuild { elements } => {
                    for el in elements {
                        if let erek_decompile::sugar::ArrayElem::Item(it) = el
                            && let Some(s) = string_lit(Some(it), &env)
                        {
                            paths.push(render_string(&s));
                        }
                    }
                }
                _ => {}
            }
        }
        if method_name.is_none() && paths.len() >= 2 {
            // `ViewV2.addMonitor(this, "path", "methodName")` fallback
            if let Some(last_quoted) = paths.pop()
                && let Some(raw_m) = last_quoted
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                && is_legal_ident(raw_m)
            {
                method_name = Some(raw_m.to_string());
            }
        }
        if let Some(mname) = method_name
            && !paths.is_empty()
        {
            let entry = out.entry(mname).or_default();
            for p in paths {
                if !entry.contains(&p) {
                    entry.push(p);
                }
            }
        }
    });
    out
}

fn collect_phi_and_branch_assigns(nodes: &[SNode]) -> BTreeMap<String, Vec<Expr>> {
    let mut map: BTreeMap<String, Vec<Expr>> = BTreeMap::new();
    let mut stack: Vec<(&[SNode], bool)> = vec![(nodes, false)];
    while let Some((seq, in_if)) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                                map.entry(target.clone()).or_default().push(value.clone());
                            }
                            Leaf::Assign { target, value } if in_if => {
                                map.entry(target.clone()).or_default().push(value.clone());
                            }
                            Leaf::Raw(Stmt::LexStore { name, value, .. }) if in_if => {
                                map.entry(name.clone()).or_default().push(value.clone());
                                let san = sanitize_cow(name);
                                if san.as_ref() != name {
                                    map.entry(san.into_owned()).or_default().push(value.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push((otherwise, true));
                    stack.push((then, true));
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push((b, in_if)),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push((fin, in_if));
                    }
                    for c in catches.iter().rev() {
                        stack.push((&c.body, in_if));
                    }
                    stack.push((body, in_if));
                }
                _ => {}
            }
        }
    }
    map
}

fn collect_non_this_obj_stores(
    nodes: &[SNode],
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> BTreeMap<String, Vec<(String, Expr)>> {
    let mut out: BTreeMap<String, Vec<(String, Expr)>> = BTreeMap::new();
    walk_ctor_stmts(nodes, &mut |stmt| {
        if let Stmt::StoreProp {
            object,
            name,
            value,
            ..
        } = stmt
            && !is_this_alias_expr(object, env, this_aliases)
            && let Some(ovar) = raw_ident_of(object)
        {
            out.entry(ovar)
                .or_default()
                .push((name.clone(), value.clone()));
        }
    });
    out
}

fn is_undefined_expr(e: &Expr) -> bool {
    matches!(e, Expr::Lit(Lit::Undefined))
        || matches!(e, Expr::Ident(s) if s == "undefined")
        || matches!(
            e,
            Expr::Unary {
                op: erek_ir::op::UnOp::Void,
                ..
            }
        )
}

fn is_param_prop_read(
    e: &Expr,
    prop: &str,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> bool {
    match resolve_expr(e, env) {
        Expr::PropName { object, name, .. } => {
            name == prop && !is_this_alias_expr(object, env, this_aliases)
        }
        Expr::PropDyn { object, key } => {
            !is_this_alias_expr(object, env, this_aliases)
                && string_lit(Some(key), env).as_deref() == Some(prop)
        }
        _ => false,
    }
}

fn is_empty_void_closure(em: &mut Emitter<'_>, e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    let Expr::Closure { body: fn_id, .. } = resolve_expr(e, env) else {
        return false;
    };
    if em.module().func(*fn_id).is_none() {
        return false;
    }
    let pre = em.peek_prepared(*fn_id, false);
    let mut non_empty = false;
    walk_leaves(pre.body(), &mut |leaf| match leaf {
        Leaf::Raw(Stmt::Return(None) | Stmt::Elided { .. }) => {}
        Leaf::Raw(Stmt::Return(Some(v))) if is_undefined_expr(v) => {}
        _ => non_empty = true,
    });
    !non_empty
}

fn unwrap_v2_param_or_event_expr<'a>(
    raw_arg: &'a Expr,
    prop: &str,
    phi_assigns: &'a BTreeMap<String, Vec<Expr>>,
    env: &'a BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> (Option<&'a Expr>, bool) {
    if let Some(tid) = raw_ident_of(raw_arg)
        && let Some(arms) = phi_assigns.get(&tid)
    {
        let mut saw_param_read = false;
        let mut fallback: Option<&'a Expr> = None;
        for arm in arms {
            if is_param_prop_read(arm, prop, env, this_aliases) {
                saw_param_read = true;
            } else {
                fallback = Some(arm);
            }
        }
        if saw_param_read {
            return match fallback {
                Some(fb) => (Some(fb), false),
                None => (None, true),
            };
        }
    }
    let resolved = resolve_expr(raw_arg, env);
    match resolved {
        Expr::Conditional {
            then_expr,
            else_expr,
            ..
        } => {
            if is_param_prop_read(then_expr, prop, env, this_aliases) {
                (Some(else_expr), false)
            } else if is_param_prop_read(else_expr, prop, env, this_aliases) {
                (Some(then_expr), false)
            } else {
                (Some(resolved), false)
            }
        }
        Expr::Logical {
            op: LogicalOp::Or | LogicalOp::Nullish,
            left,
            right,
        } if is_param_prop_read(left, prop, env, this_aliases) => (Some(right), false),
        _ if is_param_prop_read(resolved, prop, env, this_aliases) => (None, true),
        _ => (Some(resolved), false),
    }
}

fn unwrap_builder_param_proxy_init(
    em: &mut Emitter<'_>,
    prop: &str,
    arg1: Option<&Expr>,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> Option<String> {
    let raw = arg1?;
    let Expr::Closure { body: fn_id, .. } = resolve_expr(raw, env) else {
        let s = render_clean_expr(
            em,
            resolve_expr(raw, env),
            env,
            this_aliases,
            &BTreeSet::new(),
        );
        return (s != "undefined").then_some(s);
    };
    em.module().func(*fn_id)?;
    let fn_body = em.peek_prepared(*fn_id, false).body().to_vec();
    let fn_env = collect_const_bindings(&fn_body);
    let mut fn_this = this_aliases.clone();
    collect_this_aliases(&fn_body, &mut fn_this);
    let backing = format!("__{prop}");

    let mut ret_expr: Option<Expr> = None;
    walk_ctor_stmts(&fn_body, &mut |s| {
        if let Stmt::Return(Some(v)) = s
            && !is_undefined_expr(v)
        {
            ret_expr = Some(v.clone());
        }
    });
    let rv = ret_expr?;
    let resolved = resolve_expr(&rv, &fn_env);
    let chosen = match resolved {
        Expr::Conditional {
            then_expr,
            else_expr,
            ..
        } => {
            let then_is_backing = matches!(
                resolve_expr(then_expr, &fn_env),
                Expr::PropName { name, .. } if name == &backing
            ) || matches!(
                resolve_expr(then_expr, &fn_env),
                Expr::PropDyn { key, .. } if string_lit(Some(key), &fn_env).as_deref() == Some(backing.as_str())
            );
            if then_is_backing {
                resolve_expr(else_expr, &fn_env)
            } else {
                resolved
            }
        }
        Expr::Logical {
            op: LogicalOp::Or | LogicalOp::Nullish,
            left,
            right,
        } => {
            let left_is_backing = matches!(
                resolve_expr(left, &fn_env),
                Expr::PropName { name, .. } if name == &backing
            );
            if left_is_backing {
                resolve_expr(right, &fn_env)
            } else {
                resolved
            }
        }
        _ => resolved,
    };
    if is_undefined_expr(chosen) {
        return None;
    }
    let rendered = render_clean_expr(em, chosen, &fn_env, &fn_this, &BTreeSet::new());
    (rendered != "undefined").then_some(rendered)
}

fn try_rewrite_custom_dialog_controller(
    em: &mut Emitter<'_>,
    val: &Expr,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> Option<String> {
    let Expr::Call {
        callee,
        args,
        kind: CallKind::New,
        ..
    } = val
    else {
        return None;
    };
    if ident_of(callee, env).as_deref() != Some("CustomDialogController") {
        return None;
    }
    let cfg_raw = args.first()?;
    let cfg_id = raw_ident_of(cfg_raw);
    let cfg_resolved = resolve_expr(cfg_raw, env);

    let mut raw_entries: Vec<(String, Expr)> = Vec::new();
    match cfg_resolved {
        Expr::ObjectBuild { entries } => {
            for entry in entries {
                if let ObjEntry::KeyValue(Lit::String(k), v) = entry {
                    raw_entries.push((k.clone(), v.clone()));
                } else if let ObjEntry::Method(k, v) = entry {
                    raw_entries.push((k.clone(), v.clone()));
                } else {
                    return None;
                }
            }
        }
        Expr::ObjectLit { entries } => {
            for (k, v) in entries {
                if let Lit::String(ks) = k {
                    raw_entries.push((ks.clone(), Expr::Lit(v.clone())));
                } else {
                    return None;
                }
            }
        }
        _ => return None,
    }
    if let Some(id) = &cfg_id
        && let Some(stores) = obj_stores.get(id)
    {
        for (k, v) in stores {
            raw_entries.push((k.clone(), v.clone()));
        }
    }

    let empty_dec = BTreeSet::new();
    let mut ordered_keys: Vec<String> = Vec::new();
    let mut values: BTreeMap<String, String> = BTreeMap::new();
    for (k, v_expr) in raw_entries {
        let rv = resolve_expr(&v_expr, env);
        let rendered = if k == "builder"
            && let Expr::Closure { body: fn_id, .. } = rv
            && let Some(dlg_call) = extract_dialog_builder_sugar(em, *fn_id, this_aliases)
        {
            dlg_call
        } else {
            render_clean_expr(em, rv, env, this_aliases, &empty_dec)
        };
        if !values.contains_key(&k) {
            ordered_keys.push(k.clone());
        }
        values.insert(k, rendered);
    }

    let cfg_str = format_kv_map(ordered_keys, values);
    let mut call_args = vec![cfg_str];
    for extra in args.iter().skip(1) {
        if is_this_alias_expr(extra, env, this_aliases) {
            continue;
        }
        call_args.push(render_clean_expr(
            em,
            resolve_expr(extra, env),
            env,
            this_aliases,
            &empty_dec,
        ));
    }
    Some(format!(
        "new CustomDialogController({})",
        call_args.join(", ")
    ))
}

fn extract_dialog_builder_sugar(
    em: &mut Emitter<'_>,
    fn_id: erek_ir::FuncId,
    outer_this_aliases: &BTreeSet<String>,
) -> Option<String> {
    em.module().func(fn_id)?;
    let body = em.peek_prepared(fn_id, false).body().to_vec();
    let mut env = collect_const_bindings(&body);
    let mut this_aliases = outer_this_aliases.clone();
    collect_this_aliases(&body, &mut this_aliases);
    let obj_stores = collect_non_this_obj_stores(&body, &env, &this_aliases);
    let ctx = ArkUiExprCtx {
        this_aliases: this_aliases.clone(),
        decorated_names: BTreeSet::new(),
        link_names: BTreeSet::new(),
    };

    let mut found: Option<(String, Option<Expr>)> = None;
    let mut check_new_expr = |e: &Expr, env_ref: &BTreeMap<String, Expr>| {
        if found.is_some() {
            return;
        }
        if let Expr::Call {
            callee,
            args,
            kind: CallKind::New,
            ..
        } = resolve_expr(e, env_ref)
            && let Some(cname) = ident_of(callee, env_ref)
            && classify_arkui_v1_wrapper(&cname).is_none()
            && cname != "CustomDialogController"
        {
            found = Some((clean_component_name(&cname), args.get(1).cloned()));
        }
    };

    walk_leaves(&body, &mut |leaf| match leaf {
        Leaf::Decl {
            name,
            value: Some(v),
            ..
        } => {
            check_new_expr(v, &env);
            env.entry(name.clone()).or_insert_with(|| v.clone());
        }
        Leaf::Assign { target, value } => {
            check_new_expr(value, &env);
            env.entry(target.clone()).or_insert_with(|| value.clone());
        }
        Leaf::Raw(Stmt::Declare { name, value, .. } | Stmt::LexStore { name, value, .. }) => {
            check_new_expr(value, &env);
            env.entry(name.clone()).or_insert_with(|| value.clone());
        }
        Leaf::Raw(Stmt::Expr(Expr::Call { callee, args, .. })) => {
            if is_method_named(callee, "create", &env)
                && let Some(first) = args.first()
            {
                check_new_expr(first, &env);
            }
        }
        _ => {}
    });

    let (dlg_name, props_expr) = found?;
    let props_str = props_expr
        .as_ref()
        .and_then(|pe| render_props_object(em, pe, &obj_stores, &env, &ctx))
        .filter(|p| p != "{}");
    match props_str {
        Some(p) => Some(format!("{dlg_name}({p})")),
        None => Some(format!("{dlg_name}()")),
    }
}

fn render_field_init_expr(
    em: &mut Emitter<'_>,
    val: &Expr,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> String {
    if let Some(cdc) = try_rewrite_custom_dialog_controller(em, val, obj_stores, env, this_aliases)
    {
        return cdc;
    }
    render_clean_expr(em, val, env, this_aliases, &BTreeSet::new())
}

fn extract_watch_fn_arg(
    arg: Option<&Expr>,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> Option<String> {
    let e = resolve_expr(arg?, env);
    match e {
        Expr::Lit(Lit::String(s)) if !s.is_empty() => Some(s.clone()),
        Expr::PropName { object, name, .. } if is_this_alias_expr(object, env, this_aliases) => {
            Some(name.clone())
        }
        _ => None,
    }
}

fn make_decorated_field_from_spec(
    prop_name: String,
    spec: &FieldDecSpec,
    init: Option<String>,
    watch_override: Option<String>,
    owner_kind: FieldOwnerKind,
) -> ArkField {
    let watch = watch_override.or_else(|| spec.watch.clone());
    let alias = spec.alias.clone().unwrap_or_else(|| prop_name.clone());
    if spec.has(ArkUiDecoratorKind::Provider) {
        ArkField::Provider {
            alias,
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Consumer) {
        ArkField::Consumer {
            alias,
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::BuilderParam) {
        ArkField::BuilderParam {
            name: prop_name,
            require: spec.has(ArkUiDecoratorKind::Require),
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Prop) {
        ArkField::Prop {
            name: prop_name,
            require: spec.has(ArkUiDecoratorKind::Require),
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::Event) {
        ArkField::Event {
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Param)
        || spec.has(ArkUiDecoratorKind::Once)
        || (owner_kind == FieldOwnerKind::ViewV2 && spec.has(ArkUiDecoratorKind::Require))
    {
        let once = spec.has(ArkUiDecoratorKind::Once);
        let require = !once && spec.has(ArkUiDecoratorKind::Require);
        ArkField::Param {
            name: prop_name,
            once,
            require,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Trace) {
        ArkField::Trace {
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Track) {
        ArkField::Track {
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Local) {
        ArkField::Local {
            name: prop_name,
            init,
        }
    } else if spec.has(ArkUiDecoratorKind::Provide) {
        ArkField::Provide {
            alias,
            name: prop_name,
            init,
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::Consume) {
        ArkField::Consume {
            alias,
            name: prop_name,
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::State) {
        ArkField::State {
            name: prop_name,
            init,
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::Link) {
        ArkField::Link {
            name: prop_name,
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::ObjectLink) {
        ArkField::ObjectLink {
            name: prop_name,
            watch,
        }
    } else if spec.has(ArkUiDecoratorKind::Require) {
        ArkField::Plain {
            name: prop_name,
            require: true,
            init,
        }
    } else if owner_kind == FieldOwnerKind::ObservedV2 {
        ArkField::Trace {
            name: prop_name,
            init,
        }
    } else {
        ArkField::Local {
            name: prop_name,
            init,
        }
    }
}

fn is_ctor_param_or_local(
    name: &str,
    ctor_param_names: &BTreeSet<String>,
    local_decl_names: &BTreeSet<String>,
) -> bool {
    if ctor_param_names.contains(name) || local_decl_names.contains(name) {
        return true;
    }
    let san = sanitize_cow(name);
    !san.is_empty()
        && san.as_ref() != name
        && (ctor_param_names.contains(san.as_ref()) || local_decl_names.contains(san.as_ref()))
}

fn collect_closure_shadowed_names(
    params: &[String],
    hidden_params: usize,
    body: &[SNode],
    out: &mut BTreeSet<String>,
) {
    let insert_name = |raw: &str, set: &mut BTreeSet<String>| {
        let stripped = raw.trim_start_matches("...").trim();
        if !stripped.is_empty() {
            set.insert(stripped.to_string());
            let san = sanitize_cow(stripped);
            if !san.is_empty() && san.as_ref() != stripped {
                set.insert(san.into_owned());
            }
        }
    };
    for p in &params[hidden_params.min(params.len())..] {
        insert_name(p, out);
    }
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, .. } => insert_name(name, out),
                            Leaf::Destructure { keys, rest, .. } => {
                                for (_, target) in keys {
                                    insert_name(target, out);
                                }
                                insert_name(rest, out);
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    insert_name(target, out);
                                }
                            }
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name, .. },
                            ) => insert_name(name, out),
                            _ => {}
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body: b, .. } | SNode::DoWhile { body: b, .. } => stack.push(b),
                SNode::ForOf {
                    binding, body: b, ..
                }
                | SNode::ForIn {
                    binding, body: b, ..
                } => {
                    insert_name(binding, out);
                    stack.push(b);
                }
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        if let Some(cb) = &c.binding {
                            insert_name(cb, out);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(b);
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
}

#[allow(
    clippy::too_many_arguments,
    reason = "Constructor dependency check threads emitter, AST expression, bindings, object stores, this aliases, params, and hoisted/unhoisted property sets"
)]
fn expr_depends_on_ctor_param(
    em: &mut Emitter<'_>,
    root: &Expr,
    env: &BTreeMap<String, Expr>,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    this_aliases: &BTreeSet<String>,
    ctor_param_names: &BTreeSet<String>,
    hoisted_init_props: &BTreeSet<String>,
    unhoisted_props: &BTreeSet<String>,
) -> bool {
    if ctor_param_names.is_empty() && unhoisted_props.is_empty() {
        return false;
    }
    let empty_locals = BTreeSet::new();
    let mut stack: Vec<(&Expr, bool)> = vec![(root, false)];
    let mut child_buf: Vec<&Expr> = Vec::new();
    let mut visited_idents: BTreeSet<String> = BTreeSet::new();
    let mut closure_work: Vec<(erek_ir::FuncId, bool, BTreeSet<String>)> = Vec::new();
    let mut visited_closures: BTreeSet<erek_ir::FuncId> = BTreeSet::new();
    while let Some((cur, under_call)) = stack.pop() {
        if is_this_alias_expr(cur, env, this_aliases) {
            if !unhoisted_props.is_empty() {
                return true;
            }
            continue;
        }
        match cur {
            Expr::Ident(s) | Expr::Temp { name: s, .. } => {
                if is_ctor_param_or_local(s, ctor_param_names, &empty_locals) {
                    return true;
                }
                if visited_idents.insert(s.clone()) {
                    if let Some(bound) = env.get(s) {
                        stack.push((bound, under_call));
                    }
                    if let Some(stores) = obj_stores.get(s) {
                        for (_, sv) in stores {
                            stack.push((sv, under_call));
                        }
                    }
                }
            }
            Expr::PropName { object, name, .. }
                if is_this_alias_expr(object, env, this_aliases) =>
            {
                let clean = name.strip_prefix("__ob_").unwrap_or(name);
                if unhoisted_props.contains(clean)
                    || (!unhoisted_props.is_empty() && !hoisted_init_props.contains(clean))
                {
                    return true;
                }
                continue;
            }
            Expr::PropDyn { object, key } if is_this_alias_expr(object, env, this_aliases) => {
                if let Some(ks) = string_lit(Some(key), env) {
                    let clean = ks.strip_prefix("__ob_").unwrap_or(&ks);
                    if unhoisted_props.contains(clean)
                        || (!unhoisted_props.is_empty() && !hoisted_init_props.contains(clean))
                    {
                        return true;
                    }
                    stack.push((key, under_call));
                    continue;
                }
                if !unhoisted_props.is_empty() {
                    return true;
                }
            }
            Expr::Call {
                callee, this, args, ..
            } => {
                let calls_this_method = this
                    .as_ref()
                    .is_some_and(|t| is_this_alias_expr(t, env, this_aliases))
                    || matches!(
                        resolve_expr(callee, env),
                        Expr::PropName { object, .. } | Expr::PropDyn { object, .. }
                            if is_this_alias_expr(object, env, this_aliases)
                    );
                if calls_this_method && !unhoisted_props.is_empty() {
                    return true;
                }
                if let Expr::Closure { body: iife_fid, .. } = resolve_expr(callee, env) {
                    if visited_closures.insert(*iife_fid) {
                        closure_work.push((*iife_fid, true, BTreeSet::new()));
                    }
                } else {
                    stack.push((callee, true));
                }
                if let Some(t) = this {
                    stack.push((t, true));
                }
                for a in args {
                    stack.push((a, true));
                }
                continue;
            }
            Expr::Closure {
                body: child_fid, ..
            } if (!ctor_param_names.is_empty() || (!unhoisted_props.is_empty() && under_call))
                && visited_closures.insert(*child_fid) =>
            {
                closure_work.push((*child_fid, under_call, BTreeSet::new()));
                continue;
            }
            _ => {}
        }
        child_buf.clear();
        push_expr_children(cur, &mut child_buf);
        for &child in &child_buf {
            stack.push((child, under_call));
        }
    }

    while let Some((child_fid, is_sync, mut shadowed)) = closure_work.pop() {
        if em.module().func(child_fid).is_none() {
            continue;
        }
        let pre = em.peek_prepared(child_fid, false);
        let rf = pre.rf();
        collect_closure_shadowed_names(&rf.params, rf.hidden_params, pre.body(), &mut shadowed);
        let body = pre.body();
        let is_closure_this = |e: &Expr, shad: &BTreeSet<String>| -> bool {
            matches!(
                e,
                Expr::Ident(s) | Expr::Temp { name: s, .. }
                    if s == "this"
                        || (!shad.contains(s)
                            && {
                                let san = sanitize_cow(s);
                                san.is_empty() || !shad.contains(san.as_ref())
                            }
                            && this_aliases.contains(s))
            )
        };
        let mut exprs: Vec<&Expr> = Vec::new();
        let mut nstack: Vec<&[SNode]> = vec![body];
        while let Some(seq) = nstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Assign { target, .. }
                                | Leaf::Raw(
                                    Stmt::LexStore { name: target, .. }
                                    | Stmt::PhiAssign { target, .. },
                                ) => {
                                    let san = sanitize_cow(target);
                                    if !shadowed.contains(target)
                                        && (san.is_empty() || !shadowed.contains(san.as_ref()))
                                        && is_ctor_param_or_local(
                                            target,
                                            ctor_param_names,
                                            &empty_locals,
                                        )
                                    {
                                        return true;
                                    }
                                }
                                _ => {}
                            }
                            exprs.extend(leaf_exprs(l));
                        }
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        exprs.push(cond);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body: b, .. } => {
                        if let Some(c) = cond {
                            exprs.push(c);
                        }
                        nstack.push(b);
                    }
                    SNode::DoWhile { body: b, cond, .. } => {
                        exprs.push(cond);
                        nstack.push(b);
                    }
                    SNode::ForOf { iter, body: b, .. } => {
                        exprs.push(iter);
                        nstack.push(b);
                    }
                    SNode::ForIn { obj, body: b, .. } => {
                        exprs.push(obj);
                        nstack.push(b);
                    }
                    SNode::Try {
                        body: b,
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
                        nstack.push(b);
                    }
                    SNode::Switch { disc, cases } => {
                        exprs.push(disc);
                        for c in cases {
                            for t in &c.tests {
                                exprs.push(t);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        while let Some(cur) = exprs.pop() {
            match cur {
                Expr::PropName { object, name, .. } if is_closure_this(object, &shadowed) => {
                    if is_sync {
                        let clean = name.strip_prefix("__ob_").unwrap_or(name);
                        if unhoisted_props.contains(clean)
                            || (!unhoisted_props.is_empty() && !hoisted_init_props.contains(clean))
                        {
                            return true;
                        }
                    }
                    continue;
                }
                Expr::PropDyn { object, key } if is_closure_this(object, &shadowed) => {
                    if is_sync {
                        if let Some(ks) = string_lit(Some(key), &BTreeMap::new()) {
                            let clean = ks.strip_prefix("__ob_").unwrap_or(&ks);
                            if unhoisted_props.contains(clean)
                                || (!unhoisted_props.is_empty()
                                    && !hoisted_init_props.contains(clean))
                            {
                                return true;
                            }
                        } else if !unhoisted_props.is_empty() {
                            return true;
                        }
                    }
                    exprs.push(key);
                    continue;
                }
                Expr::Call { callee, this, .. }
                    if is_sync
                        && !unhoisted_props.is_empty()
                        && (this.as_ref().is_some_and(|t| is_closure_this(t, &shadowed))
                            || matches!(
                                **callee,
                                Expr::PropName { ref object, .. }
                                    | Expr::PropDyn { ref object, .. }
                                    if is_closure_this(object, &shadowed)
                            )) =>
                {
                    return true;
                }
                Expr::Ident(s) | Expr::Temp { name: s, .. } => {
                    if is_sync && !unhoisted_props.is_empty() && is_closure_this(cur, &shadowed) {
                        return true;
                    }
                    let san = sanitize_cow(s);
                    if s != "this"
                        && !shadowed.contains(s)
                        && (san.is_empty() || !shadowed.contains(san.as_ref()))
                        && is_ctor_param_or_local(s, ctor_param_names, &empty_locals)
                    {
                        return true;
                    }
                }
                Expr::Closure {
                    body: grand_fid, ..
                } if visited_closures.insert(*grand_fid) => {
                    closure_work.push((*grand_fid, is_sync, shadowed.clone()));
                    continue;
                }
                _ => {}
            }
            push_expr_children(cur, &mut exprs);
        }
    }
    false
}

#[allow(
    clippy::too_many_arguments,
    reason = "Observed constructor hoistability validates prefix state, local writes, field order, closures, and decorators together"
)]
fn observed_expr_cannot_hoist(
    em: &mut Emitter<'_>,
    raw_value: &Expr,
    hoist_prefix_open: bool,
    prop_name: &str,
    scan: &CtorHoistScan,
    obj_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    this_aliases: &BTreeSet<String>,
    ctor_param_names: &BTreeSet<String>,
    field_dec_specs: &BTreeMap<String, FieldDecSpec>,
    hoisted_init_props: &BTreeSet<String>,
    unhoisted_props: &BTreeSet<String>,
) -> bool {
    if !hoist_prefix_open
        || scan.has_dyn_this_store
        || scan
            .total_this_prop_stores
            .get(prop_name)
            .copied()
            .unwrap_or(0)
            > 1
    {
        return true;
    }

    let this_prop_blocked = |clean: &str| -> bool {
        clean == prop_name
            || unhoisted_props.contains(clean)
            || (!unhoisted_props.is_empty() && !hoisted_init_props.contains(clean))
            || ((scan.total_this_prop_stores.contains_key(clean)
                || field_dec_specs.contains_key(clean))
                && !hoisted_init_props.contains(clean))
    };

    let val = resolve_expr(raw_value, &scan.safe_local_env);
    let mut sync_exprs: Vec<(&Expr, bool)> = Vec::new();
    if let Expr::Call {
        callee,
        args,
        kind: CallKind::New,
        ..
    } = val
        && ident_of(callee, &scan.safe_local_env).as_deref() == Some("CustomDialogController")
        && let Some(first_arg) = args.first()
        && let Some(cfg_id) = raw_ident_of(first_arg)
        && let Some(cfg_init @ (Expr::ObjectBuild { .. } | Expr::ObjectLit { .. })) =
            scan.render_env.get(&cfg_id)
    {
        sync_exprs.push((callee, true));
        sync_exprs.push((cfg_init, true));
        if let Some(stores) = obj_stores.get(&cfg_id) {
            for (_, sv) in stores {
                sync_exprs.push((sv, true));
            }
        }
        for extra in args.iter().skip(1) {
            sync_exprs.push((extra, true));
        }
    } else {
        sync_exprs.push((val, false));
    }

    let mut visited_temps: BTreeSet<String> = BTreeSet::new();
    let mut closure_work: Vec<(erek_ir::FuncId, bool, BTreeSet<String>)> = Vec::new();
    let mut visited_closures: BTreeSet<erek_ir::FuncId> = BTreeSet::new();
    let mut child_buf: Vec<&Expr> = Vec::new();

    while let Some((cur, under_call)) = sync_exprs.pop() {
        if is_this_alias_expr(cur, &scan.safe_local_env, this_aliases) {
            if !unhoisted_props.is_empty() {
                return true;
            }
            continue;
        }
        match cur {
            Expr::Temp { name, .. } => {
                if let Some(Expr::Lit(_)) = scan.safe_local_env.get(name) {
                    continue;
                }
                if let Some(id_expr @ Expr::Ident(_)) = scan.safe_local_env.get(name) {
                    if !visited_temps.insert(name.clone()) {
                        return true;
                    }
                    sync_exprs.push((id_expr, under_call));
                    continue;
                }
                if is_ctor_param_or_local(name, ctor_param_names, &scan.local_decl_names) {
                    return true;
                }
            }
            Expr::Ident(s) => {
                if s != "this"
                    && is_ctor_param_or_local(s, ctor_param_names, &scan.local_decl_names)
                {
                    return true;
                }
            }
            Expr::PropName { object, name, .. }
                if is_this_alias_expr(object, &scan.safe_local_env, this_aliases) =>
            {
                let clean = name.strip_prefix("__ob_").unwrap_or(name);
                if this_prop_blocked(clean) {
                    return true;
                }
                continue;
            }
            Expr::PropDyn { object, key }
                if is_this_alias_expr(object, &scan.safe_local_env, this_aliases) =>
            {
                if let Some(ks) = string_lit(Some(key), &scan.safe_local_env) {
                    let clean = ks.strip_prefix("__ob_").unwrap_or(&ks);
                    if this_prop_blocked(clean) {
                        return true;
                    }
                    sync_exprs.push((key, under_call));
                    continue;
                }
                if !unhoisted_props.is_empty()
                    || !scan.total_this_prop_stores.is_empty()
                    || !field_dec_specs.is_empty()
                {
                    return true;
                }
            }
            Expr::Call {
                callee, this, args, ..
            } => {
                let calls_this_method = this
                    .as_ref()
                    .is_some_and(|t| is_this_alias_expr(t, &scan.safe_local_env, this_aliases))
                    || matches!(
                        resolve_expr(callee, &scan.safe_local_env),
                        Expr::PropName { object, .. } | Expr::PropDyn { object, .. }
                            if is_this_alias_expr(object, &scan.safe_local_env, this_aliases)
                    );
                if calls_this_method && !unhoisted_props.is_empty() {
                    return true;
                }
                if let Expr::Closure { body: iife_fid, .. } =
                    resolve_expr(callee, &scan.safe_local_env)
                {
                    if visited_closures.insert(*iife_fid) {
                        closure_work.push((*iife_fid, true, BTreeSet::new()));
                    }
                } else {
                    sync_exprs.push((callee, true));
                }
                if let Some(t) = this {
                    sync_exprs.push((t, true));
                }
                for a in args {
                    sync_exprs.push((a, true));
                }
                continue;
            }
            Expr::Closure {
                body: child_fid, ..
            } => {
                if visited_closures.insert(*child_fid) {
                    closure_work.push((*child_fid, under_call, BTreeSet::new()));
                }
                continue;
            }
            _ => {}
        }
        child_buf.clear();
        push_expr_children(cur, &mut child_buf);
        for &child in &child_buf {
            sync_exprs.push((child, under_call));
        }
    }

    while let Some((child_fid, is_sync, mut shadowed)) = closure_work.pop() {
        if em.module().func(child_fid).is_none() {
            continue;
        }
        let pre = em.peek_prepared(child_fid, false);
        let rf = pre.rf();
        collect_closure_shadowed_names(&rf.params, rf.hidden_params, pre.body(), &mut shadowed);
        let body = pre.body();
        let is_closure_this = |e: &Expr, shad: &BTreeSet<String>| -> bool {
            matches!(
                e,
                Expr::Ident(s) | Expr::Temp { name: s, .. }
                    if s == "this"
                        || (!shad.contains(s)
                            && {
                                let san = sanitize_cow(s);
                                san.is_empty() || !shad.contains(san.as_ref())
                            }
                            && this_aliases.contains(s))
            )
        };
        let mut exprs: Vec<&Expr> = Vec::new();
        let mut nstack: Vec<&[SNode]> = vec![body];
        while let Some(seq) = nstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Assign { target, .. }
                                | Leaf::Raw(
                                    Stmt::LexStore { name: target, .. }
                                    | Stmt::PhiAssign { target, .. },
                                ) => {
                                    let san = sanitize_cow(target);
                                    if target != "this"
                                        && !shadowed.contains(target)
                                        && (san.is_empty() || !shadowed.contains(san.as_ref()))
                                        && is_ctor_param_or_local(
                                            target,
                                            ctor_param_names,
                                            &scan.local_decl_names,
                                        )
                                    {
                                        return true;
                                    }
                                }
                                _ => {}
                            }
                            exprs.extend(leaf_exprs(l));
                        }
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        exprs.push(cond);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body: b, .. } => {
                        if let Some(c) = cond {
                            exprs.push(c);
                        }
                        nstack.push(b);
                    }
                    SNode::DoWhile { body: b, cond, .. } => {
                        exprs.push(cond);
                        nstack.push(b);
                    }
                    SNode::ForOf { iter, body: b, .. } => {
                        exprs.push(iter);
                        nstack.push(b);
                    }
                    SNode::ForIn { obj, body: b, .. } => {
                        exprs.push(obj);
                        nstack.push(b);
                    }
                    SNode::Try {
                        body: b,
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
                        nstack.push(b);
                    }
                    SNode::Switch { disc, cases } => {
                        exprs.push(disc);
                        for c in cases {
                            for t in &c.tests {
                                exprs.push(t);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        while let Some(cur) = exprs.pop() {
            match cur {
                Expr::PropName { object, name, .. } if is_closure_this(object, &shadowed) => {
                    if let Expr::Ident(s) | Expr::Temp { name: s, .. } = &**object
                        && s != "this"
                        && is_ctor_param_or_local(s, ctor_param_names, &scan.local_decl_names)
                    {
                        return true;
                    }
                    if is_sync {
                        let clean = name.strip_prefix("__ob_").unwrap_or(name);
                        if this_prop_blocked(clean) {
                            return true;
                        }
                    }
                    continue;
                }
                Expr::PropDyn { object, key } if is_closure_this(object, &shadowed) => {
                    if let Expr::Ident(s) | Expr::Temp { name: s, .. } = &**object
                        && s != "this"
                        && is_ctor_param_or_local(s, ctor_param_names, &scan.local_decl_names)
                    {
                        return true;
                    }
                    if is_sync {
                        if let Some(ks) = string_lit(Some(key), &BTreeMap::new()) {
                            let clean = ks.strip_prefix("__ob_").unwrap_or(&ks);
                            if this_prop_blocked(clean) {
                                return true;
                            }
                        } else if !unhoisted_props.is_empty()
                            || !scan.total_this_prop_stores.is_empty()
                            || !field_dec_specs.is_empty()
                        {
                            return true;
                        }
                    }
                    exprs.push(key);
                    continue;
                }
                Expr::Call { callee, this, .. }
                    if is_sync
                        && !unhoisted_props.is_empty()
                        && (this.as_ref().is_some_and(|t| is_closure_this(t, &shadowed))
                            || matches!(
                                **callee,
                                Expr::PropName { ref object, .. }
                                    | Expr::PropDyn { ref object, .. }
                                    if is_closure_this(object, &shadowed)
                            )) =>
                {
                    return true;
                }
                Expr::Ident(s) | Expr::Temp { name: s, .. } => {
                    if is_sync && !unhoisted_props.is_empty() && is_closure_this(cur, &shadowed) {
                        return true;
                    }
                    let san = sanitize_cow(s);
                    if s != "this"
                        && !shadowed.contains(s)
                        && (san.is_empty() || !shadowed.contains(san.as_ref()))
                        && is_ctor_param_or_local(s, ctor_param_names, &scan.local_decl_names)
                    {
                        return true;
                    }
                }
                Expr::Closure {
                    body: grand_fid, ..
                } if visited_closures.insert(*grand_fid) => {
                    closure_work.push((*grand_fid, is_sync, shadowed.clone()));
                    continue;
                }
                _ => {}
            }
            push_expr_children(cur, &mut exprs);
        }
    }

    false
}

#[allow(
    clippy::too_many_arguments,
    reason = "ArkUI field recovery threads emitter, constructor AST, this aliases, decorators, model flag, and ctor params"
)]
pub(super) fn extract_arkui_fields(
    em: &mut Emitter<'_>,
    ctor_body: &[SNode],
    this_aliases: &BTreeSet<String>,
    cls_decs: Option<&ClassDecorators>,
    dec_env: &BTreeMap<String, Expr>,
    owner_kind: FieldOwnerKind,
    ctor_param_names: &BTreeSet<String>,
) -> (Vec<ArkField>, BTreeSet<String>) {
    let env = collect_const_bindings(ctor_body);
    let phi_assigns = collect_phi_and_branch_assigns(ctor_body);
    let obj_stores = collect_non_this_obj_stores(ctor_body, &env, this_aliases);
    let (dec_order, field_dec_specs) = collect_field_dec_specs(cls_decs, dec_env);
    let obs_scan = owner_kind.is_observed_model().then(|| {
        scan_ctor_locals_and_props(ctor_body, &env, &obj_stores, this_aliases, ctor_param_names)
    });
    let is_v2_owner = matches!(
        owner_kind,
        FieldOwnerKind::ViewV2 | FieldOwnerKind::ObservedV2
    );
    let mut fields: Vec<ArkField> = Vec::new();
    let mut hoisted_init_props: BTreeSet<String> = BTreeSet::new();
    let mut unhoisted_props: BTreeSet<String> = BTreeSet::new();
    let mut provided_aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut watched_props: BTreeMap<String, String> = BTreeMap::new();
    let mut v1_reactive_props: BTreeSet<String> = field_dec_specs.keys().cloned().collect();

    walk_leaves(ctor_body, &mut |leaf| {
        if let Leaf::Raw(Stmt::StoreProp {
            object,
            name: raw_prop,
            value,
            ..
        }) = leaf
            && is_this_alias_expr(object, &env, this_aliases)
        {
            let val = resolve_expr(value, &env);
            if let Expr::Call { callee, args, .. } = val
                && is_method_named(callee, "makeBuilderParameterProxy", &env)
            {
                let bprop = string_lit(args.first(), &env).unwrap_or_else(|| {
                    raw_prop
                        .strip_prefix("__ob_")
                        .or_else(|| raw_prop.strip_prefix("__"))
                        .unwrap_or(raw_prop)
                        .to_string()
                });
                if !bprop.is_empty() {
                    v1_reactive_props.insert(bprop);
                }
            } else if let Some(ob_p) = raw_prop.strip_prefix("__ob_")
                && !ob_p.is_empty()
                && (is_v2_owner || field_dec_specs.contains_key(ob_p))
            {
                v1_reactive_props.insert(ob_p.to_string());
            } else if let Some(v1_p) = raw_prop.strip_prefix("__")
                && !v1_p.is_empty()
                && is_v1_reactive_backing_init(val, &env)
            {
                v1_reactive_props.insert(v1_p.to_string());
            }
        }
        let call_opt = match leaf {
            Leaf::Raw(Stmt::Expr(e))
            | Leaf::Raw(Stmt::Declare { value: e, .. })
            | Leaf::Decl { value: Some(e), .. } => Some(e),
            _ => None,
        };
        let Some(Expr::Call { callee, args, .. }) = call_opt else {
            return;
        };
        if is_method_named(callee, "initParam", &env)
            && let Some(p) = string_lit(args.first(), &env)
            && !p.is_empty()
        {
            v1_reactive_props.insert(p);
        } else if is_method_named(callee, "addProvidedVar", &env)
            && args.len() >= 2
            && let Some(alias) = string_lit(args.first(), &env)
            && let Some(prop) = backing_prop_name(&args[1], &env)
        {
            v1_reactive_props.insert(prop.clone());
            provided_aliases.insert(prop, alias);
        } else if is_method_named(callee, "declareWatch", &env)
            && args.len() >= 2
            && let Some(prop) =
                string_lit(args.first(), &env).or_else(|| backing_prop_name(&args[0], &env))
            && let Some(wfn) = extract_watch_fn_arg(args.get(1), &env, this_aliases)
        {
            v1_reactive_props.insert(prop.clone());
            watched_props.insert(prop, wfn);
        }
    });

    let mut seen = BTreeSet::new();
    let mut process_leaf = |leaf: &Leaf,
                            hoist_prefix_open: &mut bool,
                            in_top_unconditional: bool| {
        // 1. `this.initParam("prop", initExpr)` (`@Param` / `@Param @Once` / `@Param @Require`)
        let call_opt = match leaf {
            Leaf::Raw(Stmt::Expr(e))
            | Leaf::Raw(Stmt::Declare { value: e, .. })
            | Leaf::Decl { value: Some(e), .. } => Some(e),
            _ => None,
        };
        if let Some(Expr::Call { callee, args, .. }) = call_opt
            && is_method_named(callee, "initParam", &env)
            && let Some(prop_name) = string_lit(args.first(), &env)
            && !prop_name.is_empty()
            && seen.insert(prop_name.clone())
        {
            let (default_expr_opt, is_bare_required) = match args.get(1) {
                Some(a1) => {
                    unwrap_v2_param_or_event_expr(a1, &prop_name, &phi_assigns, &env, this_aliases)
                }
                None => (None, false),
            };
            let init_str = default_expr_opt
                .filter(|de| !is_undefined_expr(de))
                .map(|de| render_field_init_expr(em, de, &obj_stores, &env, this_aliases))
                .filter(|s| s != "undefined");
            let fspec = field_dec_specs.get(&prop_name);
            let once = fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Once));
            let require = !once
                && ((is_bare_required && init_str.is_none())
                    || fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Require)));
            fields.push(ArkField::Param {
                name: prop_name,
                once,
                require,
                init: init_str,
            });
            return;
        }

        // 2. `this.<prop> = value` (`Stmt::StoreProp`)
        if let Leaf::Raw(Stmt::StoreProp {
            object,
            name: raw_prop,
            value,
            ..
        }) = leaf
            && is_this_alias_expr(object, &env, this_aliases)
        {
            if raw_prop == "paramsGenerator_"
                || raw_prop.ends_with("__Internal")
                || raw_prop.starts_with("__erek_")
            {
                return;
            }
            let active_env = match &obs_scan {
                Some(scan) => &scan.safe_local_env,
                None => &env,
            };
            let active_render_env = match &obs_scan {
                Some(scan) => &scan.render_env,
                None => &env,
            };
            let val = resolve_expr(value, active_env);

            if !in_top_unconditional && obs_scan.is_some() {
                let clean = raw_prop.strip_prefix("__ob_").unwrap_or(raw_prop);
                if !clean.is_empty() {
                    unhoisted_props.insert(clean.to_string());
                }
                let is_reactive_or_decorated = (is_v2_owner && raw_prop.starts_with("__ob_"))
                    || field_dec_specs.contains_key(clean);
                if !is_reactive_or_decorated {
                    return;
                }
            }

            // `@BuilderParam` via `this.makeBuilderParameterProxy("prop", () => ...)`
            if let Expr::Call { callee, args, .. } = resolve_expr(value, &env)
                && is_method_named(callee, "makeBuilderParameterProxy", &env)
            {
                let bprop = string_lit(args.first(), &env).unwrap_or_else(|| {
                    raw_prop
                        .strip_prefix("__ob_")
                        .or_else(|| raw_prop.strip_prefix("__"))
                        .unwrap_or(raw_prop)
                        .to_string()
                });
                if !bprop.is_empty() && seen.insert(bprop.clone()) {
                    let init = unwrap_builder_param_proxy_init(
                        em,
                        &bprop,
                        args.get(1),
                        &env,
                        this_aliases,
                    );
                    let require = field_dec_specs
                        .get(&bprop)
                        .is_some_and(|d| d.has(ArkUiDecoratorKind::Require));
                    fields.push(ArkField::BuilderParam {
                        name: bprop,
                        require,
                        init,
                    });
                }
                return;
            }

            // V2 `__ob_<prop>` backing field store
            if let Some(prop) = raw_prop.strip_prefix("__ob_")
                && (is_v2_owner || field_dec_specs.contains_key(prop))
            {
                if prop.is_empty() || !seen.insert(prop.to_string()) {
                    if *hoist_prefix_open && obs_scan.is_some() && !is_pure_hoistable_expr(value) {
                        *hoist_prefix_open = false;
                    }
                    return;
                }
                let prop_name = prop.to_string();
                let fspec = field_dec_specs.get(&prop_name);
                let is_builder_param =
                    fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::BuilderParam));
                let is_prop = fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Prop));
                let is_event = fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Event));
                let is_param = !is_builder_param
                    && !is_prop
                    && fspec.is_some_and(|d| {
                        d.has(ArkUiDecoratorKind::Param)
                            || d.has(ArkUiDecoratorKind::Once)
                            || (owner_kind == FieldOwnerKind::ViewV2
                                && d.has(ArkUiDecoratorKind::Require))
                    });
                let (unwrapped_opt, bare_req) = if is_event || is_param {
                    unwrap_v2_param_or_event_expr(
                        value,
                        &prop_name,
                        &phi_assigns,
                        active_env,
                        this_aliases,
                    )
                } else {
                    (Some(val), false)
                };
                let cannot_hoist = match &obs_scan {
                    Some(scan) => observed_expr_cannot_hoist(
                        em,
                        value,
                        *hoist_prefix_open,
                        &prop_name,
                        scan,
                        &obj_stores,
                        this_aliases,
                        ctor_param_names,
                        &field_dec_specs,
                        &hoisted_init_props,
                        &unhoisted_props,
                    ),
                    None => expr_depends_on_ctor_param(
                        em,
                        value,
                        &env,
                        &obj_stores,
                        this_aliases,
                        ctor_param_names,
                        &hoisted_init_props,
                        &unhoisted_props,
                    ),
                };
                let init_str = if cannot_hoist {
                    unhoisted_props.insert(prop_name.clone());
                    if *hoist_prefix_open && obs_scan.is_some() && !is_pure_hoistable_expr(value) {
                        *hoist_prefix_open = false;
                    }
                    None
                } else {
                    let s = unwrapped_opt
                        .filter(|de| !is_undefined_expr(de))
                        .filter(|de| !(is_event && is_empty_void_closure(em, de, active_env)))
                        .map(|de| {
                            render_field_init_expr(
                                em,
                                de,
                                &obj_stores,
                                active_render_env,
                                this_aliases,
                            )
                        })
                        .filter(|s| s != "undefined");
                    if s.is_some() {
                        hoisted_init_props.insert(prop_name.clone());
                    }
                    s
                };

                if is_param {
                    let once = fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Once));
                    let require = !once
                        && ((bare_req && init_str.is_none())
                            || fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Require)));
                    fields.push(ArkField::Param {
                        name: prop_name,
                        once,
                        require,
                        init: init_str,
                    });
                } else if let Some(spec) = fspec {
                    let watch = watched_props.get(&prop_name).cloned();
                    fields.push(make_decorated_field_from_spec(
                        prop_name, spec, init_str, watch, owner_kind,
                    ));
                } else if owner_kind == FieldOwnerKind::ObservedV2 {
                    fields.push(ArkField::Trace {
                        name: prop_name,
                        init: init_str,
                    });
                } else {
                    fields.push(ArkField::Local {
                        name: prop_name,
                        init: init_str,
                    });
                }
                return;
            }

            // V1 `__<prop>` wrapper backing field store (preserve genuine user `__foo` plain fields
            // when `val` is not a V1 reactive wrapper and `foo` is not a reactive property or SDK slot).
            let full_val = resolve_expr(value, &env);
            if let Some(prop) = raw_prop.strip_prefix("__") {
                if is_v1_reactive_backing_init(full_val, &env) {
                    if prop.is_empty() || !seen.insert(prop.to_string()) {
                        return;
                    }
                    let prop_name = prop.to_string();
                    let fspec = field_dec_specs.get(&prop_name);
                    let mut prop_watch = watched_props
                        .get(&prop_name)
                        .cloned()
                        .or_else(|| fspec.and_then(|s| s.watch.clone()));

                    match full_val {
                        Expr::Call {
                            callee,
                            args,
                            kind: CallKind::New,
                            ..
                        } => {
                            let wrapper = ident_of(callee, &env).unwrap_or_default();
                            let init_str = args
                                .first()
                                .map(|a| {
                                    render_field_init_expr(
                                        em,
                                        resolve_expr(a, &env),
                                        &obj_stores,
                                        &env,
                                        this_aliases,
                                    )
                                })
                                .filter(|s| s != "undefined");
                            if prop_watch.is_none() {
                                prop_watch = extract_watch_fn_arg(args.get(3), &env, this_aliases);
                            }
                            let req = fspec.is_some_and(|d| d.has(ArkUiDecoratorKind::Require));
                            match classify_arkui_v1_wrapper(&wrapper) {
                                Some(ArkUiV1WrapperKind::State | ArkUiV1WrapperKind::Abstract) => {
                                    if let Some(alias) =
                                        provided_aliases.get(&prop_name).cloned().or_else(|| {
                                            fspec
                                                .filter(|d| d.has(ArkUiDecoratorKind::Provide))
                                                .map(|d| {
                                                    d.alias
                                                        .clone()
                                                        .unwrap_or_else(|| prop_name.clone())
                                                })
                                        })
                                    {
                                        fields.push(ArkField::Provide {
                                            alias,
                                            name: prop_name,
                                            init: init_str,
                                            watch: prop_watch,
                                        });
                                    } else {
                                        fields.push(ArkField::State {
                                            name: prop_name,
                                            init: init_str,
                                            watch: prop_watch,
                                        });
                                    }
                                }
                                Some(ArkUiV1WrapperKind::Prop) => {
                                    fields.push(ArkField::Prop {
                                        name: prop_name,
                                        require: req,
                                        watch: prop_watch,
                                    });
                                }
                                Some(ArkUiV1WrapperKind::Link) => {
                                    fields.push(ArkField::Link {
                                        name: prop_name,
                                        watch: prop_watch,
                                    });
                                }
                                Some(ArkUiV1WrapperKind::ObjectLink) => {
                                    fields.push(ArkField::ObjectLink {
                                        name: prop_name,
                                        watch: prop_watch,
                                    });
                                }
                                None => {}
                            }
                        }
                        Expr::Call { callee, args, .. } => {
                            if is_method_named(callee, "initializeConsume", &env) {
                                let alias = string_lit(args.first(), &env)
                                    .unwrap_or_else(|| prop_name.clone());
                                fields.push(ArkField::Consume {
                                    alias,
                                    name: prop_name,
                                    watch: prop_watch,
                                });
                            } else if is_method_named(callee, "createLocalStorageLink", &env) {
                                let key = string_lit(args.first(), &env)
                                    .unwrap_or_else(|| prop_name.clone());
                                let init = args
                                    .get(1)
                                    .map(|a| {
                                        render_field_init_expr(
                                            em,
                                            resolve_expr(a, &env),
                                            &obj_stores,
                                            &env,
                                            this_aliases,
                                        )
                                    })
                                    .unwrap_or_else(|| "undefined".to_string());
                                fields.push(ArkField::LocalStorageLink {
                                    key,
                                    name: prop_name,
                                    init,
                                });
                            } else if is_method_named(callee, "createLocalStorageProp", &env) {
                                let key = string_lit(args.first(), &env)
                                    .unwrap_or_else(|| prop_name.clone());
                                let init = args
                                    .get(1)
                                    .map(|a| {
                                        render_field_init_expr(
                                            em,
                                            resolve_expr(a, &env),
                                            &obj_stores,
                                            &env,
                                            this_aliases,
                                        )
                                    })
                                    .unwrap_or_else(|| "undefined".to_string());
                                fields.push(ArkField::LocalStorageProp {
                                    key,
                                    name: prop_name,
                                    init,
                                });
                            } else if is_method_named(callee, "setAndLink", &env)
                                || is_method_named(callee, "createStorageLink", &env)
                            {
                                let key = string_lit(args.first(), &env)
                                    .unwrap_or_else(|| prop_name.clone());
                                let init = args
                                    .get(1)
                                    .map(|a| {
                                        render_field_init_expr(
                                            em,
                                            resolve_expr(a, &env),
                                            &obj_stores,
                                            &env,
                                            this_aliases,
                                        )
                                    })
                                    .unwrap_or_else(|| "undefined".to_string());
                                fields.push(ArkField::StorageLink {
                                    key,
                                    name: prop_name,
                                    init,
                                });
                            } else if is_method_named(callee, "setAndProp", &env)
                                || is_method_named(callee, "createStorageProp", &env)
                            {
                                let key = string_lit(args.first(), &env)
                                    .unwrap_or_else(|| prop_name.clone());
                                let init = args
                                    .get(1)
                                    .map(|a| {
                                        render_field_init_expr(
                                            em,
                                            resolve_expr(a, &env),
                                            &obj_stores,
                                            &env,
                                            this_aliases,
                                        )
                                    })
                                    .unwrap_or_else(|| "undefined".to_string());
                                fields.push(ArkField::StorageProp {
                                    key,
                                    name: prop_name,
                                    init,
                                });
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                if prop.is_empty()
                    || v1_reactive_props.contains(prop)
                    || is_known_viewpu_internal_slot(raw_prop)
                {
                    return;
                }
            }

            // Direct `this.<prop> = value` (decorated V2/model field OR plain field)
            if is_legal_ident(raw_prop) {
                if !seen.insert(raw_prop.clone()) {
                    if *hoist_prefix_open && obs_scan.is_some() && !is_pure_hoistable_expr(value) {
                        *hoist_prefix_open = false;
                    }
                    return;
                }
                let cannot_hoist = match &obs_scan {
                    Some(scan) => observed_expr_cannot_hoist(
                        em,
                        value,
                        *hoist_prefix_open,
                        raw_prop,
                        scan,
                        &obj_stores,
                        this_aliases,
                        ctor_param_names,
                        &field_dec_specs,
                        &hoisted_init_props,
                        &unhoisted_props,
                    ),
                    None => expr_depends_on_ctor_param(
                        em,
                        value,
                        &env,
                        &obj_stores,
                        this_aliases,
                        ctor_param_names,
                        &hoisted_init_props,
                        &unhoisted_props,
                    ),
                };
                if let Some(spec) = field_dec_specs.get(raw_prop) {
                    let is_builder_param = spec.has(ArkUiDecoratorKind::BuilderParam);
                    let is_prop = spec.has(ArkUiDecoratorKind::Prop);
                    let is_event = spec.has(ArkUiDecoratorKind::Event);
                    let is_param = !is_builder_param
                        && !is_prop
                        && (spec.has(ArkUiDecoratorKind::Param)
                            || spec.has(ArkUiDecoratorKind::Once)
                            || (owner_kind == FieldOwnerKind::ViewV2
                                && spec.has(ArkUiDecoratorKind::Require)));
                    let (unwrapped_opt, bare_req) = if is_event || is_param {
                        unwrap_v2_param_or_event_expr(
                            value,
                            raw_prop,
                            &phi_assigns,
                            active_env,
                            this_aliases,
                        )
                    } else {
                        (Some(val), false)
                    };
                    let init_str = if cannot_hoist {
                        unhoisted_props.insert(raw_prop.clone());
                        if *hoist_prefix_open
                            && obs_scan.is_some()
                            && !is_pure_hoistable_expr(value)
                        {
                            *hoist_prefix_open = false;
                        }
                        None
                    } else {
                        let s = unwrapped_opt
                            .filter(|de| !is_undefined_expr(de))
                            .filter(|de| !(is_event && is_empty_void_closure(em, de, active_env)))
                            .map(|de| {
                                render_field_init_expr(
                                    em,
                                    de,
                                    &obj_stores,
                                    active_render_env,
                                    this_aliases,
                                )
                            })
                            .filter(|s| s != "undefined");
                        if s.is_some() {
                            hoisted_init_props.insert(raw_prop.clone());
                        }
                        s
                    };
                    if is_param {
                        let once = spec.has(ArkUiDecoratorKind::Once);
                        let require = !once
                            && ((bare_req && init_str.is_none())
                                || spec.has(ArkUiDecoratorKind::Require));
                        fields.push(ArkField::Param {
                            name: raw_prop.clone(),
                            once,
                            require,
                            init: init_str,
                        });
                    } else {
                        let watch = watched_props.get(raw_prop).cloned();
                        fields.push(make_decorated_field_from_spec(
                            raw_prop.clone(),
                            spec,
                            init_str,
                            watch,
                            owner_kind,
                        ));
                    }
                } else {
                    let init = if cannot_hoist {
                        unhoisted_props.insert(raw_prop.clone());
                        if *hoist_prefix_open
                            && obs_scan.is_some()
                            && !is_pure_hoistable_expr(value)
                        {
                            *hoist_prefix_open = false;
                        }
                        None
                    } else {
                        let s = render_field_init_expr(
                            em,
                            val,
                            &obj_stores,
                            active_render_env,
                            this_aliases,
                        );
                        if s == "undefined" {
                            None
                        } else {
                            hoisted_init_props.insert(raw_prop.clone());
                            Some(s)
                        }
                    };
                    fields.push(ArkField::Plain {
                        name: raw_prop.clone(),
                        require: false,
                        init,
                    });
                }
            } else if *hoist_prefix_open && obs_scan.is_some() && !is_pure_hoistable_expr(value) {
                *hoist_prefix_open = false;
            }
            return;
        }

        // Non-`this` statement encountered while scanning `@Observed` / `@ObservedV2` entry prefix.
        if *hoist_prefix_open && let Some(scan) = &obs_scan {
            let keeps_prefix_open = match leaf {
                Leaf::Raw(Stmt::Elided { .. }) | Leaf::Decl { value: None, .. } => true,
                Leaf::Decl { value: Some(v), .. } | Leaf::Raw(Stmt::Declare { value: v, .. }) => {
                    is_this_alias_expr(v, &env, this_aliases) || is_pure_hoistable_expr(v)
                }
                Leaf::Assign { target, value } => {
                    (this_aliases.contains(target) && is_this_alias_expr(value, &env, this_aliases))
                        || (scan.local_decl_names.contains(target) && is_pure_hoistable_expr(value))
                }
                Leaf::Raw(Stmt::LexStore { name, value, .. }) => {
                    (this_aliases.contains(name) && is_this_alias_expr(value, &env, this_aliases))
                        || (scan.local_decl_names.contains(name) && is_pure_hoistable_expr(value))
                }
                Leaf::Raw(Stmt::Expr(e)) => {
                    is_super_call_expr(e)
                        || is_pure_hoistable_expr(e)
                        || matches!(
                            e,
                            Expr::Call { callee, .. } if is_method_named(callee, "addMonitor", &env)
                        )
                }
                Leaf::Raw(Stmt::StoreProp { object, value, .. }) => {
                    raw_ident_of(object).is_some_and(|id| scan.render_env.contains_key(&id))
                        && is_pure_hoistable_expr(value)
                }
                _ => false,
            };
            if !keeps_prefix_open {
                *hoist_prefix_open = false;
            }
        }
    };

    if owner_kind.is_observed_model() {
        let mut hoist_prefix_open = true;
        let mut stack: Vec<(std::slice::Iter<'_, SNode>, bool)> = vec![(ctor_body.iter(), true)];
        while let Some((iter, in_top_unconditional)) = stack.last_mut() {
            let top_uncond = *in_top_unconditional;
            let Some(n) = iter.next() else {
                stack.pop();
                continue;
            };
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        process_leaf(l, &mut hoist_prefix_open, top_uncond);
                    }
                }
                SNode::Block(body) => {
                    stack.push((body.iter(), top_uncond));
                }
                SNode::Labeled { body, .. } => {
                    hoist_prefix_open = false;
                    stack.push((body.iter(), false));
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    hoist_prefix_open = false;
                    stack.push((otherwise.iter(), false));
                    stack.push((then.iter(), false));
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::ForOf { body, .. }
                | SNode::ForIn { body, .. } => {
                    hoist_prefix_open = false;
                    stack.push((body.iter(), false));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    hoist_prefix_open = false;
                    if let Some(fin) = finally {
                        stack.push((fin.iter(), false));
                    }
                    for c in catches.iter().rev() {
                        stack.push((c.body.iter(), false));
                    }
                    stack.push((body.iter(), false));
                }
                SNode::Switch { cases, .. } => {
                    hoist_prefix_open = false;
                    for c in cases.iter().rev() {
                        stack.push((c.body.iter(), false));
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                    hoist_prefix_open = false;
                }
            }
        }
    } else {
        let mut always_open = true;
        walk_leaves(ctor_body, &mut |leaf| {
            process_leaf(leaf, &mut always_open, true);
        });
    }

    // 3. Emit any remaining `@Local` / `@Param` / `@Event` / `@Provider` / `@Consumer` /
    //    `@BuilderParam` / `@Trace` / `@Track` fields declared only via `ClassDecorators`
    //    without an explicit constructor property store.
    for prop_name in dec_order {
        if !seen.insert(prop_name.clone()) {
            continue;
        }
        if let Some(spec) = field_dec_specs.get(&prop_name) {
            let watch = watched_props.get(&prop_name).cloned();
            fields.push(make_decorated_field_from_spec(
                prop_name, spec, None, watch, owner_kind,
            ));
        }
    }

    (fields, hoisted_init_props)
}

pub(super) fn is_method_named(callee: &Expr, target: &str, env: &BTreeMap<String, Expr>) -> bool {
    match resolve_expr(callee, env) {
        Expr::PropName { name, .. } => name == target,
        Expr::Ident(s) | Expr::Temp { name: s, .. } => base_ident(s) == target,
        _ => false,
    }
}

pub(super) fn string_lit(e: Option<&Expr>, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(e?, env) {
        Expr::Lit(Lit::String(s)) => Some(s.clone()),
        _ => None,
    }
}

pub(super) fn backing_prop_name(e: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(e, env) {
        Expr::PropName { name, .. } => name
            .strip_prefix("__ob_")
            .or_else(|| name.strip_prefix("__"))
            .map(str::to_string),
        Expr::Ident(s) | Expr::Temp { name: s, .. } => {
            let b = base_ident(s);
            b.strip_prefix("__ob_")
                .or_else(|| b.strip_prefix("__"))
                .map(str::to_string)
        }
        _ => None,
    }
}
