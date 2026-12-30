//! TypeScript `enum Name { ... }` IIFE recovery (`Issue #35` Wave 2B).
//!
//! Gated strictly on `opts.ts || opts.has_sugar_extension()` so plain JavaScript
//! emission (`!opts.ts && !opts.has_sugar_extension()`) never emits TypeScript-only
//! `enum` declarations.
//!
//! Recognizes both `es2abc` two-block / diamond enum initialization sequences
//! and `tsc` direct `(function (E) { ... })(E || (E = {}))` IIFEs, verifying
//! that the helper closure consists solely of forward/reverse enum member
//! assignments and has zero other references across the batch.
//!
//! All traversals use explicit heap workstacks (`Vec`) — zero recursion.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::id::FuncId;
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{BinOp, CallKind, UnOp};

use crate::consts::{ConstMethodRefCache, sym_str};
use crate::emit::{PreparedFunc, escaped_temps};
use crate::expr::{Expr, Lit, LogicalOp};
use crate::folds::{leaf_exprs, push_expr_children};
use crate::legalize::{is_ident_name, is_legal_ident, sanitize, sanitize_cow};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode};

/// Backing storage kind of a recovered TypeScript `enum` declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TsEnumStorage {
    /// Function-local binding (`let`/`const`/SSA temp or own-frame `LexStore`).
    LocalDecl,
    /// Module-record slot (`Stmt::ModuleStore`), recovered only at the root
    /// statement list of a module-initializer function and hoisted to module
    /// scope when the initializer is emitted as a wrapped function.
    ModuleStore,
}

/// One recovered TypeScript `enum` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TsEnumDecl {
    /// Legalized enum binding name.
    pub name: String,
    /// Ordered `(member_name, initializer_expr)` pairs.
    pub members: Vec<(String, Expr)>,
    /// Backing storage kind (`LocalDecl` vs `ModuleStore`).
    pub(crate) storage: TsEnumStorage,
}

/// Maximum exact safe integer magnitude in IEEE-754 `f64` (`2^53 - 1`).
const MAX_SAFE_INT_MAG: u64 = 9_007_199_254_740_991;

/// Format an `f64` without `.0` when it is an exact finite safe integer (not `-0.0`).
#[must_use]
pub(crate) fn exact_f64_i64_str(x: f64) -> Option<String> {
    const MAX_SAFE_INT: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
    if !x.is_finite() || x.fract() != 0.0 || (x == 0.0 && x.is_sign_negative()) {
        return None;
    }
    if (-MAX_SAFE_INT..=MAX_SAFE_INT).contains(&x) {
        Some((x as i64).to_string())
    } else {
        None
    }
}

/// Collect enum names emitted at root level inside `nodes` for `ts_enums`, so
/// function-top and unwrapped module-top `let <Name>;` predeclarations are
/// suppressed without letting inner block-scoped `enum`s shadow outer `let`s.
#[must_use]
pub(crate) fn collect_emitted_enum_names(
    nodes: &[SNode],
    ts_enums: &BTreeMap<FuncId, TsEnumDecl>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if ts_enums.is_empty() {
        return out;
    }
    for n in nodes {
        if let SNode::Stmts(leaves) = n {
            for l in leaves {
                if let Some(fid) = match_enum_marker_leaf(l)
                    && let Some(decl) = ts_enums.get(&fid)
                {
                    out.insert(decl.name.clone());
                }
            }
        }
    }
    out
}

/// Collect `ModuleStore`-backed enum names at root level inside `nodes` for
/// wrapped module-initializer functions so module-scope `let <Name>;`
/// predeclarations are suppressed when the `enum` hoists to module top-level.
#[must_use]
pub(crate) fn collect_root_module_stored_enum_names(
    nodes: &[SNode],
    ts_enums: &BTreeMap<FuncId, TsEnumDecl>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if ts_enums.is_empty() {
        return out;
    }
    for n in nodes {
        if let SNode::Stmts(leaves) = n {
            for l in leaves {
                if let Some(fid) = match_enum_marker_leaf(l)
                    && let Some(decl) = ts_enums.get(&fid)
                    && decl.storage == TsEnumStorage::ModuleStore
                {
                    out.insert(decl.name.clone());
                }
            }
        }
    }
    out
}

/// Return `Some(fn_id)` when `stmt` is a normalized enum marker invocation
/// `Stmt::Expr(Call { callee: Closure { body: fn_id, .. }, args: [], .. })`.
#[inline]
#[must_use]
pub(crate) fn match_enum_marker_stmt(stmt: &Stmt) -> Option<FuncId> {
    let Stmt::Expr(Expr::Call {
        callee,
        this: None,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
    }) = stmt
    else {
        return None;
    };
    if !args.is_empty() {
        return None;
    }
    match callee.as_ref() {
        Expr::Closure { body, .. } => Some(*body),
        _ => None,
    }
}

#[inline]
pub(crate) fn match_enum_marker_leaf(leaf: &Leaf) -> Option<FuncId> {
    match leaf {
        Leaf::Raw(s) => match_enum_marker_stmt(s),
        _ => None,
    }
}

/// Recover TypeScript `enum` IIFEs across a prepared batch (`N20` deterministic
/// [`BTreeMap`] order), rewriting matched initialization blocks into single
/// marker statements and returning `fn_id -> TsEnumDecl`.
#[must_use]
pub(crate) fn desugar_ts_enums_in_batch(
    module: &Module,
    summary: Option<&crate::names::ModuleDesugarSummary>,
    method_refs: &ConstMethodRefCache,
    batch: &mut BTreeMap<FuncId, PreparedFunc>,
) -> BTreeMap<FuncId, TsEnumDecl> {
    let mut recovered: BTreeMap<FuncId, TsEnumDecl> = BTreeMap::new();
    if batch.len() < 2 {
        return recovered;
    }

    // 1. Count all inline closure & class method references across `batch`.
    let mut closure_refs: HashMap<FuncId, usize> = HashMap::new();
    let mut non_closure_refs: HashSet<FuncId> = HashSet::new();
    for prep in batch.values() {
        count_func_refs_in_nodes(
            &prep.body,
            method_refs,
            &mut closure_refs,
            &mut non_closure_refs,
        );
    }

    // 2. Parse single-use candidate enum initializer bodies (checking both
    //    batch-local and module-wide `ModuleDesugarSummary` reference counts so
    //    shared helper closures are never misclassified under tight `BatchLimits`).
    let mut candidates: BTreeMap<FuncId, Vec<(String, Expr)>> = BTreeMap::new();
    for (&fid, prep) in batch.iter() {
        if !summary.is_some_and(|s| s.is_multi_or_non_closure_ref(fid))
            && closure_refs.get(&fid) == Some(&1)
            && !non_closure_refs.contains(&fid)
            && let Some(members) = parse_enum_closure_body(prep)
        {
            candidates.insert(fid, members);
        }
    }
    if candidates.is_empty() {
        return recovered;
    }

    // 3. Rewrite matching invocation blocks in every `PreparedFunc` in `batch`
    //    using an iterative top-down pre-order traversal so backing storage
    //    kinds, module-init placement, and prior bindings in scope are enforced.
    let fids: Vec<FuncId> = batch.keys().copied().collect();
    for fid in fids {
        if candidates.contains_key(&fid) {
            continue;
        }
        let is_module_init = module.func(fid).is_some_and(|fd| {
            fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
        });
        let Some(prep) = batch.get_mut(&fid) else {
            continue;
        };
        let scope_info = EnumScopeInfo::build(prep, is_module_init);
        let census = LocalNameCensus::collect(&prep.body);
        rewrite_enums_in_func(
            &mut prep.body,
            &scope_info,
            &census,
            &candidates,
            &mut recovered,
        );
    }

    recovered
}

fn count_func_refs_in_nodes<'a>(
    nodes: &'a [SNode],
    method_refs: &ConstMethodRefCache,
    closure_refs: &mut HashMap<FuncId, usize>,
    non_closure_refs: &mut HashSet<FuncId>,
) {
    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut count_expr = |root: &'a Expr,
                          closure_refs: &mut HashMap<FuncId, usize>,
                          non_closure_refs: &mut HashSet<FuncId>| {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Closure { body, .. } => {
                    *closure_refs.entry(*body).or_insert(0) += 1;
                }
                Expr::Class {
                    ctor,
                    member_buffer,
                    members,
                    ..
                } => {
                    non_closure_refs.insert(*ctor);
                    for m in members {
                        non_closure_refs.insert(m.func);
                    }
                    for &m in method_refs.get(*member_buffer) {
                        non_closure_refs.insert(m);
                    }
                }
                Expr::Lit(lit) => {
                    collect_lit_method_refs(lit, non_closure_refs);
                }
                Expr::ObjectLit { entries } => {
                    for (k, v) in entries {
                        collect_lit_method_refs(k, non_closure_refs);
                        collect_lit_method_refs(v, non_closure_refs);
                    }
                }
                Expr::ArrayLit { elements } => {
                    for el in elements {
                        collect_lit_method_refs(el, non_closure_refs);
                    }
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
                        for e in leaf_exprs(l) {
                            count_expr(e, closure_refs, non_closure_refs);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    count_expr(cond, closure_refs, non_closure_refs);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        count_expr(c, closure_refs, non_closure_refs);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    count_expr(cond, closure_refs, non_closure_refs);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    count_expr(iter, closure_refs, non_closure_refs);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    count_expr(obj, closure_refs, non_closure_refs);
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
                    count_expr(disc, closure_refs, non_closure_refs);
                    for c in cases {
                        for t in &c.tests {
                            count_expr(t, closure_refs, non_closure_refs);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn collect_lit_method_refs(root: &Lit, out: &mut HashSet<FuncId>) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Lit::MethodRef(f) => {
                out.insert(*f);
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

#[inline]
fn ident_or_temp_cow(e: &Expr) -> Option<std::borrow::Cow<'_, str>> {
    match e {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => Some(sanitize_cow(n)),
        _ => None,
    }
}

fn ident_or_temp(e: &Expr) -> Option<String> {
    ident_or_temp_cow(e).map(std::borrow::Cow::into_owned)
}

fn numeric_value_of(e: &Expr) -> Option<f64> {
    let mut cur = e;
    let mut neg = false;
    loop {
        match cur {
            Expr::Lit(Lit::Number(bits)) => {
                let x = f64::from_bits(*bits);
                return x.is_finite().then_some(if neg { -x } else { x });
            }
            Expr::Lit(Lit::Int64(n)) => {
                let x = *n as f64;
                return Some(if neg { -x } else { x });
            }
            Expr::Lit(Lit::UInt64(n)) => {
                let x = *n as f64;
                return Some(if neg { -x } else { x });
            }
            Expr::Unary {
                op: UnOp::Minus,
                operand,
            } => {
                neg = !neg;
                cur = operand;
            }
            Expr::Unary {
                op: UnOp::ToNumeric | UnOp::ToNumber,
                operand,
            } => {
                cur = operand;
            }
            _ => return None,
        }
    }
}

fn same_enum_reverse_key(fwd_val: &Expr, rev_key: &Expr) -> bool {
    if fwd_val == rev_key {
        return true;
    }
    let Some(fv) = numeric_value_of(fwd_val) else {
        return false;
    };
    if let Some(rv) = numeric_value_of(rev_key) {
        return fv == rv;
    }
    if let Expr::Lit(Lit::String(s)) = rev_key
        && let Some(int_str) = exact_f64_i64_str(fv)
    {
        return s == &int_str;
    }
    false
}

/// Whether `mname` is a legal TypeScript `enum` member name (rejecting empty
/// keys and numeric member names forbidden by TypeScript `TS2452`).
#[must_use]
pub(crate) fn is_valid_ts_enum_member_name(mname: &str) -> bool {
    if mname.is_empty() {
        return false;
    }
    let t = mname.trim();
    if t.is_empty() {
        return true;
    }
    if t.parse::<f64>().is_ok_and(f64::is_finite) {
        return false;
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return false;
    }
    if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B"))
        && !bin.is_empty()
        && bin.bytes().all(|b| matches!(b, b'0' | b'1'))
    {
        return false;
    }
    if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O"))
        && !oct.is_empty()
        && oct.bytes().all(|b| matches!(b, b'0'..=b'7'))
    {
        return false;
    }
    true
}

/// Validate that `root` belongs to the exact TypeScript enum initializer
/// expression subset rendered losslessly by Stage C (finite numbers, safe
/// 53-bit integers, string literals, unary `+`/`-`/`~`, binary arithmetic and
/// bitwise operators, and legal enum member / `EnumName.Member` references).
#[must_use]
pub(crate) fn is_valid_ts_enum_expr(root: &Expr) -> bool {
    let mut stack: Vec<&Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(Lit::Number(bits)) => {
                if !f64::from_bits(*bits).is_finite() {
                    return false;
                }
            }
            Expr::Lit(Lit::String(_) | Lit::Utf16(_)) => {}
            Expr::Lit(Lit::Int64(v)) => {
                if v.unsigned_abs() > MAX_SAFE_INT_MAG {
                    return false;
                }
            }
            Expr::Lit(Lit::UInt64(v)) => {
                if *v > MAX_SAFE_INT_MAG {
                    return false;
                }
            }
            Expr::Ident(name) => {
                if !is_legal_ident(name) {
                    return false;
                }
            }
            Expr::PropName {
                object,
                name,
                dot_legal: true,
            } => {
                let Expr::Ident(obj_name) = object.as_ref() else {
                    return false;
                };
                if !is_legal_ident(obj_name) || !is_legal_ident(name) {
                    return false;
                }
            }
            Expr::Unary {
                op: UnOp::Minus | UnOp::BitNot | UnOp::ToNumeric | UnOp::ToNumber,
                operand,
            } => {
                stack.push(operand);
            }
            Expr::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Ashr
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Exp,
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

/// Substitute local `const t = ...` temps and `p.Member` / `p["Member"]`
/// self-references inside an enum initializer expression iteratively.
fn resolve_enum_member_expr(
    root: &Expr,
    enum_param: &str,
    enum_alias: Option<&str>,
    known_members: &HashSet<String>,
    temp_consts: &HashMap<String, Expr>,
) -> Option<Expr> {
    let mut cloned = root.clone();
    let is_p = |e: &Expr| -> bool {
        ident_or_temp(e).is_some_and(|n| n == enum_param || enum_alias.is_some_and(|a| n == a))
    };

    let mut stack: Vec<&mut Expr> = vec![&mut cloned];
    while let Some(cur) = stack.pop() {
        if let Some(tname) = ident_or_temp(cur)
            && let Some(cval) = temp_consts.get(&tname)
        {
            *cur = cval.clone();
            continue;
        }
        let self_member = match cur {
            Expr::PropName { object, name, .. } if is_p(object) => Some(name.clone()),
            Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key }
                if is_p(object) =>
            {
                match key.as_ref() {
                    Expr::Lit(Lit::String(s)) => Some(s.clone()),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(mname) = self_member {
            if known_members.contains(&mname) && is_legal_ident(&mname) {
                *cur = Expr::Ident(mname);
                continue;
            }
            return None;
        }

        match cur {
            Expr::Lit(Lit::Number(bits)) if f64::from_bits(*bits).is_finite() => {}
            Expr::Lit(Lit::String(_) | Lit::Utf16(_)) => {}
            Expr::Lit(Lit::Int64(v)) if v.unsigned_abs() <= MAX_SAFE_INT_MAG => {}
            Expr::Lit(Lit::UInt64(v)) if *v <= MAX_SAFE_INT_MAG => {}
            Expr::Unary {
                op: UnOp::Minus | UnOp::BitNot | UnOp::ToNumeric | UnOp::ToNumber,
                ..
            }
            | Expr::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Ashr
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Exp,
                ..
            } => {}
            _ => return None,
        }
        stack.extend(expr_children_mut_local(cur));
    }
    is_valid_ts_enum_expr(&cloned).then_some(cloned)
}

fn expr_children_mut_local(e: &mut Expr) -> Vec<&mut Expr> {
    crate::folds::expr_children_mut(e)
}

fn extract_forward_enum_store<'a>(
    leaf: &'a Leaf,
    is_p: &dyn Fn(&Expr) -> bool,
) -> Option<(String, &'a Expr)> {
    match leaf {
        Leaf::Raw(Stmt::StoreProp {
            object,
            name,
            value,
            ..
        }) if is_p(object) && !name.is_empty() => Some((name.clone(), value)),
        Leaf::Raw(
            Stmt::StoreDyn {
                object, key, value, ..
            }
            | Stmt::StoreIndex {
                object,
                index: key,
                value,
                ..
            },
        ) if is_p(object) => match key {
            Expr::Lit(Lit::String(s)) if !s.is_empty() => Some((s.clone(), value)),
            _ => None,
        },
        _ => None,
    }
}

fn match_reverse_enum_store(
    leaf: &Leaf,
    enum_param: &str,
    enum_alias: Option<&str>,
    known_members: &HashSet<String>,
    expected_member: &str,
    expected_val: &Expr,
    temp_consts: &HashMap<String, Expr>,
) -> bool {
    let is_p = |e: &Expr| -> bool {
        ident_or_temp(e).is_some_and(|n| n == enum_param || enum_alias.is_some_and(|a| n == a))
    };
    let resolve_atom = |e: &Expr| -> Expr {
        if let Some(tn) = ident_or_temp(e)
            && let Some(cv) = temp_consts.get(&tn)
        {
            cv.clone()
        } else {
            e.clone()
        }
    };
    let resolve_key = |e: &Expr| -> Expr {
        resolve_enum_member_expr(e, enum_param, enum_alias, known_members, temp_consts)
            .unwrap_or_else(|| resolve_atom(e))
    };
    match leaf {
        Leaf::Raw(
            Stmt::StoreIndex {
                object,
                index: key,
                value,
                ..
            }
            | Stmt::StoreDyn {
                object, key, value, ..
            },
        ) if is_p(object) => {
            let rv = resolve_atom(value);
            let is_direct_self_lookup = match key {
                Expr::PropName { object, name, .. } => is_p(object) && name == expected_member,
                Expr::PropDyn { object, key } | Expr::PropIndex { object, index: key } => {
                    is_p(object)
                        && matches!(key.as_ref(), Expr::Lit(Lit::String(s)) if s == expected_member)
                }
                _ => false,
            };
            let rk = resolve_key(key);
            matches!(&rv, Expr::Lit(Lit::String(s)) if s == expected_member)
                && (is_direct_self_lookup || same_enum_reverse_key(expected_val, &rk))
        }
        Leaf::Raw(Stmt::StoreProp {
            object,
            name,
            value,
            ..
        }) if is_p(object) => {
            let rv = resolve_atom(value);
            let rk = Expr::Lit(Lit::String(name.clone()));
            matches!(&rv, Expr::Lit(Lit::String(s)) if s == expected_member)
                && same_enum_reverse_key(expected_val, &rk)
        }
        _ => false,
    }
}

/// Parse an enum IIFE closure body `(function (E) { E["A"] = 0; E[0] = "A"; ... })`.
#[must_use]
pub(crate) fn parse_enum_closure_body(prep: &PreparedFunc) -> Option<Vec<(String, Expr)>> {
    if prep.rf.params.len() != prep.rf.hidden_params + 1 {
        return None;
    }
    let param_name = sanitize(&prep.rf.params[prep.rf.hidden_params]);
    let [SNode::Stmts(leaves)] = prep.body.as_slice() else {
        return None;
    };

    let mut alias_name: Option<String> = None;
    let mut temp_consts: HashMap<String, Expr> = HashMap::new();
    let mut seen_members: HashSet<String> = HashSet::new();
    let mut members: Vec<(String, Expr)> = Vec::new();

    let mut idx = 0usize;
    while idx < leaves.len() {
        let leaf = &leaves[idx];
        match leaf {
            Leaf::Raw(Stmt::Elided { .. } | Stmt::ScopePush { .. } | Stmt::ScopePop) => {
                idx += 1;
                continue;
            }
            Leaf::Raw(Stmt::Return(None | Some(Expr::Lit(Lit::Undefined)))) => {
                if leaves[idx + 1..]
                    .iter()
                    .all(|l| matches!(l, Leaf::Raw(Stmt::Elided { .. } | Stmt::ScopePop)))
                {
                    break;
                }
                return None;
            }
            _ => {}
        }

        // Optional entry alias `let v = p;` / `const v = p;`.
        if members.is_empty()
            && alias_name.is_none()
            && let Some((lhs, rhs)) = extract_local_const_or_let(leaf)
            && ident_or_temp(rhs).as_deref() == Some(param_name.as_str())
        {
            alias_name = Some(lhs);
            idx += 1;
            continue;
        }

        // Optional local constant temp `const t = -1.0;` / `const t = "hello";`.
        if let Some((tname, rhs)) = extract_local_const_only(leaf)
            && tname != param_name
            && alias_name.as_deref() != Some(tname.as_str())
            && let Some(resolved_c) = resolve_enum_member_expr(
                rhs,
                &param_name,
                alias_name.as_deref(),
                &seen_members,
                &temp_consts,
            )
        {
            temp_consts.insert(tname, resolved_c);
            idx += 1;
            continue;
        }

        let is_p = |e: &Expr| -> bool {
            ident_or_temp(e)
                .is_some_and(|n| n == param_name || alias_name.as_deref().is_some_and(|a| n == a))
        };

        let (mname, raw_val) = extract_forward_enum_store(leaf, &is_p)?;
        if !is_valid_ts_enum_member_name(&mname) {
            return None;
        }
        let resolved_val = resolve_enum_member_expr(
            raw_val,
            &param_name,
            alias_name.as_deref(),
            &seen_members,
            &temp_consts,
        )?;
        if !is_valid_ts_enum_expr(&resolved_val) || !seen_members.insert(mname.clone()) {
            return None;
        }

        // String-literal enum members never emit a reverse-mapping store in TS
        // (`P0`: do not attempt `match_reverse_enum_store`, which would falsely
        // consume a symmetric `Right = "Left"` after `Left = "Right"`!).
        // All numeric/computed TS enum members MUST have a reverse-mapping store
        // `p[val] = "Member";` (`P0-2`, rejecting `namespace NS` IIFEs).
        if matches!(resolved_val, Expr::Lit(Lit::String(_) | Lit::Utf16(_))) {
            idx += 1;
        } else {
            let mut next_idx = idx + 1;
            while next_idx < leaves.len()
                && matches!(leaves[next_idx], Leaf::Raw(Stmt::Elided { .. }))
            {
                next_idx += 1;
            }
            if next_idx < leaves.len()
                && match_reverse_enum_store(
                    &leaves[next_idx],
                    &param_name,
                    alias_name.as_deref(),
                    &seen_members,
                    &mname,
                    &resolved_val,
                    &temp_consts,
                )
            {
                idx = next_idx + 1;
            } else {
                return None;
            }
        }
        members.push((mname, resolved_val));
    }

    (!members.is_empty()).then_some(members)
}

fn extract_local_const_or_let(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Decl {
            name,
            value: Some(v),
            ..
        } => Some((sanitize(name), v)),
        Leaf::Raw(Stmt::Declare { name, value, .. } | Stmt::LexStore { name, value, .. }) => {
            Some((sanitize(name), value))
        }
        _ => None,
    }
}

fn extract_local_const_only(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Decl {
            name,
            mutable: false,
            value: Some(v),
        }
        | Leaf::Raw(Stmt::Declare {
            name,
            mutable: false,
            value: v,
            ..
        }) => Some((sanitize(name), v)),
        _ => None,
    }
}

struct LocalNameCensus {
    reads: HashMap<String, usize>,
    writes: HashMap<String, usize>,
}

impl LocalNameCensus {
    fn collect(nodes: &[SNode]) -> Self {
        let mut out = Self {
            reads: HashMap::new(),
            writes: HashMap::new(),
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
                        out.record_expr(cond);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body, .. } => {
                        if let Some(c) = cond {
                            out.record_expr(c);
                        }
                        nstack.push(body);
                    }
                    SNode::DoWhile { body, cond, .. } => {
                        out.record_expr(cond);
                        nstack.push(body);
                    }
                    SNode::ForOf {
                        binding,
                        iter,
                        body,
                        ..
                    } => {
                        *out.writes.entry(sanitize(binding)).or_insert(0) += 1;
                        out.record_expr(iter);
                        nstack.push(body);
                    }
                    SNode::ForIn {
                        binding, obj, body, ..
                    } => {
                        *out.writes.entry(sanitize(binding)).or_insert(0) += 1;
                        out.record_expr(obj);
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
                                *out.writes.entry(sanitize(b)).or_insert(0) += 1;
                            }
                            nstack.push(&c.body);
                        }
                        nstack.push(body);
                    }
                    SNode::Switch { disc, cases } => {
                        out.record_expr(disc);
                        for c in cases {
                            for t in &c.tests {
                                out.record_expr(t);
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

    fn record_leaf(&mut self, leaf: &Leaf) {
        match leaf {
            Leaf::Decl { name, .. }
            | Leaf::Assign { target: name, .. }
            | Leaf::Raw(
                Stmt::Declare { name, .. }
                | Stmt::PhiDecl { name, .. }
                | Stmt::PhiAssign { target: name, .. }
                | Stmt::CatchBind { name }
                | Stmt::LexStore { name, .. }
                | Stmt::ModuleStore { name, .. }
                | Stmt::GlobalStore { name, .. },
            ) => {
                *self.writes.entry(sanitize(name)).or_insert(0) += 1;
            }
            Leaf::Destructure { keys, rest, .. } => {
                *self.writes.entry(sanitize(rest)).or_insert(0) += 1;
                for (_, t) in keys {
                    *self.writes.entry(sanitize(t)).or_insert(0) += 1;
                }
            }
            Leaf::ObjDestructure { keys, .. } => {
                for (_, t) in keys {
                    *self.writes.entry(sanitize(t)).or_insert(0) += 1;
                }
            }
            Leaf::Raw(_) => {}
        }
        for e in leaf_exprs(leaf) {
            self.record_expr(e);
        }
    }

    fn record_expr(&mut self, root: &Expr) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur {
                let clean = sanitize_cow(n);
                if let Some(slot) = self.reads.get_mut(clean.as_ref()) {
                    *slot += 1;
                } else {
                    self.reads.insert(clean.into_owned(), 1);
                }
            }
            push_expr_children(cur, &mut stack);
        }
    }
}

fn is_empty_object_expr(e: &Expr) -> bool {
    match e {
        Expr::ObjectLit { entries } => entries.is_empty(),
        Expr::ObjectBuild { entries } => entries.is_empty(),
        _ => false,
    }
}

fn extract_any_binding_store(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Assign { target, value } => Some((sanitize(target), value)),
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => Some((sanitize(name), value)),
        Leaf::Raw(
            Stmt::Declare { name, value, .. }
            | Stmt::LexStore { name, value, .. }
            | Stmt::ModuleStore { name, value, .. }
            | Stmt::GlobalStore { name, value, .. },
        ) => Some((sanitize(name), value)),
        _ => None,
    }
}

fn is_undef_init_for(leaf: &Leaf, enum_name: &str, undef_temps: &HashSet<String>) -> bool {
    let is_undef_val = |v: &Expr| -> bool {
        matches!(v, Expr::Lit(Lit::Undefined))
            || matches!(v, Expr::Ident(s) if s == "undefined")
            || ident_or_temp(v).is_some_and(|t| undef_temps.contains(&t))
    };
    match leaf {
        Leaf::Decl {
            name, value: None, ..
        } => sanitize(name) == enum_name,
        Leaf::Decl {
            name,
            value: Some(v),
            ..
        }
        | Leaf::Assign {
            target: name,
            value: v,
        }
        | Leaf::Raw(
            Stmt::LexStore { name, value: v, .. }
            | Stmt::ModuleStore { name, value: v, .. }
            | Stmt::GlobalStore { name, value: v, .. },
        ) => sanitize(name) == enum_name && is_undef_val(v),
        _ => false,
    }
}

fn extract_closure_binding_leaf(
    leaf: &Leaf,
    candidates: &BTreeMap<FuncId, Vec<(String, Expr)>>,
    census: &LocalNameCensus,
) -> Option<(String, FuncId)> {
    let (vname, val) = extract_any_binding_store(leaf)?;
    let Expr::Closure { body, .. } = val else {
        return None;
    };
    if candidates.contains_key(body)
        && census.reads.get(&vname) == Some(&1)
        && census.writes.get(&vname) == Some(&1)
    {
        Some((vname, *body))
    } else {
        None
    }
}

struct EnumScopeInfo {
    is_module_init: bool,
    own_scope_pushes: usize,
    param_names: HashSet<String>,
    global_store_names: HashSet<String>,
    outer_lex_names: HashSet<String>,
    escaped_temps: BTreeSet<String>,
    undef_temps: HashSet<String>,
}

impl EnumScopeInfo {
    fn build(prep: &PreparedFunc, is_module_init: bool) -> Self {
        let mut param_names = HashSet::new();
        for (idx, p) in prep.rf.params.iter().enumerate() {
            let raw = p.strip_prefix("...").unwrap_or(p);
            let clean = sanitize(raw);
            if idx >= prep.rf.hidden_params || clean != "this" {
                if !clean.is_empty() && clean != "this" {
                    param_names.insert(clean);
                }
                if !raw.is_empty() && raw != "this" {
                    param_names.insert(raw.to_string());
                }
            }
        }

        let mut global_store_names = HashSet::new();
        let mut outer_lex_names = HashSet::new();
        for blk in &prep.rf.blocks {
            for st in &blk.stmts {
                match st {
                    Stmt::GlobalStore { name, .. } => {
                        global_store_names.insert(sanitize(name));
                    }
                    Stmt::LexStore {
                        own: false, name, ..
                    } => {
                        outer_lex_names.insert(sanitize(name));
                    }
                    _ => {}
                }
            }
        }

        let mut own_scope_pushes = 0usize;
        let mut nstack: Vec<&[SNode]> = vec![&prep.body];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            if matches!(l, Leaf::Raw(Stmt::ScopePush { .. })) {
                                own_scope_pushes += 1;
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
                    | SNode::Labeled { body: b, .. }
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. }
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

        let mut undef_temp_candidates: HashSet<String> = HashSet::new();
        let mut write_counts: HashMap<String, usize> = HashMap::new();
        let mut nstack: Vec<&[SNode]> = vec![&prep.body];
        while let Some(slice) = nstack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Raw(Stmt::GlobalStore { name, .. }) => {
                                    global_store_names.insert(sanitize(name));
                                }
                                Leaf::Raw(Stmt::LexStore {
                                    level, own, name, ..
                                }) if !*own || (*level as usize) >= own_scope_pushes => {
                                    outer_lex_names.insert(sanitize(name));
                                }
                                Leaf::Raw(Stmt::Declare {
                                    name,
                                    mutable: false,
                                    value,
                                    ..
                                })
                                | Leaf::Decl {
                                    name,
                                    mutable: false,
                                    value: Some(value),
                                } if matches!(value, Expr::Lit(Lit::Undefined))
                                    || matches!(value, Expr::Ident(s) if s == "undefined") =>
                                {
                                    undef_temp_candidates.insert(sanitize(name));
                                }
                                _ => {}
                            }
                            if let Some((wname, _)) = extract_any_binding_store(l) {
                                *write_counts.entry(wname).or_insert(0) += 1;
                            } else if let Leaf::Decl {
                                name, value: None, ..
                            } = l
                            {
                                *write_counts.entry(sanitize(name)).or_insert(0) += 1;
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
                    | SNode::Labeled { body: b, .. }
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. }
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

        undef_temp_candidates.retain(|t| write_counts.get(t) == Some(&1));

        Self {
            is_module_init,
            own_scope_pushes,
            param_names,
            global_store_names,
            outer_lex_names,
            escaped_temps: escaped_temps(&prep.body),
            undef_temps: undef_temp_candidates,
        }
    }
}

fn classify_enum_store_leaf(
    leaf: &Leaf,
    enum_name: &str,
    is_root_seq: bool,
    has_local_decl_undef: bool,
    scope: &EnumScopeInfo,
) -> Option<TsEnumStorage> {
    if !is_legal_ident(enum_name)
        || scope.param_names.contains(enum_name)
        || scope.global_store_names.contains(enum_name)
        || scope.outer_lex_names.contains(enum_name)
    {
        return None;
    }
    match leaf {
        Leaf::Raw(Stmt::GlobalStore { .. }) => None,
        Leaf::Raw(Stmt::ModuleStore { .. }) => {
            (is_root_seq && scope.is_module_init).then_some(TsEnumStorage::ModuleStore)
        }
        Leaf::Decl { .. } => Some(TsEnumStorage::LocalDecl),
        Leaf::Raw(Stmt::Declare { .. }) => {
            (!scope.escaped_temps.contains(enum_name)).then_some(TsEnumStorage::LocalDecl)
        }
        Leaf::Raw(Stmt::LexStore {
            level, own: true, ..
        }) => (is_root_seq && (*level as usize) < scope.own_scope_pushes)
            .then_some(TsEnumStorage::LocalDecl),
        Leaf::Assign { .. } => {
            (is_root_seq || has_local_decl_undef).then_some(TsEnumStorage::LocalDecl)
        }
        _ => None,
    }
}

fn record_writes_in_leaf(leaf: &Leaf, out: &mut HashSet<String>) {
    match leaf {
        Leaf::Decl { name, .. }
        | Leaf::Assign { target: name, .. }
        | Leaf::Raw(
            Stmt::Declare { name, .. }
            | Stmt::PhiDecl { name, .. }
            | Stmt::PhiAssign { target: name, .. }
            | Stmt::CatchBind { name }
            | Stmt::LexStore { name, .. }
            | Stmt::ModuleStore { name, .. }
            | Stmt::GlobalStore { name, .. },
        ) => {
            out.insert(sanitize(name));
        }
        Leaf::Destructure { keys, rest, .. } => {
            out.insert(sanitize(rest));
            for (_, t) in keys {
                out.insert(sanitize(t));
            }
        }
        Leaf::ObjDestructure { keys, .. } => {
            for (_, t) in keys {
                out.insert(sanitize(t));
            }
        }
        Leaf::Raw(_) => {}
    }
}

fn leaf_writes_ident(leaf: &Leaf, target: &str) -> bool {
    match leaf {
        Leaf::Decl { name, .. }
        | Leaf::Assign { target: name, .. }
        | Leaf::Raw(
            Stmt::Declare { name, .. }
            | Stmt::PhiDecl { name, .. }
            | Stmt::PhiAssign { target: name, .. }
            | Stmt::CatchBind { name }
            | Stmt::LexStore { name, .. }
            | Stmt::ModuleStore { name, .. }
            | Stmt::GlobalStore { name, .. },
        ) => sanitize_cow(name) == target,
        Leaf::Destructure { keys, rest, .. } => {
            sanitize_cow(rest) == target || keys.iter().any(|(_, t)| sanitize_cow(t) == target)
        }
        Leaf::ObjDestructure { keys, .. } => keys.iter().any(|(_, t)| sanitize_cow(t) == target),
        Leaf::Raw(_) => false,
    }
}

fn collect_writes_in_snode(node: &SNode) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut stack: Vec<&SNode> = vec![node];
    while let Some(cur) = stack.pop() {
        match cur {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    record_writes_in_leaf(l, &mut out);
                }
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.extend(otherwise.iter());
                stack.extend(then.iter());
            }
            SNode::While { body, .. } | SNode::DoWhile { body, .. } => {
                stack.extend(body.iter());
            }
            SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                out.insert(sanitize(binding));
                stack.extend(body.iter());
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => {
                stack.extend(body.iter());
            }
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    stack.extend(fin.iter());
                }
                for c in catches {
                    if let Some(b) = &c.binding {
                        out.insert(sanitize(b));
                    }
                    stack.extend(c.body.iter());
                }
                stack.extend(body.iter());
            }
            SNode::Switch { cases, .. } => {
                for c in cases {
                    stack.extend(c.body.iter());
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
    out
}

struct EnumIfInitMatch<'a> {
    enum_name: String,
    opt_phi: Option<String>,
    opt_alias_li: Option<usize>,
    store_leaf: &'a Leaf,
}

/// Match `SNode::If` initializing `E = {}` (with optional `phi`), returning
/// the matched enum binding name, optional phi name, optional preceding alias
/// leaf index, and the store leaf assigning `{}` to `E`.
fn match_enum_init_if_node<'a>(
    node: &'a SNode,
    census: &LocalNameCensus,
    prev_ident_aliases: &HashMap<String, (usize, String)>,
) -> Option<EnumIfInitMatch<'a>> {
    let SNode::If {
        cond,
        then,
        otherwise,
    } = node
    else {
        return None;
    };
    let mut c = cond;
    let mut negated = false;
    loop {
        match c {
            Expr::Unary {
                op: UnOp::IsTrue | UnOp::JumpNez,
                operand,
            } => c = operand,
            Expr::Unary {
                op: UnOp::LogicalNot | UnOp::IsFalse | UnOp::JumpEqz,
                operand,
            } => {
                c = operand;
                negated = !negated;
            }
            _ => break,
        }
    }
    let cond_name = match c {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => sanitize(n),
        Expr::Compare { op, left, right } => {
            if !matches!(
                op,
                erek_ir::op::CmpOp::Eq
                    | erek_ir::op::CmpOp::NotEq
                    | erek_ir::op::CmpOp::StrictEq
                    | erek_ir::op::CmpOp::StrictNotEq
            ) {
                return None;
            }
            let is_eq = matches!(op, erek_ir::op::CmpOp::Eq | erek_ir::op::CmpOp::StrictEq);
            let is_loose = matches!(op, erek_ir::op::CmpOp::Eq | erek_ir::op::CmpOp::NotEq);
            let is_undef_lit = |e: &Expr| -> bool {
                matches!(e, Expr::Lit(Lit::Undefined))
                    || matches!(e, Expr::Ident(s) if s == "undefined")
                    || matches!(e, Expr::Unary { op: UnOp::Void, .. })
            };
            let match_typeof_undef = |a: &Expr, b: &Expr| -> Option<String> {
                if let Expr::Unary {
                    op: UnOp::TypeOf,
                    operand,
                } = a
                    && matches!(b, Expr::Lit(Lit::String(s)) if s == "undefined")
                {
                    ident_or_temp(operand)
                } else {
                    None
                }
            };
            let id_opt = if is_undef_lit(right) {
                ident_or_temp(left)
            } else if is_undef_lit(left) {
                ident_or_temp(right)
            } else if is_loose && matches!(right.as_ref(), Expr::Lit(Lit::Null)) {
                ident_or_temp(left)
            } else if is_loose && matches!(left.as_ref(), Expr::Lit(Lit::Null)) {
                ident_or_temp(right)
            } else {
                match_typeof_undef(left, right).or_else(|| match_typeof_undef(right, left))
            };
            if is_eq {
                negated = !negated;
            }
            id_opt?
        }
        _ => return None,
    };
    let (enum_name, opt_alias_li, expected_alias_reads) =
        if let Some((ali, orig)) = prev_ident_aliases.get(&cond_name) {
            (orig.clone(), Some(*ali), true)
        } else {
            (cond_name.clone(), None, false)
        };
    if !is_ident_name(&enum_name) {
        return None;
    }

    let (truthy_arm, falsy_arm) = if negated {
        (otherwise.as_slice(), then.as_slice())
    } else {
        (then.as_slice(), otherwise.as_slice())
    };

    // Case 1: No phi (`if (!E) { E = {}; }`).
    if truthy_arm.is_empty() {
        if expected_alias_reads && census.reads.get(&cond_name) != Some(&1) {
            return None;
        }
        let [SNode::Stmts(fleaves)] = falsy_arm else {
            return None;
        };
        let non_elided: Vec<&Leaf> = fleaves
            .iter()
            .filter(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
            .collect();
        if non_elided.len() == 1
            && let Some((lhs, rhs)) = extract_any_binding_store(non_elided[0])
            && lhs == enum_name
            && is_empty_object_expr(rhs)
        {
            return Some(EnumIfInitMatch {
                enum_name,
                opt_phi: None,
                opt_alias_li,
                store_leaf: non_elided[0],
            });
        }
        return None;
    }

    // Case 2: Phi diamond (`if (E) { phi = E; } else { const o = {}; E = o; phi = o; }`).
    fn collect_clean(arm: &[SNode]) -> Option<Vec<&Leaf>> {
        if arm.is_empty() || arm.len() > 2 {
            return None;
        }
        let mut out = Vec::new();
        for n in arm {
            let SNode::Stmts(ls) = n else {
                return None;
            };
            out.extend(
                ls.iter()
                    .filter(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. }))),
            );
        }
        Some(out)
    }
    let t_clean = collect_clean(truthy_arm)?;
    if t_clean.len() != 1 {
        return None;
    }
    let Leaf::Raw(Stmt::PhiAssign {
        target: phi_name,
        value: t_val,
        exceptional: false,
        ..
    }) = t_clean[0]
    else {
        return None;
    };
    let t_id = ident_or_temp(t_val)?;
    if expected_alias_reads {
        let req_reads = if t_id == cond_name { 2 } else { 1 };
        if (t_id != cond_name && t_id != enum_name)
            || census.reads.get(&cond_name) != Some(&req_reads)
        {
            return None;
        }
    } else if t_id != enum_name {
        return None;
    }
    let phi_clean = sanitize(phi_name);
    if census.reads.get(&phi_clean) != Some(&1) {
        return None;
    }

    let f_clean = collect_clean(falsy_arm)?;
    let matched_store: Option<&Leaf> = match f_clean.as_slice() {
        [
            store_l,
            Leaf::Raw(Stmt::PhiAssign {
                target: fp,
                value: fv,
                exceptional: false,
                ..
            }),
        ] if sanitize(fp) == phi_clean => extract_any_binding_store(store_l)
            .filter(|(lhs, rhs)| {
                *lhs == enum_name
                    && is_empty_object_expr(rhs)
                    && (is_empty_object_expr(fv)
                        || ident_or_temp(fv).as_deref() == Some(enum_name.as_str()))
            })
            .map(|_| *store_l),
        [
            decl_o,
            store_l,
            Leaf::Raw(Stmt::PhiAssign {
                target: fp,
                value: fv,
                exceptional: false,
                ..
            }),
        ] if sanitize(fp) == phi_clean => {
            if let Some((o_name, o_rhs)) = extract_any_binding_store(decl_o)
                && is_empty_object_expr(o_rhs)
                && let Some((lhs, s_rhs)) = extract_any_binding_store(store_l)
                && lhs == enum_name
                && ident_or_temp(s_rhs).as_deref() == Some(o_name.as_str())
                && (ident_or_temp(fv).as_deref() == Some(o_name.as_str())
                    || ident_or_temp(fv).as_deref() == Some(enum_name.as_str()))
            {
                Some(*store_l)
            } else {
                None
            }
        }
        _ => None,
    };
    matched_store.map(|store_leaf| EnumIfInitMatch {
        enum_name,
        opt_phi: Some(phi_clean),
        opt_alias_li,
        store_leaf,
    })
}

/// Match `E || {}` / `E ?? {}` / `E ? E : {}` / `{}` on `enum_name` when
/// actually assigned back to `E` (`E = E || {}` / `E = {}`).
fn is_enum_obj_init_rhs(rhs: &Expr, enum_name: &str) -> bool {
    if is_empty_object_expr(rhs) {
        return true;
    }
    match rhs {
        Expr::Logical {
            op: LogicalOp::Or | LogicalOp::Nullish,
            left,
            right,
        } => ident_or_temp(left).as_deref() == Some(enum_name) && is_empty_object_expr(right),
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => {
            ident_or_temp(cond).as_deref() == Some(enum_name)
                && ident_or_temp(then_expr).as_deref() == Some(enum_name)
                && is_empty_object_expr(else_expr)
        }
        _ => false,
    }
}

fn make_enum_marker_leaf(fn_id: FuncId, enum_name: &str) -> Leaf {
    Leaf::Raw(Stmt::Expr(Expr::Call {
        callee: Box::new(Expr::Closure {
            body: fn_id,
            name: enum_name.to_string(),
            kind: FunctionKind::Function,
            captures: Vec::new(),
        }),
        this: None,
        args: Vec::new(),
        kind: CallKind::Dynamic,
    }))
}

fn leaf_reads_ident(leaf: &Leaf, target: &str) -> bool {
    let mut stack = Vec::new();
    for e in leaf_exprs(leaf) {
        stack.clear();
        stack.push(e);
        while let Some(cur) = stack.pop() {
            if ident_or_temp_cow(cur).as_deref() == Some(target) {
                return true;
            }
            push_expr_children(cur, &mut stack);
        }
    }
    false
}

fn snode_reads_ident<'a>(node: &'a SNode, target: &str) -> bool {
    let mut estack: Vec<&'a Expr> = Vec::new();
    let mut expr_reads = |root: &'a Expr| -> bool {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            if ident_or_temp_cow(cur).as_deref() == Some(target) {
                return true;
            }
            push_expr_children(cur, &mut estack);
        }
        false
    };
    let mut stack: Vec<&SNode> = vec![node];
    while let Some(cur) = stack.pop() {
        match cur {
            SNode::Stmts(leaves) => {
                if leaves.iter().any(|l| leaf_reads_ident(l, target)) {
                    return true;
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                if expr_reads(cond) {
                    return true;
                }
                stack.extend(otherwise.iter());
                stack.extend(then.iter());
            }
            SNode::While { cond, body, .. } => {
                if cond.as_ref().is_some_and(&mut expr_reads) {
                    return true;
                }
                stack.extend(body.iter());
            }
            SNode::DoWhile { body, cond, .. } => {
                if expr_reads(cond) {
                    return true;
                }
                stack.extend(body.iter());
            }
            SNode::ForOf { iter, body, .. } => {
                if expr_reads(iter) {
                    return true;
                }
                stack.extend(body.iter());
            }
            SNode::ForIn { obj, body, .. } => {
                if expr_reads(obj) {
                    return true;
                }
                stack.extend(body.iter());
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => {
                stack.extend(body.iter());
            }
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    stack.extend(fin.iter());
                }
                for c in catches {
                    stack.extend(c.body.iter());
                }
                stack.extend(body.iter());
            }
            SNode::Switch { disc, cases } => {
                if expr_reads(disc) {
                    return true;
                }
                for c in cases {
                    if c.tests.iter().any(&mut expr_reads) {
                        return true;
                    }
                    stack.extend(c.body.iter());
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
    false
}

/// Validate `seq[..node_end_exclusive]` (with optional leaf cutoff
/// `tail_leaf_limit` in the last node) for `enum_name`: every prior write to
/// `enum_name` in the same sequence must be an `undefined` initialization
/// (`let E;` / `E = undefined;`), no compound sibling node may write
/// `enum_name`, and zero reads of `enum_name` (other than `skip_read`) may
/// appear anywhere before the enum initialization.
fn collect_consumable_undef_inits_in_seq_prefix(
    seq: &[SNode],
    node_end_exclusive: usize,
    tail_leaf_limit: Option<usize>,
    skip_read: Option<(usize, usize)>,
    enum_name: &str,
    undef_temps: &HashSet<String>,
) -> Option<(BTreeMap<usize, BTreeSet<usize>>, bool)> {
    let mut undef_sites: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut has_local_decl = false;

    for (ni, node) in seq[..node_end_exclusive].iter().enumerate() {
        match node {
            SNode::Stmts(leaves) => {
                let limit = if ni + 1 == node_end_exclusive {
                    tail_leaf_limit.unwrap_or(leaves.len()).min(leaves.len())
                } else {
                    leaves.len()
                };
                for (li, leaf) in leaves[..limit].iter().enumerate() {
                    if leaf_writes_ident(leaf, enum_name) {
                        if !is_undef_init_for(leaf, enum_name, undef_temps) {
                            return None;
                        }
                        if matches!(leaf, Leaf::Decl { .. }) {
                            has_local_decl = true;
                        }
                        undef_sites.entry(ni).or_default().insert(li);
                    } else if Some((ni, li)) != skip_read && leaf_reads_ident(leaf, enum_name) {
                        return None;
                    }
                }
            }
            other => {
                if collect_writes_in_snode(other).contains(enum_name)
                    || snode_reads_ident(other, enum_name)
                {
                    return None;
                }
            }
        }
    }
    Some((undef_sites, has_local_decl))
}

fn is_guaranteed_primitive_const_expr(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(
                Lit::Number(_)
                | Lit::Int64(_)
                | Lit::UInt64(_)
                | Lit::Bool(_)
                | Lit::Null
                | Lit::Undefined
                | Lit::String(_)
                | Lit::Utf16(_),
            ) => {}
            Expr::Unary {
                op:
                    UnOp::Minus
                    | UnOp::BitNot
                    | UnOp::LogicalNot
                    | UnOp::Void
                    | UnOp::TypeOf
                    | UnOp::IsTrue
                    | UnOp::IsFalse
                    | UnOp::JumpNez
                    | UnOp::JumpEqz
                    | UnOp::ToNumeric
                    | UnOp::ToNumber,
                operand,
            } => stack.push(operand),
            Expr::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Mod
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Ashr
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Exp,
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

fn is_pure_declarative_module_init_expr(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_)
            | Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::GlobalThis
            | Expr::NewTarget
            | Expr::ObjectLit { .. }
            | Expr::ArrayLit { .. } => {}
            Expr::Closure { captures, .. } => {
                stack.extend(captures.iter().map(|(_, e)| e));
            }
            Expr::Class { heritage, .. } => {
                if let Some(h) = heritage {
                    stack.push(h);
                }
            }
            Expr::ObjectBuild { entries } => {
                for entry in entries {
                    match entry {
                        crate::expr::ObjEntry::KeyValue(_, v)
                        | crate::expr::ObjEntry::Method(_, v) => stack.push(v),
                        _ => return false,
                    }
                }
            }
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    match el {
                        crate::expr::ArrayElem::Item(v) => stack.push(v),
                        crate::expr::ArrayElem::Spread(_) => return false,
                    }
                }
            }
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
            Expr::Unary {
                op: UnOp::Minus | UnOp::BitNot | UnOp::ToNumeric | UnOp::ToNumber,
                operand,
            } => {
                if !is_guaranteed_primitive_const_expr(operand) {
                    return false;
                }
            }
            Expr::Binary { .. } => {
                if !is_guaranteed_primitive_const_expr(cur) {
                    return false;
                }
            }
            Expr::Logical { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(cond);
            }
            Expr::Compare {
                op:
                    erek_ir::op::CmpOp::Eq
                    | erek_ir::op::CmpOp::NotEq
                    | erek_ir::op::CmpOp::StrictEq
                    | erek_ir::op::CmpOp::StrictNotEq,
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

fn is_pure_declarative_module_init_leaf(leaf: &Leaf) -> bool {
    if matches!(leaf, Leaf::Raw(Stmt::Elided { .. })) || match_enum_marker_leaf(leaf).is_some() {
        return true;
    }
    match leaf {
        Leaf::Decl { value: None, .. } => true,
        Leaf::Decl {
            value: Some(rhs), ..
        }
        | Leaf::Assign { value: rhs, .. }
        | Leaf::Raw(
            Stmt::Declare { value: rhs, .. }
            | Stmt::LexStore { value: rhs, .. }
            | Stmt::ModuleStore { value: rhs, .. },
        ) => is_pure_declarative_module_init_expr(rhs),
        _ => false,
    }
}

fn is_pure_module_init_prefix_before_enum(
    seq: &[SNode],
    node_end_exclusive: usize,
    tail_leaf_limit: Option<usize>,
    setup_sites: &BTreeMap<usize, BTreeSet<usize>>,
) -> bool {
    for (ni, node) in seq[..node_end_exclusive].iter().enumerate() {
        let SNode::Stmts(leaves) = node else {
            return false;
        };
        let limit = if ni + 1 == node_end_exclusive {
            tail_leaf_limit.unwrap_or(leaves.len()).min(leaves.len())
        } else {
            leaves.len()
        };
        let skip_set = setup_sites.get(&ni);
        for (li, leaf) in leaves[..limit].iter().enumerate() {
            if skip_set.is_some_and(|s| s.contains(&li)) {
                continue;
            }
            if !is_pure_declarative_module_init_leaf(leaf) {
                return false;
            }
        }
    }
    true
}

fn rewrite_enums_in_func(
    root: &mut Vec<SNode>,
    scope: &EnumScopeInfo,
    census: &LocalNameCensus,
    candidates: &BTreeMap<FuncId, Vec<(String, Expr)>>,
    recovered: &mut BTreeMap<FuncId, TsEnumDecl>,
) {
    struct SeqTask<'a> {
        seq: &'a mut Vec<SNode>,
        is_root_seq: bool,
        enclosing_writes: HashSet<String>,
    }

    let mut stack = vec![SeqTask {
        seq: root,
        is_root_seq: true,
        enclosing_writes: scope.param_names.clone(),
    }];

    while let Some(SeqTask {
        seq,
        is_root_seq,
        enclosing_writes,
    }) = stack.pop()
    {
        rewrite_enums_in_seq(
            seq,
            is_root_seq,
            &enclosing_writes,
            scope,
            census,
            candidates,
            recovered,
        );

        let mut running_writes = enclosing_writes;
        let mut child_tasks: Vec<SeqTask<'_>> = Vec::new();
        for node in seq.iter_mut() {
            let node_writes = collect_writes_in_snode(node);
            match node {
                SNode::If {
                    then, otherwise, ..
                } => {
                    child_tasks.push(SeqTask {
                        seq: then,
                        is_root_seq: false,
                        enclosing_writes: running_writes.clone(),
                    });
                    child_tasks.push(SeqTask {
                        seq: otherwise,
                        is_root_seq: false,
                        enclosing_writes: running_writes.clone(),
                    });
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. } => {
                    child_tasks.push(SeqTask {
                        seq: body,
                        is_root_seq: false,
                        enclosing_writes: running_writes.clone(),
                    });
                }
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    let mut inner_w = running_writes.clone();
                    inner_w.insert(sanitize(binding));
                    child_tasks.push(SeqTask {
                        seq: body,
                        is_root_seq: false,
                        enclosing_writes: inner_w,
                    });
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    child_tasks.push(SeqTask {
                        seq: body,
                        is_root_seq: false,
                        enclosing_writes: running_writes.clone(),
                    });
                    for c in catches {
                        let mut cw = running_writes.clone();
                        if let Some(b) = &c.binding {
                            cw.insert(sanitize(b));
                        }
                        child_tasks.push(SeqTask {
                            seq: &mut c.body,
                            is_root_seq: false,
                            enclosing_writes: cw,
                        });
                    }
                    if let Some(fin) = finally {
                        child_tasks.push(SeqTask {
                            seq: fin,
                            is_root_seq: false,
                            enclosing_writes: running_writes.clone(),
                        });
                    }
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        child_tasks.push(SeqTask {
                            seq: &mut c.body,
                            is_root_seq: false,
                            enclosing_writes: running_writes.clone(),
                        });
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
            running_writes.extend(node_writes);
        }
        // Push in reverse so children execute in deterministic left-to-right pre-order.
        while let Some(task) = child_tasks.pop() {
            stack.push(task);
        }
    }
}

fn rewrite_enums_in_seq(
    seq: &mut Vec<SNode>,
    is_root_seq: bool,
    enclosing_writes: &HashSet<String>,
    scope: &EnumScopeInfo,
    census: &LocalNameCensus,
    candidates: &BTreeMap<FuncId, Vec<(String, Expr)>>,
    recovered: &mut BTreeMap<FuncId, TsEnumDecl>,
) {
    // Pass A: Multi-node `SNode::If` (`seq[k]`) + `SNode::Stmts` (`seq[k + 1]`).
    let mut k = 0usize;
    while k + 1 < seq.len() {
        let mut prev_closure_binds: HashMap<String, (usize, FuncId)> = HashMap::new();
        let mut prev_ident_aliases: HashMap<String, (usize, String)> = HashMap::new();
        if k > 0
            && let SNode::Stmts(prev_leaves) = &seq[k - 1]
        {
            for (pli, pl) in prev_leaves.iter().enumerate() {
                if let Some((vname, fid)) = extract_closure_binding_leaf(pl, candidates, census) {
                    prev_closure_binds.insert(vname, (pli, fid));
                } else if let Some((al, rhs)) = extract_local_const_only(pl)
                    && let Some(orig) = ident_or_temp(rhs)
                    && al != orig
                    && is_ident_name(&orig)
                    && census.writes.get(&al) == Some(&1)
                {
                    prev_ident_aliases.insert(al, (pli, orig));
                }
            }
        }

        let Some(EnumIfInitMatch {
            enum_name,
            opt_phi,
            opt_alias_li,
            store_leaf,
        }) = match_enum_init_if_node(&seq[k], census, &prev_ident_aliases)
        else {
            k += 1;
            continue;
        };

        if enclosing_writes.contains(&enum_name) {
            k += 1;
            continue;
        }

        let skip_read = opt_alias_li.and_then(|ali| k.checked_sub(1).map(|pni| (pni, ali)));
        let Some((mut prev_undef_sites, has_local_decl_undef)) =
            collect_consumable_undef_inits_in_seq_prefix(
                seq,
                k,
                None,
                skip_read,
                &enum_name,
                &scope.undef_temps,
            )
        else {
            k += 1;
            continue;
        };

        let Some(storage) = classify_enum_store_leaf(
            store_leaf,
            &enum_name,
            is_root_seq,
            has_local_decl_undef,
            scope,
        ) else {
            k += 1;
            continue;
        };

        struct EnumIfCallMatch {
            fn_id: FuncId,
            prev_cls_li: Option<usize>,
            next_cls_li: Option<usize>,
            call_li: usize,
            opt_phi_li: Option<usize>,
        }

        let next_match: Option<EnumIfCallMatch> = if let SNode::Stmts(next_leaves) = &seq[k + 1] {
            let mut pos = 0usize;
            let phi_decl_idx = if let Some(phi) = &opt_phi {
                match next_leaves.first() {
                    Some(Leaf::Raw(Stmt::PhiDecl { name, .. })) if sanitize(name) == *phi => {
                        pos = 1;
                        Some(0)
                    }
                    _ => None,
                }
            } else {
                Some(usize::MAX)
            };

            if let Some(pidx) = phi_decl_idx {
                while pos < next_leaves.len()
                    && matches!(next_leaves[pos], Leaf::Raw(Stmt::Elided { .. }))
                {
                    pos += 1;
                }
                let mut local_cls_leaf: Option<(usize, String, FuncId)> = None;
                if pos < next_leaves.len()
                    && let Some((vname, fid)) =
                        extract_closure_binding_leaf(&next_leaves[pos], candidates, census)
                {
                    local_cls_leaf = Some((pos, vname, fid));
                    pos += 1;
                    while pos < next_leaves.len()
                        && matches!(next_leaves[pos], Leaf::Raw(Stmt::Elided { .. }))
                    {
                        pos += 1;
                    }
                }

                let expected_arg = opt_phi.as_deref().unwrap_or(enum_name.as_str());
                if let Some(Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                }))) = next_leaves.get(pos)
                    && args.len() == 1
                    && ident_or_temp(&args[0]).as_deref() == Some(expected_arg)
                {
                    let resolved_fn: Option<(FuncId, Option<usize>, Option<usize>)> =
                        match callee.as_ref() {
                            Expr::Closure { body, .. } if candidates.contains_key(body) => {
                                Some((*body, None, None))
                            }
                            _ => ident_or_temp(callee).and_then(|cname| {
                                if let Some((lidx, lvar, fid)) = &local_cls_leaf
                                    && lvar == &cname
                                {
                                    Some((*fid, None, Some(*lidx)))
                                } else if let Some(&(p_li, fid)) = prev_closure_binds.get(&cname) {
                                    Some((fid, Some(p_li), None))
                                } else {
                                    None
                                }
                            }),
                        };
                    resolved_fn.map(|(fn_id, prev_cls_li, next_cls_li)| EnumIfCallMatch {
                        fn_id,
                        prev_cls_li,
                        next_cls_li,
                        call_li: pos,
                        opt_phi_li: (pidx != usize::MAX).then_some(pidx),
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(EnumIfCallMatch {
            fn_id,
            prev_cls_li,
            next_cls_li,
            call_li,
            opt_phi_li,
        }) = next_match
            && let Some(members) = candidates.get(&fn_id).cloned()
        {
            let undef_write_count: usize = prev_undef_sites.values().map(BTreeSet::len).sum();
            if let Some(pni) = k.checked_sub(1) {
                if let Some(cli) = prev_cls_li {
                    prev_undef_sites.entry(pni).or_default().insert(cli);
                }
                if let Some(ali) = opt_alias_li {
                    prev_undef_sites.entry(pni).or_default().insert(ali);
                }
            }
            if storage == TsEnumStorage::ModuleStore {
                let total_writes = census.writes.get(&enum_name).copied().unwrap_or(0);
                if undef_write_count > 1
                    || total_writes != 1 + undef_write_count
                    || !is_pure_module_init_prefix_before_enum(seq, k, None, &prev_undef_sites)
                {
                    k += 1;
                    continue;
                }
            }
            for (ni, dead_set) in &prev_undef_sites {
                if let Some(SNode::Stmts(ls)) = seq.get_mut(*ni) {
                    let mut idx = 0usize;
                    ls.retain(|_| {
                        let cur = idx;
                        idx += 1;
                        !dead_set.contains(&cur)
                    });
                }
            }

            if let SNode::Stmts(next_leaves) = &mut seq[k + 1] {
                next_leaves[call_li] = make_enum_marker_leaf(fn_id, &enum_name);
                let mut idx = 0usize;
                next_leaves.retain(|_| {
                    let cur = idx;
                    idx += 1;
                    Some(cur) != opt_phi_li && Some(cur) != next_cls_li
                });
            }
            recovered.insert(
                fn_id,
                TsEnumDecl {
                    name: enum_name,
                    members,
                    storage,
                },
            );
            seq.remove(k);
            let mut empty_before_k = 0usize;
            let mut ni = 0usize;
            while ni < seq.len() {
                if matches!(&seq[ni], SNode::Stmts(l) if l.is_empty()) {
                    if ni < k {
                        empty_before_k += 1;
                    }
                    seq.remove(ni);
                } else {
                    ni += 1;
                }
            }
            k = k.saturating_sub(empty_before_k);
            continue;
        }

        k += 1;
    }

    // Pass B: Single-`SNode::Stmts` IIFE forms where `E = E || {}` / `E = {}`
    // is explicitly assigned before `fn(E);` (`fn(E || {})` without assigning
    // `E` is rejected per `P1-5`).
    let mut node_idx = 0usize;
    while node_idx < seq.len() {
        let is_empty_stmts = match &seq[node_idx] {
            SNode::Stmts(leaves) => leaves.is_empty(),
            _ => {
                node_idx += 1;
                continue;
            }
        };
        if is_empty_stmts {
            node_idx += 1;
            continue;
        }
        let mut i = 0usize;
        loop {
            let leaves_len = match &seq[node_idx] {
                SNode::Stmts(l) => l.len(),
                _ => 0,
            };
            if i >= leaves_len {
                break;
            }
            struct SingleEnumMatch {
                fn_id: FuncId,
                enum_name: String,
                storage: TsEnumStorage,
                dead_sites: BTreeMap<usize, BTreeSet<usize>>,
            }
            let matched_single: Option<SingleEnumMatch> = {
                let Some(SNode::Stmts(leaves)) = seq.get(node_idx) else {
                    break;
                };
                if let Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                })) = &leaves[i]
                    && args.len() == 1
                {
                    let resolved_callee: Option<(FuncId, Option<usize>)> = match callee.as_ref() {
                        Expr::Closure { body, .. }
                            if candidates.contains_key(body) && !recovered.contains_key(body) =>
                        {
                            Some((*body, None))
                        }
                        _ => ident_or_temp(callee).and_then(|cname| {
                            (0..i).rev().find_map(|pi| {
                                let (vn, fid) =
                                    extract_closure_binding_leaf(&leaves[pi], candidates, census)?;
                                (vn == cname && !recovered.contains_key(&fid))
                                    .then_some((fid, Some(pi)))
                            })
                        }),
                    };

                    resolved_callee.and_then(|(fn_id, opt_cls_idx)| {
                        let arg_name = ident_or_temp(&args[0])?;
                        if !is_ident_name(&arg_name) || enclosing_writes.contains(&arg_name) {
                            return None;
                        }
                        let mut scan = i;
                        let mut init_store_idx: Option<usize> = None;
                        while scan > 0 {
                            scan -= 1;
                            if Some(scan) == opt_cls_idx
                                || matches!(leaves[scan], Leaf::Raw(Stmt::Elided { .. }))
                            {
                                continue;
                            }
                            if let Some((lhs, rhs)) = extract_any_binding_store(&leaves[scan])
                                && lhs == arg_name
                                && is_enum_obj_init_rhs(rhs, &arg_name)
                            {
                                init_store_idx = Some(scan);
                            }
                            break;
                        }
                        let s_idx = init_store_idx?;
                        let (mut undef_sites, has_local_decl_undef) =
                            collect_consumable_undef_inits_in_seq_prefix(
                                seq,
                                node_idx + 1,
                                Some(s_idx),
                                None,
                                &arg_name,
                                &scope.undef_temps,
                            )?;
                        let storage = classify_enum_store_leaf(
                            &leaves[s_idx],
                            &arg_name,
                            is_root_seq,
                            has_local_decl_undef,
                            scope,
                        )?;
                        let undef_write_count: usize =
                            undef_sites.values().map(BTreeSet::len).sum();
                        let here = undef_sites.entry(node_idx).or_default();
                        if let Some(ci) = opt_cls_idx {
                            here.insert(ci);
                        }
                        here.insert(s_idx);
                        if storage == TsEnumStorage::ModuleStore {
                            let total_writes = census.writes.get(&arg_name).copied().unwrap_or(0);
                            if undef_write_count > 1
                                || total_writes != 1 + undef_write_count
                                || !is_pure_module_init_prefix_before_enum(
                                    seq,
                                    node_idx + 1,
                                    Some(s_idx),
                                    &undef_sites,
                                )
                            {
                                return None;
                            }
                        }
                        Some(SingleEnumMatch {
                            fn_id,
                            enum_name: arg_name,
                            storage,
                            dead_sites: undef_sites,
                        })
                    })
                } else {
                    None
                }
            };

            if let Some(SingleEnumMatch {
                fn_id,
                enum_name,
                storage,
                dead_sites,
            }) = matched_single
                && let Some(members) = candidates.get(&fn_id).cloned()
            {
                if let SNode::Stmts(leaves) = &mut seq[node_idx] {
                    leaves[i] = make_enum_marker_leaf(fn_id, &enum_name);
                }
                recovered.insert(
                    fn_id,
                    TsEnumDecl {
                        name: enum_name,
                        members,
                        storage,
                    },
                );
                let removed_before_i = dead_sites
                    .get(&node_idx)
                    .map_or(0, |ds| ds.iter().filter(|&&d| d < i).count());
                for (ni, dead_set) in &dead_sites {
                    if let Some(SNode::Stmts(ls)) = seq.get_mut(*ni) {
                        let mut idx = 0usize;
                        ls.retain(|_| {
                            let cur = idx;
                            idx += 1;
                            !dead_set.contains(&cur)
                        });
                    }
                }
                i = (i - removed_before_i) + 1;
                continue;
            }
            i += 1;
        }
        node_idx += 1;
    }
    seq.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
}
