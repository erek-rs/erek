//! ArkUI V1 + V2 `@Entry` / `@Reusable*` / `@CustomDialog` / `@Component*` `struct`,
//! `@Observed* class`, `@Monitor` / `@Computed`, `@Extend`, and `@Builder`
//! precomputation and declaration emission (`0` recursion).

use std::collections::{BTreeMap, BTreeSet};

use erek_decompile::sugar::{
    ClassDecoratorPlan, ClassDecorators, ClassMember, ConstMethodRefCache, DecoratedMemberKey,
    Emitter, Expr, Leaf, Lit, LogicalOp, MemberAttrs, ObjEntry, PreparedFunc, SNode, Stmt,
    TopLevelSugarEmit, effective_kind, extract_ts_decorators, is_legal_ident, leaf_exprs,
    lex_decls, push_expr_children, render_string, sanitize, sanitize_cow,
};
use erek_ir::consts::ConstView;
use erek_ir::id::{ConstId, FuncId};
use erek_ir::module::{Dialect, FunctionKind, Module};
use erek_ir::op::CallKind;

use crate::generated::arkui_tables::{
    ArkUiDecoratorKind, ArkUiViewVersion, classify_arkui_decorator_ident, classify_arkui_view_base,
    is_builtin_arkui_component, is_synthetic_view_method,
};

use super::fields::{
    ArkField, ArkUiExprCtx, FieldOwnerKind, base_ident, clean_component_name,
    collect_const_bindings, collect_this_aliases, extract_arkui_fields, extract_ctor_monitors,
    ident_of, is_arkui_field_decorator_kind, is_method_named, is_pure_hoistable_expr,
    parse_arkui_decorator_expr, resolve_expr, string_lit, walk_ctor_stmts,
};
use super::scan::{
    ArkUiModuleScan, FLAG_HAS_DEFINE_CLASS, FLAG_MAY_OBSERVE_CREATION, FLAG_MAY_PURE_STYLES,
    FLAG_SUBTREE_HAS_DEFINE_CLASS, FLAG_TOP_ARKUI_MASK, MainBodyOverlay, arkui_scan_of,
    collect_const_bindings_with_overlay, effective_leaf_from_parts, walk_leaves_with_overlay,
};
use super::ui_emit::{
    is_this_alias_expr, nodes_mention_ob_prop, render_call_args_clean, render_clean_expr,
    render_ui_nodes, rewrite_ob_props_in_nodes,
};
use super::ui_tree::{
    body_has_observe_creation, method_name_of, receiver_component_name, reconstruct_ui_body,
};
use super::{
    inspect_arkui_main_plan_for_precompute, is_unwrappable_arkts_init_try,
    precompute_active_arkui_seqs, raw_ident_of, seq_has_arkui_activity,
};

pub(super) const KNOWN_VOID_ARKUI_CLASS_DECORATORS: &[&str] = &[
    "Observed",
    "ObservedV2",
    "Reusable",
    "ReusableV2",
    "__ReusableV2_Inner_Decorator__",
    "Component",
    "ComponentV2",
    "CustomDialog",
    "Entry",
    "Preview",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArkUiClassKind {
    ViewStruct {
        version: ArkUiViewVersion,
        base_is_custom_dialog: bool,
    },
    ObservedModel {
        version: ArkUiViewVersion,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ExtraClassMember {
    pub(super) name: String,
    pub(super) func: FuncId,
    pub(super) kind: Option<FunctionKind>,
}

pub(super) fn extract_leaf_class_def(leaf: &Leaf) -> Option<(&str, &Expr)> {
    match leaf {
        Leaf::Raw(Stmt::Declare {
            name,
            value: cls @ Expr::Class {
                sendable: false, ..
            },
            ..
        })
        | Leaf::Decl {
            name,
            value:
                Some(
                    cls @ Expr::Class {
                        sendable: false, ..
                    },
                ),
            ..
        }
        | Leaf::Raw(
            Stmt::LexStore {
                name,
                value: cls @ Expr::Class {
                    sendable: false, ..
                },
                ..
            }
            | Stmt::ModuleStore {
                name,
                value: cls @ Expr::Class {
                    sendable: false, ..
                },
                ..
            }
            | Stmt::GlobalStore {
                name,
                value: cls @ Expr::Class {
                    sendable: false, ..
                },
                ..
            },
        ) => Some((name.as_str(), cls)),
        Leaf::Assign {
            target,
            value: cls @ Expr::Class {
                sendable: false, ..
            },
        } => Some((target.as_str(), cls)),
        _ => None,
    }
}

pub(super) fn lookup_merged_class_decorators(
    dec_plan: &ClassDecoratorPlan,
    binding_name: &str,
    class_expr_name: &str,
) -> Option<ClassDecorators> {
    if dec_plan.is_empty() {
        return None;
    }
    let b_san = sanitize_cow(binding_name);
    let b_clean = clean_component_name(binding_name);
    let c_san = sanitize_cow(class_expr_name);
    let c_clean = clean_component_name(class_expr_name);
    let candidates: [&str; 6] = [
        binding_name,
        b_san.as_ref(),
        b_clean.as_str(),
        class_expr_name,
        c_san.as_ref(),
        c_clean.as_str(),
    ];
    let mut visited_keys: [&str; 6] = [""; 6];
    let mut visited_len = 0usize;
    let mut merged = ClassDecorators::default();
    for key in candidates {
        if key.is_empty() || visited_keys[..visited_len].contains(&key) {
            continue;
        }
        visited_keys[visited_len] = key;
        visited_len += 1;
        if let Some(d) = dec_plan.get(key) {
            for cd in &d.class_decorators {
                if !merged.class_decorators.contains(cd) {
                    merged.class_decorators.push(cd.clone());
                }
            }
            for (mk, fds) in &d.field_decorators {
                let dst = merged.field_decorators.entry(mk.clone()).or_default();
                for fd in fds {
                    if !dst.contains(fd) {
                        dst.push(fd.clone());
                    }
                }
            }
            for (mk, mds) in &d.method_decorators {
                let dst = merged.method_decorators.entry(mk.clone()).or_default();
                for md in mds {
                    if !dst.contains(md) {
                        dst.push(md.clone());
                    }
                }
            }
        }
    }
    (!merged.is_empty()).then_some(merged)
}

fn is_class_level_arkui_decorator(kind: ArkUiDecoratorKind) -> bool {
    matches!(
        kind,
        ArkUiDecoratorKind::Component
            | ArkUiDecoratorKind::ComponentV2
            | ArkUiDecoratorKind::CustomDialog
            | ArkUiDecoratorKind::Entry
            | ArkUiDecoratorKind::Observed
            | ArkUiDecoratorKind::ObservedV2
            | ArkUiDecoratorKind::Preview
            | ArkUiDecoratorKind::Reusable
            | ArkUiDecoratorKind::ReusableV2
    )
}

fn reclassify_arkui_field_decorators(
    dec_plan: &mut ClassDecoratorPlan,
    env: &BTreeMap<String, Expr>,
) {
    for cls_decs in dec_plan.classes.values_mut() {
        let mkeys: Vec<DecoratedMemberKey> = cls_decs.method_decorators.keys().cloned().collect();
        for mkey in mkeys {
            let Some(mdecs) = cls_decs.method_decorators.remove(&mkey) else {
                continue;
            };
            let mut moved_fields = Vec::new();
            let mut kept_methods = Vec::new();
            for d in mdecs {
                if parse_arkui_decorator_expr(&d, env)
                    .is_some_and(|(dk, _)| is_arkui_field_decorator_kind(dk))
                {
                    moved_fields.push(d);
                } else {
                    kept_methods.push(d);
                }
            }
            if !moved_fields.is_empty() {
                let dst = cls_decs.field_decorators.entry(mkey.clone()).or_default();
                for fd in moved_fields {
                    if !dst.contains(&fd) {
                        dst.push(fd);
                    }
                }
            }
            if !kept_methods.is_empty() {
                cls_decs.method_decorators.insert(mkey, kept_methods);
            }
        }
    }
}

/// Supplement [`extract_ts_decorators`] with `ets_loader`-specific chained class
/// decorator bindings (`const c1 = __ReusableV2_Inner_Decorator__(Cls); const c2 = ComponentV2(c1);`)
/// and 3-arg non-`undefined` member decorator calls (`Computed(proto, "prop", descObj)`)
/// directly into `overlay` (`ClassDecoratorPlan::mark_consumed_leaf`) without
/// cloning or mutating `nodes`.
pub(super) fn supplement_arkui_decorators_with_overlay(
    nodes: &[SNode],
    env: &BTreeMap<String, Expr>,
    overlay: &mut MainBodyOverlay,
    class_aliases: &mut BTreeMap<String, String>,
    consumed_alias_temps: &mut BTreeSet<String>,
) -> bool {
    reclassify_arkui_field_decorators(&mut overlay.dec_plan, env);

    let mut proto_map: BTreeMap<String, String> = BTreeMap::new();
    let mut fac_env: BTreeMap<String, Expr> = BTreeMap::new();

    // Seed `class_aliases` with every surviving `Expr::Class` definition in `nodes`.
    walk_leaves_with_overlay(nodes, overlay, &mut |leaf| {
        if let Some((bname, Expr::Class { name: cname, .. })) = extract_leaf_class_def(leaf) {
            let root = bname.to_string();
            class_aliases.insert(bname.to_string(), root.clone());
            let b_san = sanitize_cow(bname);
            if b_san.as_ref() != bname {
                class_aliases.insert(b_san.into_owned(), root.clone());
            }
            if !cname.is_empty() {
                class_aliases.insert(cname.clone(), root.clone());
                let c_san = sanitize_cow(cname);
                if c_san.as_ref() != cname {
                    class_aliases.insert(c_san.into_owned(), root.clone());
                }
                class_aliases.insert(clean_component_name(cname), root);
            }
        }
    });

    if class_aliases.is_empty() {
        return false;
    }

    let resolve_cls_target = |e: &Expr,
                              class_aliases: &BTreeMap<String, String>,
                              proto_map: &BTreeMap<String, String>,
                              env: &BTreeMap<String, Expr>|
     -> Option<(String, bool)> {
        match resolve_expr(e, env) {
            Expr::PropName { object, name, .. } if name == "prototype" => {
                let id = raw_ident_of(object)?;
                let cls = class_aliases
                    .get(&id)
                    .or_else(|| class_aliases.get(sanitize_cow(&id).as_ref()))?;
                Some((cls.clone(), false))
            }
            _ => {
                if let Some(id) = raw_ident_of(e) {
                    let id_san = sanitize_cow(&id);
                    if let Some(cls) = proto_map
                        .get(&id)
                        .or_else(|| proto_map.get(id_san.as_ref()))
                    {
                        return Some((cls.clone(), false));
                    }
                    if let Some(cls) = class_aliases
                        .get(&id)
                        .or_else(|| class_aliases.get(id_san.as_ref()))
                    {
                        return Some((cls.clone(), true));
                    }
                }
                None
            }
        }
    };

    let insert_raw_and_san = |set: &mut BTreeSet<String>, raw: &str| {
        set.insert(raw.to_string());
        let san = sanitize_cow(raw);
        if san.as_ref() != raw {
            set.insert(san.into_owned());
        }
    };
    let insert_map_raw_and_san = |map: &mut BTreeMap<String, String>, raw: &str, val: String| {
        let san = sanitize_cow(raw);
        if san.as_ref() != raw {
            map.insert(san.into_owned(), val.clone());
        }
        map.insert(raw.to_string(), val);
    };

    enum SuppStep<'a> {
        ContinueSeq {
            seq: &'a [SNode],
            next_idx: usize,
        },
        EnterSeq {
            seg_a: usize,
            seg_b: Option<usize>,
            seq: &'a [SNode],
        },
        PopPath(usize),
    }

    let mut marked_any_void = false;
    let mut cur_path: Vec<usize> = Vec::new();
    let mut stack: Vec<SuppStep<'_>> = vec![SuppStep::ContinueSeq {
        seq: nodes,
        next_idx: 0,
    }];
    while let Some(step) = stack.pop() {
        match step {
            SuppStep::PopPath(len) => cur_path.truncate(len),
            SuppStep::EnterSeq {
                seg_a,
                seg_b,
                seq: sub_seq,
            } => {
                let saved = cur_path.len();
                cur_path.push(seg_a);
                if let Some(b) = seg_b {
                    cur_path.push(b);
                }
                stack.push(SuppStep::PopPath(saved));
                stack.push(SuppStep::ContinueSeq {
                    seq: sub_seq,
                    next_idx: 0,
                });
            }
            SuppStep::ContinueSeq { seq, mut next_idx } => {
                while next_idx < seq.len() {
                    let idx = next_idx;
                    next_idx += 1;
                    if overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                        continue;
                    }
                    let node = &seq[idx];
                    match node {
                        SNode::Stmts(leaves) => {
                            cur_path.push(idx);
                            let sp = &cur_path;
                            for (li, raw_leaf) in leaves.iter().enumerate() {
                                let Some(leaf) = effective_leaf_from_parts(
                                    &overlay.dec_plan,
                                    &overlay.leaf_overrides,
                                    sp,
                                    true,
                                    li,
                                    raw_leaf,
                                ) else {
                                    continue;
                                };
                                // Record prototype aliases `const p = Cls.prototype` and class aliases.
                                let decl_pair: Option<(&str, &Expr, bool)> = match leaf {
                                    Leaf::Decl {
                                        name,
                                        value: Some(v),
                                        ..
                                    } => Some((name.as_str(), v, false)),
                                    Leaf::Assign { target, value } => {
                                        Some((target.as_str(), value, false))
                                    }
                                    Leaf::Raw(
                                        Stmt::Declare { name, value, .. }
                                        | Stmt::LexStore { name, value, .. }
                                        | Stmt::ModuleStore { name, value, .. }
                                        | Stmt::GlobalStore { name, value, .. },
                                    ) => Some((name.as_str(), value, false)),
                                    Leaf::Raw(Stmt::Expr(v)) => Some(("", v, true)),
                                    _ => None,
                                };
                                let Some((lhs, val, is_void_stmt)) = decl_pair else {
                                    continue;
                                };
                                if !lhs.is_empty()
                                    && let Some(rhs_id) = raw_ident_of(val)
                                    && let Some(root_cls) = class_aliases
                                        .get(&rhs_id)
                                        .or_else(|| {
                                            class_aliases.get(sanitize_cow(&rhs_id).as_ref())
                                        })
                                        .cloned()
                                {
                                    insert_map_raw_and_san(class_aliases, lhs, root_cls);
                                    continue;
                                }
                                if !lhs.is_empty()
                                    && let Expr::PropName { object, name, .. } = val
                                    && name == "prototype"
                                    && let Some(oid) = raw_ident_of(object)
                                    && let Some(root_cls) = class_aliases
                                        .get(&oid)
                                        .or_else(|| class_aliases.get(sanitize_cow(&oid).as_ref()))
                                        .cloned()
                                {
                                    insert_map_raw_and_san(&mut proto_map, lhs, root_cls);
                                    continue;
                                }

                                let Expr::Call {
                                    callee,
                                    this: None,
                                    args,
                                    kind: CallKind::Direct | CallKind::Dynamic,
                                } = val
                                else {
                                    continue;
                                };

                                // 0. `tslib` `__decorate([...], ...)` with SSA-temp array/target/descriptor arguments.
                                if ident_of(callee, env).as_deref() == Some("__decorate") {
                                    let resolved_arr: Option<Vec<Expr>> =
                                        args.first().and_then(|a0| match resolve_expr(a0, env) {
                                            Expr::ArrayLit { elements } if !elements.is_empty() => {
                                                Some(
                                                    elements
                                                        .iter()
                                                        .cloned()
                                                        .map(Expr::Lit)
                                                        .collect(),
                                                )
                                            }
                                            Expr::ArrayBuild { elements }
                                                if !elements.is_empty() =>
                                            {
                                                let mut out_decs =
                                                    Vec::with_capacity(elements.len());
                                                for el in elements {
                                                    let erek_decompile::sugar::ArrayElem::Item(it) =
                                                        el
                                                    else {
                                                        return None;
                                                    };
                                                    let resolved_it = if let Some(id) =
                                                        raw_ident_of(it)
                                                        && let Some(fe) =
                                                            fac_env.get(&id).or_else(|| {
                                                                fac_env
                                                                    .get(sanitize_cow(&id).as_ref())
                                                            }) {
                                                        fe.clone()
                                                    } else {
                                                        resolve_expr(it, env).clone()
                                                    };
                                                    if let Some(id) = raw_ident_of(it) {
                                                        insert_raw_and_san(
                                                            consumed_alias_temps,
                                                            &id,
                                                        );
                                                    }
                                                    out_decs.push(resolved_it);
                                                }
                                                Some(out_decs)
                                            }
                                            _ => None,
                                        });
                                    if let Some(decs) = resolved_arr {
                                        if args.len() == 2
                                            && let Some(aid) = raw_ident_of(&args[1])
                                            && let Some(root_cls) = class_aliases
                                                .get(&aid)
                                                .or_else(|| {
                                                    class_aliases.get(sanitize_cow(&aid).as_ref())
                                                })
                                                .cloned()
                                        {
                                            let entry = overlay
                                                .dec_plan
                                                .classes
                                                .entry(sanitize(&root_cls))
                                                .or_default();
                                            for d in decs {
                                                if !entry.class_decorators.contains(&d) {
                                                    entry.class_decorators.push(d);
                                                }
                                            }
                                            for op_e in [callee.as_ref(), &args[0]] {
                                                if let Some(id) = raw_ident_of(op_e) {
                                                    insert_raw_and_san(consumed_alias_temps, &id);
                                                }
                                            }
                                            if is_void_stmt {
                                                overlay.dec_plan.mark_consumed_leaf(sp.clone(), li);
                                                marked_any_void = true;
                                                continue;
                                            }
                                            if !lhs.is_empty() {
                                                insert_map_raw_and_san(
                                                    class_aliases,
                                                    lhs,
                                                    root_cls,
                                                );
                                                insert_raw_and_san(consumed_alias_temps, lhs);
                                            }
                                            continue;
                                        }
                                        if args.len() >= 3
                                            && let Some((root_cls, is_static)) = resolve_cls_target(
                                                &args[1],
                                                class_aliases,
                                                &proto_map,
                                                env,
                                            )
                                            && let Some(mname) = string_lit(args.get(2), env)
                                            && !mname.is_empty()
                                        {
                                            let desc_kind_is_method = match args
                                                .get(3)
                                                .map(|a| resolve_expr(a, env))
                                            {
                                                None
                                                | Some(Expr::Lit(Lit::Undefined))
                                                | Some(Expr::Unary {
                                                    op: erek_ir::op::UnOp::Void,
                                                    ..
                                                }) => Some(false),
                                                Some(Expr::Ident(s)) if s == "undefined" => {
                                                    Some(false)
                                                }
                                                Some(Expr::Lit(Lit::Null)) => Some(true),
                                                Some(Expr::Call { callee: dc, .. })
                                                    if matches!(
                                                        resolve_expr(dc, env),
                                                        Expr::PropName { name, .. }
                                                            if name == "getOwnPropertyDescriptor"
                                                    ) =>
                                                {
                                                    Some(true)
                                                }
                                                _ => None,
                                            };
                                            let has_known_arkui_dec = decs.iter().any(|d| {
                                                parse_arkui_decorator_expr(d, env).is_some()
                                            });
                                            if desc_kind_is_method.is_some() || has_known_arkui_dec
                                            {
                                                let default_is_method =
                                                    desc_kind_is_method.unwrap_or(true);
                                                let entry = overlay
                                                    .dec_plan
                                                    .classes
                                                    .entry(sanitize(&root_cls))
                                                    .or_default();
                                                let mkey = DecoratedMemberKey {
                                                    is_static,
                                                    name: mname,
                                                };
                                                for d in decs {
                                                    let is_method_d =
                                                match parse_arkui_decorator_expr(&d, env) {
                                                    Some((dk, _))
                                                        if is_arkui_field_decorator_kind(dk) =>
                                                    {
                                                        false
                                                    }
                                                    Some((
                                                        ArkUiDecoratorKind::Computed
                                                        | ArkUiDecoratorKind::Monitor
                                                        | ArkUiDecoratorKind::SyncMonitor
                                                        | ArkUiDecoratorKind::Builder
                                                        | ArkUiDecoratorKind::LocalBuilder,
                                                        _,
                                                    )) => true,
                                                    _ => default_is_method,
                                                };
                                                    let dst = if is_method_d {
                                                        entry
                                                            .method_decorators
                                                            .entry(mkey.clone())
                                                            .or_default()
                                                    } else {
                                                        entry
                                                            .field_decorators
                                                            .entry(mkey.clone())
                                                            .or_default()
                                                    };
                                                    if !dst.contains(&d) {
                                                        dst.push(d);
                                                    }
                                                }
                                                for op_e in [callee.as_ref(), &args[0]] {
                                                    if let Some(id) = raw_ident_of(op_e) {
                                                        insert_raw_and_san(
                                                            consumed_alias_temps,
                                                            &id,
                                                        );
                                                    }
                                                }
                                                if let Some(a3) = args.get(3)
                                                    && let Some(id) = raw_ident_of(a3)
                                                {
                                                    insert_raw_and_san(consumed_alias_temps, &id);
                                                }
                                                if is_void_stmt {
                                                    overlay
                                                        .dec_plan
                                                        .mark_consumed_leaf(sp.clone(), li);
                                                    marked_any_void = true;
                                                    continue;
                                                }
                                                if !lhs.is_empty() {
                                                    insert_raw_and_san(consumed_alias_temps, lhs);
                                                }
                                                continue;
                                            }
                                        }
                                    }
                                }

                                // Resolve `callee` through `fac_env` or `env`.
                                let resolved_dec_callee: Expr = if let Some(cid) =
                                    raw_ident_of(callee)
                                    && let Some(fe) = fac_env
                                        .get(&cid)
                                        .or_else(|| fac_env.get(sanitize_cow(&cid).as_ref()))
                                {
                                    fe.clone()
                                } else {
                                    resolve_expr(callee, env).clone()
                                };

                                // 1. Class decorator call (`args.len() == 1`, `arg0` is class or alias).
                                if args.len() == 1
                                    && let Some((dkind, _)) =
                                        parse_arkui_decorator_expr(&resolved_dec_callee, env)
                                    && is_class_level_arkui_decorator(dkind)
                                    && let Some(aid) = raw_ident_of(&args[0])
                                    && let Some(root_cls) = class_aliases
                                        .get(&aid)
                                        .or_else(|| class_aliases.get(sanitize_cow(&aid).as_ref()))
                                        .cloned()
                                {
                                    let entry = overlay
                                        .dec_plan
                                        .classes
                                        .entry(sanitize(&root_cls))
                                        .or_default();
                                    if !entry.class_decorators.contains(&resolved_dec_callee) {
                                        entry.class_decorators.insert(0, resolved_dec_callee);
                                    }
                                    if is_void_stmt {
                                        overlay.dec_plan.mark_consumed_leaf(sp.clone(), li);
                                        marked_any_void = true;
                                        continue;
                                    }
                                    if !lhs.is_empty() {
                                        insert_map_raw_and_san(class_aliases, lhs, root_cls);
                                        insert_raw_and_san(consumed_alias_temps, lhs);
                                    }
                                    continue;
                                }

                                // 2. Member decorator call (`Dec(proto, "member"[, desc])`).
                                if (args.len() == 2 || args.len() == 3)
                                    && let Some((dkind, _)) =
                                        parse_arkui_decorator_expr(&resolved_dec_callee, env)
                                    && !is_class_level_arkui_decorator(dkind)
                                    && let Some((root_cls, is_static)) =
                                        resolve_cls_target(&args[0], class_aliases, &proto_map, env)
                                    && let Some(mname) = string_lit(args.get(1), env)
                                    && !mname.is_empty()
                                {
                                    let entry = overlay
                                        .dec_plan
                                        .classes
                                        .entry(sanitize(&root_cls))
                                        .or_default();
                                    let mkey = DecoratedMemberKey {
                                        is_static,
                                        name: mname,
                                    };
                                    let is_method_dec = !is_arkui_field_decorator_kind(dkind);
                                    let dst = if is_method_dec {
                                        entry.method_decorators.entry(mkey).or_default()
                                    } else {
                                        entry.field_decorators.entry(mkey).or_default()
                                    };
                                    if !dst.contains(&resolved_dec_callee) {
                                        dst.insert(0, resolved_dec_callee);
                                    }
                                    if is_void_stmt {
                                        overlay.dec_plan.mark_consumed_leaf(sp.clone(), li);
                                        marked_any_void = true;
                                        continue;
                                    }
                                    if !lhs.is_empty() {
                                        insert_raw_and_san(consumed_alias_temps, lhs);
                                    }
                                    continue;
                                }

                                // 3. Decorator factory binding (`const fac = Provider("k");` or `const entryDec = Entry(opts);`)
                                if !lhs.is_empty()
                                    && let Some(cname) = ident_of(callee, env)
                                    && classify_arkui_decorator_ident(&cname).is_some()
                                {
                                    let l_san = sanitize_cow(lhs);
                                    if l_san.as_ref() != lhs {
                                        fac_env.insert(l_san.into_owned(), val.clone());
                                    }
                                    fac_env.insert(lhs.to_string(), val.clone());
                                    insert_raw_and_san(consumed_alias_temps, lhs);
                                }
                            }
                            cur_path.pop();
                        }
                        SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                            if next_idx < seq.len() {
                                stack.push(SuppStep::ContinueSeq { seq, next_idx });
                            }
                            stack.push(SuppStep::EnterSeq {
                                seg_a: idx,
                                seg_b: None,
                                seq: b,
                            });
                            break;
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            if next_idx < seq.len() {
                                stack.push(SuppStep::ContinueSeq { seq, next_idx });
                            }
                            if let Some(fin) = finally {
                                stack.push(SuppStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1 + catches.len()),
                                    seq: fin,
                                });
                            }
                            for (ci, c) in catches.iter().enumerate().rev() {
                                stack.push(SuppStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1 + ci),
                                    seq: &c.body,
                                });
                            }
                            stack.push(SuppStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                            });
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    marked_any_void
}

pub(super) fn is_object_define_property_call<'a>(
    e: &'a Expr,
    env: &'a BTreeMap<String, Expr>,
) -> Option<(&'a Expr, &'a Expr, &'a Expr)> {
    let Expr::Call {
        callee,
        args,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    } = e
    else {
        return None;
    };
    if args.len() < 3 {
        return None;
    }
    let Expr::PropName { object, name, .. } = resolve_expr(callee, env) else {
        return None;
    };
    if name != "defineProperty" || ident_of(object, env).as_deref() != Some("Object") {
        return None;
    }
    Some((&args[0], &args[1], &args[2]))
}

pub(super) fn extract_accessors_from_descriptor(
    prop_name: &str,
    desc_expr: &Expr,
    obj_prop_stores: &BTreeMap<String, Vec<(String, Expr)>>,
    env: &BTreeMap<String, Expr>,
    out: &mut Vec<ExtraClassMember>,
) -> bool {
    let mut entries: Vec<(String, FuncId)> = Vec::new();
    let resolved = resolve_expr(desc_expr, env);
    match resolved {
        Expr::ObjectBuild { entries: obj_ents } => {
            for ent in obj_ents {
                match ent {
                    ObjEntry::KeyValue(Lit::String(k), v) | ObjEntry::Method(k, v) => {
                        if let Expr::Closure { body: fid, .. } = resolve_expr(v, env) {
                            entries.push((k.clone(), *fid));
                        } else if let Expr::Lit(Lit::MethodRef(fid)) = resolve_expr(v, env) {
                            entries.push((k.clone(), *fid));
                        }
                    }
                    _ => {}
                }
            }
        }
        Expr::ObjectLit { entries: lit_ents } => {
            for (k, v) in lit_ents {
                if let (Lit::String(ks), Lit::MethodRef(fid)) = (k, v) {
                    entries.push((ks.clone(), *fid));
                }
            }
        }
        _ => {}
    }
    if let Some(dvar) = raw_ident_of(desc_expr)
        && let Some(stores) = obj_prop_stores.get(&dvar)
    {
        for (k, v) in stores {
            if let Expr::Closure { body: fid, .. } = resolve_expr(v, env) {
                entries.push((k.clone(), *fid));
            }
        }
    }

    let mut matched = false;
    for (k, fid) in entries {
        let kind = match k.as_str() {
            "get" => Some(FunctionKind::Getter),
            "set" => Some(FunctionKind::Setter),
            "value" => None,
            _ => continue,
        };
        matched = true;
        if !out
            .iter()
            .any(|m| m.name == prop_name && m.func == fid && m.kind == kind)
        {
            out.push(ExtraClassMember {
                name: prop_name.to_string(),
                func: fid,
                kind,
            });
        }
    }
    matched
}

pub(super) fn classify_view_heritage_ident(ident: &str) -> Option<(ArkUiViewVersion, bool)> {
    if ident == "BaseCustomDialog" {
        return Some((ArkUiViewVersion::V1, true));
    }
    if let Some(ver) = classify_arkui_view_base(ident) {
        return Some((ver, false));
    }
    match ident {
        "NativeViewPartialUpdate" => Some((ArkUiViewVersion::V1, false)),
        "ViewBuildNodeBase" => Some((ArkUiViewVersion::V2, false)),
        _ => None,
    }
}

pub(super) fn classify_view_heritage(
    heritage: Option<&Expr>,
    env: &BTreeMap<String, Expr>,
) -> Option<(ArkUiViewVersion, bool)> {
    let h = heritage?;
    let id = ident_of(h, env).or_else(|| match h {
        Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(base_ident(s).to_string()),
        _ => None,
    })?;
    classify_view_heritage_ident(&id)
}

pub(super) fn is_view_heritage(heritage: Option<&Expr>, env: &BTreeMap<String, Expr>) -> bool {
    classify_view_heritage(heritage, env).is_some()
}

pub(super) fn ctor_body_has_v2_ob_store(cbody: &[SNode]) -> bool {
    let mut has_ob_store = false;
    walk_ctor_stmts(cbody, &mut |s| {
        if let Stmt::StoreProp { name, .. } = s
            && name.starts_with("__ob_")
            && name.len() > 5
        {
            has_ob_store = true;
        }
    });
    has_ob_store
}

pub(super) fn classify_arkui_class_lazy(
    heritage: Option<&Expr>,
    members: &[ClassMember],
    cls_decs: Option<&ClassDecorators>,
    env: &BTreeMap<String, Expr>,
    ctor_has_ob_store: impl FnOnce() -> bool,
) -> Option<ArkUiClassKind> {
    let mut has_comp_v1 = false;
    let mut has_comp_v2 = false;
    let mut has_custom_dialog = false;
    let mut has_obs_v1 = false;
    let mut has_obs_v2 = false;

    if let Some(decs) = cls_decs {
        for cd in &decs.class_decorators {
            if let Some((dk, _)) = parse_arkui_decorator_expr(cd, env) {
                match dk {
                    ArkUiDecoratorKind::Component | ArkUiDecoratorKind::Reusable => {
                        has_comp_v1 = true;
                    }
                    ArkUiDecoratorKind::ComponentV2 | ArkUiDecoratorKind::ReusableV2 => {
                        has_comp_v2 = true;
                    }
                    ArkUiDecoratorKind::CustomDialog => {
                        has_custom_dialog = true;
                    }
                    ArkUiDecoratorKind::Observed => {
                        has_obs_v1 = true;
                    }
                    ArkUiDecoratorKind::ObservedV2 => {
                        has_obs_v2 = true;
                    }
                    _ => {}
                }
            }
        }
        for fdecs in decs
            .field_decorators
            .values()
            .chain(decs.method_decorators.values())
        {
            for fd in fdecs {
                if let Some((dk, _)) = parse_arkui_decorator_expr(fd, env) {
                    match dk {
                        ArkUiDecoratorKind::Trace => has_obs_v2 = true,
                        ArkUiDecoratorKind::Track => has_obs_v1 = true,
                        ArkUiDecoratorKind::Local
                        | ArkUiDecoratorKind::Param
                        | ArkUiDecoratorKind::Once
                        | ArkUiDecoratorKind::Event
                        | ArkUiDecoratorKind::Provider
                        | ArkUiDecoratorKind::Consumer => has_comp_v2 = true,
                        ArkUiDecoratorKind::State
                        | ArkUiDecoratorKind::Prop
                        | ArkUiDecoratorKind::Link
                        | ArkUiDecoratorKind::ObjectLink
                        | ArkUiDecoratorKind::Provide
                        | ArkUiDecoratorKind::Consume
                        | ArkUiDecoratorKind::StorageLink
                        | ArkUiDecoratorKind::StorageProp
                        | ArkUiDecoratorKind::LocalStorageLink
                        | ArkUiDecoratorKind::LocalStorageProp
                        | ArkUiDecoratorKind::BuilderParam => has_comp_v1 = true,
                        _ => {}
                    }
                }
            }
        }
    }

    if let Some((mut ver, base_dlg)) = classify_view_heritage(heritage, env) {
        if has_comp_v2 {
            ver = ArkUiViewVersion::V2;
        }
        return Some(ArkUiClassKind::ViewStruct {
            version: ver,
            base_is_custom_dialog: base_dlg || has_custom_dialog,
        });
    }

    if has_comp_v2 {
        return Some(ArkUiClassKind::ViewStruct {
            version: ArkUiViewVersion::V2,
            base_is_custom_dialog: has_custom_dialog,
        });
    }
    if has_comp_v1 || has_custom_dialog {
        return Some(ArkUiClassKind::ViewStruct {
            version: ArkUiViewVersion::V1,
            base_is_custom_dialog: has_custom_dialog,
        });
    }

    let mut saw_set_controller = false;
    let mut saw_initial_render = false;
    for cm in members {
        if cm.name == "setController" {
            saw_set_controller = true;
        } else if cm.name == "initialRender" {
            saw_initial_render = true;
        }
    }
    if saw_set_controller && saw_initial_render {
        return Some(ArkUiClassKind::ViewStruct {
            version: ArkUiViewVersion::V1,
            base_is_custom_dialog: true,
        });
    }

    if has_obs_v2 {
        return Some(ArkUiClassKind::ObservedModel {
            version: ArkUiViewVersion::V2,
        });
    }
    if has_obs_v1 {
        return Some(ArkUiClassKind::ObservedModel {
            version: ArkUiViewVersion::V1,
        });
    }

    if ctor_has_ob_store() {
        return Some(ArkUiClassKind::ObservedModel {
            version: ArkUiViewVersion::V2,
        });
    }

    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrecomputeWalkMode {
    /// Mirrors `emit_arkui_main_nodes`'s `Task::Nodes`: `extract_leaf_class_def`
    /// leaves here were already classified by `MainArkUiPlan` and any ArkUI
    /// classes are emitted directly by `emit_arkui_main_leaf` (never via
    /// `em.sugar_components`), so they must NOT be pre-rendered here (which
    /// would prematurely drain their batch-desugared `PreparedFunc`s from
    /// `em.prepared`).
    DirectMain,
    /// Mirrors `emit_verbatim_node_with_overlay` / `Task::EmitNodesVerbatim`
    /// (and all non-`func_main_0` functions): emitted via `Emitter::emit_node(s)`,
    /// which splices ArkUI classes from `em.sugar_components`.
    Verbatim,
}

/// Precompute `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog` / `@Observed*`
/// classes reachable from `root_func` in post-order so [`Emitter::step_start_class`]
/// can splice them without mutual call-graph cycles.
pub(super) fn precompute_arkui_components(em: &mut Emitter<'_>, root_func: FuncId) {
    if let Some(scan) = arkui_scan_of(em)
        && (scan.flags_of(root_func) & FLAG_SUBTREE_HAS_DEFINE_CLASS) == 0
    {
        return;
    }

    let root_main_info = inspect_arkui_main_plan_for_precompute(em, root_func);

    struct RawClassDef {
        binding_name: String,
        class_expr_name: String,
        ctor: FuncId,
        heritage: Option<Expr>,
        member_buffer: ConstId,
        members: Vec<ClassMember>,
    }

    struct ClassCand {
        binding_name: String,
        expr_name: String,
        ctor: FuncId,
        heritage: Option<Expr>,
        member_buffer: ConstId,
        members: Vec<ClassMember>,
        kind: ArkUiClassKind,
        cls_decs: Option<ClassDecorators>,
        extra_members: Vec<ExtraClassMember>,
        env: std::rc::Rc<BTreeMap<String, Expr>>,
    }

    let mut visited_funcs: BTreeSet<FuncId> = BTreeSet::new();
    let mut fstack: Vec<(FuncId, bool)> = vec![(root_func, true)];
    let mut candidates: Vec<ClassCand> = Vec::new();
    let owned_cache;
    let method_refs = match em.index() {
        Some(idx) => &idx.const_method_refs,
        None => {
            owned_cache = ConstMethodRefCache::build(em.module());
            &owned_cache
        }
    };

    while let Some((fid, is_top)) = fstack.pop() {
        if !visited_funcs.insert(fid) || em.module().func(fid).is_none() {
            continue;
        }
        let fid_has_own_class = match arkui_scan_of(em) {
            Some(scan) => {
                let flags = scan.flags_of(fid);
                if (flags & FLAG_SUBTREE_HAS_DEFINE_CLASS) == 0 {
                    continue;
                }
                (flags & FLAG_HAS_DEFINE_CLASS) != 0
            }
            None => true,
        };

        if !fid_has_own_class {
            let pre = em.peek_prepared(fid, is_top);
            let mut estack: Vec<&Expr> = Vec::new();
            collect_inline_funcs_in_nodes(method_refs, pre.body(), &mut estack, &mut fstack);
            continue;
        }

        let reuse_root_plan = (fid == root_func)
            .then_some(root_main_info.as_ref())
            .flatten();

        let (owned_overlay, owned_env, extra_map, raw_defs) = {
            let pre = em.peek_prepared(fid, is_top);
            let raw_body = pre.body();
            let mut estack: Vec<&Expr> = Vec::new();

            let mut local_overlay_opt: Option<MainBodyOverlay> = None;
            let mut local_env_opt: Option<std::rc::Rc<BTreeMap<String, Expr>>> = None;
            let (overlay_ref, env_ref, active_main_plan, init_mode) = match reuse_root_plan {
                Some((plan_arc, will_emit_main)) => {
                    if *will_emit_main {
                        for emem in plan_arc.extra_members.values().flatten() {
                            fstack.push((emem.func, false));
                        }
                        (
                            &plan_arc.overlay,
                            &plan_arc.env,
                            Some(plan_arc.as_ref()),
                            PrecomputeWalkMode::DirectMain,
                        )
                    } else {
                        (
                            &plan_arc.overlay,
                            &plan_arc.env,
                            None,
                            PrecomputeWalkMode::Verbatim,
                        )
                    }
                }
                None => {
                    let dec_plan =
                        extract_ts_decorators(raw_body, KNOWN_VOID_ARKUI_CLASS_DECORATORS);
                    let mut overlay = MainBodyOverlay::from_dec_plan(raw_body, dec_plan);
                    let pre_env = collect_const_bindings_with_overlay(raw_body, &overlay);
                    let mut cls_aliases = BTreeMap::new();
                    let mut alias_temps = BTreeSet::new();
                    let marked_void = supplement_arkui_decorators_with_overlay(
                        raw_body,
                        &pre_env,
                        &mut overlay,
                        &mut cls_aliases,
                        &mut alias_temps,
                    );
                    let env = if marked_void {
                        collect_const_bindings_with_overlay(raw_body, &overlay)
                    } else {
                        pre_env
                    };
                    let ov_ref = local_overlay_opt.insert(overlay);
                    let e_ref = local_env_opt.insert(std::rc::Rc::new(env));
                    (&*ov_ref, &**e_ref, None, PrecomputeWalkMode::Verbatim)
                }
            };

            enum PrecStep<'a> {
                ContinueSeq {
                    seq: &'a [SNode],
                    next_idx: usize,
                    in_dec: bool,
                    mode: PrecomputeWalkMode,
                },
                EnterSeq {
                    seg_a: usize,
                    seg_b: Option<usize>,
                    seq: &'a [SNode],
                    in_dec: bool,
                    mode: PrecomputeWalkMode,
                },
                PopPath(usize),
            }

            let active_seqs =
                active_main_plan.map(|p| precompute_active_arkui_seqs(raw_body, env_ref, p));
            let mut raw_defs: Vec<RawClassDef> = Vec::new();
            let mut cur_path: Vec<usize> = Vec::new();
            let mut nstack: Vec<PrecStep<'_>> = vec![PrecStep::ContinueSeq {
                seq: raw_body,
                next_idx: 0,
                in_dec: true,
                mode: init_mode,
            }];
            while let Some(step) = nstack.pop() {
                match step {
                    PrecStep::PopPath(len) => cur_path.truncate(len),
                    PrecStep::EnterSeq {
                        seg_a,
                        seg_b,
                        seq: sub_seq,
                        in_dec,
                        mode,
                    } => {
                        let saved = cur_path.len();
                        cur_path.push(seg_a);
                        if let Some(b) = seg_b {
                            cur_path.push(b);
                        }
                        nstack.push(PrecStep::PopPath(saved));
                        nstack.push(PrecStep::ContinueSeq {
                            seq: sub_seq,
                            next_idx: 0,
                            in_dec,
                            mode,
                        });
                    }
                    PrecStep::ContinueSeq {
                        seq: slice,
                        mut next_idx,
                        in_dec,
                        mode,
                    } => {
                        while next_idx < slice.len() {
                            let idx = next_idx;
                            next_idx += 1;
                            if in_dec && overlay_ref.dec_plan.is_consumed_node_at(&cur_path, idx) {
                                continue;
                            }
                            match &slice[idx] {
                                SNode::If {
                                    cond,
                                    then,
                                    otherwise,
                                } if mode == PrecomputeWalkMode::DirectMain
                                    && is_finalize_construction_polyfill(
                                        cond, then, otherwise, env_ref,
                                    ) => {}
                                SNode::Stmts(leaves) => {
                                    cur_path.push(idx);
                                    for (li, raw_l) in leaves.iter().enumerate() {
                                        let Some(l) = overlay_ref
                                            .effective_leaf_at(&cur_path, in_dec, li, raw_l)
                                        else {
                                            continue;
                                        };
                                        if mode != PrecomputeWalkMode::DirectMain
                                            && let Some((
                                                bname,
                                                Expr::Class {
                                                    ctor,
                                                    name: cname,
                                                    heritage,
                                                    member_buffer,
                                                    members,
                                                    sendable: false,
                                                },
                                            )) = extract_leaf_class_def(l)
                                        {
                                            raw_defs.push(RawClassDef {
                                                binding_name: bname.to_string(),
                                                class_expr_name: cname.clone(),
                                                ctor: *ctor,
                                                heritage: heritage.as_deref().cloned(),
                                                member_buffer: *member_buffer,
                                                members: members.clone(),
                                            });
                                        }
                                        for e in leaf_exprs(l) {
                                            collect_inline_funcs_from_expr(
                                                method_refs,
                                                e,
                                                &mut estack,
                                                &mut fstack,
                                            );
                                        }
                                    }
                                    cur_path.pop();
                                }
                                SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                                    let next_mode = if mode == PrecomputeWalkMode::DirectMain
                                        && active_seqs.as_ref().is_some_and(|acts| {
                                            seq_has_arkui_activity(acts, b, in_dec)
                                        }) {
                                        PrecomputeWalkMode::DirectMain
                                    } else {
                                        PrecomputeWalkMode::Verbatim
                                    };
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: None,
                                        seq: b,
                                        in_dec,
                                        mode: next_mode,
                                    });
                                    break;
                                }
                                SNode::If {
                                    cond,
                                    then,
                                    otherwise,
                                } => {
                                    collect_inline_funcs_from_expr(
                                        method_refs,
                                        cond,
                                        &mut estack,
                                        &mut fstack,
                                    );
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1),
                                        seq: otherwise,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: then,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    break;
                                }
                                SNode::While { cond, body: b, .. } => {
                                    if let Some(c) = cond {
                                        collect_inline_funcs_from_expr(
                                            method_refs,
                                            c,
                                            &mut estack,
                                            &mut fstack,
                                        );
                                    }
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    break;
                                }
                                SNode::DoWhile { body: b, cond, .. } => {
                                    collect_inline_funcs_from_expr(
                                        method_refs,
                                        cond,
                                        &mut estack,
                                        &mut fstack,
                                    );
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    break;
                                }
                                SNode::ForOf { iter, body: b, .. } => {
                                    collect_inline_funcs_from_expr(
                                        method_refs,
                                        iter,
                                        &mut estack,
                                        &mut fstack,
                                    );
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    break;
                                }
                                SNode::ForIn { obj, body: b, .. } => {
                                    collect_inline_funcs_from_expr(
                                        method_refs,
                                        obj,
                                        &mut estack,
                                        &mut fstack,
                                    );
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec: false,
                                        mode: PrecomputeWalkMode::Verbatim,
                                    });
                                    break;
                                }
                                SNode::Try {
                                    body: b,
                                    catches,
                                    finally,
                                    ..
                                } => {
                                    let (unwrap_try, body_mode) = if mode
                                        == PrecomputeWalkMode::DirectMain
                                        && let (Some(p), Some(acts)) =
                                            (active_main_plan, active_seqs.as_ref())
                                    {
                                        cur_path.push(idx);
                                        let unwrap = is_unwrappable_arkts_init_try(
                                            b,
                                            &cur_path,
                                            in_dec,
                                            catches,
                                            finally.as_ref(),
                                            acts,
                                            p,
                                        );
                                        cur_path.pop();
                                        let has_act =
                                            !unwrap && seq_has_arkui_activity(acts, b, in_dec);
                                        (
                                            unwrap,
                                            if unwrap || has_act {
                                                PrecomputeWalkMode::DirectMain
                                            } else {
                                                PrecomputeWalkMode::Verbatim
                                            },
                                        )
                                    } else {
                                        (false, PrecomputeWalkMode::Verbatim)
                                    };
                                    if next_idx < slice.len() {
                                        nstack.push(PrecStep::ContinueSeq {
                                            seq: slice,
                                            next_idx,
                                            in_dec,
                                            mode,
                                        });
                                    }
                                    if !unwrap_try {
                                        if let Some(fin) = finally {
                                            nstack.push(PrecStep::EnterSeq {
                                                seg_a: idx,
                                                seg_b: Some(1 + catches.len()),
                                                seq: fin,
                                                in_dec,
                                                mode: PrecomputeWalkMode::Verbatim,
                                            });
                                        }
                                        for (ci, c) in catches.iter().enumerate().rev() {
                                            nstack.push(PrecStep::EnterSeq {
                                                seg_a: idx,
                                                seg_b: Some(1 + ci),
                                                seq: &c.body,
                                                in_dec,
                                                mode: PrecomputeWalkMode::Verbatim,
                                            });
                                        }
                                    }
                                    nstack.push(PrecStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec,
                                        mode: body_mode,
                                    });
                                    break;
                                }
                                SNode::Switch { disc, cases } => {
                                    collect_inline_funcs_from_expr(
                                        method_refs,
                                        disc,
                                        &mut estack,
                                        &mut fstack,
                                    );
                                    for c in cases {
                                        for t in &c.tests {
                                            collect_inline_funcs_from_expr(
                                                method_refs,
                                                t,
                                                &mut estack,
                                                &mut fstack,
                                            );
                                        }
                                    }
                                    if !cases.is_empty() {
                                        if next_idx < slice.len() {
                                            nstack.push(PrecStep::ContinueSeq {
                                                seq: slice,
                                                next_idx,
                                                in_dec,
                                                mode,
                                            });
                                        }
                                        for (ci, c) in cases.iter().enumerate().rev() {
                                            nstack.push(PrecStep::EnterSeq {
                                                seg_a: idx,
                                                seg_b: Some(ci),
                                                seq: &c.body,
                                                in_dec: false,
                                                mode: PrecomputeWalkMode::Verbatim,
                                            });
                                        }
                                        break;
                                    }
                                }
                                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                                }
                            }
                        }
                    }
                }
            }

            let extra_map = if raw_defs.is_empty() {
                BTreeMap::new()
            } else {
                let mut known_classes = BTreeSet::new();
                walk_leaves_with_overlay(raw_body, overlay_ref, &mut |leaf| {
                    if let Some((bname, Expr::Class { name: cname, .. })) =
                        extract_leaf_class_def(leaf)
                    {
                        known_classes.insert(bname.to_string());
                        if !cname.is_empty() {
                            known_classes.insert(cname.clone());
                        }
                    }
                });
                collect_extra_members_in_nodes_with_overlay(
                    raw_body,
                    overlay_ref,
                    env_ref,
                    &known_classes,
                )
            };

            (local_overlay_opt, local_env_opt, extra_map, raw_defs)
        };

        if raw_defs.is_empty() {
            continue;
        }
        let (overlay_for_defs, env_rc_for_defs): (
            &MainBodyOverlay,
            std::rc::Rc<BTreeMap<String, Expr>>,
        ) = match reuse_root_plan {
            Some((plan_arc, _)) => (&plan_arc.overlay, std::rc::Rc::new(plan_arc.env.clone())),
            None => {
                let Some(ref ov) = owned_overlay else {
                    continue;
                };
                let Some(ev_rc) = owned_env else {
                    continue;
                };
                (ov, ev_rc)
            }
        };

        for def in raw_defs {
            let merged_decs = lookup_merged_class_decorators(
                &overlay_for_defs.dec_plan,
                &def.binding_name,
                &def.class_expr_name,
            );
            let ckind_opt = classify_arkui_class_lazy(
                def.heritage.as_ref(),
                &def.members,
                merged_decs.as_ref(),
                &env_rc_for_defs,
                || {
                    em.module().func(def.ctor).is_some()
                        && ctor_body_has_v2_ob_store(em.peek_prepared(def.ctor, false).body())
                },
            );
            if let Some(kind) = ckind_opt {
                let mut extra = extra_map
                    .get(&def.binding_name)
                    .cloned()
                    .unwrap_or_default();
                if def.class_expr_name != def.binding_name
                    && let Some(more) = extra_map.get(&def.class_expr_name)
                {
                    for m in more {
                        if !extra.iter().any(|x| x.func == m.func) {
                            extra.push(m.clone());
                        }
                    }
                }
                candidates.push(ClassCand {
                    binding_name: def.binding_name,
                    expr_name: sanitize(&def.class_expr_name),
                    ctor: def.ctor,
                    heritage: def.heritage,
                    member_buffer: def.member_buffer,
                    members: def.members,
                    kind,
                    cls_decs: merged_decs,
                    extra_members: extra,
                    env: std::rc::Rc::clone(&env_rc_for_defs),
                });
            }
        }
    }

    for cand in candidates.into_iter().rev() {
        if em.has_sugar_component(cand.ctor, &cand.binding_name) {
            continue;
        }
        let saved_stats = std::mem::take(em.stats_mut());
        let saved_fn_fb = em.current_fn_has_fallback();
        let saved_kind = em.current_kind();
        let saved_depth = em.class_depth();
        let saved_hoisted = std::mem::take(em.hoisted_mut());

        let mut rendered = String::new();
        let ok = emit_arkui_class_or_struct(
            em,
            "",
            0,
            &cand.binding_name,
            cand.ctor,
            cand.heritage.as_ref(),
            cand.member_buffer,
            &cand.members,
            &cand.extra_members,
            cand.kind,
            cand.cls_decs.as_ref(),
            &cand.env,
            false,
            &mut rendered,
        );

        let delta_stats = std::mem::replace(em.stats_mut(), saved_stats);
        let had_fb = em.current_fn_has_fallback();
        em.set_current_fn_has_fallback(saved_fn_fb);
        em.set_current_kind(saved_kind);
        em.set_class_depth(saved_depth);
        *em.hoisted_mut() = saved_hoisted;

        if ok {
            if !cand.expr_name.is_empty() && cand.expr_name != cand.binding_name {
                em.insert_sugar_component(
                    cand.ctor,
                    cand.expr_name,
                    rendered.clone(),
                    delta_stats.clone(),
                    had_fb,
                );
            }
            em.insert_sugar_component(cand.ctor, cand.binding_name, rendered, delta_stats, had_fb);
        }
    }
}

fn collect_extra_members_in_nodes_with_overlay(
    nodes: &[SNode],
    overlay: &MainBodyOverlay,
    env: &BTreeMap<String, Expr>,
    known_classes: &BTreeSet<String>,
) -> BTreeMap<String, Vec<ExtraClassMember>> {
    let mut proto_to_cls: BTreeMap<String, String> = BTreeMap::new();
    let mut obj_stores: BTreeMap<String, Vec<(String, Expr)>> = BTreeMap::new();
    walk_leaves_with_overlay(nodes, overlay, &mut |leaf| {
        let decl = match leaf {
            Leaf::Decl {
                name,
                value: Some(v),
                ..
            } => Some((name.as_str(), v)),
            Leaf::Assign { target, value } => Some((target.as_str(), value)),
            Leaf::Raw(Stmt::Declare { name, value, .. } | Stmt::LexStore { name, value, .. }) => {
                Some((name.as_str(), value))
            }
            _ => None,
        };
        if let Some((pname, Expr::PropName { object, name, .. })) = decl
            && name == "prototype"
            && let Some(cid) = raw_ident_of(object)
            && known_classes.contains(&cid)
        {
            let p_san = sanitize_cow(pname);
            if p_san.as_ref() != pname {
                proto_to_cls.insert(p_san.into_owned(), cid.clone());
            }
            proto_to_cls.insert(pname.to_string(), cid);
        }
        if let Leaf::Raw(Stmt::StoreProp {
            object,
            name,
            value,
            ..
        }) = leaf
            && let Some(ovar) = raw_ident_of(object)
        {
            obj_stores
                .entry(ovar)
                .or_default()
                .push((name.clone(), value.clone()));
        }
    });

    let resolve_proto_cls = |e: &Expr| -> Option<String> {
        if let Some(id) = raw_ident_of(e)
            && let Some(cls) = proto_to_cls.get(&id)
        {
            return Some(cls.clone());
        }
        if let Expr::PropName { object, name, .. } = resolve_expr(e, env)
            && name == "prototype"
            && let Some(cid) = raw_ident_of(object)
            && known_classes.contains(&cid)
        {
            return Some(cid);
        }
        None
    };

    let mut out: BTreeMap<String, Vec<ExtraClassMember>> = BTreeMap::new();
    walk_leaves_with_overlay(nodes, overlay, &mut |leaf| match leaf {
        Leaf::Raw(
            Stmt::DefineMethod {
                object, name, func, ..
            }
            | Stmt::StoreProp {
                object,
                name,
                value: func,
                ..
            },
        ) => {
            if let Some(cls_var) = resolve_proto_cls(object)
                && let Expr::Closure { body: mfid, .. } = resolve_expr(func, env)
                && !name.starts_with("#~@")
            {
                let list = out.entry(cls_var).or_default();
                if !list.iter().any(|m| m.name == *name || m.func == *mfid) {
                    list.push(ExtraClassMember {
                        name: name.clone(),
                        func: *mfid,
                        kind: None,
                    });
                }
            }
        }
        Leaf::Raw(Stmt::Expr(Expr::DefineGetterSetter {
            obj,
            key,
            getter,
            setter,
        })) => {
            if let Some(cls_var) = resolve_proto_cls(obj)
                && let Some(pname) = string_lit(Some(key), env)
            {
                let list = out.entry(cls_var).or_default();
                if let Expr::Closure { body: gfid, .. } = resolve_expr(getter, env)
                    && !list.iter().any(|m| m.func == *gfid)
                {
                    list.push(ExtraClassMember {
                        name: pname.clone(),
                        func: *gfid,
                        kind: Some(FunctionKind::Getter),
                    });
                }
                if let Expr::Closure { body: sfid, .. } = resolve_expr(setter, env)
                    && !list.iter().any(|m| m.func == *sfid)
                {
                    list.push(ExtraClassMember {
                        name: pname,
                        func: *sfid,
                        kind: Some(FunctionKind::Setter),
                    });
                }
            }
        }
        Leaf::Raw(Stmt::Expr(call))
        | Leaf::Raw(Stmt::Declare { value: call, .. })
        | Leaf::Decl {
            value: Some(call), ..
        } => {
            if let Some((target, key_e, desc_e)) = is_object_define_property_call(call, env)
                && let Some(cls_var) = resolve_proto_cls(target)
                && let Some(pname) = string_lit(Some(key_e), env)
            {
                let list = out.entry(cls_var).or_default();
                let _ = extract_accessors_from_descriptor(&pname, desc_e, &obj_stores, env, list);
            }
        }
        _ => {}
    });
    out
}

fn collect_inline_funcs_from_expr<'a>(
    method_refs: &ConstMethodRefCache,
    root: &'a Expr,
    estack: &mut Vec<&'a Expr>,
    out: &mut Vec<(FuncId, bool)>,
) {
    estack.clear();
    estack.push(root);
    while let Some(cur) = estack.pop() {
        match cur {
            Expr::Closure { body, .. } => out.push((*body, false)),
            Expr::Class {
                ctor,
                member_buffer,
                members,
                ..
            } => {
                out.push((*ctor, false));
                for cm in members {
                    out.push((cm.func, false));
                }
                for &m in method_refs.get(*member_buffer) {
                    out.push((m, false));
                }
            }
            _ => {}
        }
        push_expr_children(cur, estack);
    }
}

fn collect_inline_funcs_in_nodes<'a>(
    method_refs: &ConstMethodRefCache,
    root_nodes: &'a [SNode],
    estack: &mut Vec<&'a Expr>,
    out: &mut Vec<(FuncId, bool)>,
) {
    let mut nstack: Vec<&'a [SNode]> = vec![root_nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            collect_inline_funcs_from_expr(method_refs, e, estack, out);
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_inline_funcs_from_expr(method_refs, cond, estack, out);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body: b, .. } => {
                    if let Some(c) = cond {
                        collect_inline_funcs_from_expr(method_refs, c, estack, out);
                    }
                    nstack.push(b);
                }
                SNode::DoWhile { body: b, cond, .. } => {
                    collect_inline_funcs_from_expr(method_refs, cond, estack, out);
                    nstack.push(b);
                }
                SNode::ForOf { iter, body: b, .. } => {
                    collect_inline_funcs_from_expr(method_refs, iter, estack, out);
                    nstack.push(b);
                }
                SNode::ForIn { obj, body: b, .. } => {
                    collect_inline_funcs_from_expr(method_refs, obj, estack, out);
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
                    for c in catches.iter().rev() {
                        nstack.push(&c.body);
                    }
                    nstack.push(b);
                }
                SNode::Switch { disc, cases } => {
                    collect_inline_funcs_from_expr(method_refs, disc, estack, out);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_inline_funcs_from_expr(method_refs, t, estack, out);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

#[derive(Default)]
struct MemberDecoratorInfo {
    is_computed: bool,
    monitor_lines: Vec<String>,
}

fn collect_member_decorator_info(
    em: &mut Emitter<'_>,
    cls_decs: Option<&ClassDecorators>,
    dec_env: &BTreeMap<String, Expr>,
    ctor_monitors: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, MemberDecoratorInfo> {
    let mut map: BTreeMap<String, MemberDecoratorInfo> = BTreeMap::new();
    let empty_set = BTreeSet::new();
    if let Some(decs) = cls_decs {
        for (mkey, list) in decs
            .method_decorators
            .iter()
            .chain(decs.field_decorators.iter())
        {
            if mkey.is_static {
                continue;
            }
            for dec_e in list {
                let Some((dkind, fargs)) = parse_arkui_decorator_expr(dec_e, dec_env) else {
                    continue;
                };
                match dkind {
                    ArkUiDecoratorKind::Computed => {
                        map.entry(mkey.name.clone()).or_default().is_computed = true;
                    }
                    ArkUiDecoratorKind::Monitor | ArkUiDecoratorKind::SyncMonitor => {
                        let tag = if dkind == ArkUiDecoratorKind::SyncMonitor {
                            "@SyncMonitor"
                        } else {
                            "@Monitor"
                        };
                        let args_str = fargs
                            .map(|args| {
                                args.iter()
                                    .map(|a| {
                                        render_clean_expr(
                                            em,
                                            resolve_expr(a, dec_env),
                                            dec_env,
                                            &empty_set,
                                            &empty_set,
                                        )
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            })
                            .unwrap_or_default();
                        let line = format!("{tag}({args_str})");
                        let entry = map.entry(mkey.name.clone()).or_default();
                        if !entry.monitor_lines.contains(&line) {
                            entry.monitor_lines.push(line);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for (mname, paths) in ctor_monitors {
        let entry = map.entry(mname.clone()).or_default();
        if entry.monitor_lines.is_empty() && !paths.is_empty() {
            entry
                .monitor_lines
                .push(format!("@Monitor({})", paths.join(", ")));
        }
    }
    map
}

fn format_watch_suffix(watch: Option<&str>) -> String {
    match watch {
        Some(w) => format!(" @Watch({})", render_string(w)),
        None => String::new(),
    }
}

fn emit_ark_fields(
    pad: &str,
    fields: &[ArkField],
    decorated_names: &mut BTreeSet<String>,
    backing_field_names: &mut BTreeSet<String>,
    link_names: &mut BTreeSet<String>,
    out: &mut String,
) {
    for field in fields {
        match field {
            ArkField::State { name, init, watch } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let w = format_watch_suffix(watch.as_deref());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @State{w} {name}: any = {v};\n")),
                    None => out.push_str(&format!("{pad}  @State{w} {name}: any;\n")),
                }
            }
            ArkField::Prop {
                name,
                require,
                watch,
            } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let req = if *require { "@Require " } else { "" };
                let w = format_watch_suffix(watch.as_deref());
                out.push_str(&format!("{pad}  {req}@Prop{w} {name}: any;\n"));
            }
            ArkField::Link { name, watch } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                link_names.insert(name.clone());
                let w = format_watch_suffix(watch.as_deref());
                out.push_str(&format!("{pad}  @Link{w} {name}: any;\n"));
            }
            ArkField::ObjectLink { name, watch } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let w = format_watch_suffix(watch.as_deref());
                out.push_str(&format!("{pad}  @ObjectLink{w} {name}: any;\n"));
            }
            ArkField::Provide {
                alias,
                name,
                init,
                watch,
            } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let dec = if alias == name {
                    "@Provide".to_string()
                } else {
                    format!("@Provide({})", render_string(alias))
                };
                let w = format_watch_suffix(watch.as_deref());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  {dec}{w} {name}: any = {v};\n")),
                    None => out.push_str(&format!("{pad}  {dec}{w} {name}: any;\n")),
                }
            }
            ArkField::Consume { alias, name, watch } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let dec = if alias == name {
                    "@Consume".to_string()
                } else {
                    format!("@Consume({})", render_string(alias))
                };
                let w = format_watch_suffix(watch.as_deref());
                out.push_str(&format!("{pad}  {dec}{w} {name}: any;\n"));
            }
            ArkField::LocalStorageLink { key, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                out.push_str(&format!(
                    "{pad}  @LocalStorageLink({}) {name}: any = {init};\n",
                    render_string(key)
                ));
            }
            ArkField::LocalStorageProp { key, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                out.push_str(&format!(
                    "{pad}  @LocalStorageProp({}) {name}: any = {init};\n",
                    render_string(key)
                ));
            }
            ArkField::StorageLink { key, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                out.push_str(&format!(
                    "{pad}  @StorageLink({}) {name}: any = {init};\n",
                    render_string(key)
                ));
            }
            ArkField::StorageProp { key, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                out.push_str(&format!(
                    "{pad}  @StorageProp({}) {name}: any = {init};\n",
                    render_string(key)
                ));
            }
            ArkField::Local { name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @Local {name} = {v};\n")),
                    None => out.push_str(&format!("{pad}  @Local {name}: any;\n")),
                }
            }
            ArkField::Param {
                name,
                once,
                require,
                init,
            } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let extra = if *once {
                    " @Once"
                } else if *require {
                    " @Require"
                } else {
                    ""
                };
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @Param{extra} {name}: any = {v};\n")),
                    None => out.push_str(&format!("{pad}  @Param{extra} {name}: any;\n")),
                }
            }
            ArkField::Event { name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @Event {name} = {v};\n")),
                    None => out.push_str(&format!("{pad}  @Event {name}: any;\n")),
                }
            }
            ArkField::Provider { alias, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let dec = if alias == name {
                    "@Provider".to_string()
                } else {
                    format!("@Provider({})", render_string(alias))
                };
                match init {
                    Some(v) => out.push_str(&format!("{pad}  {dec} {name}: any = {v};\n")),
                    None => out.push_str(&format!("{pad}  {dec} {name}: any;\n")),
                }
            }
            ArkField::Consumer { alias, name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let dec = if alias == name {
                    "@Consumer".to_string()
                } else {
                    format!("@Consumer({})", render_string(alias))
                };
                match init {
                    Some(v) => out.push_str(&format!("{pad}  {dec} {name}: any = {v};\n")),
                    None => out.push_str(&format!("{pad}  {dec} {name}: any;\n")),
                }
            }
            ArkField::BuilderParam {
                name,
                require,
                init,
            } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                let req = if *require { "@Require " } else { "" };
                match init {
                    Some(v) => {
                        out.push_str(&format!("{pad}  {req}@BuilderParam {name}: any = {v};\n"))
                    }
                    None => out.push_str(&format!("{pad}  {req}@BuilderParam {name}: any;\n")),
                }
            }
            ArkField::Trace { name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @Trace {name} = {v};\n")),
                    None => out.push_str(&format!("{pad}  @Trace {name}: any;\n")),
                }
            }
            ArkField::Track { name, init } => {
                decorated_names.insert(name.clone());
                backing_field_names.insert(name.clone());
                match init {
                    Some(v) => out.push_str(&format!("{pad}  @Track {name} = {v};\n")),
                    None => out.push_str(&format!("{pad}  @Track {name}: any;\n")),
                }
            }
            ArkField::Plain {
                name,
                require,
                init,
            } => {
                let req = if *require { "@Require " } else { "" };
                match init {
                    Some(v) => out.push_str(&format!("{pad}  {req}{name} = {v};\n")),
                    None => out.push_str(&format!("{pad}  {req}{name}: any;\n")),
                }
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "method emitter threads indentation, method metadata, and V2 __ob_ rewrite sets"
)]
fn emit_method_with_optional_ob_rewrite(
    em: &mut Emitter<'_>,
    pad: &str,
    indent: usize,
    mname: &str,
    mfid: FuncId,
    kind: FunctionKind,
    attrs: Option<&MemberAttrs>,
    base_this_aliases: &BTreeSet<String>,
    ob_names: &BTreeSet<String>,
    out: &mut String,
) {
    let synthesized_attrs = MemberAttrs {
        is_static: attrs.is_some_and(|a| a.is_static),
        kind,
    };
    let effective_attrs = attrs.unwrap_or(&synthesized_attrs);
    if !ob_names.is_empty()
        && em.module().func(mfid).is_some()
        && nodes_mention_ob_prop(em.peek_prepared(mfid, false).body(), ob_names)
    {
        em.stats_mut().class_methods += 1;
        let (rf, mut mbody) = em.func_nodes(mfid, false);
        let m_env = collect_const_bindings(&mbody);
        let mut method_this = base_this_aliases.clone();
        collect_this_aliases(&mbody, &mut method_this);
        rewrite_ob_props_in_nodes(&mut mbody, &m_env, &method_this, ob_names);
        let placement = if effective_attrs.is_static {
            "static "
        } else {
            ""
        };
        let prefix = match kind {
            FunctionKind::Getter => "get ",
            FunctionKind::Setter => "set ",
            FunctionKind::Async => "async ",
            FunctionKind::Generator => "*",
            FunctionKind::AsyncGenerator => "async *",
            _ => "",
        };
        let key = if is_legal_ident(mname) {
            mname.to_string()
        } else {
            render_string(mname)
        };
        let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
        out.push_str(&format!(
            "{pad}  {placement}{prefix}{key}({}) {{\n",
            visible.join(", ")
        ));
        for d in lex_decls(&mbody, &rf.params) {
            if !method_this.contains(&d) {
                out.push_str(&format!("{pad}    let {d};\n"));
            }
        }
        let prev_kind = em.current_kind();
        em.set_current_kind(rf.kind);
        em.emit_nodes(&mbody, indent + 2, out);
        em.set_current_kind(prev_kind);
        out.push_str(&format!("{pad}  }}\n"));
    } else {
        em.emit_class_method(pad, indent, mname, mfid, Some(effective_attrs), out);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "unified ArkUI class/struct emitter threads indentation, ctor, heritage, members, decorators, and entry state"
)]
pub(super) fn emit_arkui_class_or_struct(
    em: &mut Emitter<'_>,
    pad: &str,
    indent: usize,
    raw_name: &str,
    ctor: FuncId,
    heritage: Option<&Expr>,
    member_buffer: ConstId,
    members: &[ClassMember],
    extra_members: &[ExtraClassMember],
    class_kind: ArkUiClassKind,
    cls_decs: Option<&ClassDecorators>,
    dec_env: &BTreeMap<String, Expr>,
    is_entry: bool,
    out: &mut String,
) -> bool {
    match class_kind {
        ArkUiClassKind::ViewStruct {
            version,
            base_is_custom_dialog,
        } => emit_arkui_struct(
            em,
            pad,
            indent,
            raw_name,
            ctor,
            member_buffer,
            members,
            extra_members,
            version,
            base_is_custom_dialog,
            cls_decs,
            dec_env,
            is_entry,
            out,
        ),
        ArkUiClassKind::ObservedModel { version } => emit_arkui_observed_class(
            em,
            pad,
            indent,
            raw_name,
            ctor,
            heritage,
            member_buffer,
            members,
            extra_members,
            version,
            cls_decs,
            dec_env,
            out,
        ),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "struct emitter threads indentation, ctor, member buffers, overflow members, version, decorators, and entry flag"
)]
fn emit_arkui_struct(
    em: &mut Emitter<'_>,
    pad: &str,
    indent: usize,
    raw_name: &str,
    ctor: FuncId,
    member_buffer: ConstId,
    members: &[ClassMember],
    extra_members: &[ExtraClassMember],
    mut view_version: ArkUiViewVersion,
    base_is_custom_dialog: bool,
    cls_decs: Option<&ClassDecorators>,
    dec_env: &BTreeMap<String, Expr>,
    mut is_entry: bool,
    out: &mut String,
) -> bool {
    if !matches!(
        em.module().consts.get(member_buffer),
        Some(ConstView::ArrayLiteral(_))
    ) {
        return false;
    }

    let mut is_custom_dialog = base_is_custom_dialog;
    let mut is_reusable_v1 = false;
    let mut is_reusable_v2 = false;
    if let Some(decs) = cls_decs {
        for cd in &decs.class_decorators {
            if let Some((dk, _)) = parse_arkui_decorator_expr(cd, dec_env) {
                match dk {
                    ArkUiDecoratorKind::Entry => is_entry = true,
                    ArkUiDecoratorKind::CustomDialog => is_custom_dialog = true,
                    ArkUiDecoratorKind::Reusable => is_reusable_v1 = true,
                    ArkUiDecoratorKind::ReusableV2 => {
                        is_reusable_v2 = true;
                        view_version = ArkUiViewVersion::V2;
                    }
                    ArkUiDecoratorKind::ComponentV2 => view_version = ArkUiViewVersion::V2,
                    _ => {}
                }
            }
        }
    }

    let mut method_entries: Vec<(String, FuncId, Option<&MemberAttrs>, Option<FunctionKind>)> =
        Vec::new();
    let mut seen_fids = BTreeSet::new();
    for cm in members {
        let mname = cm.name.clone();
        let f = cm.func;
        let attrs = cm.attrs.as_ref();
        if mname == "getEntryName" {
            is_entry = true;
        }
        if mname == "setController" {
            is_custom_dialog = true;
        }
        if view_version == ArkUiViewVersion::V2
            && matches!(
                mname.as_str(),
                "resetStateVarsOnReuse" | "__resetStateVarsOnReuse__Internal"
            )
        {
            is_reusable_v2 = true;
        }
        seen_fids.insert(f);
        method_entries.push((mname, f, attrs, None));
    }
    for emem in extra_members {
        if emem.name == "getEntryName" {
            is_entry = true;
        }
        if emem.name == "setController" {
            is_custom_dialog = true;
        }
        if view_version == ArkUiViewVersion::V2
            && matches!(
                emem.name.as_str(),
                "resetStateVarsOnReuse" | "__resetStateVarsOnReuse__Internal"
            )
        {
            is_reusable_v2 = true;
        }
        if seen_fids.insert(emem.func) {
            method_entries.push((emem.name.clone(), emem.func, None, emem.kind));
        }
    }

    em.stats_mut().classes += 1;
    let struct_name = clean_component_name(raw_name);
    if is_entry {
        out.push_str(&format!("{pad}@Entry\n"));
    }
    if is_reusable_v2 {
        out.push_str(&format!("{pad}@ReusableV2\n"));
    } else if is_reusable_v1 {
        out.push_str(&format!("{pad}@Reusable\n"));
    }
    if is_custom_dialog {
        out.push_str(&format!("{pad}@CustomDialog\n"));
    }
    if view_version == ArkUiViewVersion::V2 {
        out.push_str(&format!("{pad}@ComponentV2\n"));
    } else {
        out.push_str(&format!("{pad}@Component\n"));
    }
    out.push_str(&format!("{pad}struct {struct_name} {{\n"));

    let (ctor_rf, ctor_body) = em.func_nodes(ctor, false);
    let mut base_this_aliases = BTreeSet::from(["this".to_string()]);
    for p in &ctor_rf.params {
        if p == "this" {
            base_this_aliases.insert(p.clone());
        }
    }
    collect_this_aliases(&ctor_body, &mut base_this_aliases);
    let ctor_monitors = extract_ctor_monitors(&ctor_body, &base_this_aliases);
    let empty_ctor_params = BTreeSet::new();
    let struct_owner_kind = if view_version == ArkUiViewVersion::V2 {
        FieldOwnerKind::ViewV2
    } else {
        FieldOwnerKind::ViewV1
    };
    let (fields, _) = extract_arkui_fields(
        em,
        &ctor_body,
        &base_this_aliases,
        cls_decs,
        dec_env,
        struct_owner_kind,
        &empty_ctor_params,
    );
    let member_decs = collect_member_decorator_info(em, cls_decs, dec_env, &ctor_monitors);

    let mut decorated_names = BTreeSet::new();
    let mut backing_field_names = BTreeSet::new();
    let mut link_names = BTreeSet::new();
    emit_ark_fields(
        pad,
        &fields,
        &mut decorated_names,
        &mut backing_field_names,
        &mut link_names,
        out,
    );
    if decorated_names.is_empty()
        && fields
            .iter()
            .any(|f| matches!(f, ArkField::Plain { name, .. } if name.starts_with("__")))
    {
        decorated_names.insert(String::new());
    }

    let empty_ob_names = BTreeSet::new();
    em.set_class_depth(em.class_depth() + 1);
    for (mname, mfid, attrs, extra_kind) in method_entries {
        let is_static = attrs.is_some_and(|a| a.is_static);
        if !is_static
            && (is_synthetic_view_method(&mname)
                || matches!(
                    mname.as_str(),
                    "observeComponentCreation"
                        | "observeComponentCreation2"
                        | "observeRecycleComponentCreation"
                        | "updateParam"
                ))
        {
            continue;
        }
        let kind = extra_kind
            .or_else(|| attrs.map(|a| a.kind))
            .unwrap_or_else(|| effective_kind(em.module(), mfid));
        let mdec = (!is_static).then(|| member_decs.get(&mname)).flatten();
        let is_computed = mdec.is_some_and(|d| d.is_computed);
        if !is_static
            && matches!(kind, FunctionKind::Getter | FunctionKind::Setter)
            && (backing_field_names.contains(&mname) || mname.starts_with("__ob_"))
            && !(kind == FunctionKind::Getter && is_computed)
        {
            continue;
        }
        if !is_static && mname.starts_with("__ob_") && !is_computed {
            continue;
        }

        if !is_static && mname == "initialRender" {
            em.stats_mut().class_methods += 1;
            let (_rf, mbody) = em.func_nodes(mfid, false);
            let mut method_this = base_this_aliases.clone();
            collect_this_aliases(&mbody, &mut method_this);
            let ui_ctx = ArkUiExprCtx {
                this_aliases: method_this,
                decorated_names: decorated_names.clone(),
                link_names: link_names.clone(),
            };
            let ui_nodes = reconstruct_ui_body(em, &mbody, &ui_ctx);
            out.push_str(&format!("{pad}  build() {{\n"));
            render_ui_nodes(&ui_nodes, indent + 2, out);
            out.push_str(&format!("{pad}  }}\n"));
            continue;
        }

        let is_builder = !is_static
            && !matches!(kind, FunctionKind::Getter | FunctionKind::Setter)
            && method_has_observe_creation(em, mfid);
        if is_builder {
            em.stats_mut().class_methods += 1;
            let (rf, mut mbody) = em.func_nodes(mfid, false);
            let mut visible: Vec<String> =
                rf.params[rf.hidden_params.min(rf.params.len())..].to_vec();
            let mut method_this = base_this_aliases.clone();
            collect_this_aliases(&mbody, &mut method_this);
            strip_synthetic_builder_parent_param(&mut visible, &mut mbody, &mut method_this);
            let clean_m = sanitize(&mname);
            let ui_ctx = ArkUiExprCtx {
                this_aliases: method_this,
                decorated_names: decorated_names.clone(),
                link_names: link_names.clone(),
            };
            let ui_nodes = reconstruct_ui_body(em, &mbody, &ui_ctx);
            out.push_str(&format!(
                "{pad}  @Builder\n{pad}  {clean_m}({}) {{\n",
                visible.join(", ")
            ));
            for d in lex_decls(&mbody, &rf.params) {
                if !ui_ctx.this_aliases.contains(&d) {
                    out.push_str(&format!("{pad}    let {d};\n"));
                }
            }
            render_ui_nodes(&ui_nodes, indent + 2, out);
            out.push_str(&format!("{pad}  }}\n"));
            continue;
        }

        if let Some(d) = mdec {
            if d.is_computed {
                out.push_str(&format!("{pad}  @Computed\n"));
            }
            for mline in &d.monitor_lines {
                out.push_str(&format!("{pad}  {mline}\n"));
            }
        }
        let ob_set = if !is_static && view_version == ArkUiViewVersion::V2 {
            &decorated_names
        } else {
            &empty_ob_names
        };
        emit_method_with_optional_ob_rewrite(
            em,
            pad,
            indent,
            &mname,
            mfid,
            kind,
            attrs,
            &base_this_aliases,
            ob_set,
            out,
        );
    }
    em.set_class_depth(em.class_depth().saturating_sub(1));

    out.push_str(&format!("{pad}}}\n"));
    true
}

#[allow(
    clippy::too_many_arguments,
    reason = "Observed/ObservedV2 model class emitter threads indentation, ctor, heritage, members, version, and decorators"
)]
fn emit_arkui_observed_class(
    em: &mut Emitter<'_>,
    pad: &str,
    indent: usize,
    raw_name: &str,
    ctor: FuncId,
    heritage: Option<&Expr>,
    member_buffer: ConstId,
    members: &[ClassMember],
    extra_members: &[ExtraClassMember],
    version: ArkUiViewVersion,
    cls_decs: Option<&ClassDecorators>,
    dec_env: &BTreeMap<String, Expr>,
    out: &mut String,
) -> bool {
    if !matches!(
        em.module().consts.get(member_buffer),
        Some(ConstView::ArrayLiteral(_))
    ) {
        return false;
    }

    let mut method_entries: Vec<(String, FuncId, Option<&MemberAttrs>, Option<FunctionKind>)> =
        Vec::new();
    let mut seen_fids = BTreeSet::new();
    for cm in members {
        seen_fids.insert(cm.func);
        method_entries.push((cm.name.clone(), cm.func, cm.attrs.as_ref(), None));
    }
    for emem in extra_members {
        if seen_fids.insert(emem.func) {
            method_entries.push((emem.name.clone(), emem.func, None, emem.kind));
        }
    }

    em.stats_mut().classes += 1;
    let class_name = clean_component_name(raw_name);
    if version == ArkUiViewVersion::V2 {
        out.push_str(&format!("{pad}@ObservedV2\n"));
    } else {
        out.push_str(&format!("{pad}@Observed\n"));
    }
    let extends_clause = match heritage {
        Some(h) if !matches!(h, Expr::Lit(Lit::Hole)) => {
            let h_s = render_clean_expr(
                em,
                resolve_expr(h, dec_env),
                dec_env,
                &BTreeSet::new(),
                &BTreeSet::new(),
            );
            format!(" extends {h_s}")
        }
        _ => String::new(),
    };
    out.push_str(&format!("{pad}class {class_name}{extends_clause} {{\n"));

    let (ctor_rf, mut ctor_body) = em.func_nodes(ctor, false);
    let mut base_this_aliases = BTreeSet::from(["this".to_string()]);
    for p in &ctor_rf.params {
        if p == "this" {
            base_this_aliases.insert(p.clone());
        }
    }
    collect_this_aliases(&ctor_body, &mut base_this_aliases);
    let visible_ctor_params = &ctor_rf.params[ctor_rf.hidden_params.min(ctor_rf.params.len())..];
    let mut ctor_param_names = BTreeSet::new();
    for p in visible_ctor_params {
        let stripped = p.trim_start_matches("...").trim();
        if !stripped.is_empty() {
            ctor_param_names.insert(stripped.to_string());
            let san = sanitize(stripped);
            if !san.is_empty() {
                ctor_param_names.insert(san);
            }
        }
    }
    let ctor_monitors = extract_ctor_monitors(&ctor_body, &base_this_aliases);
    let obs_owner_kind = if version == ArkUiViewVersion::V2 {
        FieldOwnerKind::ObservedV2
    } else {
        FieldOwnerKind::ObservedV1
    };
    let (fields, hoisted_init_props) = extract_arkui_fields(
        em,
        &ctor_body,
        &base_this_aliases,
        cls_decs,
        dec_env,
        obs_owner_kind,
        &ctor_param_names,
    );
    let member_decs = collect_member_decorator_info(em, cls_decs, dec_env, &ctor_monitors);

    let mut decorated_names = BTreeSet::new();
    let mut backing_field_names = BTreeSet::new();
    let mut link_names = BTreeSet::new();
    emit_ark_fields(
        pad,
        &fields,
        &mut decorated_names,
        &mut backing_field_names,
        &mut link_names,
        out,
    );

    let ctor_env = collect_const_bindings(&ctor_body);
    let mut ob_rewrite_names = decorated_names.clone();
    if version == ArkUiViewVersion::V2 {
        walk_ctor_stmts(&ctor_body, &mut |s| {
            if let Stmt::StoreProp { object, name, .. } = s
                && is_this_alias_expr(object, &ctor_env, &base_this_aliases)
                && let Some(stripped) = name.strip_prefix("__ob_")
                && !stripped.is_empty()
            {
                ob_rewrite_names.insert(stripped.to_string());
            }
        });
    }

    em.set_class_depth(em.class_depth() + 1);

    // Emit user `constructor(...)` only if it takes visible user parameters or has
    // statements beyond hoisted field-initializer stores and `return this;` / `addMonitor`.
    if !visible_ctor_params.is_empty()
        || ctor_has_non_field_init_logic(
            &ctor_body,
            &ctor_env,
            &base_this_aliases,
            &hoisted_init_props,
        )
    {
        strip_hoisted_observed_ctor_prefix_and_ret(
            &mut ctor_body,
            &ctor_env,
            &base_this_aliases,
            &hoisted_init_props,
        );
        if !ob_rewrite_names.is_empty() {
            rewrite_ob_props_in_nodes(
                &mut ctor_body,
                &ctor_env,
                &base_this_aliases,
                &ob_rewrite_names,
            );
        }
        let surviving_refs =
            prune_dead_observed_ctor_decls(em, &mut ctor_body, &ctor_env, &base_this_aliases);
        out.push_str(&format!(
            "{pad}  constructor({}) {{\n",
            visible_ctor_params.join(", ")
        ));
        for d in lex_decls(&ctor_body, &ctor_rf.params) {
            if !base_this_aliases.contains(&d)
                || surviving_refs.contains(&d)
                || surviving_refs.contains(sanitize_cow(&d).as_ref())
            {
                out.push_str(&format!("{pad}    let {d};\n"));
            }
        }
        let prev_kind = em.current_kind();
        em.set_current_kind(ctor_rf.kind);
        em.emit_nodes(&ctor_body, indent + 2, out);
        em.set_current_kind(prev_kind);
        out.push_str(&format!("{pad}  }}\n"));
    }

    let empty_ob_names = BTreeSet::new();
    for (mname, mfid, attrs, extra_kind) in method_entries {
        let is_static = attrs.is_some_and(|a| a.is_static);
        if !is_static && mname.starts_with("__ob_") {
            continue;
        }
        let kind = extra_kind
            .or_else(|| attrs.map(|a| a.kind))
            .unwrap_or_else(|| effective_kind(em.module(), mfid));
        let mdec = (!is_static).then(|| member_decs.get(&mname)).flatten();
        let is_computed = mdec.is_some_and(|d| d.is_computed);
        if !is_static
            && matches!(kind, FunctionKind::Getter | FunctionKind::Setter)
            && (backing_field_names.contains(&mname) || mname.starts_with("__ob_"))
            && !(kind == FunctionKind::Getter && is_computed)
        {
            continue;
        }
        if let Some(d) = mdec {
            if d.is_computed {
                out.push_str(&format!("{pad}  @Computed\n"));
            }
            for mline in &d.monitor_lines {
                out.push_str(&format!("{pad}  {mline}\n"));
            }
        }
        let ob_set =
            if !is_static && (version == ArkUiViewVersion::V2 || !ob_rewrite_names.is_empty()) {
                &ob_rewrite_names
            } else {
                &empty_ob_names
            };
        emit_method_with_optional_ob_rewrite(
            em,
            pad,
            indent,
            &mname,
            mfid,
            kind,
            attrs,
            &base_this_aliases,
            ob_set,
            out,
        );
    }

    em.set_class_depth(em.class_depth().saturating_sub(1));
    out.push_str(&format!("{pad}}}\n"));
    true
}

fn strip_hoisted_observed_ctor_prefix_and_ret(
    ctor_body: &mut [SNode],
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    hoisted_init_props: &BTreeSet<String>,
) {
    let mut stripped_once: BTreeSet<String> = BTreeSet::new();
    let mut in_entry_prefix = true;
    // Forward program-order stack across contiguous `SNode::Stmts` / `SNode::Block`.
    let mut sstack: Vec<&mut [SNode]> = vec![ctor_body];
    while let Some(seq) = sstack.pop() {
        let Some((first, rest)) = seq.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            sstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                let mut kept = Vec::with_capacity(leaves.len());
                for l in std::mem::take(leaves) {
                    if let Leaf::Raw(Stmt::Expr(Expr::Call { ref callee, .. })) = l
                        && is_method_named(callee, "addMonitor", env)
                    {
                        continue;
                    }
                    if in_entry_prefix
                        && let Leaf::Raw(Stmt::StoreProp {
                            ref object,
                            ref name,
                            ref value,
                            ..
                        }) = l
                        && is_this_alias_expr(object, env, this_aliases)
                    {
                        let prop = if hoisted_init_props.contains(name.as_str()) {
                            name.as_str()
                        } else {
                            name.strip_prefix("__ob_").unwrap_or(name)
                        };
                        if hoisted_init_props.contains(prop)
                            && stripped_once.insert(prop.to_string())
                        {
                            continue;
                        }
                        if !is_pure_hoistable_expr(value) {
                            in_entry_prefix = false;
                        }
                        kept.push(l);
                        continue;
                    }
                    if in_entry_prefix {
                        let keeps_open = match &l {
                            Leaf::Raw(Stmt::Elided { .. }) | Leaf::Decl { value: None, .. } => true,
                            Leaf::Decl { value: Some(v), .. }
                            | Leaf::Raw(Stmt::Declare { value: v, .. }) => {
                                is_this_alias_expr(v, env, this_aliases)
                                    || is_pure_hoistable_expr(v)
                            }
                            Leaf::Assign { value: v, .. }
                            | Leaf::Raw(Stmt::LexStore { value: v, .. }) => {
                                is_this_alias_expr(v, env, this_aliases)
                                    || is_pure_hoistable_expr(v)
                            }
                            Leaf::Raw(Stmt::Expr(e)) => {
                                matches!(
                                    e,
                                    Expr::Call {
                                        kind: CallKind::Super
                                            | CallKind::SuperArrow
                                            | CallKind::SuperSpread
                                            | CallKind::SuperForwardAllArgs,
                                        ..
                                    }
                                ) || is_pure_hoistable_expr(e)
                            }
                            Leaf::Raw(Stmt::StoreProp { value: v, .. }) => {
                                is_pure_hoistable_expr(v)
                            }
                            _ => false,
                        };
                        if !keeps_open {
                            in_entry_prefix = false;
                        }
                    }
                    kept.push(l);
                }
                *leaves = kept;
            }
            SNode::Block(b) => {
                sstack.push(b.as_mut_slice());
            }
            _ => {
                in_entry_prefix = false;
            }
        }
    }

    // Strip trailing `return;` / `return this;` / `return undefined;` at constructor exit.
    if let Some(SNode::Stmts(last_leaves)) = ctor_body.last_mut()
        && let Some(last) = last_leaves.last()
    {
        let is_implicit_ctor_ret = match last {
            Leaf::Raw(Stmt::Return(None)) => true,
            Leaf::Raw(Stmt::Return(Some(v))) => {
                is_this_alias_expr(v, env, this_aliases) || matches!(v, Expr::Lit(Lit::Undefined))
            }
            _ => false,
        };
        if is_implicit_ctor_ret {
            last_leaves.pop();
        }
    }
}

fn collect_referenced_idents_in_ctor(
    em: &mut Emitter<'_>,
    ctor_body: &[SNode],
) -> BTreeSet<String> {
    fn insert_ident_and_san(set: &mut BTreeSet<String>, raw: &str) {
        if !set.contains(raw) {
            set.insert(raw.to_string());
        }
        let san = sanitize_cow(raw);
        if !san.is_empty() && san.as_ref() != raw && !set.contains(san.as_ref()) {
            set.insert(san.into_owned());
        }
    }

    fn add_expr_idents<'a>(
        root: &'a Expr,
        estack: &mut Vec<&'a Expr>,
        visited_closures: &mut BTreeSet<FuncId>,
        set: &mut BTreeSet<String>,
        cfids: &mut Vec<FuncId>,
    ) {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Ident(s) | Expr::Temp { name: s, .. } => {
                    insert_ident_and_san(set, s);
                }
                Expr::Closure { body: cfid, .. } if visited_closures.insert(*cfid) => {
                    cfids.push(*cfid);
                }
                _ => {}
            }
            push_expr_children(cur, estack);
        }
    }

    fn scan_nodes(
        root_nodes: &[SNode],
        visited_closures: &mut BTreeSet<FuncId>,
        set: &mut BTreeSet<String>,
        cfids: &mut Vec<FuncId>,
        include_alias_lex_target: bool,
    ) {
        let mut estack: Vec<&Expr> = Vec::new();
        let mut nstack: Vec<&[SNode]> = vec![root_nodes];
        while let Some(seq) = nstack.pop() {
            for n in seq {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            match l {
                                Leaf::Assign { target, .. }
                                | Leaf::Raw(Stmt::PhiAssign { target, .. }) => {
                                    insert_ident_and_san(set, target);
                                }
                                Leaf::Raw(Stmt::LexStore { name: target, .. })
                                    if include_alias_lex_target =>
                                {
                                    insert_ident_and_san(set, target);
                                }
                                _ => {}
                            }
                            for e in leaf_exprs(l) {
                                add_expr_idents(e, &mut estack, visited_closures, set, cfids);
                            }
                        }
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        add_expr_idents(cond, &mut estack, visited_closures, set, cfids);
                        nstack.push(otherwise);
                        nstack.push(then);
                    }
                    SNode::While { cond, body: b, .. } => {
                        if let Some(c) = cond {
                            add_expr_idents(c, &mut estack, visited_closures, set, cfids);
                        }
                        nstack.push(b);
                    }
                    SNode::DoWhile { body: b, cond, .. } => {
                        add_expr_idents(cond, &mut estack, visited_closures, set, cfids);
                        nstack.push(b);
                    }
                    SNode::ForOf { iter, body: b, .. } => {
                        add_expr_idents(iter, &mut estack, visited_closures, set, cfids);
                        nstack.push(b);
                    }
                    SNode::ForIn { obj, body: b, .. } => {
                        add_expr_idents(obj, &mut estack, visited_closures, set, cfids);
                        nstack.push(b);
                    }
                    SNode::Try {
                        body: b,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(f) = finally {
                            nstack.push(f);
                        }
                        for c in catches {
                            nstack.push(&c.body);
                        }
                        nstack.push(b);
                    }
                    SNode::Switch { disc, cases } => {
                        add_expr_idents(disc, &mut estack, visited_closures, set, cfids);
                        for c in cases {
                            for t in &c.tests {
                                add_expr_idents(t, &mut estack, visited_closures, set, cfids);
                            }
                            nstack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
    }

    let mut referenced_idents = BTreeSet::new();
    let mut closure_fids: Vec<FuncId> = Vec::new();
    let mut visited_closures: BTreeSet<FuncId> = BTreeSet::new();

    scan_nodes(
        ctor_body,
        &mut visited_closures,
        &mut referenced_idents,
        &mut closure_fids,
        false,
    );
    while let Some(cfid) = closure_fids.pop() {
        if em.module().func(cfid).is_none() {
            continue;
        }
        let pre = em.peek_prepared(cfid, false);
        scan_nodes(
            pre.body(),
            &mut visited_closures,
            &mut referenced_idents,
            &mut closure_fids,
            true,
        );
    }
    referenced_idents
}

fn prune_dead_observed_ctor_decls(
    em: &mut Emitter<'_>,
    ctor_body: &mut Vec<SNode>,
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
) -> BTreeSet<String> {
    for _ in 0..8 {
        let refs = collect_referenced_idents_in_ctor(em, ctor_body);
        let mut changed = false;
        let mut bstack: Vec<&mut Vec<SNode>> = vec![ctor_body];
        while let Some(seq) = bstack.pop() {
            for n in seq.iter_mut() {
                match n {
                    SNode::Stmts(leaves) => {
                        let mut next_leaves = Vec::with_capacity(leaves.len());
                        for l in std::mem::take(leaves) {
                            let is_ref = |name: &str| -> bool {
                                refs.contains(name) || refs.contains(sanitize_cow(name).as_ref())
                            };
                            match l {
                                Leaf::Decl {
                                    ref name,
                                    value: Some(ref v),
                                    ..
                                }
                                | Leaf::Raw(Stmt::Declare {
                                    ref name,
                                    value: ref v,
                                    ..
                                }) if !this_aliases.contains(name) && is_pure_hoistable_expr(v) => {
                                    if is_ref(name) {
                                        next_leaves.push(l);
                                    } else {
                                        changed = true;
                                    }
                                }
                                Leaf::Decl {
                                    ref name,
                                    ref value,
                                    ..
                                } if this_aliases.contains(name) && !is_ref(name) => match value {
                                    None => {
                                        changed = true;
                                    }
                                    Some(v)
                                        if is_this_alias_expr(v, env, this_aliases)
                                            || is_pure_hoistable_expr(v) =>
                                    {
                                        changed = true;
                                    }
                                    Some(v)
                                        if matches!(
                                            v,
                                            Expr::Call {
                                                kind: CallKind::Super
                                                    | CallKind::SuperArrow
                                                    | CallKind::SuperSpread
                                                    | CallKind::SuperForwardAllArgs,
                                                ..
                                            }
                                        ) =>
                                    {
                                        next_leaves.push(Leaf::Raw(Stmt::Expr(v.clone())));
                                        changed = true;
                                    }
                                    Some(_) => next_leaves.push(l),
                                },
                                Leaf::Raw(Stmt::Declare {
                                    ref name,
                                    value: ref v,
                                    ..
                                }) if this_aliases.contains(name) && !is_ref(name) => {
                                    if is_this_alias_expr(v, env, this_aliases)
                                        || is_pure_hoistable_expr(v)
                                    {
                                        changed = true;
                                    } else if matches!(
                                        v,
                                        Expr::Call {
                                            kind: CallKind::Super
                                                | CallKind::SuperArrow
                                                | CallKind::SuperSpread
                                                | CallKind::SuperForwardAllArgs,
                                            ..
                                        }
                                    ) {
                                        next_leaves.push(Leaf::Raw(Stmt::Expr(v.clone())));
                                        changed = true;
                                    } else {
                                        next_leaves.push(l);
                                    }
                                }
                                Leaf::Raw(Stmt::LexStore {
                                    ref name,
                                    value: ref v,
                                    ..
                                }) if this_aliases.contains(name)
                                    && !is_ref(name)
                                    && is_this_alias_expr(v, env, this_aliases) =>
                                {
                                    changed = true;
                                }
                                _ => next_leaves.push(l),
                            }
                        }
                        *leaves = next_leaves;
                    }
                    SNode::Block(b) => bstack.push(b),
                    _ => {}
                }
            }
        }
        if !changed {
            ctor_body.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
            return refs;
        }
    }
    ctor_body.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
    collect_referenced_idents_in_ctor(em, ctor_body)
}

fn ctor_has_non_field_init_logic(
    ctor_body: &[SNode],
    env: &BTreeMap<String, Expr>,
    this_aliases: &BTreeSet<String>,
    hoisted_init_props: &BTreeSet<String>,
) -> bool {
    let mut local_declared = BTreeSet::new();
    let mut dstack: Vec<&[SNode]> = vec![ctor_body];
    while let Some(seq) = dstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, .. }
                            | Leaf::Raw(Stmt::Declare { name, .. } | Stmt::PhiDecl { name, .. }) => {
                                if !local_declared.contains(name.as_str()) {
                                    local_declared.insert(name.clone());
                                }
                                let san = sanitize_cow(name);
                                if !san.is_empty() && !local_declared.contains(san.as_ref()) {
                                    local_declared.insert(san.into_owned());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::Block(b) => dstack.push(b),
                _ => {}
            }
        }
    }

    let mut seen_hoisted_once = BTreeSet::new();
    let mut sstack: Vec<std::slice::Iter<'_, SNode>> = vec![ctor_body.iter()];
    while let Some(iter) = sstack.last_mut() {
        let Some(n) = iter.next() else {
            sstack.pop();
            continue;
        };
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    match l {
                        Leaf::Decl { value: None, .. } => {}
                        Leaf::Decl { value: Some(v), .. }
                        | Leaf::Raw(Stmt::Declare { value: v, .. }) => {
                            if !is_this_alias_expr(v, env, this_aliases)
                                && !is_pure_hoistable_expr(v)
                            {
                                return true;
                            }
                        }
                        Leaf::Assign { target, value: v } => {
                            let is_local = this_aliases.contains(target)
                                || local_declared.contains(target)
                                || local_declared.contains(sanitize_cow(target).as_ref());
                            if !is_local
                                || (!is_this_alias_expr(v, env, this_aliases)
                                    && !is_pure_hoistable_expr(v))
                            {
                                return true;
                            }
                        }
                        Leaf::Raw(Stmt::LexStore { name, value: v, .. }) => {
                            if !this_aliases.contains(name)
                                || !is_this_alias_expr(v, env, this_aliases)
                            {
                                return true;
                            }
                        }
                        Leaf::Raw(Stmt::Elided { .. } | Stmt::Return(None)) => {}
                        Leaf::Raw(Stmt::Return(Some(v)))
                            if is_this_alias_expr(v, env, this_aliases)
                                || matches!(v, Expr::Lit(Lit::Undefined)) => {}
                        Leaf::Raw(Stmt::StoreProp { object, name, .. })
                            if is_this_alias_expr(object, env, this_aliases) =>
                        {
                            let prop = if hoisted_init_props.contains(name.as_str()) {
                                name.as_str()
                            } else {
                                name.strip_prefix("__ob_").unwrap_or(name)
                            };
                            if !hoisted_init_props.contains(prop)
                                || !seen_hoisted_once.insert(prop.to_string())
                            {
                                return true;
                            }
                        }
                        Leaf::Raw(Stmt::Expr(Expr::Call { callee, .. }))
                            if is_method_named(callee, "addMonitor", env) => {}
                        _ => return true,
                    }
                }
            }
            SNode::Block(b) => sstack.push(b.iter()),
            _ => return true,
        }
    }
    false
}

/// Parse `__<BuiltinComp>__<fnName>` or `_____<BuiltinComp>__<fnName>` -> `Some((comp, fn_name))`.
pub(super) fn parse_extend_func_name(raw: &str) -> Option<(&str, &str)> {
    let tail = raw.rsplit(['#', '/']).next().unwrap_or(raw);
    let after_prefix = tail.strip_prefix("__")?;
    let trimmed = after_prefix.trim_start_matches('_');
    let (comp, fn_name) = trimmed.split_once("__")?;
    if !is_builtin_arkui_component(comp) || fn_name.is_empty() {
        return None;
    }
    let clean = sanitize_cow(fn_name);
    if !is_legal_ident(clean.as_ref()) {
        return None;
    }
    Some((comp, fn_name))
}

fn body_uses_animatable_property(nodes: &[SNode], env: &BTreeMap<String, Expr>) -> bool {
    let mut hit = false;
    walk_ctor_stmts(nodes, &mut |s| {
        if let Stmt::Expr(Expr::Call { callee, .. }) = s
            && (is_method_named(callee, "createAnimatableProperty", env)
                || is_method_named(callee, "updateAnimatableProperty", env))
        {
            hit = true;
        }
    });
    hit
}

fn param_used_as_widget_value(nodes: &[SNode], param_name: &str) -> bool {
    let env = collect_const_bindings(nodes);
    let mut used = false;
    walk_ctor_stmts(nodes, &mut |s| {
        if used {
            return;
        }
        if let Stmt::Expr(call @ Expr::Call { callee, args, .. }) = s {
            if is_method_named(callee, "observeComponentCreation2", &env)
                || is_method_named(callee, "observeComponentCreation", &env)
                || is_method_named(callee, "observeRecycleComponentCreation", &env)
            {
                return;
            }
            if let Some(recv) = receiver_component_name(callee, call, &env)
                && is_builtin_arkui_component(&recv)
            {
                let mut estack: Vec<&Expr> = Vec::new();
                for a in args {
                    estack.clear();
                    estack.push(a);
                    while let Some(cur) = estack.pop() {
                        if let Expr::Ident(id) | Expr::Temp { name: id, .. } = cur
                            && id == param_name
                        {
                            used = true;
                            break;
                        }
                        push_expr_children(cur, &mut estack);
                    }
                    if used {
                        break;
                    }
                }
            }
        }
    });
    used
}

fn strip_synthetic_builder_parent_param(
    visible_params: &mut Vec<String>,
    body: &mut Vec<SNode>,
    this_aliases: &mut BTreeSet<String>,
) {
    let Some(last) = visible_params.last().cloned() else {
        return;
    };
    if base_ident(&last) != "parent" || param_used_as_widget_value(body, &last) {
        return;
    }
    visible_params.pop();
    this_aliases.insert(last.clone());

    // Strip leading `if (parent === undefined) { parent = null; }` default-parameter prologue.
    body.retain(|node| {
        let SNode::If {
            cond,
            then,
            otherwise,
        } = node
        else {
            return true;
        };
        if !otherwise.is_empty() {
            return true;
        }
        let mentions_parent = match cond {
            Expr::Compare { left, right, .. } => {
                raw_ident_of(left).as_deref() == Some(last.as_str())
                    || raw_ident_of(right).as_deref() == Some(last.as_str())
            }
            _ => false,
        };
        if !mentions_parent {
            return true;
        }
        let [SNode::Stmts(leaves)] = then.as_slice() else {
            return true;
        };
        !leaves.iter().all(|l| match l {
            Leaf::Assign { target, .. } => target == &last,
            Leaf::Raw(Stmt::LexStore { name, .. }) => {
                name == &last || sanitize_cow(name).as_ref() == last.as_str()
            }
            Leaf::Raw(Stmt::Elided { .. }) => true,
            _ => false,
        })
    });
}

fn body_is_pure_styles_modifiers(nodes: &[SNode], env: &BTreeMap<String, Expr>) -> bool {
    let mut saw_style_call = false;
    for n in nodes {
        let SNode::Stmts(leaves) = n else {
            return false;
        };
        for l in leaves {
            match l {
                Leaf::Decl { .. } | Leaf::Raw(Stmt::Declare { .. }) => {}
                Leaf::Raw(Stmt::Return(None) | Stmt::Elided { .. }) => {}
                Leaf::Raw(Stmt::Expr(call @ Expr::Call { callee, .. })) => {
                    let Some(recv) = receiver_component_name(callee, call, env) else {
                        return false;
                    };
                    if recv == "ViewStackProcessor" {
                        continue;
                    }
                    if matches!(recv.as_str(), "__Common__" | "CommonInstance") {
                        saw_style_call = true;
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    saw_style_call
}

const MEMO_BODY_MASK: u8 = 0x03;
const MEMO_BODY_PLAIN: u8 = 1;
const MEMO_BODY_OBSERVE_CREATION: u8 = 2;
const MEMO_BODY_PURE_STYLES: u8 = 3;
const MEMO_NO_HINT_IS_ARKUI: u8 = 0x40;

#[inline]
fn classify_arkui_top_name(raw_name: &str, body_kind: u8) -> Option<String> {
    if raw_name == "func_main_0" {
        return None;
    }
    if let Some((_, fn_name)) = parse_extend_func_name(raw_name) {
        return Some(sanitize(fn_name));
    }
    if matches!(
        body_kind,
        MEMO_BODY_OBSERVE_CREATION | MEMO_BODY_PURE_STYLES
    ) {
        return Some(clean_component_name(raw_name));
    }
    None
}

#[inline]
fn method_has_observe_creation(em: &mut Emitter<'_>, mfid: FuncId) -> bool {
    if em.module().func(mfid).is_none() {
        return false;
    }
    let tag = em.ext_func_memo(mfid);
    if tag != 0 {
        return (tag & MEMO_BODY_MASK) == MEMO_BODY_OBSERVE_CREATION;
    }
    if let Some(scan) = arkui_scan_of(em)
        && (scan.flags_of(mfid) & FLAG_MAY_OBSERVE_CREATION) == 0
    {
        return false;
    }
    body_has_observe_creation(em.peek_prepared(mfid, false).body())
}

fn compute_arkui_func_memo_tag(
    rf_name: &str,
    rf_params: &[String],
    rf_hidden_params: usize,
    body: &[SNode],
    ir_flags: Option<u8>,
) -> u8 {
    let may_obs = ir_flags.is_none_or(|f| (f & FLAG_MAY_OBSERVE_CREATION) != 0);
    let may_styles = ir_flags.is_none_or(|f| (f & FLAG_MAY_PURE_STYLES) != 0);
    let body_kind = if may_obs && body_has_observe_creation(body) {
        MEMO_BODY_OBSERVE_CREATION
    } else if may_styles {
        let visible = &rf_params[rf_hidden_params.min(rf_params.len())..];
        if visible.is_empty() && {
            let env = collect_const_bindings(body);
            body_is_pure_styles_modifiers(body, &env)
        } {
            MEMO_BODY_PURE_STYLES
        } else {
            MEMO_BODY_PLAIN
        }
    } else {
        MEMO_BODY_PLAIN
    };
    let no_hint_is_arkui = classify_arkui_top_name(rf_name, body_kind).is_some();
    body_kind
        | if no_hint_is_arkui {
            MEMO_NO_HINT_IS_ARKUI
        } else {
            0
        }
}

/// Parallel batch-worker single-byte ArkUI function classification hook
/// (`DecompileExtension::analyze_func`).
pub(super) fn analyze_arkui_func_tag(
    module: &Module,
    scan: Option<&ArkUiModuleScan>,
    func: FuncId,
    pre: &PreparedFunc,
) -> u8 {
    let Some(fd) = module.func(func) else {
        return 0;
    };
    if fd.role.is_module_init() || module.func_dialect(fd) != Dialect::DynamicEcma {
        return 0;
    }
    let rf = pre.rf();
    compute_arkui_func_memo_tag(
        &rf.name,
        &rf.params,
        rf.hidden_params,
        pre.body(),
        scan.map(|s| s.flags_of(func)),
    )
}

/// Classify a `func_main_0`-bound closure `(bname, fn_id)` during parallel
/// `DecompileExtension::plan_func` using `scan` and `lookup_prepared`.
pub(super) fn classify_arkui_closure_with_lookup<'a>(
    module: &'a Module,
    scan: Option<&'a ArkUiModuleScan>,
    fn_id: FuncId,
    bname: &str,
    lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
    missed_child: &mut bool,
) -> Option<String> {
    let fd = module.func(fn_id)?;
    if fd.role.is_module_init() || bname == "func_main_0" {
        return None;
    }
    if let Some((_, fn_name)) = parse_extend_func_name(bname) {
        return Some(sanitize(fn_name));
    }
    let ir_flags = scan.map(|s| s.flags_of(fn_id));
    if let Some(f) = ir_flags
        && (f & (FLAG_MAY_OBSERVE_CREATION | FLAG_MAY_PURE_STYLES)) == 0
    {
        return None;
    }
    let Some(pre) = lookup_prepared(fn_id) else {
        *missed_child = true;
        return None;
    };
    let rf = pre.rf();
    let tag =
        compute_arkui_func_memo_tag(&rf.name, &rf.params, rf.hidden_params, pre.body(), ir_flags);
    classify_arkui_top_name(bname, tag & MEMO_BODY_MASK)
}

/// Check whether `func` (with optional binding `name_hint`) is a top-level
/// ArkUI `@Extend`, `@AnimatableExtend`, `@Styles`, or standalone `@Builder`
/// function without consuming its [`PreparedFunc`].
pub(super) fn classify_arkui_top_level_func(
    em: &mut Emitter<'_>,
    func: FuncId,
    name_hint: Option<&str>,
) -> Option<String> {
    let fd = em.module().func(func)?;
    if fd.role.is_module_init() {
        return None;
    }
    let tag = em.ext_func_memo(func);
    if tag != 0 {
        let body_kind = tag & MEMO_BODY_MASK;
        if let Some(hint) = name_hint {
            return classify_arkui_top_name(hint, body_kind);
        }
        if (tag & MEMO_NO_HINT_IS_ARKUI) == 0 {
            return None;
        }
        let pre = em.peek_prepared(func, false);
        return classify_arkui_top_name(&pre.rf().name, body_kind);
    }

    let ir_flags = arkui_scan_of(em).map(|s| s.flags_of(func));
    if let Some(f) = ir_flags
        && (f & FLAG_TOP_ARKUI_MASK) == 0
    {
        em.set_ext_func_memo(func, MEMO_BODY_PLAIN);
        return match name_hint {
            Some(hint) => classify_arkui_top_name(hint, MEMO_BODY_PLAIN),
            None => None,
        };
    }

    let (memo_tag, result) = {
        let pre = em.peek_prepared(func, false);
        let rf = pre.rf();
        let new_tag = compute_arkui_func_memo_tag(
            &rf.name,
            &rf.params,
            rf.hidden_params,
            pre.body(),
            ir_flags,
        );
        let body_kind = new_tag & MEMO_BODY_MASK;
        let res = match name_hint {
            Some(hint) => classify_arkui_top_name(hint, body_kind),
            None if (new_tag & MEMO_NO_HINT_IS_ARKUI) != 0 => {
                classify_arkui_top_name(&rf.name, body_kind)
            }
            None => None,
        };
        (new_tag, res)
    };
    em.set_ext_func_memo(func, memo_tag);
    result
}

/// Attempt to emit a top-level function `func` as `@Extend(<Comp>)`,
/// `@AnimatableExtend(<Comp>)`, `@Styles`, or standalone `@Builder`.
pub(super) fn try_emit_arkui_top_level_func(
    em: &mut Emitter<'_>,
    func: FuncId,
    name_hint: Option<&str>,
    count_as_top_func: bool,
    out: &mut String,
) -> Option<TopLevelSugarEmit> {
    classify_arkui_top_level_func(em, func, name_hint)?;
    let pre_raw_name = match name_hint {
        Some(hint) => hint.to_string(),
        None => em.peek_prepared(func, false).rf().name.clone(),
    };

    if count_as_top_func {
        em.stats_mut().functions += 1;
        em.set_current_fn_has_fallback(false);
    }

    // 1. `@Extend(Comp)` / `@AnimatableExtend(Comp)`
    if let Some((comp_str, fn_raw)) = parse_extend_func_name(&pre_raw_name) {
        let comp = comp_str.to_string();
        let clean_fn = sanitize(fn_raw);
        let emitted_name = if count_as_top_func {
            em.fn_names_mut().mint(&clean_fn)
        } else {
            em.fn_names_mut().reserve(&clean_fn);
            clean_fn
        };
        let (rf, mbody) = em.func_nodes(func, false);
        em.set_current_kind(rf.kind);
        let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
        let env = collect_const_bindings(&mbody);
        let dec_tag = if body_uses_animatable_property(&mbody, &env) {
            "@AnimatableExtend"
        } else {
            "@Extend"
        };
        let mut this_aliases = BTreeSet::from(["this".to_string()]);
        collect_this_aliases(&mbody, &mut this_aliases);
        let ctx = ArkUiExprCtx {
            this_aliases,
            decorated_names: BTreeSet::new(),
            link_names: BTreeSet::new(),
        };

        out.push_str(&format!(
            "{dec_tag}({comp})\nfunction {emitted_name}({}) {{\n",
            visible.join(", ")
        ));
        emit_extend_or_styles_body(em, &mbody, &comp, &env, &ctx, 1, out);
        out.push_str("}\n");
        if count_as_top_func && em.current_fn_has_fallback() {
            em.stats_mut().functions_with_fallbacks += 1;
        }
        return Some(TopLevelSugarEmit {
            emitted_name,
            raw_name: rf.name,
        });
    }

    let (rf, mut mbody) = em.func_nodes(func, false);
    em.set_current_kind(rf.kind);
    let env = collect_const_bindings(&mbody);
    let mut visible: Vec<String> = rf.params[rf.hidden_params.min(rf.params.len())..].to_vec();

    // 2. `@Styles`
    if visible.is_empty() && body_is_pure_styles_modifiers(&mbody, &env) {
        let clean_fn = clean_component_name(&pre_raw_name);
        let emitted_name = if count_as_top_func {
            em.fn_names_mut().mint(&clean_fn)
        } else {
            em.fn_names_mut().reserve(&clean_fn);
            clean_fn
        };
        let ctx = ArkUiExprCtx {
            this_aliases: BTreeSet::from(["this".to_string()]),
            decorated_names: BTreeSet::new(),
            link_names: BTreeSet::new(),
        };
        out.push_str(&format!("@Styles\nfunction {emitted_name}() {{\n"));
        emit_extend_or_styles_body(em, &mbody, "__Common__", &env, &ctx, 1, out);
        out.push_str("}\n");
        if count_as_top_func && em.current_fn_has_fallback() {
            em.stats_mut().functions_with_fallbacks += 1;
        }
        return Some(TopLevelSugarEmit {
            emitted_name,
            raw_name: rf.name,
        });
    }

    // 3. Standalone `@Builder`
    let clean_fn = clean_component_name(&pre_raw_name);
    let emitted_name = if count_as_top_func {
        em.fn_names_mut().mint(&clean_fn)
    } else {
        em.fn_names_mut().reserve(&clean_fn);
        clean_fn
    };
    let mut this_aliases = BTreeSet::from(["this".to_string()]);
    for p in &rf.params {
        if p == "this" {
            this_aliases.insert(p.clone());
        }
    }
    collect_this_aliases(&mbody, &mut this_aliases);
    strip_synthetic_builder_parent_param(&mut visible, &mut mbody, &mut this_aliases);
    let ui_ctx = ArkUiExprCtx {
        this_aliases,
        decorated_names: BTreeSet::new(),
        link_names: BTreeSet::new(),
    };
    let ui_nodes = reconstruct_ui_body(em, &mbody, &ui_ctx);
    out.push_str(&format!(
        "@Builder\nfunction {emitted_name}({}) {{\n",
        visible.join(", ")
    ));
    for d in lex_decls(&mbody, &rf.params) {
        if !ui_ctx.this_aliases.contains(&d) {
            out.push_str(&format!("  let {d};\n"));
        }
    }
    render_ui_nodes(&ui_nodes, 1, out);
    out.push_str("}\n");
    if count_as_top_func && em.current_fn_has_fallback() {
        em.stats_mut().functions_with_fallbacks += 1;
    }
    Some(TopLevelSugarEmit {
        emitted_name,
        raw_name: rf.name,
    })
}

fn emit_extend_or_styles_body(
    em: &mut Emitter<'_>,
    nodes: &[SNode],
    target_comp: &str,
    env: &BTreeMap<String, Expr>,
    ctx: &ArkUiExprCtx,
    indent: usize,
    out: &mut String,
) {
    let pad = "  ".repeat(indent);
    for n in nodes {
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    match l {
                        Leaf::Decl { .. } | Leaf::Raw(Stmt::Declare { .. }) => {}
                        Leaf::Raw(Stmt::Return(None)) => {}
                        Leaf::Raw(s @ Stmt::Elided { .. }) => em.emit_stmt(s, indent, out),
                        Leaf::Raw(Stmt::Expr(call @ Expr::Call { callee, args, .. })) => {
                            let recv = receiver_component_name(callee, call, env);
                            if recv.as_deref() == Some("ViewStackProcessor") {
                                continue;
                            }
                            let matches_target = recv.as_deref() == Some(target_comp)
                                || (target_comp == "__Common__"
                                    && recv.as_deref() == Some("CommonInstance"));
                            if matches_target
                                && let Some(mname) = method_name_of(callee, env)
                                && !matches!(mname.as_str(), "create" | "pop")
                            {
                                let a_str = render_call_args_clean(em, args, env, ctx, false);
                                out.push_str(&format!("{pad}.{mname}({a_str})\n"));
                            } else {
                                em.emit_leaf(l, indent, out);
                            }
                        }
                        _ => em.emit_leaf(l, indent, out),
                    }
                }
            }
            _ => em.emit_node(n, indent, out),
        }
    }
}

// ── `func_main_0` polyfill, setup & entry helpers ─────────────────────────

fn is_finalize_in_view_proto(cond: &Expr, env: &BTreeMap<String, Expr>) -> Option<bool> {
    let mut cur = resolve_expr(cond, env);
    let mut negated = false;
    for _ in 0..8 {
        match cur {
            Expr::Unary {
                op:
                    erek_ir::op::UnOp::LogicalNot
                    | erek_ir::op::UnOp::IsFalse
                    | erek_ir::op::UnOp::JumpEqz,
                operand,
            } => {
                negated = !negated;
                cur = resolve_expr(operand, env);
            }
            Expr::Unary {
                op: erek_ir::op::UnOp::IsTrue | erek_ir::op::UnOp::JumpNez,
                operand,
            } => {
                cur = resolve_expr(operand, env);
            }
            _ => break,
        }
    }
    let Expr::Compare {
        op: erek_ir::op::CmpOp::In,
        left,
        right,
    } = cur
    else {
        return None;
    };
    let is_view_proto = |e: &Expr| -> bool {
        matches!(
            resolve_expr(e, env),
            Expr::PropName { object, name, .. }
                if name == "prototype"
                    && ident_of(object, env)
                        .is_some_and(|id| classify_view_heritage_ident(&id).is_some())
        )
    };
    let is_fc_str =
        |e: &Expr| -> bool { string_lit(Some(e), env).as_deref() == Some("finalizeConstruction") };
    let matches_in_guard =
        (is_fc_str(left) && is_view_proto(right)) || (is_view_proto(left) && is_fc_str(right));
    matches_in_guard.then_some(negated)
}

fn is_reflect_set_call(e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    let Expr::Call { callee, .. } = resolve_expr(e, env) else {
        return false;
    };
    matches!(
        resolve_expr(callee, env),
        Expr::PropName { object, name, .. }
            if name == "set" && ident_of(object, env).as_deref() == Some("Reflect")
    )
}

fn is_view_prototype_expr(e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    matches!(
        resolve_expr(e, env),
        Expr::PropName { object, name, .. }
            if name == "prototype"
                && ident_of(object, env)
                    .is_some_and(|id| classify_view_heritage_ident(&id).is_some())
    )
}

fn is_pure_finalize_polyfill_val(e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    let resolved = resolve_expr(e, env);
    matches!(resolved, Expr::Closure { .. } | Expr::Lit(_))
        || is_pure_arkui_main_setup(resolved, env)
}

fn is_finalize_install_call(e: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    let resolved = resolve_expr(e, env);
    if is_reflect_set_call(resolved, env)
        && let Expr::Call { args, .. } = resolved
    {
        return args.len() >= 2
            && is_view_prototype_expr(&args[0], env)
            && string_lit(args.get(1), env).as_deref() == Some("finalizeConstruction")
            && args
                .get(2)
                .is_none_or(|v| is_pure_finalize_polyfill_val(v, env));
    }
    if let Some((target, key, _desc)) = is_object_define_property_call(resolved, env) {
        return is_view_prototype_expr(target, env)
            && string_lit(Some(key), env).as_deref() == Some("finalizeConstruction");
    }
    false
}

fn is_finalize_polyfill_branch_body(branch: &[SNode], outer_env: &BTreeMap<String, Expr>) -> bool {
    if branch.is_empty() {
        return false;
    }
    let mut local_env = outer_env.clone();
    local_env.extend(collect_const_bindings(branch));

    let mut saw_install = false;
    let mut stack: Vec<&[SNode]> = vec![branch];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Block(b) => stack.push(b),
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::Elided { .. } | Stmt::PhiDecl { .. })
                            | Leaf::Decl { value: None, .. } => {}
                            Leaf::Raw(Stmt::Expr(e)) => {
                                if is_finalize_install_call(e, &local_env) {
                                    saw_install = true;
                                } else {
                                    return false;
                                }
                            }
                            Leaf::Raw(
                                Stmt::StoreProp {
                                    object,
                                    name,
                                    value,
                                    ..
                                }
                                | Stmt::DefineMethod {
                                    object,
                                    name,
                                    func: value,
                                    ..
                                },
                            ) => {
                                if name == "finalizeConstruction"
                                    && is_view_prototype_expr(object, &local_env)
                                    && is_pure_finalize_polyfill_val(value, &local_env)
                                {
                                    saw_install = true;
                                } else {
                                    return false;
                                }
                            }
                            Leaf::Raw(Stmt::StoreDyn {
                                object, key, value, ..
                            }) => {
                                if is_view_prototype_expr(object, &local_env)
                                    && string_lit(Some(key), &local_env).as_deref()
                                        == Some("finalizeConstruction")
                                    && is_pure_finalize_polyfill_val(value, &local_env)
                                {
                                    saw_install = true;
                                } else {
                                    return false;
                                }
                            }
                            Leaf::Decl { value: Some(v), .. }
                            | Leaf::Assign { value: v, .. }
                            | Leaf::Raw(
                                Stmt::Declare { value: v, .. } | Stmt::PhiAssign { value: v, .. },
                            ) => {
                                if is_finalize_install_call(v, &local_env) {
                                    saw_install = true;
                                } else if !is_pure_finalize_polyfill_val(v, &local_env) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    saw_install
}

/// Match ONLY `ets_loader`'s synthetic constructor guard
/// `if (!("finalizeConstruction" in ViewPU.prototype)) { Reflect.set(...); }`
/// (for both `ViewPU` / `View` and `ViewV2` / `PUV2ViewBase`), never arbitrary user `if` blocks.
pub(super) fn is_finalize_construction_polyfill(
    cond: &Expr,
    then: &[SNode],
    otherwise: &[SNode],
    env: &BTreeMap<String, Expr>,
) -> bool {
    let Some(negated) = is_finalize_in_view_proto(cond, env) else {
        return false;
    };
    if negated {
        otherwise.is_empty() && is_finalize_polyfill_branch_body(then, env)
    } else {
        then.is_empty() && is_finalize_polyfill_branch_body(otherwise, env)
    }
}

/// Match Wave 2B short-circuit / ternary `finalizeConstruction` polyfill expressions:
/// `("finalizeConstruction" in ViewV2.prototype) || Reflect.set(...)` or
/// `!("finalizeConstruction" in ViewPU.prototype) && Reflect.set(...)`.
pub(super) fn is_finalize_construction_polyfill_expr(
    e: &Expr,
    env: &BTreeMap<String, Expr>,
) -> bool {
    match e {
        Expr::Logical {
            op: LogicalOp::Or,
            left,
            right,
        } => {
            is_finalize_in_view_proto(left, env) == Some(false)
                && is_finalize_install_call(right, env)
        }
        Expr::Logical {
            op: LogicalOp::And,
            left,
            right,
        } => {
            is_finalize_in_view_proto(left, env) == Some(true)
                && is_finalize_install_call(right, env)
        }
        Expr::Conditional {
            cond,
            then_expr,
            else_expr,
        } => match is_finalize_in_view_proto(cond, env) {
            Some(true) => {
                is_finalize_install_call(then_expr, env)
                    && matches!(resolve_expr(else_expr, env), Expr::Lit(_))
            }
            Some(false) => {
                is_finalize_install_call(else_expr, env)
                    && matches!(resolve_expr(then_expr, env), Expr::Lit(_))
            }
            None => false,
        },
        _ => false,
    }
}

pub(super) fn is_pure_arkui_main_setup(value: &Expr, env: &BTreeMap<String, Expr>) -> bool {
    match value {
        Expr::Lit(Lit::Undefined) => true,
        Expr::Lit(Lit::String(s)) if s == "finalizeConstruction" => true,
        Expr::Ident(s) | Expr::Temp { name: s, .. } => {
            let b = base_ident(s);
            classify_view_heritage_ident(b).is_some()
                || classify_arkui_decorator_ident(b).is_some()
                || matches!(
                    b,
                    "Reflect" | "Object" | "registerNamedRoute" | "loadDocument" | "__decorate"
                )
        }
        Expr::PropName { object, name, .. }
            if matches!(
                name.as_str(),
                "prototype" | "set" | "defineProperty" | "getOwnPropertyDescriptor"
            ) && ident_of(object, env).is_some_and(|id| {
                classify_view_heritage_ident(&id).is_some()
                    || matches!(id.as_str(), "Reflect" | "Object")
            }) =>
        {
            true
        }
        _ => false,
    }
}

pub(super) fn is_class_alias_store(
    value: &Expr,
    env: &BTreeMap<String, Expr>,
    arkui_classes: &BTreeMap<String, ArkUiClassKind>,
    class_aliases: &BTreeMap<String, String>,
) -> bool {
    if let Some(id) = raw_ident_of(value)
        && (arkui_classes.contains_key(&id) || class_aliases.contains_key(&id))
    {
        return true;
    }
    matches!(resolve_expr(value, env), Expr::Class { heritage, .. } if is_view_heritage(heritage.as_deref(), env))
}

pub(super) fn is_prototype_touch(e: &Expr) -> bool {
    matches!(e, Expr::PropName { name, .. } if name == "prototype")
}

fn class_or_ident_of(e: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
    match resolve_expr(e, env) {
        Expr::Class { name, .. } if !name.is_empty() && name != "_" => Some(name.clone()),
        Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(base_ident(s).to_string()),
        _ => raw_ident_of(e).map(|s| base_ident(&s).to_string()),
    }
}

pub(super) fn extract_route_target_from_closure_body(cbody: &[SNode]) -> Option<String> {
    let cenv = collect_const_bindings(cbody);
    let mut target: Option<String> = None;
    walk_ctor_stmts(cbody, &mut |s| {
        let expr_opt = match s {
            Stmt::Return(Some(v)) | Stmt::Expr(v) | Stmt::Declare { value: v, .. } => Some(v),
            _ => None,
        };
        if let Some(v) = expr_opt
            && let Expr::Call {
                callee: new_c,
                kind: CallKind::New,
                ..
            } = resolve_expr(v, &cenv)
            && let Some(id) = class_or_ident_of(new_c, &cenv)
        {
            target = Some(id);
        }
    });
    target
}

pub(super) fn extract_entry_registration_with(
    e: &Expr,
    env: &BTreeMap<String, Expr>,
    mut inspect_route_closure: impl FnMut(FuncId) -> Option<String>,
) -> Option<String> {
    let Expr::Call { callee, args, .. } = e else {
        return None;
    };
    if let Some(cname) = ident_of(callee, env) {
        if cname == "registerNamedRoute" {
            if let Some(first) = args.first() {
                let r0 = resolve_expr(first, env);
                match r0 {
                    Expr::Closure { body: fn_id, .. } => {
                        if let Some(t) = inspect_route_closure(*fn_id) {
                            return Some(t);
                        }
                    }
                    Expr::Class { name, .. } if !name.is_empty() => {
                        return Some(name.clone());
                    }
                    _ => {
                        if let Some(id) = raw_ident_of(first) {
                            return Some(id);
                        }
                    }
                }
            }
            return Some("*".to_string());
        }
        if cname == "loadDocument"
            && let Some(first) = args.first()
            && let Expr::Call {
                callee: new_callee,
                kind: CallKind::New,
                ..
            } = resolve_expr(first, env)
        {
            return class_or_ident_of(new_callee, env);
        }
    }
    // `ViewPU.create(new EntryPage(...))` / `ViewV2.create(new EntryPage(...))` at top level
    if is_method_named(callee, "create", env)
        && matches!(
            receiver_component_name(callee, e, env).as_deref(),
            Some("ViewPU" | "View" | "ViewV2")
        )
        && let Some(first) = args.first()
        && let Expr::Call {
            callee: new_callee,
            kind: CallKind::New,
            ..
        } = resolve_expr(first, env)
    {
        return class_or_ident_of(new_callee, env);
    }
    None
}

pub(super) fn extract_entry_registration(
    e: &Expr,
    env: &BTreeMap<String, Expr>,
    mut em: Option<&mut Emitter<'_>>,
) -> Option<String> {
    extract_entry_registration_with(e, env, |fn_id| {
        let em_ref = em.as_deref_mut()?;
        em_ref.module().func(fn_id)?;
        let pre = em_ref.peek_prepared(fn_id, false);
        extract_route_target_from_closure_body(pre.body())
    })
}
