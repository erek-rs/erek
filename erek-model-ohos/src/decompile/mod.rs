//! OpenHarmony ArkTS / ArkUI declarative UI sugar recovery and OHMUrl
//! `--split-modules` path policy (`feature = "decompile"`, `#109`, `#35`, `#148`).
//!
//! - **Dynamic ArkUI V1 & V2 (`Dialect::DynamicEcma`)**: Reconstructs
//!   `ets_loader` / `ui2abc`-lowered imperative `ViewPU` / `View` / `ViewV2` /
//!   `BaseCustomDialog` / `@Observed*` classes, `ObservedProperty*PU` /
//!   `SynchedProperty*` state wrappers, `@Watch` / `@Monitor` / `@Computed`
//!   bindings, `@Extend` / `@AnimatableExtend` / `@Styles` / `@Builder`
//!   top-level helpers, and `observeComponentCreation2` / `If` / `ForEach` /
//!   `LazyForEach` / `Repeat` imperative chains into readable `@Entry` /
//!   `@Component*` / `@CustomDialog` / `@Reusable* struct` and `build() { ... }`
//!   ArkTS syntax via [`ArkUiDecompileExtension`].
//! - **Static ArkTS 1.2 (`Dialect::StaticArkTS`)**: Recognizes `ets2panda`
//!   `CustomComponent` / `CustomComponentV2` / `CustomDialogController`
//!   hierarchies and `Larkui/annotations/*` class/field/method annotations,
//!   suppresses compiler-synthesized `__Options_*` parameter carriers and
//!   `$`-prefixed backing fields/accessors, and reconstructs typed `@State` /
//!   `@Prop` / `@Link` / `@Provide` / `@Consume` / `@Local` / `@Param` /
//!   `@Trace` properties and trailing-lambda `build()` trees.
//! - **Multi-File `.ets` Splitting & Overlay Synergy**: [`OHOS_SPLIT_POLICY`]
//!   peels `@bundle:`, `@package:`, and `@normalized:` OHMUrl specifiers into
//!   navigable POSIX relative imports, composing seamlessly with zero-mutation
//!   [`crate::NameCache::to_symbol_overlay`] via `EmitOptions::symbol_overlay`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use erek_decompile::sugar::{
    ClassDecoratorPlan, DecompileExtension, EmitOptions, Emitter, Expr, Leaf, Lit, ObjEntry,
    PreparedFunc, SNode, SplitPathPolicy, Stmt, TopLevelSugarEmit, extract_ts_decorators, sanitize,
    strip_known_ext,
};
use erek_ir::id::FuncId;
use erek_ir::module::FunctionKind;

use crate::ohmurl::OhmUrl;

mod fields;
mod static_arkui;
mod struct_emit;
mod ui_emit;
mod ui_node;
mod ui_tree;

use self::fields::{
    clean_component_name, collect_const_bindings, resolve_expr, string_lit, walk_leaves,
};
use self::struct_emit::{
    ArkUiClassKind, ExtraClassMember, KNOWN_VOID_ARKUI_CLASS_DECORATORS, classify_arkui_class,
    classify_arkui_top_level_func, emit_arkui_class_or_struct, extract_accessors_from_descriptor,
    extract_entry_registration, extract_leaf_class_def, is_class_alias_store,
    is_finalize_construction_polyfill, is_finalize_construction_polyfill_expr,
    is_object_define_property_call, is_prototype_touch, is_pure_arkui_main_setup,
    lookup_merged_class_decorators, parse_extend_func_name, precompute_arkui_components,
    supplement_arkui_decorators, try_emit_arkui_top_level_func,
};

fn ohos_extra_record_keys(record_name: &str, out: &mut Vec<String>) {
    if let Some(u) = OhmUrl::parse(record_name)
        && !u.bundle_name.is_empty()
    {
        out.push(format!("{}/{}", u.bundle_name, u.import_path));
    }
}

fn ohos_internal_bundle_lookup_keys(raw: &str) -> Option<Vec<String>> {
    let parsed_ohm = OhmUrl::parse(raw)?;
    if !parsed_ohm.is_internal_bundle_url() {
        return None;
    }

    let peeled = parsed_ohm.import_path;
    let mut lookup_candidates = vec![
        peeled.to_string(),
        peeled.replace('@', "/"),
        strip_known_ext(peeled).to_string(),
    ];
    if !parsed_ohm.bundle_name.is_empty() {
        let with_bundle = format!("{}/{}", parsed_ohm.bundle_name, peeled);
        lookup_candidates.push(strip_known_ext(&with_bundle).to_string());
        lookup_candidates.push(with_bundle);
    }
    if !parsed_ohm.module_name.is_empty() && !peeled.starts_with(parsed_ohm.module_name) {
        let with_mod = format!("{}/{}", parsed_ohm.module_name, peeled);
        lookup_candidates.push(strip_known_ext(&with_mod).to_string());
        lookup_candidates.push(with_mod);
    }
    Some(lookup_candidates)
}

/// OpenHarmony / HarmonyOS NEXT [`SplitPathPolicy`] for `erek-decompile`
/// `--split-modules` directory-tree emission.
pub const OHOS_SPLIT_POLICY: SplitPathPolicy = SplitPathPolicy {
    strip_descriptor: OhmUrl::strip_descriptor,
    is_external_sdk: OhmUrl::is_sdk_specifier,
    peel_logical_path: OhmUrl::peel_ohmurl_path,
    extra_record_keys: ohos_extra_record_keys,
    internal_bundle_lookup_keys: ohos_internal_bundle_lookup_keys,
};

/// Pluggable ArkTS / ArkUI `@Entry` / `@Component` / `@ComponentV2 struct`,
/// `@Observed* class`, `@Extend`, `@Builder` & `build()` syntax-sugar
/// [`DecompileExtension`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ArkUiDecompileExtension;

impl DecompileExtension for ArkUiDecompileExtension {
    fn default_split_ext(&self) -> Option<&'static str> {
        Some("ets")
    }

    fn suppress_split_preamble(&self) -> bool {
        true
    }

    fn retain_inline_prepared(&self) -> bool {
        true
    }

    fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
        arkui_main_struct_names(pre)
    }

    fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
        precompute_arkui_components(em, func);
    }

    fn try_emit_module_init(&self, em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
        if em
            .module()
            .func(func)
            .is_none_or(|fd| em.module().func_dialect(fd) != erek_ir::Dialect::DynamicEcma)
        {
            return false;
        }
        try_emit_arkui_main(em, func, out)
    }

    fn try_emit_top_level_func(
        &self,
        em: &mut Emitter<'_>,
        func: FuncId,
        out: &mut String,
    ) -> Option<TopLevelSugarEmit> {
        if em
            .module()
            .func(func)
            .is_some_and(|fd| em.module().func_dialect(fd) != erek_ir::Dialect::DynamicEcma)
        {
            return None;
        }
        try_emit_arkui_top_level_func(em, func, None, true, out)
    }

    fn suppress_static_class(&self, module: &erek_ir::Module, class_id: erek_ir::ClassId) -> bool {
        static_arkui::suppress_static_arkui_class(module, class_id)
    }

    fn try_emit_static_class(
        &self,
        em: &mut Emitter<'_>,
        class_id: erek_ir::ClassId,
        out: &mut String,
    ) -> bool {
        static_arkui::try_emit_static_arkui_class(em, class_id, out)
    }
}

/// Return a shared [`Arc<dyn DecompileExtension>`] instance for [`ArkUiDecompileExtension`].
#[must_use]
pub fn arkui_extension() -> Arc<dyn DecompileExtension> {
    static EXT: OnceLock<Arc<dyn DecompileExtension>> = OnceLock::new();
    Arc::clone(EXT.get_or_init(|| Arc::new(ArkUiDecompileExtension)))
}

/// Build [`EmitOptions`] preconfigured with [`arkui_extension`],
/// [`OHOS_SPLIT_POLICY`], and `suppress_elided_comments: true`.
#[must_use]
pub fn arkui_emit_options() -> EmitOptions {
    EmitOptions {
        suppress_elided_comments: true,
        extension: Some(arkui_extension()),
        split_policy: Some(OHOS_SPLIT_POLICY),
        ..EmitOptions::default()
    }
}

#[derive(Default)]
struct MainArkUiPlan {
    has_arkui_construct: bool,
    dec_plan: ClassDecoratorPlan,
    arkui_classes: BTreeMap<String, ArkUiClassKind>,
    class_clean_names: BTreeMap<String, String>,
    class_aliases: BTreeMap<String, String>,
    consumed_alias_temps: BTreeSet<String>,
    arkui_closure_funcs: BTreeMap<String, (FuncId, String)>,
    struct_names: BTreeSet<String>,
    proto_to_class: BTreeMap<String, String>,
    extra_members: BTreeMap<String, Vec<ExtraClassMember>>,
    dead_temps: BTreeSet<String>,
    consumed_desc_objs: BTreeSet<String>,
    live_idents: BTreeSet<String>,
    polyfill_phis: BTreeSet<String>,
    entry_targets: BTreeSet<String>,
}

impl MainArkUiPlan {
    fn resolve_class_key(&self, raw: &str) -> Option<String> {
        if self.arkui_classes.contains_key(raw) {
            return Some(raw.to_string());
        }
        let san = sanitize(raw);
        if self.arkui_classes.contains_key(&san) {
            return Some(san);
        }
        if let Some(root) = self
            .class_aliases
            .get(raw)
            .or_else(|| self.class_aliases.get(&san))
            && self.arkui_classes.contains_key(root)
        {
            return Some(root.clone());
        }
        None
    }

    fn resolve_proto_target_class(&self, e: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
        if let Some(pvar) = raw_ident_of(e)
            && let Some(cls) = self
                .proto_to_class
                .get(&pvar)
                .or_else(|| self.proto_to_class.get(&sanitize(&pvar)))
        {
            return Some(cls.clone());
        }
        if let Expr::PropName { object, name, .. } = resolve_expr(e, env)
            && name == "prototype"
            && let Some(oid) = raw_ident_of(object)
        {
            return self.resolve_class_key(&oid);
        }
        None
    }

    fn is_entry_for(&self, bname: &str, cname: &str) -> bool {
        if self.entry_targets.contains("*") {
            return true;
        }
        let clean_b = clean_component_name(bname);
        let clean_c = clean_component_name(cname);
        for t in &self.entry_targets {
            if t == bname || t == cname {
                return true;
            }
            let ct = clean_component_name(t);
            if (!clean_b.is_empty() && ct == clean_b) || (!clean_c.is_empty() && ct == clean_c) {
                return true;
            }
            if let Some(root) = self.resolve_class_key(t)
                && (root == bname || root == cname)
            {
                return true;
            }
        }
        false
    }
}

/// Return the top-level ArkUI `struct` / `@Observed* class` / `@Extend` /
/// `@Builder` names that [`try_emit_arkui_main`] will emit for `pre`, so
/// module-level `let <Name>;` predeclarations can be suppressed.
fn arkui_main_struct_names(pre: &PreparedFunc) -> BTreeSet<String> {
    let (_body, _env, plan) = prepare_main_arkui_plan(None, pre.body());
    if plan.has_arkui_construct {
        plan.struct_names
    } else {
        BTreeSet::new()
    }
}

fn module_has_sibling_arkui_top_func(em: &mut Emitter<'_>, main_func: FuncId) -> bool {
    let Some(main_cid) = em.module().func(main_func).map(|fd| fd.class_id) else {
        return false;
    };
    let siblings: Vec<FuncId> = em.class_funcs(main_cid).into_owned();
    for fid in siblings {
        if fid == main_func {
            continue;
        }
        if classify_arkui_top_level_func(em, fid, None).is_some() {
            return true;
        }
    }
    false
}

/// Attempt to emit `func_main_0` at module top-level under `--arkui` by
/// unwrapping `ets_loader`'s `finalizeConstruction` polyfill, ArkTS top-level
/// `try { ... } catch` wrappers, prototype decorator/overflow plumbing, and
/// `registerNamedRoute` / `loadDocument` registration calls.
fn try_emit_arkui_main(em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
    if em.module().func(func).is_none() {
        return false;
    }
    let raw_body = em.peek_prepared(func, true).body().to_vec();
    let (stripped_body, env, plan) = prepare_main_arkui_plan(Some(em), &raw_body);
    if !plan.has_arkui_construct && !module_has_sibling_arkui_top_func(em, func) {
        return false;
    }

    let (rf, _consumed_orig) = em.func_nodes(func, true);
    em.stats_mut().functions += 1;
    em.set_current_fn_has_fallback(false);
    em.set_current_kind(rf.kind);

    emit_arkui_main_nodes(em, &stripped_body, 0, &env, &plan, out);

    if em.current_fn_has_fallback() {
        em.stats_mut().functions_with_fallbacks += 1;
    }
    true
}

fn prepare_main_arkui_plan(
    mut em: Option<&mut Emitter<'_>>,
    raw_body: &[SNode],
) -> (Vec<SNode>, BTreeMap<String, Expr>, MainArkUiPlan) {
    let mut body = raw_body.to_vec();
    let mut dec_plan = extract_ts_decorators(&body, KNOWN_VOID_ARKUI_CLASS_DECORATORS);
    dec_plan.strip_consumed(&mut body);
    let pre_env = collect_const_bindings(&body);

    let mut plan = MainArkUiPlan::default();
    supplement_arkui_decorators(
        &mut body,
        &pre_env,
        &mut dec_plan,
        &mut plan.class_aliases,
        &mut plan.consumed_alias_temps,
    );
    plan.dec_plan = dec_plan;
    let env = collect_const_bindings(&body);

    scan_main_body(&body, &env, &mut em, &mut plan);
    (body, env, plan)
}

fn extract_leaf_closure_def(leaf: &Leaf) -> Option<(&str, FuncId)> {
    match leaf {
        Leaf::Decl {
            name,
            value: Some(Expr::Closure { body, .. }),
            ..
        }
        | Leaf::Raw(
            Stmt::Declare {
                name,
                value: Expr::Closure { body, .. },
                ..
            }
            | Stmt::LexStore {
                name,
                value: Expr::Closure { body, .. },
                ..
            }
            | Stmt::ModuleStore {
                name,
                value: Expr::Closure { body, .. },
                ..
            }
            | Stmt::GlobalStore {
                name,
                value: Expr::Closure { body, .. },
                ..
            },
        ) => Some((name.as_str(), *body)),
        Leaf::Assign {
            target,
            value: Expr::Closure { body, .. },
        } => Some((target.as_str(), *body)),
        _ => None,
    }
}

fn scan_main_body(
    nodes: &[SNode],
    env: &BTreeMap<String, Expr>,
    em: &mut Option<&mut Emitter<'_>>,
    plan: &mut MainArkUiPlan,
) {
    // Pass 1: discover ArkUI View / Observed classes, top-level `@Extend` / `@Builder`
    // closures, polyfill phis, and entry registrations across top-level AND `Try` / `Block`.
    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = nstack.pop() {
        for n in seq {
            match n {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } if is_finalize_construction_polyfill(cond, then, otherwise, env) => {
                    collect_phi_targets(then, &mut plan.polyfill_phis);
                    collect_phi_targets(otherwise, &mut plan.polyfill_phis);
                }
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Some((
                            bname,
                            Expr::Class {
                                ctor,
                                name: cname,
                                heritage,
                                members,
                                ..
                            },
                        )) = extract_leaf_class_def(l)
                        {
                            let merged_decs =
                                lookup_merged_class_decorators(&plan.dec_plan, bname, cname);
                            let ctor_body_opt = em.as_deref_mut().and_then(|em_ref| {
                                em_ref
                                    .module()
                                    .func(*ctor)
                                    .is_some()
                                    .then(|| em_ref.peek_prepared(*ctor, false).body().to_vec())
                            });
                            if let Some(ckind) = classify_arkui_class(
                                heritage.as_deref(),
                                members,
                                merged_decs.as_ref(),
                                env,
                                ctor_body_opt.as_deref(),
                            ) {
                                plan.has_arkui_construct = true;
                                let display_raw = if !cname.is_empty() && cname != "_" {
                                    cname.as_str()
                                } else {
                                    bname
                                };
                                let clean = clean_component_name(display_raw);
                                plan.arkui_classes.insert(bname.to_string(), ckind);
                                plan.arkui_classes.insert(sanitize(bname), ckind);
                                plan.class_clean_names
                                    .insert(bname.to_string(), clean.clone());
                                plan.class_clean_names
                                    .insert(sanitize(bname), clean.clone());
                                if !cname.is_empty() && cname != "_" {
                                    plan.arkui_classes.insert(cname.clone(), ckind);
                                    plan.arkui_classes.insert(sanitize(cname), ckind);
                                    plan.class_clean_names.insert(cname.clone(), clean.clone());
                                    plan.class_clean_names
                                        .insert(sanitize(cname), clean.clone());
                                }
                                plan.struct_names.insert(clean);
                                plan.struct_names.insert(sanitize(bname));
                            }
                            continue;
                        }

                        if let Some((bname, fn_id)) = extract_leaf_closure_def(l) {
                            let classified = if let Some(em_ref) = em.as_deref_mut() {
                                classify_arkui_top_level_func(em_ref, fn_id, Some(bname))
                            } else {
                                parse_extend_func_name(bname).map(|(_, fn_n)| sanitize(fn_n))
                            };
                            if let Some(emitted_fn) = classified {
                                plan.has_arkui_construct = true;
                                plan.struct_names.insert(emitted_fn.clone());
                                plan.struct_names.insert(sanitize(bname));
                                plan.arkui_closure_funcs
                                    .insert(bname.to_string(), (fn_id, emitted_fn.clone()));
                                plan.arkui_closure_funcs
                                    .insert(sanitize(bname), (fn_id, emitted_fn));
                                continue;
                            }
                        }

                        // Check entry registrations across expression/declaration leaves.
                        let expr_opt = match l {
                            Leaf::Decl { value: Some(v), .. }
                            | Leaf::Assign { value: v, .. }
                            | Leaf::Raw(
                                Stmt::Declare { value: v, .. }
                                | Stmt::LexStore { value: v, .. }
                                | Stmt::Expr(v),
                            ) => Some(v),
                            _ => None,
                        };
                        if let Some(e) = expr_opt
                            && let Some(t) = extract_entry_registration(e, env, em.as_deref_mut())
                        {
                            plan.entry_targets.insert(t);
                            collect_expr_raw_idents(e, &mut plan.dead_temps);
                            if let Expr::Call { args, .. } = e {
                                for a in args {
                                    collect_expr_raw_idents(
                                        resolve_expr(a, env),
                                        &mut plan.dead_temps,
                                    );
                                }
                            }
                        }
                    }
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
                    for c in catches.iter().rev() {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                _ => {}
            }
        }
    }

    // Pass 2: collect prototype aliases, object property stores (for `Object.defineProperty`
    // descriptors), prototype-overflow methods, `DefineGetterSetter`, and `Object.defineProperty`.
    let mut obj_prop_stores: BTreeMap<String, Vec<(String, Expr)>> = BTreeMap::new();
    walk_leaves(nodes, &mut |leaf| {
        let decl_opt = match leaf {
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
        if let Some((pname, Expr::PropName { object, name, .. })) = decl_opt
            && name == "prototype"
            && let Some(oid) = raw_ident_of(object)
            && let Some(cls_key) = plan.resolve_class_key(&oid)
        {
            plan.proto_to_class
                .insert(pname.to_string(), cls_key.clone());
            plan.proto_to_class.insert(sanitize(pname), cls_key);
        }
        if let Leaf::Raw(Stmt::StoreProp {
            object,
            name,
            value,
            ..
        }) = leaf
            && let Some(ovar) = raw_ident_of(object)
        {
            obj_prop_stores
                .entry(ovar)
                .or_default()
                .push((name.clone(), value.clone()));
        }
    });

    walk_leaves(nodes, &mut |leaf| match leaf {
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
            if let Some(cls_var) = plan.resolve_proto_target_class(object, env)
                && let Expr::Closure { body: mfid, .. } = resolve_expr(func, env)
                && !name.starts_with("#~@")
            {
                let list = plan.extra_members.entry(cls_var).or_default();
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
            if let Some(cls_var) = plan.resolve_proto_target_class(obj, env) {
                for operand in [key.as_ref(), getter.as_ref(), setter.as_ref()] {
                    if let Some(id) = raw_ident_of(operand) {
                        plan.dead_temps.insert(id);
                    }
                }
                if let Some(pname) = string_lit(Some(key), env) {
                    let list = plan.extra_members.entry(cls_var).or_default();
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
        }
        Leaf::Raw(Stmt::Expr(call))
        | Leaf::Raw(Stmt::Declare { value: call, .. })
        | Leaf::Decl {
            value: Some(call), ..
        } => {
            if let Some((target, key_e, desc_e)) = is_object_define_property_call(call, env)
                && let Some(cls_var) = plan.resolve_proto_target_class(target, env)
                && let Some(pname) = string_lit(Some(key_e), env)
            {
                let mut extracted = Vec::new();
                if extract_accessors_from_descriptor(
                    &pname,
                    desc_e,
                    &obj_prop_stores,
                    env,
                    &mut extracted,
                ) {
                    let list = plan.extra_members.entry(cls_var).or_default();
                    for item in extracted {
                        if !list.iter().any(|m| m.func == item.func) {
                            list.push(item);
                        }
                    }
                    if let Some(dvar) = raw_ident_of(desc_e) {
                        if let Some(stores) = obj_prop_stores.get(&dvar) {
                            for (_, sv) in stores {
                                collect_expr_raw_idents(sv, &mut plan.dead_temps);
                            }
                        }
                        plan.consumed_desc_objs.insert(dvar.clone());
                        plan.dead_temps.insert(dvar);
                    }
                    collect_expr_raw_idents(resolve_expr(desc_e, env), &mut plan.dead_temps);
                    if let Some(kvar) = raw_ident_of(key_e) {
                        plan.dead_temps.insert(kvar);
                    }
                }
            }
        }
        _ => {}
    });

    // Pass 3: collect identifier/temp references across all SURVIVING statements
    // and control-flow headers so live `const t = undefined;` or pure-setup
    // declarations are never stripped while still referenced.
    collect_surviving_main_uses(nodes, env, plan);
}

pub(super) fn is_pure_rethrow_catch_body(
    catch_body: &[SNode],
    catch_binding: Option<&str>,
) -> bool {
    let Some(cb) = catch_binding else {
        return false;
    };
    let cb_san = sanitize(cb);
    if cb.is_empty() && cb_san.is_empty() {
        return false;
    }
    let mut aliases: BTreeSet<String> = BTreeSet::from([cb.to_string(), cb_san.clone()]);
    let mut saw_rethrow = false;
    let mut stack: Vec<std::slice::Iter<'_, SNode>> = vec![catch_body.iter()];
    while let Some(iter) = stack.last_mut() {
        let Some(n) = iter.next() else {
            stack.pop();
            continue;
        };
        match n {
            SNode::Block(inner) => {
                stack.push(inner.iter());
            }
            SNode::Stmts(leaves) => {
                for l in leaves {
                    if saw_rethrow {
                        if matches!(l, Leaf::Raw(Stmt::Elided { .. })) {
                            continue;
                        }
                        return false;
                    }
                    match l {
                        Leaf::Raw(Stmt::CatchBind { name }) => {
                            if name != cb && sanitize(name) != cb_san {
                                return false;
                            }
                        }
                        Leaf::Raw(Stmt::Elided { .. }) => {}
                        Leaf::Decl {
                            name,
                            value: Some(init),
                            ..
                        }
                        | Leaf::Raw(Stmt::Declare {
                            name, value: init, ..
                        }) => {
                            let is_cb_copy = raw_ident_of(init).is_some_and(|id| {
                                aliases.contains(&id) || aliases.contains(&sanitize(&id))
                            });
                            if is_cb_copy {
                                aliases.insert(name.clone());
                                aliases.insert(sanitize(name));
                            } else if matches!(init, Expr::Lit(_))
                                && name != cb
                                && sanitize(name) != cb_san
                            {
                                aliases.remove(name);
                                aliases.remove(&sanitize(name));
                            } else {
                                return false;
                            }
                        }
                        Leaf::Decl {
                            name, value: None, ..
                        } if name != cb && sanitize(name) != cb_san => {
                            aliases.remove(name);
                            aliases.remove(&sanitize(name));
                        }
                        Leaf::Raw(Stmt::Throw(v))
                            if raw_ident_of(v).is_some_and(|id| {
                                aliases.contains(&id) || aliases.contains(&sanitize(&id))
                            }) =>
                        {
                            saw_rethrow = true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    saw_rethrow
}

fn try_body_has_arkui_init_activity(
    body: &[SNode],
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
) -> bool {
    let mut hit = false;
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if is_finalize_construction_polyfill(cond, then, otherwise, env) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Some((bname, Expr::Class { name: cname, .. })) =
                            extract_leaf_class_def(l)
                            && (plan.arkui_classes.contains_key(bname)
                                || plan.arkui_classes.contains_key(cname))
                        {
                            hit = true;
                            break;
                        }
                        if let Some((bname, _)) = extract_leaf_closure_def(l)
                            && plan.arkui_closure_funcs.contains_key(bname)
                        {
                            hit = true;
                            break;
                        }
                        let expr_opt = match l {
                            Leaf::Decl { value: Some(v), .. }
                            | Leaf::Assign { value: v, .. }
                            | Leaf::Raw(
                                Stmt::Declare { value: v, .. }
                                | Stmt::LexStore { value: v, .. }
                                | Stmt::Expr(v),
                            ) => Some(v),
                            _ => None,
                        };
                        if let Some(e) = expr_opt
                            && (extract_entry_registration(e, env, None).is_some()
                                || is_finalize_construction_polyfill_expr(e, env))
                        {
                            hit = true;
                            break;
                        }
                    }
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try { body: b, .. } => stack.push(b),
                _ => {}
            }
        }
        if hit {
            return true;
        }
    }
    false
}

fn is_unwrappable_arkts_init_try(
    body: &[SNode],
    catches: &[erek_decompile::sugar::CatchClause],
    finally: Option<&Vec<SNode>>,
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
) -> bool {
    if finally.is_some() || catches.is_empty() {
        return false;
    }
    if !catches
        .iter()
        .all(|c| is_pure_rethrow_catch_body(&c.body, c.binding.as_deref()))
    {
        return false;
    }
    try_body_has_arkui_init_activity(body, env, plan)
}

fn is_empty_desc_obj_init(e: &Expr) -> bool {
    match e {
        Expr::ObjectLit { entries } => entries.is_empty(),
        Expr::ObjectBuild { entries } => entries.iter().all(|ent| {
            matches!(
                ent,
                ObjEntry::KeyValue(Lit::String(k), _) | ObjEntry::Method(k, _)
                    if matches!(k.as_str(), "get" | "set" | "value" | "enumerable" | "configurable")
            )
        }),
        _ => false,
    }
}

fn collect_expr_raw_idents(root: &Expr, out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Ident(s) | Expr::Temp { name: s, .. } => {
                out.insert(s.clone());
            }
            _ => {}
        }
        stack.extend(erek_decompile::sugar::expr_children(cur));
    }
}

fn is_candidate_dead_setup_decl<'a>(
    leaf: &'a Leaf,
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
) -> Option<(&'a str, &'a Expr)> {
    let (name, value) = match leaf {
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => (name.as_str(), value),
        Leaf::Raw(Stmt::Declare { name, value, .. }) => (name.as_str(), value),
        _ => return None,
    };
    if plan.proto_to_class.contains_key(name)
        || plan.dead_temps.contains(name)
        || plan.consumed_alias_temps.contains(name)
        || (plan.consumed_desc_objs.contains(name) && is_empty_desc_obj_init(value))
        || is_pure_arkui_main_setup(value, env)
    {
        Some((name, value))
    } else {
        None
    }
}

fn leaf_is_handled_at_arkui_scope(
    leaf: &Leaf,
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
) -> bool {
    if let Some((bname, Expr::Class { name: cname, .. })) = extract_leaf_class_def(leaf)
        && (plan.arkui_classes.contains_key(bname) || plan.arkui_classes.contains_key(cname))
    {
        return true;
    }
    if let Some((bname, _)) = extract_leaf_closure_def(leaf)
        && plan.arkui_closure_funcs.contains_key(bname)
    {
        return true;
    }
    match leaf {
        Leaf::Decl {
            name, value: None, ..
        } if plan.arkui_classes.contains_key(name)
            || plan.struct_names.contains(&clean_component_name(name))
            || plan.consumed_alias_temps.contains(name) =>
        {
            true
        }
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } if plan.consumed_alias_temps.contains(name)
            || is_class_alias_store(value, env, &plan.arkui_classes, &plan.class_aliases) =>
        {
            true
        }
        Leaf::Assign { target, value }
            if plan.consumed_alias_temps.contains(target)
                || is_class_alias_store(value, env, &plan.arkui_classes, &plan.class_aliases) =>
        {
            true
        }
        Leaf::Raw(s) => match s {
            Stmt::PhiDecl { name, .. } if plan.polyfill_phis.contains(name) => true,
            Stmt::DefineMethod { object, func, .. }
            | Stmt::StoreProp {
                object,
                value: func,
                ..
            } if plan.resolve_proto_target_class(object, env).is_some()
                && matches!(resolve_expr(func, env), Expr::Closure { .. }) =>
            {
                true
            }
            Stmt::StoreProp { object, .. }
                if raw_ident_of(object).is_some_and(|o| plan.consumed_desc_objs.contains(&o)) =>
            {
                true
            }
            Stmt::StoreDyn {
                object, key, value, ..
            } if plan.resolve_proto_target_class(object, env).is_some()
                && string_lit(Some(key), env).is_some_and(|k| k.starts_with("#~@"))
                && matches!(resolve_expr(value, env), Expr::Closure { .. }) =>
            {
                true
            }
            Stmt::Expr(Expr::DefineGetterSetter { obj, .. })
                if plan.resolve_proto_target_class(obj, env).is_some() =>
            {
                true
            }
            Stmt::Expr(call) | Stmt::Declare { value: call, .. }
                if is_object_define_property_call(call, env).is_some_and(|(t, k, _)| {
                    plan.resolve_proto_target_class(t, env).is_some()
                        && string_lit(Some(k), env).is_some()
                }) =>
            {
                true
            }
            Stmt::ModuleStore { value, .. }
                if raw_ident_of(value).is_some_and(|v| {
                    plan.resolve_class_key(&v).is_some()
                        || plan.arkui_closure_funcs.contains_key(&v)
                }) =>
            {
                true
            }
            Stmt::LexStore { name, value, .. } | Stmt::GlobalStore { name, value, .. }
                if plan.consumed_alias_temps.contains(name)
                    || is_class_alias_store(
                        value,
                        env,
                        &plan.arkui_classes,
                        &plan.class_aliases,
                    ) =>
            {
                true
            }
            Stmt::Expr(e)
                if is_prototype_touch(e)
                    || is_finalize_construction_polyfill_expr(e, env)
                    || extract_entry_registration(e, env, None).is_some() =>
            {
                true
            }
            Stmt::Return(None) | Stmt::Elided { .. } => true,
            _ => false,
        },
        Leaf::Decl {
            value: Some(call), ..
        } if is_object_define_property_call(call, env).is_some_and(|(t, k, _)| {
            plan.resolve_proto_target_class(t, env).is_some() && string_lit(Some(k), env).is_some()
        }) =>
        {
            true
        }
        _ => false,
    }
}

fn collect_surviving_main_uses(
    nodes: &[SNode],
    env: &BTreeMap<String, Expr>,
    plan: &mut MainArkUiPlan,
) {
    let mut candidate_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut nstack: Vec<(&[SNode], bool)> = vec![(nodes, true)];
    while let Some((slice, in_arkui_scope)) = nstack.pop() {
        for n in slice {
            match n {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if in_arkui_scope
                        && is_finalize_construction_polyfill(cond, then, otherwise, env)
                    {
                        continue;
                    }
                    collect_expr_raw_idents(cond, &mut plan.live_idents);
                    nstack.push((otherwise, false));
                    nstack.push((then, false));
                }
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if in_arkui_scope {
                            if leaf_is_handled_at_arkui_scope(l, env, plan) {
                                continue;
                            }
                            if let Some((name, value)) = is_candidate_dead_setup_decl(l, env, plan)
                            {
                                let mut deps = BTreeSet::new();
                                collect_expr_raw_idents(value, &mut deps);
                                candidate_deps.insert(name.to_string(), deps);
                                continue;
                            }
                        }
                        for e in erek_decompile::sugar::leaf_exprs(l) {
                            collect_expr_raw_idents(e, &mut plan.live_idents);
                        }
                    }
                }
                SNode::Block(body) | SNode::Labeled { body, .. } => {
                    nstack.push((body, in_arkui_scope));
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr_raw_idents(c, &mut plan.live_idents);
                    }
                    nstack.push((body, false));
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr_raw_idents(cond, &mut plan.live_idents);
                    nstack.push((body, false));
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr_raw_idents(iter, &mut plan.live_idents);
                    nstack.push((body, false));
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr_raw_idents(obj, &mut plan.live_idents);
                    nstack.push((body, false));
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if in_arkui_scope
                        && is_unwrappable_arkts_init_try(body, catches, finally.as_ref(), env, plan)
                    {
                        nstack.push((body, true));
                        continue;
                    }
                    let has_inner_arkui = try_body_has_arkui_init_activity(body, env, plan);
                    if let Some(fin) = finally {
                        nstack.push((fin, false));
                    }
                    for c in catches.iter().rev() {
                        nstack.push((&c.body, false));
                    }
                    nstack.push((body, has_inner_arkui));
                }
                SNode::Switch { disc, cases } => {
                    collect_expr_raw_idents(disc, &mut plan.live_idents);
                    for c in cases.iter().rev() {
                        for t in &c.tests {
                            collect_expr_raw_idents(t, &mut plan.live_idents);
                        }
                        nstack.push((&c.body, false));
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }

    // Transitively mark pure-setup candidates referenced by live statements.
    let mut work: Vec<String> = plan.live_idents.iter().cloned().collect();
    while let Some(live) = work.pop() {
        if let Some(deps) = candidate_deps.get(&live) {
            for dep in deps {
                if plan.live_idents.insert(dep.clone()) {
                    work.push(dep.clone());
                }
            }
        }
    }
}

fn collect_phi_targets(nodes: &[SNode], out: &mut BTreeSet<String>) {
    for n in nodes {
        if let SNode::Stmts(leaves) = n {
            for l in leaves {
                if let Leaf::Raw(Stmt::PhiAssign { target, .. }) = l {
                    out.insert(target.clone());
                }
            }
        }
    }
}

pub(super) fn raw_ident_of(e: &Expr) -> Option<String> {
    match e {
        Expr::Ident(s) | Expr::Temp { name: s, .. } => Some(s.clone()),
        _ => None,
    }
}

fn emit_arkui_main_nodes(
    em: &mut Emitter<'_>,
    root_nodes: &[SNode],
    root_indent: usize,
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
    out: &mut String,
) {
    enum Task<'a> {
        Nodes {
            slice: &'a [SNode],
            indent: usize,
            in_unwrapped_init_try: bool,
        },
        EmitNodesVerbatim {
            slice: &'a [SNode],
            indent: usize,
        },
        Raw(String),
    }

    let mut tasks = vec![Task::Nodes {
        slice: root_nodes,
        indent: root_indent,
        in_unwrapped_init_try: false,
    }];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Raw(s) => out.push_str(&s),
            Task::EmitNodesVerbatim { slice, indent } => {
                em.emit_nodes(slice, indent, out);
            }
            Task::Nodes {
                slice,
                indent,
                in_unwrapped_init_try,
            } => {
                let Some((n, rest)) = slice.split_first() else {
                    continue;
                };
                if !rest.is_empty() {
                    tasks.push(Task::Nodes {
                        slice: rest,
                        indent,
                        in_unwrapped_init_try,
                    });
                }
                let pad = "  ".repeat(indent);
                match n {
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } if is_finalize_construction_polyfill(cond, then, otherwise, env) => {}
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            emit_arkui_main_leaf(em, l, &pad, indent, env, plan, out);
                        }
                    }
                    SNode::Block(body) if try_body_has_arkui_init_activity(body, env, plan) => {
                        tasks.push(Task::Nodes {
                            slice: body,
                            indent,
                            in_unwrapped_init_try: false,
                        });
                    }
                    SNode::Labeled { label, body }
                        if try_body_has_arkui_init_activity(body, env, plan) =>
                    {
                        out.push_str(&format!("{pad}{label}: {{\n"));
                        tasks.push(Task::Raw(format!("{pad}}}\n")));
                        tasks.push(Task::Nodes {
                            slice: body,
                            indent: indent + 1,
                            in_unwrapped_init_try: false,
                        });
                    }
                    SNode::Try {
                        body,
                        catches,
                        note,
                        finally,
                    } => {
                        if is_unwrappable_arkts_init_try(body, catches, finally.as_ref(), env, plan)
                        {
                            tasks.push(Task::Nodes {
                                slice: body,
                                indent,
                                in_unwrapped_init_try: true,
                            });
                        } else if try_body_has_arkui_init_activity(body, env, plan) {
                            if let Some(note) = note {
                                out.push_str(&format!("{pad}/* {note} */\n"));
                            }
                            out.push_str(&format!("{pad}try {{\n"));
                            tasks.push(Task::Raw(format!("{pad}}}\n")));
                            if let Some(fin) = finally {
                                tasks.push(Task::EmitNodesVerbatim {
                                    slice: fin,
                                    indent: indent + 1,
                                });
                                tasks.push(Task::Raw(format!("{pad}}} finally {{\n")));
                            }
                            match catches.split_first() {
                                Some((first_catch, rest_catches)) => {
                                    let binding = first_catch
                                        .binding
                                        .clone()
                                        .unwrap_or_else(|| "e".to_string());
                                    let catch_param = if em.hoisted().contains(&binding) {
                                        format!("{binding}$catch")
                                    } else {
                                        binding.clone()
                                    };
                                    for extra in rest_catches.iter().rev() {
                                        tasks.push(Task::EmitNodesVerbatim {
                                            slice: &extra.body,
                                            indent: indent + 1,
                                        });
                                        let mut hdr = format!(
                                            "{pad}  /* additional typed-catch handler (no JS surface) — body merged: */\n"
                                        );
                                        if let Some(b) = &extra.binding
                                            && *b != catch_param
                                        {
                                            if em.hoisted().contains(b) {
                                                hdr.push_str(&format!(
                                                    "{pad}  {b} = {catch_param}; /* merged typed-catch binding */\n"
                                                ));
                                            } else {
                                                hdr.push_str(&format!(
                                                    "{pad}  const {b} = {catch_param}; /* merged typed-catch binding */\n"
                                                ));
                                            }
                                        }
                                        tasks.push(Task::Raw(hdr));
                                    }
                                    tasks.push(Task::EmitNodesVerbatim {
                                        slice: &first_catch.body,
                                        indent: indent + 1,
                                    });
                                    if em.hoisted().contains(&binding) {
                                        tasks.push(Task::Raw(format!(
                                            "{pad}}} catch ({catch_param}) {{\n{pad}  {binding} = {catch_param};\n"
                                        )));
                                    } else {
                                        tasks.push(Task::Raw(format!(
                                            "{pad}}} catch ({binding}) {{\n"
                                        )));
                                    }
                                }
                                None => {
                                    if finally.is_none() {
                                        tasks.push(Task::Raw(format!(
                                            "{pad}}} catch (e) {{\n{pad}  /* handler body unavailable */\n"
                                        )));
                                    }
                                }
                            }
                            tasks.push(Task::Nodes {
                                slice: body,
                                indent: indent + 1,
                                in_unwrapped_init_try: false,
                            });
                        } else {
                            em.emit_node(n, indent, out);
                        }
                    }
                    SNode::Honest(note) => {
                        let belongs_to_unwrapped_init_try = note.starts_with("try region ")
                            && (in_unwrapped_init_try
                                || rest.first().is_some_and(|rn| {
                                    matches!(
                                        rn,
                                        SNode::Try {
                                            body,
                                            catches,
                                            finally,
                                            ..
                                        } if is_unwrappable_arkts_init_try(
                                            body,
                                            catches,
                                            finally.as_ref(),
                                            env,
                                            plan,
                                        )
                                    )
                                }));
                        if !belongs_to_unwrapped_init_try {
                            out.push_str(&format!("{pad}/* {note} */\n"));
                        }
                    }
                    _ => em.emit_node(n, indent, out),
                }
            }
        }
    }
}

fn emit_arkui_main_leaf(
    em: &mut Emitter<'_>,
    leaf: &Leaf,
    pad: &str,
    indent: usize,
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
    out: &mut String,
) {
    // 1. ArkUI View `struct` or `@Observed* class` across all 6 leaf declaration/store forms!
    if let Some((
        bname,
        Expr::Class {
            ctor,
            name: cname,
            heritage,
            member_buffer,
            members,
            sendable: false,
        },
    )) = extract_leaf_class_def(leaf)
        && let Some(&class_kind) = plan
            .arkui_classes
            .get(bname)
            .or_else(|| plan.arkui_classes.get(cname))
    {
        let is_entry = plan.is_entry_for(bname, cname);
        let mut extra = plan.extra_members.get(bname).cloned().unwrap_or_default();
        if cname != bname
            && let Some(more) = plan.extra_members.get(cname)
        {
            for m in more {
                if !extra.iter().any(|x| x.func == m.func) {
                    extra.push(m.clone());
                }
            }
        }
        let cls_decs = lookup_merged_class_decorators(&plan.dec_plan, bname, cname);
        let display_raw = if !cname.is_empty() && cname != "_" {
            cname.as_str()
        } else {
            bname
        };
        let _ = emit_arkui_class_or_struct(
            em,
            pad,
            indent,
            display_raw,
            *ctor,
            heritage.as_deref(),
            *member_buffer,
            members,
            &extra,
            class_kind,
            cls_decs.as_ref(),
            env,
            is_entry,
            out,
        );
        if let Leaf::Raw(Stmt::ModuleStore {
            name: slot_name, ..
        }) = leaf
        {
            let sname = clean_component_name(display_raw);
            if slot_name != &sname {
                out.push_str(&format!("{pad}{slot_name} = {sname};\n"));
            }
        }
        return;
    }

    // 2. `func_main_0`-bound `@Extend`, `@Styles`, or standalone `@Builder` closures!
    if let Some((bname, fn_id)) = extract_leaf_closure_def(leaf)
        && plan.arkui_closure_funcs.contains_key(bname)
        && let Some(TopLevelSugarEmit {
            emitted_name: emitted_fn,
            ..
        }) = try_emit_arkui_top_level_func(em, fn_id, Some(bname), false, out)
    {
        if let Leaf::Raw(Stmt::ModuleStore {
            name: slot_name, ..
        }) = leaf
            && slot_name != &emitted_fn
        {
            out.push_str(&format!("{pad}{slot_name} = {emitted_fn};\n"));
        }
        return;
    }

    // 3. Dead setup / decorator / prototype / descriptor declarations.
    if let Some((name, _)) = is_candidate_dead_setup_decl(leaf, env, plan)
        && !plan.live_idents.contains(name)
    {
        return;
    }

    match leaf {
        Leaf::Decl {
            name, value: None, ..
        } if plan.arkui_classes.contains_key(name)
            || plan.struct_names.contains(&clean_component_name(name))
            || (!plan.live_idents.contains(name) && plan.consumed_alias_temps.contains(name)) => {}
        Leaf::Decl {
            name,
            value: Some(value),
            ..
        } if !plan.live_idents.contains(name)
            && (plan.consumed_alias_temps.contains(name)
                || is_class_alias_store(value, env, &plan.arkui_classes, &plan.class_aliases)) => {}
        Leaf::Assign { target, value }
            if (!plan.live_idents.contains(target)
                && plan.consumed_alias_temps.contains(target))
                || is_class_alias_store(value, env, &plan.arkui_classes, &plan.class_aliases) => {}
        Leaf::Decl {
            value: Some(call), ..
        } if is_object_define_property_call(call, env).is_some_and(|(t, k, _)| {
            plan.resolve_proto_target_class(t, env).is_some() && string_lit(Some(k), env).is_some()
        }) => {}
        Leaf::Raw(s) => match s {
            Stmt::PhiDecl { name, .. } if plan.polyfill_phis.contains(name) => {}
            Stmt::DefineMethod { object, func, .. }
            | Stmt::StoreProp {
                object,
                value: func,
                ..
            } if plan.resolve_proto_target_class(object, env).is_some()
                && matches!(resolve_expr(func, env), Expr::Closure { .. }) => {}
            Stmt::StoreProp { object, .. }
                if raw_ident_of(object).is_some_and(|o| {
                    !plan.live_idents.contains(&o) && plan.consumed_desc_objs.contains(&o)
                }) => {}
            Stmt::StoreDyn {
                object, key, value, ..
            } if plan.resolve_proto_target_class(object, env).is_some()
                && string_lit(Some(key), env).is_some_and(|k| k.starts_with("#~@"))
                && matches!(resolve_expr(value, env), Expr::Closure { .. }) => {}
            Stmt::Expr(Expr::DefineGetterSetter { obj, .. })
                if plan.resolve_proto_target_class(obj, env).is_some() => {}
            Stmt::Expr(call) | Stmt::Declare { value: call, .. }
                if is_object_define_property_call(call, env).is_some_and(|(t, k, _)| {
                    plan.resolve_proto_target_class(t, env).is_some()
                        && string_lit(Some(k), env).is_some()
                }) => {}
            Stmt::ModuleStore {
                name: slot_name,
                value,
                ..
            } if raw_ident_of(value).is_some_and(|v| {
                plan.resolve_class_key(&v).is_some() || plan.arkui_closure_funcs.contains_key(&v)
            }) =>
            {
                if let Some(vid) = raw_ident_of(value) {
                    if let Some(cls_key) = plan.resolve_class_key(&vid) {
                        let sname = plan
                            .class_clean_names
                            .get(&cls_key)
                            .cloned()
                            .unwrap_or_else(|| clean_component_name(&cls_key));
                        if slot_name != &sname {
                            out.push_str(&format!("{pad}{slot_name} = {sname};\n"));
                        }
                    } else if let Some((_, fn_name)) = plan.arkui_closure_funcs.get(&vid)
                        && slot_name != fn_name
                    {
                        out.push_str(&format!("{pad}{slot_name} = {fn_name};\n"));
                    }
                }
            }
            Stmt::LexStore { name, value, .. } | Stmt::GlobalStore { name, value, .. }
                if (!plan.live_idents.contains(name)
                    && plan.consumed_alias_temps.contains(name))
                    || is_class_alias_store(
                        value,
                        env,
                        &plan.arkui_classes,
                        &plan.class_aliases,
                    ) => {}
            Stmt::Expr(e)
                if is_prototype_touch(e)
                    || is_finalize_construction_polyfill_expr(e, env)
                    || extract_entry_registration(e, env, None).is_some() => {}
            Stmt::Return(None) => {}
            Stmt::Elided { .. } => em.emit_stmt(s, indent, out),
            _ => em.emit_leaf(leaf, indent, out),
        },
        _ => em.emit_leaf(leaf, indent, out),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use erek_decompile::{decompile_module, decompile_module_split};
    use erek_ir::consts::Const;
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::module::{
        ClassData, EsModule, ExportDecl, FuncRole, ModuleRecord, ModuleRecordKind,
    };
    use erek_ir::op::{CallKind, EnvBase, Op};
    use erek_ir::ty::Ty;
    use erek_ir::{BlockId, ClassId, FuncId, Module, ValueDef, ValueId, verify_module};

    use super::*;

    fn add_record_class(m: &mut Module, desc: &str, local_exports: Vec<ExportDecl>) -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let dsym = m.sym.intern(desc);
        m.classes.push(ClassData::new(dsym, dsym));
        let _ = m.add_module_record(ModuleRecord {
            name: dsym,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                module_requests: Vec::new(),
                imports: Vec::new(),
                exports: local_exports,
            }),
        });
        cid
    }

    fn add_fn_in_class(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        role: FuncRole,
        param_count: u16,
    ) -> (FuncId, BlockId) {
        let nsym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, nsym, FunctionKind::Function);
        fd.role = role;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..param_count {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[b.index()].insts.push(iid);
        vid
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    fn emit_builder_body(m: &mut Module, fid: FuncId, b: BlockId, label: &str) {
        // Inner `observeComponentCreation2` creation callback `(elmtId, isInitialRender) => { Text.create(label); Text.pop(); }`
        let cid = m.functions[fid.index()].class_id;
        let (cb_fid, cb_b) = add_fn_in_class(m, cid, "", FuncRole::Normal, 3);
        let s_text = m.sym.intern("Text");
        let text_obj = emit_val(
            m,
            cb_b,
            Op::TryGetGlobal {
                name: s_text,
                default: None,
            },
        );
        let s_create = m.sym.intern("create");
        let create_fn = emit_val(
            m,
            cb_b,
            Op::LoadProp {
                object: text_obj,
                name: s_create,
            },
        );
        let lsym = m.sym.intern(label);
        let lcid = m.consts.push(Const::String(lsym));
        let lval = emit_val(m, cb_b, Op::LoadConst(lcid));
        let _ = emit_val(
            m,
            cb_b,
            Op::Call {
                callee: create_fn,
                this: Some(text_obj),
                args: vec![lval],
                kind: CallKind::Direct,
            },
        );
        let s_pop = m.sym.intern("pop");
        let pop_fn = emit_val(
            m,
            cb_b,
            Op::LoadProp {
                object: text_obj,
                name: s_pop,
            },
        );
        let _ = emit_val(
            m,
            cb_b,
            Op::Call {
                callee: pop_fn,
                this: Some(text_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(m, cb_b, Op::Return { value: None });

        let this_v = m.functions[fid.index()].params[0];
        let s_obs = m.sym.intern("observeComponentCreation2");
        let obs_fn = emit_val(
            m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_obs,
            },
        );
        let df = emit_val(
            m,
            b,
            Op::DefineFunc {
                body: cb_fid,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl = emit_val(m, b, Op::AllocClosure { func: df });
        let outer_text = emit_val(
            m,
            b,
            Op::TryGetGlobal {
                name: s_text,
                default: None,
            },
        );
        let _ = emit_val(
            m,
            b,
            Op::Call {
                callee: obs_fn,
                this: Some(this_v),
                args: vec![cl, outer_text],
                kind: CallKind::Direct,
            },
        );
        emit_void(m, b, Op::Return { value: None });
    }

    fn emit_styles_body(m: &mut Module, b: BlockId, width_px: u32) {
        let s_common = m.sym.intern("CommonInstance");
        let common_obj = emit_val(
            m,
            b,
            Op::TryGetGlobal {
                name: s_common,
                default: None,
            },
        );
        let s_width = m.sym.intern("width");
        let width_fn = emit_val(
            m,
            b,
            Op::LoadProp {
                object: common_obj,
                name: s_width,
            },
        );
        let wcid = m.consts.push(Const::Int32(width_px));
        let wval = emit_val(m, b, Op::LoadConst(wcid));
        let _ = emit_val(
            m,
            b,
            Op::Call {
                callee: width_fn,
                this: Some(common_obj),
                args: vec![wval],
                kind: CallKind::Direct,
            },
        );
        emit_void(m, b, Op::Return { value: None });
    }

    fn emit_extend_body(m: &mut Module, b: BlockId, comp: &str, prop: &str, val: u32) {
        let s_comp = m.sym.intern(comp);
        let comp_obj = emit_val(
            m,
            b,
            Op::TryGetGlobal {
                name: s_comp,
                default: None,
            },
        );
        let s_prop = m.sym.intern(prop);
        let prop_fn = emit_val(
            m,
            b,
            Op::LoadProp {
                object: comp_obj,
                name: s_prop,
            },
        );
        let vcid = m.consts.push(Const::Int32(val));
        let vval = emit_val(m, b, Op::LoadConst(vcid));
        let _ = emit_val(
            m,
            b,
            Op::Call {
                callee: prop_fn,
                this: Some(comp_obj),
                args: vec![vval],
                kind: CallKind::Direct,
            },
        );
        emit_void(m, b, Op::Return { value: None });
    }

    #[test]
    fn multi_record_sibling_arkui_top_funcs_and_non_arkui_record_short_circuit() {
        let mut m = Module::new();
        let s_ver = m.sym.intern("PLAIN_UTIL_READY");
        let cid_ui = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/Builders;",
            Vec::new(),
        );
        let cid_util = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/utils/PlainUtil;",
            vec![ExportDecl::Local {
                local_name: s_ver,
                export_name: s_ver,
            }],
        );
        let cid_ext = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/ButtonExt;",
            Vec::new(),
        );

        // Record 0 (`cid_ui`): `func_main_0` has no class/closure of its own, only sibling
        // top-level `@Builder`, `@Styles`, and `@Extend(Text)` functions in `cid_ui`.
        let (_main_ui, b_main_ui) =
            add_fn_in_class(&mut m, cid_ui, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main_ui, Op::Return { value: None });

        let (f_bld, b_bld) = add_fn_in_class(&mut m, cid_ui, "cardBuilder", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_bld, b_bld, "hello");

        let (_f_sty, b_sty) = add_fn_in_class(&mut m, cid_ui, "boxStyles", FuncRole::Normal, 1);
        emit_styles_body(&mut m, b_sty, 120);

        let (_f_ext, b_ext) =
            add_fn_in_class(&mut m, cid_ui, "__Text__accentText", FuncRole::Normal, 1);
        emit_extend_body(&mut m, b_ext, "Text", "fontSize", 18);

        // Record 1 (`cid_util`): pure non-ArkUI record with a side-effecting `func_main_0`
        // and plain sibling helper functions. Must NOT pick up siblings from `cid_ui`/`cid_ext`.
        let (_main_util, b_main_util) =
            add_fn_in_class(&mut m, cid_util, "func_main_0", FuncRole::ModuleInit, 1);
        let c_ver = m.consts.push(Const::Int32(42));
        let v_ver = emit_val(&mut m, b_main_util, Op::LoadConst(c_ver));
        emit_void(
            &mut m,
            b_main_util,
            Op::StoreModuleVar {
                index: 0,
                value: v_ver,
            },
        );
        emit_void(&mut m, b_main_util, Op::Return { value: None });

        let (f_add, b_add) = add_fn_in_class(&mut m, cid_util, "identityVal", FuncRole::Normal, 2);
        let p_arg = m.functions[f_add.index()].params[1];
        emit_void(&mut m, b_add, Op::Return { value: Some(p_arg) });

        // Record 2 (`cid_ext`): sibling `@Extend(Button)` only.
        let (_main_ext, b_main_ext) =
            add_fn_in_class(&mut m, cid_ext, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main_ext, Op::Return { value: None });
        let (_f_btn_ext, b_btn_ext) =
            add_fn_in_class(&mut m, cid_ext, "__Button__pillBtn", FuncRole::Normal, 1);
        emit_extend_body(&mut m, b_btn_ext, "Button", "height", 44);

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let split = decompile_module_split(&m, &arkui_emit_options());
        let files_by_path: BTreeMap<&str, &str> = split
            .files
            .iter()
            .map(|f| (f.rel_path.as_str(), f.text.as_str()))
            .collect();

        let builders_src = files_by_path
            .get("com.demo/entry/ets/pages/Builders.ets")
            .copied()
            .expect("Builders.ets present");
        assert!(
            builders_src.contains("@Builder\nfunction cardBuilder()")
                && builders_src.contains("@Styles\nfunction boxStyles()")
                && builders_src.contains("@Extend(Text)\nfunction accentText()"),
            "Record 0 sibling @Builder/@Styles/@Extend must be emitted:\n{builders_src}"
        );
        assert!(
            !builders_src.contains("function func_main_0"),
            "Record 0 func_main_0 must be unwrapped when sibling ArkUI top funcs exist:\n{builders_src}"
        );

        let util_src = files_by_path
            .get("com.demo/entry/ets/utils/PlainUtil.ets")
            .copied()
            .expect("PlainUtil.ets present");
        assert!(
            util_src.contains("function func_main_0()")
                && util_src.contains("PLAIN_UTIL_READY = 42")
                && util_src.contains("function identityVal(")
                && !util_src.contains("@Builder")
                && !util_src.contains("@Styles")
                && !util_src.contains("@Extend"),
            "Non-ArkUI Record 1 must short-circuit without cross-record ArkUI leakage:\n{util_src}"
        );

        let btn_src = files_by_path
            .get("com.demo/entry/ets/pages/ButtonExt.ets")
            .copied()
            .expect("ButtonExt.ets present");
        assert!(
            btn_src.contains("@Extend(Button)\nfunction pillBtn()")
                && !btn_src.contains("function func_main_0"),
            "Record 2 sibling @Extend(Button) must unwrap func_main_0:\n{btn_src}"
        );
    }

    #[test]
    fn classify_arkui_top_level_func_memoizes_none_then_some_hint_identically() {
        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/MemoProbe;",
            Vec::new(),
        );

        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main, Op::Return { value: None });

        // 1. `@Builder` closure with regular IR name.
        let (f_builder, b_bld) = add_fn_in_class(&mut m, cid, "rawBuilder", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_builder, b_bld, "item");

        // 2. `@Builder` closure whose IR name happens to be `"func_main_0"` (non-ModuleInit):
        //    `None` must return `None` (`0x40` clear, low bits = 2), while subsequent `Some(bname)`
        //    must still return `Some("aliasedBuilder")` from cached body kind!
        let (f_main_named_bld, b_mbld) =
            add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_main_named_bld, b_mbld, "hidden");

        // 3. `@Styles` closure.
        let (f_styles, b_sty) = add_fn_in_class(&mut m, cid, "rawStyles", FuncRole::Normal, 1);
        emit_styles_body(&mut m, b_sty, 88);

        // 4. `@Extend` function by IR name with a plain body: `None` returns `Some("headline")`,
        //    `Some("__Button__cta")` returns `Some("cta")`, `Some("plainAlias")` returns `None`.
        let (f_extend_plain, b_ext) =
            add_fn_in_class(&mut m, cid, "__Text__headline", FuncRole::Normal, 1);
        emit_void(&mut m, b_ext, Op::Return { value: None });

        // 5. Plain helper function: `None` returns `None`, `Some("plainAlias")` returns `None`,
        //    `Some("__Row__rowStyle")` returns `Some("rowStyle")`.
        let (f_plain, b_plain) = add_fn_in_class(&mut m, cid, "plainHelper", FuncRole::Normal, 2);
        let p = m.functions[f_plain.index()].params[1];
        emit_void(&mut m, b_plain, Op::Return { value: Some(p) });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let queries: Vec<(FuncId, Option<&'static str>, Option<&'static str>, u8)> = vec![
            (f_builder, None, Some("rawBuilder"), 0x42),
            (f_builder, Some("boundCard"), Some("boundCard"), 0x42),
            (f_builder, Some("func_main_0"), None, 0x42),
            (f_builder, None, Some("rawBuilder"), 0x42),
            (f_main_named_bld, None, None, 0x02),
            (
                f_main_named_bld,
                Some("aliasedBuilder"),
                Some("aliasedBuilder"),
                0x02,
            ),
            (f_main_named_bld, None, None, 0x02),
            (f_styles, None, Some("rawStyles"), 0x43),
            (f_styles, Some("cardBoxStyle"), Some("cardBoxStyle"), 0x43),
            (f_extend_plain, None, Some("headline"), 0x41),
            (f_extend_plain, Some("__Button__cta"), Some("cta"), 0x41),
            (f_extend_plain, Some("plainAlias"), None, 0x41),
            (f_plain, None, None, 0x01),
            (f_plain, Some("plainAlias"), None, 0x01),
            (f_plain, Some("__Row__rowStyle"), Some("rowStyle"), 0x01),
            (f_plain, None, None, 0x01),
            (f_main, None, None, 0x00),
            (f_main, Some("boundMain"), None, 0x00),
        ];

        // 1. Run every query sequentially on ONE shared `Emitter` (exercising `None` -> `Some(bname)`
        //    and `Some(bname)` -> `None` memo hits).
        #[derive(Debug)]
        struct SharedMemoProbe {
            main_fid: FuncId,
            queries: Vec<(FuncId, Option<&'static str>, Option<&'static str>, u8)>,
            ran: Arc<Mutex<bool>>,
        }
        impl DecompileExtension for SharedMemoProbe {
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                _out: &mut String,
            ) -> bool {
                if func != self.main_fid {
                    return false;
                }
                for &(fid, hint, expected, expected_tag) in &self.queries {
                    let got = classify_arkui_top_level_func(em, fid, hint);
                    assert_eq!(
                        got.as_deref(),
                        expected,
                        "memoized classify mismatch for {fid:?} with hint {hint:?}"
                    );
                    assert_eq!(
                        em.ext_func_memo(fid),
                        expected_tag,
                        "memo tag mismatch for {fid:?}"
                    );
                }
                *self.ran.lock().unwrap() = true;
                false
            }
        }

        let ran = Arc::new(Mutex::new(false));
        let opts = EmitOptions {
            extension: Some(Arc::new(SharedMemoProbe {
                main_fid: f_main,
                queries: queries.clone(),
                ran: Arc::clone(&ran),
            })),
            ..EmitOptions::default()
        };
        let _ = decompile_module(&m, &opts);
        assert!(*ran.lock().unwrap(), "SharedMemoProbe must execute");

        // 2. Cross-check each `(fid, hint)` query on a fresh uncached `Emitter` (`tag == 0`) to
        //    prove 100% parity between first-visit and cached-visit results.
        for (fid, hint, expected, expected_tag) in queries {
            #[derive(Debug)]
            struct FreshSingleProbe {
                main_fid: FuncId,
                fid: FuncId,
                hint: Option<&'static str>,
                expected: Option<&'static str>,
                expected_tag: u8,
            }
            impl DecompileExtension for FreshSingleProbe {
                fn try_emit_module_init(
                    &self,
                    em: &mut Emitter<'_>,
                    func: FuncId,
                    _out: &mut String,
                ) -> bool {
                    if func == self.main_fid {
                        assert_eq!(em.ext_func_memo(self.fid), 0);
                        let got = classify_arkui_top_level_func(em, self.fid, self.hint);
                        assert_eq!(got.as_deref(), self.expected);
                        assert_eq!(em.ext_func_memo(self.fid), self.expected_tag);
                    }
                    false
                }
            }
            let fresh_opts = EmitOptions {
                extension: Some(Arc::new(FreshSingleProbe {
                    main_fid: f_main,
                    fid,
                    hint,
                    expected,
                    expected_tag,
                })),
                ..EmitOptions::default()
            };
            let _ = decompile_module(&m, &fresh_opts);
        }
    }
}
