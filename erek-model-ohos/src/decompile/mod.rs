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

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use erek_decompile::sugar::{
    CatchClause, DecompileExtension, EmitOptions, Emitter, Expr, Leaf, Lit, ObjEntry, PreparedFunc,
    SNode, SplitPathPolicy, Stmt, TopLevelSugarEmit, extract_ts_decorators, leaf_exprs,
    push_expr_children, sanitize, sanitize_cow, strip_known_ext, sym_str,
};
use erek_ir::collections::DetHashSet;
use erek_ir::id::FuncId;
use erek_ir::module::FunctionKind;

use crate::ohmurl::OhmUrl;

mod fields;
mod scan;
mod static_arkui;
mod struct_emit;
mod ui_emit;
mod ui_node;
mod ui_tree;

use self::fields::{clean_component_name, resolve_expr, string_lit};
use self::scan::{
    ArkUiModuleScan, MainBodyOverlay, arkui_scan_of, collect_const_bindings_with_overlay,
    nodes_have_split_rewrite_site, walk_leaves_with_overlay,
};
use self::struct_emit::{
    ArkUiClassKind, ExtraClassMember, KNOWN_VOID_ARKUI_CLASS_DECORATORS, analyze_arkui_func_tag,
    classify_arkui_class_lazy, classify_arkui_closure_with_lookup, classify_arkui_top_level_func,
    ctor_body_has_v2_ob_store, emit_arkui_class_or_struct, extract_accessors_from_descriptor,
    extract_entry_registration, extract_entry_registration_with, extract_leaf_class_def,
    extract_route_target_from_closure_body, is_class_alias_store,
    is_finalize_construction_polyfill, is_finalize_construction_polyfill_expr,
    is_object_define_property_call, is_prototype_touch, is_pure_arkui_main_setup,
    lookup_merged_class_decorators, parse_extend_func_name, precompute_arkui_components,
    supplement_arkui_decorators_with_overlay, try_emit_arkui_top_level_func,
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

    fn scan_module(
        &self,
        module: &erek_ir::Module,
        overlay: Option<&erek_ir::SymbolOverlay>,
    ) -> Option<Arc<dyn Any + Send + Sync>> {
        Some(Arc::new(ArkUiModuleScan::build(module, overlay)))
    }

    fn scan_approx_heap_bytes(&self, scan: &(dyn Any + Send + Sync)) -> u64 {
        scan.downcast_ref::<ArkUiModuleScan>()
            .map_or(0, ArkUiModuleScan::approx_heap_bytes)
    }

    fn analyze_func(
        &self,
        module: &erek_ir::Module,
        scan: Option<&(dyn Any + Send + Sync)>,
        func: FuncId,
        pre: &PreparedFunc,
    ) -> u8 {
        let ark_scan = scan.and_then(|s| s.downcast_ref::<ArkUiModuleScan>());
        analyze_arkui_func_tag(module, ark_scan, func, pre)
    }

    fn plan_func<'a>(
        &self,
        module: &'a erek_ir::Module,
        scan: Option<&'a (dyn Any + Send + Sync)>,
        func: FuncId,
        pre: &'a PreparedFunc,
        lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
    ) -> Option<Box<dyn Any + Send + Sync>> {
        let fd = module.func(func)?;
        if module.func_dialect(fd) != erek_ir::Dialect::DynamicEcma {
            return None;
        }
        if !fd.role.is_module_init() && sym_str(module, fd.name) != "func_main_0" {
            return None;
        }
        let ark_scan = scan.and_then(|s| s.downcast_ref::<ArkUiModuleScan>());
        Some(Box::new(Arc::new(build_main_arkui_plan_with_lookup(
            module,
            ark_scan,
            pre.body(),
            lookup_prepared,
        ))))
    }

    fn planned_suppressed_let_names(
        &self,
        plan: &(dyn Any + Send + Sync),
        pre: &PreparedFunc,
    ) -> BTreeSet<String> {
        if let Some(ark_plan) = plan.downcast_ref::<Arc<MainArkUiPlan>>() {
            return ark_plan.suppressed_let_names.clone();
        }
        if let Some(ark_plan) = plan.downcast_ref::<MainArkUiPlan>() {
            return ark_plan.suppressed_let_names.clone();
        }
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

#[derive(Clone, Debug, Default)]
struct MainArkUiPlan {
    has_arkui_construct: bool,
    has_split_rewrite_site: bool,
    needs_emitter_recheck: bool,
    overlay: MainBodyOverlay,
    env: BTreeMap<String, Expr>,
    arkui_classes: BTreeMap<String, ArkUiClassKind>,
    class_clean_names: BTreeMap<String, String>,
    class_aliases: BTreeMap<String, String>,
    consumed_alias_temps: BTreeSet<String>,
    arkui_closure_funcs: BTreeMap<String, (FuncId, String)>,
    struct_names: BTreeSet<String>,
    suppressed_let_names: BTreeSet<String>,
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
        let san = sanitize_cow(raw);
        if san.as_ref() != raw && self.arkui_classes.contains_key(san.as_ref()) {
            return Some(san.into_owned());
        }
        if let Some(root) = self.class_aliases.get(raw).or_else(|| {
            (san.as_ref() != raw)
                .then(|| self.class_aliases.get(san.as_ref()))
                .flatten()
        }) && self.arkui_classes.contains_key(root)
        {
            return Some(root.clone());
        }
        None
    }

    fn resolve_proto_target_class(&self, e: &Expr, env: &BTreeMap<String, Expr>) -> Option<String> {
        if let Some(pvar) = raw_ident_of(e) {
            let p_san = sanitize_cow(&pvar);
            if let Some(cls) = self.proto_to_class.get(&pvar).or_else(|| {
                (p_san.as_ref() != pvar.as_str())
                    .then(|| self.proto_to_class.get(p_san.as_ref()))
                    .flatten()
            }) {
                return Some(cls.clone());
            }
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

trait MainChildInspector {
    fn ctor_has_v2_ob_store(&mut self, ctor: FuncId) -> bool;
    fn classify_top_closure(&mut self, fn_id: FuncId, bname: &str) -> Option<String>;
    fn extract_route_closure_target(&mut self, fn_id: FuncId) -> Option<String>;
}

struct NoopChildInspector;

impl MainChildInspector for NoopChildInspector {
    fn ctor_has_v2_ob_store(&mut self, _ctor: FuncId) -> bool {
        false
    }

    fn classify_top_closure(&mut self, _fn_id: FuncId, bname: &str) -> Option<String> {
        parse_extend_func_name(bname).map(|(_, fn_n)| sanitize(fn_n))
    }

    fn extract_route_closure_target(&mut self, _fn_id: FuncId) -> Option<String> {
        None
    }
}

struct LookupChildInspector<'b, 'a> {
    module: &'a erek_ir::Module,
    scan: Option<&'a ArkUiModuleScan>,
    lookup: &'b dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
    missed_child: bool,
}

impl MainChildInspector for LookupChildInspector<'_, '_> {
    fn ctor_has_v2_ob_store(&mut self, ctor: FuncId) -> bool {
        if self.module.func(ctor).is_none() {
            return false;
        }
        let Some(pre) = (self.lookup)(ctor) else {
            self.missed_child = true;
            return false;
        };
        ctor_body_has_v2_ob_store(pre.body())
    }

    fn classify_top_closure(&mut self, fn_id: FuncId, bname: &str) -> Option<String> {
        classify_arkui_closure_with_lookup(
            self.module,
            self.scan,
            fn_id,
            bname,
            self.lookup,
            &mut self.missed_child,
        )
    }

    fn extract_route_closure_target(&mut self, fn_id: FuncId) -> Option<String> {
        self.module.func(fn_id)?;
        let Some(pre) = (self.lookup)(fn_id) else {
            self.missed_child = true;
            return None;
        };
        extract_route_target_from_closure_body(pre.body())
    }
}

struct EmitterChildInspector<'a, 'm> {
    em: &'a mut Emitter<'m>,
}

impl MainChildInspector for EmitterChildInspector<'_, '_> {
    fn ctor_has_v2_ob_store(&mut self, ctor: FuncId) -> bool {
        self.em.module().func(ctor).is_some()
            && ctor_body_has_v2_ob_store(self.em.peek_prepared(ctor, false).body())
    }

    fn classify_top_closure(&mut self, fn_id: FuncId, bname: &str) -> Option<String> {
        classify_arkui_top_level_func(self.em, fn_id, Some(bname))
    }

    fn extract_route_closure_target(&mut self, fn_id: FuncId) -> Option<String> {
        self.em.module().func(fn_id)?;
        let pre = self.em.peek_prepared(fn_id, false);
        extract_route_target_from_closure_body(pre.body())
    }
}

#[derive(Default)]
struct PreResolvedChildAnswers {
    ctor_ob: BTreeMap<FuncId, bool>,
    closures: BTreeMap<(FuncId, String), Option<String>>,
    routes: BTreeMap<FuncId, Option<String>>,
}

impl MainChildInspector for PreResolvedChildAnswers {
    fn ctor_has_v2_ob_store(&mut self, ctor: FuncId) -> bool {
        self.ctor_ob.get(&ctor).copied().unwrap_or(false)
    }

    fn classify_top_closure(&mut self, fn_id: FuncId, bname: &str) -> Option<String> {
        self.closures
            .get(&(fn_id, bname.to_string()))
            .cloned()
            .flatten()
    }

    fn extract_route_closure_target(&mut self, fn_id: FuncId) -> Option<String> {
        self.routes.get(&fn_id).cloned().flatten()
    }
}

/// Return the top-level ArkUI `struct` / `@Observed* class` / `@Extend` names
/// deterministically recoverable from `pre` alone (independent of child
/// [`PreparedFunc`] batch boundaries), so module-level `let <Name>;`
/// predeclarations can be suppressed without dropping orphan lexenv slots.
fn arkui_main_struct_names(pre: &PreparedFunc) -> BTreeSet<String> {
    let mut noop = NoopChildInspector;
    build_main_arkui_plan_with_inspector(pre.body(), &mut noop).suppressed_let_names
}

fn module_has_sibling_arkui_top_func(em: &mut Emitter<'_>, main_func: FuncId) -> bool {
    let Some(main_cid) = em.module().func(main_func).map(|fd| fd.class_id) else {
        return false;
    };
    if let Some(scan) = arkui_scan_of(em) {
        let slice = scan.candidate_top_funcs(main_cid);
        if slice.is_empty() {
            return false;
        }
        let cands = slice.to_vec();
        for fid in cands {
            if fid != main_func && classify_arkui_top_level_func(em, fid, None).is_some() {
                return true;
            }
        }
        return false;
    }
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

fn is_arkui_module_init_candidate(em: &Emitter<'_>, func: FuncId) -> bool {
    if em.opts().call_entry {
        return false;
    }
    let Some(fd) = em.module().func(func) else {
        return false;
    };
    em.module().func_dialect(fd) == erek_ir::Dialect::DynamicEcma
        && (fd.role.is_module_init() || sym_str(em.module(), fd.name) == "func_main_0")
}

/// Inspect (or compute on demand without consuming `root_func`) the
/// [`MainArkUiPlan`] for a `DynamicEcma` module-initializer function during
/// [`precompute_arkui_components`], returning `(plan, will_emit_arkui_main)`.
fn inspect_arkui_main_plan_for_precompute(
    em: &mut Emitter<'_>,
    root_func: FuncId,
) -> Option<(Arc<MainArkUiPlan>, bool)> {
    if !is_arkui_module_init_candidate(em, root_func) {
        return None;
    }
    let cached = em
        .peek_ext_plan(root_func)
        .and_then(|p| p.downcast_ref::<Arc<MainArkUiPlan>>())
        .filter(|p| !p.needs_emitter_recheck)
        .cloned();
    let plan_arc = match cached {
        Some(arc_p) if !arc_p.has_split_rewrite_site => arc_p,
        Some(arc_p) => {
            let split_rewritten = matches!(
                em.peek_prepared(root_func, true),
                std::borrow::Cow::Owned(_)
            );
            if split_rewritten {
                Arc::new(build_main_arkui_plan_on_emitter_without_clone(
                    em, root_func,
                ))
            } else {
                arc_p
            }
        }
        None => Arc::new(build_main_arkui_plan_on_emitter_without_clone(
            em, root_func,
        )),
    };
    let will_emit_main =
        plan_arc.has_arkui_construct || module_has_sibling_arkui_top_func(em, root_func);
    Some((plan_arc, will_emit_main))
}

/// Attempt to emit `func_main_0` at module top-level under `--arkui` by
/// unwrapping `ets_loader`'s `finalizeConstruction` polyfill, ArkTS top-level
/// `try { ... } catch` wrappers, prototype decorator/overflow plumbing, and
/// `registerNamedRoute` / `loadDocument` registration calls (`0` AST clones).
fn try_emit_arkui_main(em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
    if em.module().func(func).is_none() {
        return false;
    }
    let (mut plan, from_pre_split_cache) = match em.take_ext_plan(func) {
        Some(boxed) => match boxed.downcast::<Arc<MainArkUiPlan>>() {
            Ok(arc_box) if !arc_box.needs_emitter_recheck => (
                Arc::try_unwrap(*arc_box).unwrap_or_else(|a| (*a).clone()),
                true,
            ),
            _ => (
                build_main_arkui_plan_on_emitter_without_clone(em, func),
                false,
            ),
        },
        None => (
            build_main_arkui_plan_on_emitter_without_clone(em, func),
            false,
        ),
    };
    if !plan.has_arkui_construct && !module_has_sibling_arkui_top_func(em, func) {
        return false;
    }

    let (rf, body) = em.func_nodes(func, true);
    if from_pre_split_cache && plan.has_split_rewrite_site {
        let mut inspector = EmitterChildInspector { em };
        plan = build_main_arkui_plan_with_inspector(&body, &mut inspector);
    }
    em.stats_mut().functions += 1;
    em.set_current_fn_has_fallback(false);
    em.set_current_kind(rf.kind);

    emit_arkui_main_nodes(em, &body, 0, &plan.env, &plan, out);

    if em.current_fn_has_fallback() {
        em.stats_mut().functions_with_fallbacks += 1;
    }
    true
}

fn prepare_main_arkui_overlay_and_env(
    raw_body: &[SNode],
) -> (
    MainBodyOverlay,
    BTreeMap<String, Expr>,
    BTreeMap<String, String>,
    BTreeSet<String>,
) {
    let dec_plan = extract_ts_decorators(raw_body, KNOWN_VOID_ARKUI_CLASS_DECORATORS);
    let mut overlay = MainBodyOverlay::from_dec_plan(raw_body, dec_plan);
    let pre_env = collect_const_bindings_with_overlay(raw_body, &overlay);
    let mut class_aliases = BTreeMap::new();
    let mut consumed_alias_temps = BTreeSet::new();
    let marked_void = supplement_arkui_decorators_with_overlay(
        raw_body,
        &pre_env,
        &mut overlay,
        &mut class_aliases,
        &mut consumed_alias_temps,
    );
    let env = if marked_void {
        collect_const_bindings_with_overlay(raw_body, &overlay)
    } else {
        pre_env
    };
    (overlay, env, class_aliases, consumed_alias_temps)
}

fn build_main_arkui_plan_with_inspector(
    raw_body: &[SNode],
    inspector: &mut impl MainChildInspector,
) -> MainArkUiPlan {
    let (overlay, env, class_aliases, consumed_alias_temps) =
        prepare_main_arkui_overlay_and_env(raw_body);
    let mut plan = MainArkUiPlan {
        has_split_rewrite_site: nodes_have_split_rewrite_site(raw_body),
        overlay,
        class_aliases,
        consumed_alias_temps,
        ..MainArkUiPlan::default()
    };
    scan_main_body(raw_body, &env, inspector, &mut plan);
    plan.env = env;
    plan
}

fn build_main_arkui_plan_with_lookup<'a>(
    module: &'a erek_ir::Module,
    scan: Option<&'a ArkUiModuleScan>,
    raw_body: &[SNode],
    lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
) -> MainArkUiPlan {
    let mut inspector = LookupChildInspector {
        module,
        scan,
        lookup: lookup_prepared,
        missed_child: false,
    };
    let mut plan = build_main_arkui_plan_with_inspector(raw_body, &mut inspector);
    plan.needs_emitter_recheck = inspector.missed_child;
    plan
}

/// Cold-path non-cloning fallback when `plan_func` did not pre-populate `func`
/// (e.g. out-of-batch child miss or custom direct `Emitter` invocation).
fn build_main_arkui_plan_on_emitter_without_clone(
    em: &mut Emitter<'_>,
    func: FuncId,
) -> MainArkUiPlan {
    let (
        overlay,
        env,
        class_aliases,
        consumed_alias_temps,
        has_split_rewrite_site,
        ctors_to_check,
        closures_to_check,
        routes_to_check,
    ) = {
        let pre = em.peek_prepared(func, true);
        let raw_body = pre.body();
        let (overlay, env, class_aliases, consumed_alias_temps) =
            prepare_main_arkui_overlay_and_env(raw_body);
        let has_split = nodes_have_split_rewrite_site(raw_body);
        let mut ctors = Vec::new();
        let mut closures = Vec::new();
        let mut routes = Vec::new();
        walk_leaves_with_overlay(raw_body, &overlay, &mut |l| {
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
                let merged = lookup_merged_class_decorators(&overlay.dec_plan, bname, cname);
                if classify_arkui_class_lazy(
                    heritage.as_deref(),
                    members,
                    merged.as_ref(),
                    &env,
                    || false,
                )
                .is_none()
                {
                    ctors.push(*ctor);
                }
                return;
            }
            if let Some((bname, fn_id)) = extract_leaf_closure_def(l) {
                closures.push((fn_id, bname.to_string()));
                return;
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
            if let Some(e) = expr_opt {
                let _ = extract_entry_registration_with(e, &env, |rfid| {
                    routes.push(rfid);
                    None
                });
            }
        });
        (
            overlay,
            env,
            class_aliases,
            consumed_alias_temps,
            has_split,
            ctors,
            closures,
            routes,
        )
    };

    let mut answers = PreResolvedChildAnswers::default();
    for ctor in ctors_to_check {
        if em.module().func(ctor).is_some() {
            let has_ob = ctor_body_has_v2_ob_store(em.peek_prepared(ctor, false).body());
            answers.ctor_ob.insert(ctor, has_ob);
        }
    }
    for (fn_id, bname) in closures_to_check {
        let res = classify_arkui_top_level_func(em, fn_id, Some(&bname));
        answers.closures.insert((fn_id, bname), res);
    }
    for rfid in routes_to_check {
        if em.module().func(rfid).is_some() {
            let target =
                extract_route_target_from_closure_body(em.peek_prepared(rfid, false).body());
            answers.routes.insert(rfid, target);
        }
    }

    let pre = em.peek_prepared(func, true);
    let raw_body = pre.body();
    let mut plan = MainArkUiPlan {
        has_split_rewrite_site,
        overlay,
        class_aliases,
        consumed_alias_temps,
        ..MainArkUiPlan::default()
    };
    scan_main_body(raw_body, &env, &mut answers, &mut plan);
    plan.env = env;
    plan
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
    inspector: &mut impl MainChildInspector,
    plan: &mut MainArkUiPlan,
) {
    let mut estack: Vec<&Expr> = Vec::new();
    // Pass 1: discover ArkUI View / Observed classes, top-level `@Extend` / `@Builder`
    // closures, polyfill phis, and entry registrations across top-level AND `Try` / `Block`.
    enum Pass1Step<'a> {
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

    let mut cur_path: Vec<usize> = Vec::new();
    let mut nstack: Vec<Pass1Step<'_>> = vec![Pass1Step::ContinueSeq {
        seq: nodes,
        next_idx: 0,
    }];
    while let Some(step) = nstack.pop() {
        match step {
            Pass1Step::PopPath(len) => cur_path.truncate(len),
            Pass1Step::EnterSeq {
                seg_a,
                seg_b,
                seq: sub_seq,
            } => {
                let saved = cur_path.len();
                cur_path.push(seg_a);
                if let Some(b) = seg_b {
                    cur_path.push(b);
                }
                nstack.push(Pass1Step::PopPath(saved));
                nstack.push(Pass1Step::ContinueSeq {
                    seq: sub_seq,
                    next_idx: 0,
                });
            }
            Pass1Step::ContinueSeq { seq, mut next_idx } => {
                while next_idx < seq.len() {
                    let idx = next_idx;
                    next_idx += 1;
                    if plan.overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                        continue;
                    }
                    match &seq[idx] {
                        SNode::If {
                            cond,
                            then,
                            otherwise,
                        } if is_finalize_construction_polyfill(cond, then, otherwise, env) => {
                            collect_phi_targets(then, &mut plan.polyfill_phis);
                            collect_phi_targets(otherwise, &mut plan.polyfill_phis);
                        }
                        SNode::Stmts(leaves) => {
                            cur_path.push(idx);
                            let sp = &cur_path;
                            for (li, raw_l) in leaves.iter().enumerate() {
                                let Some(l) = plan.overlay.effective_leaf_at(sp, true, li, raw_l)
                                else {
                                    continue;
                                };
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
                                    let merged_decs = lookup_merged_class_decorators(
                                        &plan.overlay.dec_plan,
                                        bname,
                                        cname,
                                    );
                                    let mut used_ctor_fallback = false;
                                    if let Some(ckind) = classify_arkui_class_lazy(
                                        heritage.as_deref(),
                                        members,
                                        merged_decs.as_ref(),
                                        env,
                                        || {
                                            used_ctor_fallback = true;
                                            inspector.ctor_has_v2_ob_store(*ctor)
                                        },
                                    ) {
                                        plan.has_arkui_construct = true;
                                        let display_raw = if !cname.is_empty() && cname != "_" {
                                            cname.as_str()
                                        } else {
                                            bname
                                        };
                                        let clean = clean_component_name(display_raw);
                                        let b_san = sanitize(bname);
                                        plan.arkui_classes.insert(bname.to_string(), ckind);
                                        plan.arkui_classes.insert(b_san.clone(), ckind);
                                        plan.class_clean_names
                                            .insert(bname.to_string(), clean.clone());
                                        plan.class_clean_names.insert(b_san.clone(), clean.clone());
                                        if !cname.is_empty() && cname != "_" {
                                            let c_san = sanitize(cname);
                                            plan.arkui_classes.insert(cname.clone(), ckind);
                                            plan.arkui_classes.insert(c_san.clone(), ckind);
                                            plan.class_clean_names
                                                .insert(cname.clone(), clean.clone());
                                            plan.class_clean_names.insert(c_san, clean.clone());
                                        }
                                        if !used_ctor_fallback {
                                            plan.suppressed_let_names.insert(clean.clone());
                                            plan.suppressed_let_names.insert(b_san.clone());
                                        }
                                        plan.struct_names.insert(clean);
                                        plan.struct_names.insert(b_san);
                                    }
                                    continue;
                                }

                                if let Some((bname, fn_id)) = extract_leaf_closure_def(l) {
                                    if let Some((_, fn_n)) = parse_extend_func_name(bname) {
                                        plan.suppressed_let_names.insert(sanitize(fn_n));
                                        plan.suppressed_let_names.insert(sanitize(bname));
                                    }
                                    if let Some(emitted_fn) =
                                        inspector.classify_top_closure(fn_id, bname)
                                    {
                                        plan.has_arkui_construct = true;
                                        let b_san = sanitize(bname);
                                        plan.struct_names.insert(emitted_fn.clone());
                                        plan.struct_names.insert(b_san.clone());
                                        plan.arkui_closure_funcs
                                            .insert(bname.to_string(), (fn_id, emitted_fn.clone()));
                                        plan.arkui_closure_funcs.insert(b_san, (fn_id, emitted_fn));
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
                                    && let Some(t) =
                                        extract_entry_registration_with(e, env, |rfid| {
                                            inspector.extract_route_closure_target(rfid)
                                        })
                                {
                                    plan.entry_targets.insert(t);
                                    collect_expr_raw_idents(e, &mut estack, &mut plan.dead_temps);
                                    if let Expr::Call { args, .. } = e {
                                        for a in args {
                                            collect_expr_raw_idents(
                                                resolve_expr(a, env),
                                                &mut estack,
                                                &mut plan.dead_temps,
                                            );
                                        }
                                    }
                                }
                            }
                            cur_path.pop();
                        }
                        SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                            if next_idx < seq.len() {
                                nstack.push(Pass1Step::ContinueSeq { seq, next_idx });
                            }
                            nstack.push(Pass1Step::EnterSeq {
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
                                nstack.push(Pass1Step::ContinueSeq { seq, next_idx });
                            }
                            if let Some(fin) = finally {
                                nstack.push(Pass1Step::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1 + catches.len()),
                                    seq: fin,
                                });
                            }
                            for (ci, c) in catches.iter().enumerate().rev() {
                                nstack.push(Pass1Step::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1 + ci),
                                    seq: &c.body,
                                });
                            }
                            nstack.push(Pass1Step::EnterSeq {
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

    // Pass 2: collect prototype aliases, object property stores (for `Object.defineProperty`
    // descriptors), prototype-overflow methods, `DefineGetterSetter`, and `Object.defineProperty`.
    let mut obj_prop_stores: BTreeMap<String, Vec<(String, Expr)>> = BTreeMap::new();
    let mut proto_candidates: Vec<(String, String)> = Vec::new();
    walk_leaves_with_overlay(nodes, &plan.overlay, &mut |leaf| {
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
            proto_candidates.push((pname.to_string(), cls_key));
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
    for (pname, cls_key) in proto_candidates {
        let p_san = sanitize(&pname);
        plan.proto_to_class.insert(pname, cls_key.clone());
        plan.proto_to_class.insert(p_san, cls_key);
    }

    // Collect prototype-overflow methods, `DefineGetterSetter`, and `Object.defineProperty`
    // using local accumulators so `&plan.overlay` remains immutably borrowed during traversal.
    let mut new_extra_members: Vec<(String, ExtraClassMember)> = Vec::new();
    let mut new_dead_temps: BTreeSet<String> = BTreeSet::new();
    let mut new_consumed_desc_objs: BTreeSet<String> = BTreeSet::new();
    walk_leaves_with_overlay(nodes, &plan.overlay, &mut |leaf| match leaf {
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
                new_extra_members.push((
                    cls_var,
                    ExtraClassMember {
                        name: name.clone(),
                        func: *mfid,
                        kind: None,
                    },
                ));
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
                        new_dead_temps.insert(id);
                    }
                }
                if let Some(pname) = string_lit(Some(key), env) {
                    if let Expr::Closure { body: gfid, .. } = resolve_expr(getter, env) {
                        new_extra_members.push((
                            cls_var.clone(),
                            ExtraClassMember {
                                name: pname.clone(),
                                func: *gfid,
                                kind: Some(FunctionKind::Getter),
                            },
                        ));
                    }
                    if let Expr::Closure { body: sfid, .. } = resolve_expr(setter, env) {
                        new_extra_members.push((
                            cls_var,
                            ExtraClassMember {
                                name: pname,
                                func: *sfid,
                                kind: Some(FunctionKind::Setter),
                            },
                        ));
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
                    for item in extracted {
                        new_extra_members.push((cls_var.clone(), item));
                    }
                    let mut desc_estack: Vec<&Expr> = Vec::new();
                    if let Some(dvar) = raw_ident_of(desc_e) {
                        if let Some(stores) = obj_prop_stores.get(&dvar) {
                            for (_, sv) in stores {
                                collect_expr_raw_idents(sv, &mut desc_estack, &mut new_dead_temps);
                            }
                        }
                        new_consumed_desc_objs.insert(dvar.clone());
                        new_dead_temps.insert(dvar);
                    }
                    collect_expr_raw_idents(
                        resolve_expr(desc_e, env),
                        &mut desc_estack,
                        &mut new_dead_temps,
                    );
                    if let Some(kvar) = raw_ident_of(key_e) {
                        new_dead_temps.insert(kvar);
                    }
                }
            }
        }
        _ => {}
    });
    for (cls_var, item) in new_extra_members {
        let list = plan.extra_members.entry(cls_var).or_default();
        let dup = match item.kind {
            None => list
                .iter()
                .any(|m| m.name == item.name || m.func == item.func),
            Some(_) => list.iter().any(|m| m.func == item.func),
        };
        if !dup {
            list.push(item);
        }
    }
    plan.dead_temps.extend(new_dead_temps);
    plan.consumed_desc_objs.extend(new_consumed_desc_objs);

    // Pass 3: collect identifier/temp references across all SURVIVING statements
    // and control-flow headers so live `const t = undefined;` or pure-setup
    // declarations are never stripped while still referenced.
    collect_surviving_main_uses(nodes, env, plan);
}

pub(super) fn is_pure_rethrow_catch_body(
    catch_body: &[SNode],
    catch_binding: Option<&str>,
) -> bool {
    is_pure_rethrow_catch_body_with_overlay(
        catch_body,
        &[],
        false,
        &MainBodyOverlay::default(),
        catch_binding,
    )
}

fn is_pure_rethrow_catch_body_with_overlay(
    catch_body: &[SNode],
    catch_path: &[usize],
    in_dec: bool,
    overlay: &MainBodyOverlay,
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
    let is_alias = |aliases: &BTreeSet<String>, id: &str| -> bool {
        aliases.contains(id) || aliases.contains(sanitize_cow(id).as_ref())
    };
    let is_cb_name =
        |name: &str| -> bool { name == cb || sanitize_cow(name).as_ref() == cb_san.as_str() };

    enum RethrowStep<'a> {
        ContinueSeq(&'a [SNode], usize),
        PopPath(usize),
    }

    let mut saw_rethrow = false;
    let mut cur_path: Vec<usize> = catch_path.to_vec();
    let mut stack: Vec<RethrowStep<'_>> = vec![RethrowStep::ContinueSeq(catch_body, 0)];
    while let Some(step) = stack.pop() {
        match step {
            RethrowStep::PopPath(len) => cur_path.truncate(len),
            RethrowStep::ContinueSeq(seq, idx) => {
                if idx >= seq.len() {
                    continue;
                }
                stack.push(RethrowStep::ContinueSeq(seq, idx + 1));
                if in_dec && overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                    continue;
                }
                match &seq[idx] {
                    SNode::Block(inner) => {
                        let saved = cur_path.len();
                        cur_path.push(idx);
                        stack.push(RethrowStep::PopPath(saved));
                        stack.push(RethrowStep::ContinueSeq(inner, 0));
                    }
                    SNode::Stmts(leaves) => {
                        cur_path.push(idx);
                        for (li, raw_l) in leaves.iter().enumerate() {
                            let Some(l) = overlay.effective_leaf_at(&cur_path, in_dec, li, raw_l)
                            else {
                                continue;
                            };
                            if saw_rethrow {
                                if matches!(l, Leaf::Raw(Stmt::Elided { .. })) {
                                    continue;
                                }
                                return false;
                            }
                            match l {
                                Leaf::Raw(Stmt::CatchBind { name }) => {
                                    if !is_cb_name(name) {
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
                                    let is_cb_copy = raw_ident_of(init)
                                        .is_some_and(|id| is_alias(&aliases, &id));
                                    if is_cb_copy {
                                        aliases.insert(name.clone());
                                        aliases.insert(sanitize(name));
                                    } else if matches!(init, Expr::Lit(_)) && !is_cb_name(name) {
                                        aliases.remove(name);
                                        aliases.remove(sanitize_cow(name).as_ref());
                                    } else {
                                        return false;
                                    }
                                }
                                Leaf::Decl {
                                    name, value: None, ..
                                } if !is_cb_name(name) => {
                                    aliases.remove(name);
                                    aliases.remove(sanitize_cow(name).as_ref());
                                }
                                Leaf::Raw(Stmt::Throw(v))
                                    if raw_ident_of(v)
                                        .is_some_and(|id| is_alias(&aliases, &id)) =>
                                {
                                    saw_rethrow = true;
                                }
                                _ => return false,
                            }
                        }
                        cur_path.pop();
                    }
                    _ => return false,
                }
            }
        }
    }
    saw_rethrow
}

#[inline]
fn seq_has_arkui_activity(
    active_seqs: &DetHashSet<(usize, usize, bool)>,
    seq: &[SNode],
    in_dec: bool,
) -> bool {
    !seq.is_empty() && active_seqs.contains(&(seq.as_ptr() as usize, seq.len(), in_dec))
}

fn precompute_active_arkui_seqs(
    root_nodes: &[SNode],
    env: &BTreeMap<String, Expr>,
    plan: &MainArkUiPlan,
) -> DetHashSet<(usize, usize, bool)> {
    struct ActFrame<'a> {
        seq: &'a [SNode],
        next_idx: usize,
        in_dec: bool,
        enter_seg_a: Option<usize>,
        enter_seg_b: Option<usize>,
        entered: bool,
        saved_path_len: usize,
        parent_stack_idx: Option<usize>,
        active: bool,
    }

    let mut active_seqs: DetHashSet<(usize, usize, bool)> = DetHashSet::default();
    if root_nodes.is_empty() {
        return active_seqs;
    }
    let mut cur_path: Vec<usize> = Vec::new();
    let mut stack: Vec<ActFrame<'_>> = vec![ActFrame {
        seq: root_nodes,
        next_idx: 0,
        in_dec: true,
        enter_seg_a: None,
        enter_seg_b: None,
        entered: true,
        saved_path_len: 0,
        parent_stack_idx: None,
        active: false,
    }];

    'frames: while let Some(mut frame) = stack.pop() {
        if !frame.entered {
            frame.saved_path_len = cur_path.len();
            if let Some(a) = frame.enter_seg_a {
                cur_path.push(a);
            }
            if let Some(b) = frame.enter_seg_b {
                cur_path.push(b);
            }
            frame.entered = true;
        }
        while frame.next_idx < frame.seq.len() {
            let idx = frame.next_idx;
            frame.next_idx += 1;
            if frame.in_dec && plan.overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                continue;
            }
            match &frame.seq[idx] {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if is_finalize_construction_polyfill(cond, then, otherwise, env) {
                        frame.active = true;
                        continue;
                    }
                    if !then.is_empty() || !otherwise.is_empty() {
                        let p_idx = stack.len();
                        stack.push(frame);
                        if !otherwise.is_empty() {
                            stack.push(ActFrame {
                                seq: otherwise,
                                next_idx: 0,
                                in_dec: false,
                                enter_seg_a: Some(idx),
                                enter_seg_b: Some(1),
                                entered: false,
                                saved_path_len: 0,
                                parent_stack_idx: Some(p_idx),
                                active: false,
                            });
                        }
                        if !then.is_empty() {
                            stack.push(ActFrame {
                                seq: then,
                                next_idx: 0,
                                in_dec: false,
                                enter_seg_a: Some(idx),
                                enter_seg_b: Some(0),
                                entered: false,
                                saved_path_len: 0,
                                parent_stack_idx: Some(p_idx),
                                active: false,
                            });
                        }
                        continue 'frames;
                    }
                }
                SNode::Stmts(leaves) => {
                    if frame.active {
                        continue;
                    }
                    cur_path.push(idx);
                    for (li, raw_l) in leaves.iter().enumerate() {
                        let Some(l) =
                            plan.overlay
                                .effective_leaf_at(&cur_path, frame.in_dec, li, raw_l)
                        else {
                            continue;
                        };
                        if let Some((bname, Expr::Class { name: cname, .. })) =
                            extract_leaf_class_def(l)
                            && (plan.arkui_classes.contains_key(bname)
                                || plan.arkui_classes.contains_key(cname))
                        {
                            frame.active = true;
                            break;
                        }
                        if let Some((bname, _)) = extract_leaf_closure_def(l)
                            && plan.arkui_closure_funcs.contains_key(bname)
                        {
                            frame.active = true;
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
                            frame.active = true;
                            break;
                        }
                    }
                    cur_path.pop();
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } if !b.is_empty() => {
                    let in_dec = frame.in_dec;
                    let p_idx = stack.len();
                    stack.push(frame);
                    stack.push(ActFrame {
                        seq: b,
                        next_idx: 0,
                        in_dec,
                        enter_seg_a: Some(idx),
                        enter_seg_b: None,
                        entered: false,
                        saved_path_len: 0,
                        parent_stack_idx: Some(p_idx),
                        active: false,
                    });
                    continue 'frames;
                }
                SNode::Try { body: b, .. } if !b.is_empty() => {
                    let in_dec = frame.in_dec;
                    let p_idx = stack.len();
                    stack.push(frame);
                    stack.push(ActFrame {
                        seq: b,
                        next_idx: 0,
                        in_dec,
                        enter_seg_a: Some(idx),
                        enter_seg_b: Some(0),
                        entered: false,
                        saved_path_len: 0,
                        parent_stack_idx: Some(p_idx),
                        active: false,
                    });
                    continue 'frames;
                }
                _ => {}
            }
        }
        cur_path.truncate(frame.saved_path_len);
        if frame.active && !frame.seq.is_empty() {
            active_seqs.insert((frame.seq.as_ptr() as usize, frame.seq.len(), frame.in_dec));
            if let Some(p_idx) = frame.parent_stack_idx
                && let Some(parent) = stack.get_mut(p_idx)
            {
                parent.active = true;
            }
        }
    }
    active_seqs
}

#[allow(
    clippy::too_many_arguments,
    reason = "unwrappable-try predicate threads body, catch clauses, path coordinates, decoratability flag, precomputed activity set, and plan"
)]
fn is_unwrappable_arkts_init_try(
    body: &[SNode],
    try_node_path: &[usize],
    in_dec: bool,
    catches: &[CatchClause],
    finally: Option<&Vec<SNode>>,
    active_seqs: &DetHashSet<(usize, usize, bool)>,
    plan: &MainArkUiPlan,
) -> bool {
    if finally.is_some() || catches.is_empty() || !seq_has_arkui_activity(active_seqs, body, in_dec)
    {
        return false;
    }
    let mut cp = Vec::with_capacity(try_node_path.len() + 1);
    cp.extend_from_slice(try_node_path);
    for (ci, c) in catches.iter().enumerate() {
        cp.truncate(try_node_path.len());
        cp.push(1 + ci);
        if !is_pure_rethrow_catch_body_with_overlay(
            &c.body,
            &cp,
            in_dec,
            &plan.overlay,
            c.binding.as_deref(),
        ) {
            return false;
        }
    }
    true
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

fn collect_expr_raw_idents<'a>(
    root: &'a Expr,
    estack: &mut Vec<&'a Expr>,
    out: &mut BTreeSet<String>,
) {
    estack.clear();
    estack.push(root);
    while let Some(cur) = estack.pop() {
        match cur {
            Expr::Ident(s) | Expr::Temp { name: s, .. } if !out.contains(s.as_str()) => {
                out.insert(s.clone());
            }
            _ => {}
        }
        push_expr_children(cur, estack);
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
    enum SurvStep<'a> {
        ContinueSeq {
            seq: &'a [SNode],
            next_idx: usize,
            in_arkui_scope: bool,
            in_dec: bool,
        },
        EnterSeq {
            seg_a: usize,
            seg_b: Option<usize>,
            seq: &'a [SNode],
            in_arkui_scope: bool,
            in_dec: bool,
        },
        PopPath(usize),
    }

    let active_seqs = precompute_active_arkui_seqs(nodes, env, plan);
    let mut estack: Vec<&Expr> = Vec::new();
    let mut candidate_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut cur_path: Vec<usize> = Vec::new();
    let mut nstack: Vec<SurvStep<'_>> = vec![SurvStep::ContinueSeq {
        seq: nodes,
        next_idx: 0,
        in_arkui_scope: true,
        in_dec: true,
    }];
    while let Some(step) = nstack.pop() {
        match step {
            SurvStep::PopPath(len) => cur_path.truncate(len),
            SurvStep::EnterSeq {
                seg_a,
                seg_b,
                seq: sub_seq,
                in_arkui_scope,
                in_dec,
            } => {
                let saved = cur_path.len();
                cur_path.push(seg_a);
                if let Some(b) = seg_b {
                    cur_path.push(b);
                }
                nstack.push(SurvStep::PopPath(saved));
                nstack.push(SurvStep::ContinueSeq {
                    seq: sub_seq,
                    next_idx: 0,
                    in_arkui_scope,
                    in_dec,
                });
            }
            SurvStep::ContinueSeq {
                seq: slice,
                mut next_idx,
                in_arkui_scope,
                in_dec,
            } => {
                while next_idx < slice.len() {
                    let idx = next_idx;
                    next_idx += 1;
                    if in_dec && plan.overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                        continue;
                    }
                    match &slice[idx] {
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
                            collect_expr_raw_idents(cond, &mut estack, &mut plan.live_idents);
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(1),
                                seq: otherwise,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: then,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            break;
                        }
                        SNode::Stmts(leaves) => {
                            cur_path.push(idx);
                            for (li, raw_l) in leaves.iter().enumerate() {
                                let Some(l) =
                                    plan.overlay.effective_leaf_at(&cur_path, in_dec, li, raw_l)
                                else {
                                    continue;
                                };
                                if in_arkui_scope {
                                    if leaf_is_handled_at_arkui_scope(l, env, plan) {
                                        continue;
                                    }
                                    if let Some((name, value)) =
                                        is_candidate_dead_setup_decl(l, env, plan)
                                    {
                                        let mut deps = BTreeSet::new();
                                        collect_expr_raw_idents(value, &mut estack, &mut deps);
                                        candidate_deps.insert(name.to_string(), deps);
                                        continue;
                                    }
                                }
                                for e in leaf_exprs(l) {
                                    collect_expr_raw_idents(e, &mut estack, &mut plan.live_idents);
                                }
                            }
                            cur_path.pop();
                        }
                        SNode::Block(body) | SNode::Labeled { body, .. } => {
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: None,
                                seq: body,
                                in_arkui_scope,
                                in_dec,
                            });
                            break;
                        }
                        SNode::While { cond, body, .. } => {
                            if let Some(c) = cond {
                                collect_expr_raw_idents(c, &mut estack, &mut plan.live_idents);
                            }
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            break;
                        }
                        SNode::DoWhile { body, cond, .. } => {
                            collect_expr_raw_idents(cond, &mut estack, &mut plan.live_idents);
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            break;
                        }
                        SNode::ForOf { iter, body, .. } => {
                            collect_expr_raw_idents(iter, &mut estack, &mut plan.live_idents);
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            break;
                        }
                        SNode::ForIn { obj, body, .. } => {
                            collect_expr_raw_idents(obj, &mut estack, &mut plan.live_idents);
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                                in_arkui_scope: false,
                                in_dec: false,
                            });
                            break;
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            cur_path.push(idx);
                            let unwrap = in_arkui_scope
                                && is_unwrappable_arkts_init_try(
                                    body,
                                    &cur_path,
                                    in_dec,
                                    catches,
                                    finally.as_ref(),
                                    &active_seqs,
                                    plan,
                                );
                            cur_path.pop();
                            let has_inner_arkui =
                                !unwrap && seq_has_arkui_activity(&active_seqs, body, in_dec);
                            if next_idx < slice.len() {
                                nstack.push(SurvStep::ContinueSeq {
                                    seq: slice,
                                    next_idx,
                                    in_arkui_scope,
                                    in_dec,
                                });
                            }
                            if !unwrap {
                                if let Some(fin) = finally {
                                    nstack.push(SurvStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + catches.len()),
                                        seq: fin,
                                        in_arkui_scope: false,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in catches.iter().enumerate().rev() {
                                    nstack.push(SurvStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + ci),
                                        seq: &c.body,
                                        in_arkui_scope: false,
                                        in_dec,
                                    });
                                }
                            }
                            nstack.push(SurvStep::EnterSeq {
                                seg_a: idx,
                                seg_b: Some(0),
                                seq: body,
                                in_arkui_scope: unwrap || has_inner_arkui,
                                in_dec,
                            });
                            break;
                        }
                        SNode::Switch { disc, cases } => {
                            collect_expr_raw_idents(disc, &mut estack, &mut plan.live_idents);
                            for c in cases {
                                for t in &c.tests {
                                    collect_expr_raw_idents(t, &mut estack, &mut plan.live_idents);
                                }
                            }
                            if !cases.is_empty() {
                                if next_idx < slice.len() {
                                    nstack.push(SurvStep::ContinueSeq {
                                        seq: slice,
                                        next_idx,
                                        in_arkui_scope,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in cases.iter().enumerate().rev() {
                                    nstack.push(SurvStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(ci),
                                        seq: &c.body,
                                        in_arkui_scope: false,
                                        in_dec: false,
                                    });
                                }
                                break;
                            }
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                    }
                }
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

#[allow(
    clippy::too_many_arguments,
    reason = "verbatim node helper threads emitter, overlay, path coordinates, decoratability flag, node, indentation, and output buffer"
)]
fn emit_verbatim_node_with_overlay(
    em: &mut Emitter<'_>,
    overlay: &MainBodyOverlay,
    parent_path: &[usize],
    in_dec: bool,
    idx: usize,
    node: &SNode,
    indent: usize,
    out: &mut String,
) {
    if !overlay.subtree_has_edits(parent_path, in_dec, idx, node) {
        em.emit_node(node, indent, out);
    } else if let Some(mat) = overlay.materialize_node(parent_path, in_dec, idx, node) {
        em.emit_node(&mat, indent, out);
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
            seq: &'a [SNode],
            idx: usize,
            in_dec: bool,
            indent: usize,
            in_unwrapped_init_try: bool,
        },
        EmitNodesVerbatim {
            slice: &'a [SNode],
            in_dec: bool,
            indent: usize,
        },
        PushPath(usize, Option<usize>),
        PopPath(usize),
        Raw(String),
    }

    let active_seqs = precompute_active_arkui_seqs(root_nodes, env, plan);
    let mut cur_path: Vec<usize> = Vec::new();
    let mut tasks = vec![Task::Nodes {
        seq: root_nodes,
        idx: 0,
        in_dec: true,
        indent: root_indent,
        in_unwrapped_init_try: false,
    }];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Raw(s) => out.push_str(&s),
            Task::PushPath(seg_a, seg_b) => {
                cur_path.push(seg_a);
                if let Some(b) = seg_b {
                    cur_path.push(b);
                }
            }
            Task::PopPath(len) => cur_path.truncate(len),
            Task::EmitNodesVerbatim {
                slice,
                in_dec,
                indent,
            } => {
                if !plan.overlay.seq_has_edits(&cur_path, in_dec, slice) {
                    em.emit_nodes(slice, indent, out);
                } else {
                    let mat = plan.overlay.materialize_seq(&cur_path, in_dec, slice);
                    em.emit_nodes(&mat, indent, out);
                }
            }
            Task::Nodes {
                seq,
                idx,
                in_dec,
                indent,
                in_unwrapped_init_try,
            } => {
                if idx >= seq.len() {
                    continue;
                }
                if idx + 1 < seq.len() {
                    tasks.push(Task::Nodes {
                        seq,
                        idx: idx + 1,
                        in_dec,
                        indent,
                        in_unwrapped_init_try,
                    });
                }
                if in_dec && plan.overlay.dec_plan.is_consumed_node_at(&cur_path, idx) {
                    continue;
                }
                let n = &seq[idx];
                let pad = "  ".repeat(indent);
                match n {
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } if is_finalize_construction_polyfill(cond, then, otherwise, env) => {}
                    SNode::Stmts(leaves) => {
                        cur_path.push(idx);
                        for (li, raw_l) in leaves.iter().enumerate() {
                            if let Some(l) =
                                plan.overlay.effective_leaf_at(&cur_path, in_dec, li, raw_l)
                            {
                                emit_arkui_main_leaf(em, l, &pad, indent, env, plan, out);
                            }
                        }
                        cur_path.pop();
                    }
                    SNode::Block(body) => {
                        let saved = cur_path.len();
                        let has_act = seq_has_arkui_activity(&active_seqs, body, in_dec);
                        if has_act {
                            tasks.push(Task::PopPath(saved));
                            tasks.push(Task::Nodes {
                                seq: body,
                                idx: 0,
                                in_dec,
                                indent,
                                in_unwrapped_init_try: false,
                            });
                            tasks.push(Task::PushPath(idx, None));
                        } else {
                            emit_verbatim_node_with_overlay(
                                em,
                                &plan.overlay,
                                &cur_path,
                                in_dec,
                                idx,
                                n,
                                indent,
                                out,
                            );
                        }
                    }
                    SNode::Labeled { label, body } => {
                        let saved = cur_path.len();
                        let has_act = seq_has_arkui_activity(&active_seqs, body, in_dec);
                        if has_act {
                            out.push_str(&format!("{pad}{label}: {{\n"));
                            tasks.push(Task::Raw(format!("{pad}}}\n")));
                            tasks.push(Task::PopPath(saved));
                            tasks.push(Task::Nodes {
                                seq: body,
                                idx: 0,
                                in_dec,
                                indent: indent + 1,
                                in_unwrapped_init_try: false,
                            });
                            tasks.push(Task::PushPath(idx, None));
                        } else {
                            emit_verbatim_node_with_overlay(
                                em,
                                &plan.overlay,
                                &cur_path,
                                in_dec,
                                idx,
                                n,
                                indent,
                                out,
                            );
                        }
                    }
                    SNode::Try {
                        body,
                        catches,
                        note,
                        finally,
                    } => {
                        let saved = cur_path.len();
                        cur_path.push(idx);
                        let unwrap_try = is_unwrappable_arkts_init_try(
                            body,
                            &cur_path,
                            in_dec,
                            catches,
                            finally.as_ref(),
                            &active_seqs,
                            plan,
                        );
                        cur_path.pop();
                        let has_act =
                            !unwrap_try && seq_has_arkui_activity(&active_seqs, body, in_dec);
                        if unwrap_try {
                            tasks.push(Task::PopPath(saved));
                            tasks.push(Task::Nodes {
                                seq: body,
                                idx: 0,
                                in_dec,
                                indent,
                                in_unwrapped_init_try: true,
                            });
                            tasks.push(Task::PushPath(idx, Some(0)));
                        } else if has_act {
                            if let Some(note) = note {
                                out.push_str(&format!("{pad}/* {note} */\n"));
                            }
                            out.push_str(&format!("{pad}try {{\n"));
                            tasks.push(Task::Raw(format!("{pad}}}\n")));
                            if let Some(fin) = finally {
                                tasks.push(Task::PopPath(saved));
                                tasks.push(Task::EmitNodesVerbatim {
                                    slice: fin,
                                    in_dec,
                                    indent: indent + 1,
                                });
                                tasks.push(Task::PushPath(idx, Some(1 + catches.len())));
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
                                    for (ri, extra) in rest_catches.iter().enumerate().rev() {
                                        tasks.push(Task::PopPath(saved));
                                        tasks.push(Task::EmitNodesVerbatim {
                                            slice: &extra.body,
                                            in_dec,
                                            indent: indent + 1,
                                        });
                                        tasks.push(Task::PushPath(idx, Some(2 + ri)));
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
                                    tasks.push(Task::PopPath(saved));
                                    tasks.push(Task::EmitNodesVerbatim {
                                        slice: &first_catch.body,
                                        in_dec,
                                        indent: indent + 1,
                                    });
                                    tasks.push(Task::PushPath(idx, Some(1)));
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
                            tasks.push(Task::PopPath(saved));
                            tasks.push(Task::Nodes {
                                seq: body,
                                idx: 0,
                                in_dec,
                                indent: indent + 1,
                                in_unwrapped_init_try: false,
                            });
                            tasks.push(Task::PushPath(idx, Some(0)));
                        } else {
                            emit_verbatim_node_with_overlay(
                                em,
                                &plan.overlay,
                                &cur_path,
                                in_dec,
                                idx,
                                n,
                                indent,
                                out,
                            );
                        }
                    }
                    SNode::Honest(note) => {
                        let belongs_to_unwrapped_init_try = note.starts_with("try region ")
                            && (in_unwrapped_init_try || {
                                let mut next_i = idx + 1;
                                while next_i < seq.len()
                                    && plan.overlay.node_is_elided(
                                        &cur_path,
                                        in_dec,
                                        next_i,
                                        &seq[next_i],
                                    )
                                {
                                    next_i += 1;
                                }
                                seq.get(next_i).is_some_and(|rn| match rn {
                                    SNode::Try {
                                        body,
                                        catches,
                                        finally,
                                        ..
                                    } => {
                                        cur_path.push(next_i);
                                        let res = is_unwrappable_arkts_init_try(
                                            body,
                                            &cur_path,
                                            in_dec,
                                            catches,
                                            finally.as_ref(),
                                            &active_seqs,
                                            plan,
                                        );
                                        cur_path.pop();
                                        res
                                    }
                                    _ => false,
                                })
                            });
                        if !belongs_to_unwrapped_init_try {
                            out.push_str(&format!("{pad}/* {note} */\n"));
                        }
                    }
                    _ => emit_verbatim_node_with_overlay(
                        em,
                        &plan.overlay,
                        &cur_path,
                        in_dec,
                        idx,
                        n,
                        indent,
                        out,
                    ),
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
        let cls_decs = lookup_merged_class_decorators(&plan.overlay.dec_plan, bname, cname);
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

    #[test]
    fn non_cloning_overlay_matches_cloned_strip_consumed_byte_for_byte() {
        use erek_decompile::sugar::{ArrayElem, ClassMember, MemberAttrs};
        use erek_ir::op::{CmpOp, UnOp};

        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/OverlayParity;",
            Vec::new(),
        );
        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main, Op::Return { value: None });

        // `DashView` constructor (`this.__ob_count = 0;`) + `initialRender` + `total` getter.
        let (f_dash_ctor, b_dctor) = add_fn_in_class(&mut m, cid, "DashView", FuncRole::Normal, 1);
        let p_dthis = m.functions[f_dash_ctor.index()].params[0];
        let s_ob_cnt = m.sym.intern("__ob_count");
        let c0 = m.consts.push(Const::Int32(0));
        let v0 = emit_val(&mut m, b_dctor, Op::LoadConst(c0));
        emit_void(
            &mut m,
            b_dctor,
            Op::StoreProp {
                object: p_dthis,
                name: s_ob_cnt,
                value: v0,
            },
        );
        emit_void(
            &mut m,
            b_dctor,
            Op::Return {
                value: Some(p_dthis),
            },
        );

        let (f_dash_render, b_dren) =
            add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_dash_render, b_dren, "dash");

        let (f_dash_total, b_dtot) = add_fn_in_class(&mut m, cid, "total", FuncRole::Normal, 1);
        let p_tthis = m.functions[f_dash_total.index()].params[0];
        let v_cnt = emit_val(
            &mut m,
            b_dtot,
            Op::LoadProp {
                object: p_tthis,
                name: s_ob_cnt,
            },
        );
        emit_void(&mut m, b_dtot, Op::Return { value: Some(v_cnt) });

        // `StoreModel` constructor (`this.__ob_score = 1;`) + `onScoreChange` `@Monitor` method.
        let (f_store_ctor, b_sctor) =
            add_fn_in_class(&mut m, cid, "StoreModel", FuncRole::Normal, 1);
        let p_sthis = m.functions[f_store_ctor.index()].params[0];
        let s_ob_score = m.sym.intern("__ob_score");
        let c1 = m.consts.push(Const::Int32(1));
        let v1 = emit_val(&mut m, b_sctor, Op::LoadConst(c1));
        emit_void(
            &mut m,
            b_sctor,
            Op::StoreProp {
                object: p_sthis,
                name: s_ob_score,
                value: v1,
            },
        );
        emit_void(
            &mut m,
            b_sctor,
            Op::Return {
                value: Some(p_sthis),
            },
        );

        let (f_store_mon, b_smon) =
            add_fn_in_class(&mut m, cid, "onScoreChange", FuncRole::Normal, 2);
        emit_void(&mut m, b_smon, Op::Return { value: None });

        // `PlainBox` non-ArkUI decorated class inside a sibling `Block` (exercising verbatim
        // subtree overlay materialization when a non-ArkUI `Block` has TS decorator edits).
        let (f_plain_ctor, b_pctor) = add_fn_in_class(&mut m, cid, "PlainBox", FuncRole::Normal, 1);
        emit_void(&mut m, b_pctor, Op::Return { value: None });

        // `registerNamedRoute(() => new DashView())` closure.
        let (f_route_cb, b_rcb) = add_fn_in_class(&mut m, cid, "", FuncRole::Normal, 1);
        let s_dash = m.sym.intern("DashView");
        let v_dash_g = emit_val(
            &mut m,
            b_rcb,
            Op::TryGetGlobal {
                name: s_dash,
                default: None,
            },
        );
        let v_new_dash = emit_val(
            &mut m,
            b_rcb,
            Op::Call {
                callee: v_dash_g,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b_rcb,
            Op::Return {
                value: Some(v_new_dash),
            },
        );

        let (f_noop, b_noop) = add_fn_in_class(&mut m, cid, "noopDec", FuncRole::Normal, 4);
        emit_void(&mut m, b_noop, Op::Return { value: None });

        let empty_arr_cid = m.consts.push_array([]);
        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let vid = |n: u32| ValueId::new(n);
        let ident = |s: &str| Expr::Ident(s.to_string());
        let str_e = |s: &str| Expr::Lit(Lit::String(s.to_string()));
        let prop_e = |obj: Expr, name: &str| Expr::PropName {
            object: Box::new(obj),
            name: name.to_string(),
            dot_legal: true,
        };

        // Build structured `raw_body` covering:
        // 1. `Honest("try region 0..1")` followed by an `SNode::Stmts` containing ONLY a dead
        //    local `__decorate` helper declaration, followed by an unwrappable ArkTS init `Try`!
        // 2. Inside the unwrappable `Try`:
        //    - `SNode::If` (`finalizeConstruction` polyfill),
        //    - `SNode::Block` with single-use temp class fold (`const _tmpDash = class ...; DashView = _tmpDash`),
        //      chained V2 decorators (`__ReusableV2_Inner_Decorator__` + `ComponentV2`),
        //      `Computed(DashView.prototype, "total", desc)` 3-arg member decorator, and
        //      `registerNamedRoute(() => new DashView())`.
        // 3. A non-unwrapped `SNode::Try` (real `catch (err) { logErr(err); }`) wrapping
        //    `StoreModel` (single-root `LexStore` class + `tslib` `__decorate` for `@Trace`,
        //    `@Monitor("score")`, and `@ObservedV2`) plus a non-ArkUI `SNode::Block` with a
        //    consumed inline decorator `If` (`if (_r) Object.defineProperty(...)`).
        let polyfill_if = SNode::If {
            cond: Expr::Unary {
                op: UnOp::LogicalNot,
                operand: Box::new(Expr::Compare {
                    op: CmpOp::In,
                    left: Box::new(str_e("finalizeConstruction")),
                    right: Box::new(prop_e(ident("ViewV2"), "prototype")),
                }),
            },
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(prop_e(ident("Reflect"), "set")),
                this: Some(Box::new(ident("Reflect"))),
                args: vec![
                    prop_e(ident("ViewV2"), "prototype"),
                    str_e("finalizeConstruction"),
                    Expr::Closure {
                        body: f_noop,
                        name: String::new(),
                        kind: FunctionKind::Arrow,
                        captures: Vec::new(),
                    },
                ],
                kind: CallKind::Direct,
            }))])],
            otherwise: Vec::new(),
        };

        let dash_cls_expr = Expr::Class {
            ctor: f_dash_ctor,
            name: "_".to_string(),
            heritage: Some(Box::new(ident("ViewV2"))),
            member_buffer: empty_arr_cid,
            members: vec![
                ClassMember {
                    name: "initialRender".to_string(),
                    func: f_dash_render,
                    attrs: None,
                },
                ClassMember {
                    name: "total".to_string(),
                    func: f_dash_total,
                    attrs: Some(MemberAttrs {
                        is_static: false,
                        kind: FunctionKind::Getter,
                    }),
                },
            ],
            sendable: false,
        };

        let inner_dash_block = SNode::Block(vec![SNode::Stmts(vec![
            Leaf::Raw(Stmt::Declare {
                name: "_tmpDash".to_string(),
                mutable: false,
                value: dash_cls_expr,
                value_id: vid(1),
            }),
            Leaf::Assign {
                target: "DashView".to_string(),
                value: ident("_tmpDash"),
            },
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(ident("__decorate")),
                this: None,
                args: vec![
                    Expr::ArrayBuild {
                        elements: vec![
                            ArrayElem::Item(ident("__ReusableV2_Inner_Decorator__")),
                            ArrayElem::Item(ident("ComponentV2")),
                        ],
                    },
                    ident("DashView"),
                ],
                kind: CallKind::Direct,
            })),
            Leaf::Raw(Stmt::Declare {
                name: "dProto".to_string(),
                mutable: false,
                value: prop_e(ident("DashView"), "prototype"),
                value_id: vid(2),
            }),
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(ident("Computed")),
                this: None,
                args: vec![
                    ident("dProto"),
                    str_e("total"),
                    Expr::Call {
                        callee: Box::new(prop_e(ident("Object"), "getOwnPropertyDescriptor")),
                        this: Some(Box::new(ident("Object"))),
                        args: vec![ident("dProto"), str_e("total")],
                        kind: CallKind::Direct,
                    },
                ],
                kind: CallKind::Direct,
            })),
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(ident("registerNamedRoute")),
                this: None,
                args: vec![Expr::Closure {
                    body: f_route_cb,
                    name: String::new(),
                    kind: FunctionKind::Arrow,
                    captures: Vec::new(),
                }],
                kind: CallKind::Direct,
            })),
        ])]);

        let unwrappable_try = SNode::Try {
            body: vec![polyfill_if, inner_dash_block],
            catches: vec![CatchClause {
                binding: Some("e0".to_string()),
                type_classes: Vec::new(),
                body: vec![SNode::Stmts(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "e0".to_string(),
                    }),
                    Leaf::Raw(Stmt::Throw(ident("e0"))),
                ])],
            }],
            note: None,
            finally: None,
        };

        let store_cls_expr = Expr::Class {
            ctor: f_store_ctor,
            name: "StoreModel".to_string(),
            heritage: None,
            member_buffer: empty_arr_cid,
            members: vec![ClassMember {
                name: "onScoreChange".to_string(),
                func: f_store_mon,
                attrs: None,
            }],
            sendable: false,
        };

        let non_arkui_decorated_block = SNode::Block(vec![SNode::Stmts(vec![
            Leaf::Decl {
                name: "PlainBox".to_string(),
                mutable: true,
                value: Some(Expr::Class {
                    ctor: f_plain_ctor,
                    name: "PlainBox".to_string(),
                    heritage: None,
                    member_buffer: empty_arr_cid,
                    members: Vec::new(),
                    sendable: false,
                }),
            },
            Leaf::Assign {
                target: "PlainBox".to_string(),
                value: Expr::Call {
                    callee: Box::new(ident("__decorate")),
                    this: None,
                    args: vec![
                        Expr::ArrayBuild {
                            elements: vec![ArrayElem::Item(ident("CustomTsDec"))],
                        },
                        ident("PlainBox"),
                    ],
                    kind: CallKind::Direct,
                },
            },
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(ident("keepLive")),
                this: None,
                args: vec![ident("PlainBox")],
                kind: CallKind::Direct,
            })),
        ])]);

        let real_try = SNode::Try {
            body: vec![
                SNode::Stmts(vec![
                    Leaf::Decl {
                        name: "StoreModel".to_string(),
                        mutable: true,
                        value: Some(store_cls_expr),
                    },
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        callee: Box::new(ident("__decorate")),
                        this: None,
                        args: vec![
                            Expr::ArrayBuild {
                                elements: vec![ArrayElem::Item(ident("Trace"))],
                            },
                            prop_e(ident("StoreModel"), "prototype"),
                            str_e("score"),
                            Expr::Lit(Lit::Undefined),
                        ],
                        kind: CallKind::Direct,
                    })),
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        callee: Box::new(ident("__decorate")),
                        this: None,
                        args: vec![
                            Expr::ArrayBuild {
                                elements: vec![ArrayElem::Item(Expr::Call {
                                    callee: Box::new(ident("Monitor")),
                                    this: None,
                                    args: vec![str_e("score")],
                                    kind: CallKind::Direct,
                                })],
                            },
                            prop_e(ident("StoreModel"), "prototype"),
                            str_e("onScoreChange"),
                            Expr::Lit(Lit::Null),
                        ],
                        kind: CallKind::Direct,
                    })),
                    Leaf::Assign {
                        target: "StoreModel".to_string(),
                        value: Expr::Call {
                            callee: Box::new(ident("__decorate")),
                            this: None,
                            args: vec![
                                Expr::ArrayBuild {
                                    elements: vec![ArrayElem::Item(ident("ObservedV2"))],
                                },
                                ident("StoreModel"),
                            ],
                            kind: CallKind::Direct,
                        },
                    },
                ]),
                non_arkui_decorated_block,
            ],
            catches: vec![CatchClause {
                binding: Some("err".to_string()),
                type_classes: Vec::new(),
                body: vec![SNode::Stmts(vec![
                    Leaf::Raw(Stmt::CatchBind {
                        name: "err".to_string(),
                    }),
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        callee: Box::new(ident("reportError")),
                        this: None,
                        args: vec![ident("err")],
                        kind: CallKind::Direct,
                    })),
                ])],
            }],
            note: None,
            finally: None,
        };

        let raw_body = vec![
            SNode::Honest("try region 0..1".to_string()),
            SNode::Stmts(vec![Leaf::Raw(Stmt::Declare {
                name: "__decorate".to_string(),
                mutable: false,
                value: Expr::Closure {
                    body: f_noop,
                    name: "__decorate".to_string(),
                    kind: FunctionKind::Function,
                    captures: Vec::new(),
                },
                value_id: vid(0),
            })]),
            unwrappable_try,
            real_try,
        ];

        // Run both the non-cloning `MainBodyOverlay` pipeline and a reference
        // `raw_body.to_vec()` + `ClassDecoratorPlan::strip_consumed` clone pipeline!
        #[derive(Debug)]
        struct OverlayVsCloneProbe {
            main_fid: FuncId,
            raw_body: Vec<SNode>,
            out_overlay: Arc<Mutex<String>>,
            out_cloned_ref: Arc<Mutex<String>>,
        }
        impl DecompileExtension for OverlayVsCloneProbe {
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                _out: &mut String,
            ) -> bool {
                if func != self.main_fid {
                    return false;
                }
                if self.out_overlay.lock().unwrap().is_empty() {
                    let mut inspector = EmitterChildInspector { em };
                    let plan = build_main_arkui_plan_with_inspector(&self.raw_body, &mut inspector);
                    let mut buf = String::new();
                    emit_arkui_main_nodes(em, &self.raw_body, 0, &plan.env, &plan, &mut buf);
                    *self.out_overlay.lock().unwrap() = buf;
                } else {
                    // Reference `strip_consumed` clone path:
                    // 1. Strip `extract_ts_decorators` consumed nodes/leaves into `cloned`.
                    // 2. Run `supplement_arkui_decorators` against a fresh `ClassDecoratorPlan`
                    //    carrying ONLY `dec_plan.classes` (so already-stripped coordinates from
                    //    step 1 are NOT stripped a second time!), and strip any newly marked
                    //    void decorator leaves from `cloned`.
                    // 3. Scan & emit from `&cloned` with an empty overlay!
                    let mut cloned = self.raw_body.to_vec();
                    let dec_plan =
                        extract_ts_decorators(&cloned, KNOWN_VOID_ARKUI_CLASS_DECORATORS);
                    dec_plan.strip_consumed(&mut cloned);

                    let mut fresh_dec_plan = erek_decompile::sugar::ClassDecoratorPlan::default();
                    fresh_dec_plan.classes = dec_plan.classes;
                    let mut supp_ov = MainBodyOverlay {
                        dec_plan: fresh_dec_plan,
                        leaf_overrides: BTreeMap::new(),
                    };
                    let pre_env = collect_const_bindings_with_overlay(&cloned, &supp_ov);
                    let mut class_aliases = BTreeMap::new();
                    let mut consumed_alias_temps = BTreeSet::new();
                    let marked_void = supplement_arkui_decorators_with_overlay(
                        &cloned,
                        &pre_env,
                        &mut supp_ov,
                        &mut class_aliases,
                        &mut consumed_alias_temps,
                    );
                    if marked_void {
                        supp_ov.dec_plan.strip_consumed(&mut cloned);
                    }
                    let mut stripped_only_plan =
                        erek_decompile::sugar::ClassDecoratorPlan::default();
                    stripped_only_plan.classes = supp_ov.dec_plan.classes;
                    let stripped_only_ov = MainBodyOverlay {
                        dec_plan: stripped_only_plan,
                        leaf_overrides: BTreeMap::new(),
                    };
                    let env = collect_const_bindings_with_overlay(&cloned, &stripped_only_ov);
                    let mut plan = MainArkUiPlan {
                        overlay: stripped_only_ov,
                        class_aliases,
                        consumed_alias_temps,
                        ..MainArkUiPlan::default()
                    };
                    let mut inspector = EmitterChildInspector { em };
                    scan_main_body(&cloned, &env, &mut inspector, &mut plan);
                    plan.env = env;
                    let mut buf = String::new();
                    emit_arkui_main_nodes(em, &cloned, 0, &plan.env, &plan, &mut buf);
                    *self.out_cloned_ref.lock().unwrap() = buf;
                }
                false
            }
        }

        let out_overlay = Arc::new(Mutex::new(String::new()));
        let out_cloned_ref = Arc::new(Mutex::new(String::new()));
        let probe_opts = EmitOptions {
            extension: Some(Arc::new(OverlayVsCloneProbe {
                main_fid: f_main,
                raw_body,
                out_overlay: Arc::clone(&out_overlay),
                out_cloned_ref: Arc::clone(&out_cloned_ref),
            })),
            ..EmitOptions::default()
        };
        let _ = decompile_module(&m, &probe_opts);
        let _ = decompile_module(&m, &probe_opts);

        let got_overlay = out_overlay.lock().unwrap().clone();
        let got_cloned = out_cloned_ref.lock().unwrap().clone();
        assert!(!got_overlay.is_empty());
        assert_eq!(
            got_overlay, got_cloned,
            "non-cloning MainBodyOverlay emission must match reference strip_consumed clone path byte-for-byte"
        );
        assert!(got_overlay.contains("@Entry\n@ComponentV2\nstruct _tmpDash {"));
        assert!(got_overlay.contains("@Computed\n  get total()"));
        assert!(got_overlay.contains("  @ObservedV2\n  class StoreModel {"));
        assert!(got_overlay.contains("    @Trace score = 1"));
        assert!(got_overlay.contains("    @Monitor(\"score\")\n    onScoreChange("));
        assert!(got_overlay.contains("    keepLive(PlainBox);"));
    }

    #[test]
    fn two_phase_arkui_extension_scan_overlay_and_prepared_decompile_parity() {
        use erek_decompile::sugar::PreparedDecompile;
        use erek_ir::function::{DebugData, LineEntry};

        use crate::NameCache;

        let mut m = Module::new();
        let cid_ui = add_record_class(&mut m, "L&entry/src/main/ets/pages/a&1.0.0;", Vec::new());
        let cid_util = add_record_class(&mut m, "L&entry/src/main/ets/utils/b&1.0.0;", Vec::new());

        let attach_lines = |m: &mut Module, fid: FuncId, b: BlockId, start: u32, end: u32| {
            let first_iid = m.blocks[b.index()].insts[0];
            let last_iid = *m.blocks[b.index()].insts.last().unwrap();
            m.functions[fid.index()].debug = Some(DebugData {
                line_table: vec![
                    LineEntry {
                        inst: first_iid,
                        line: start,
                    },
                    LineEntry {
                        inst: last_iid,
                        line: end,
                    },
                ],
                ..DebugData::default()
            });
        };

        let (f_main_ui, b_main_ui) =
            add_fn_in_class(&mut m, cid_ui, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main_ui, Op::Return { value: None });

        // Obfuscated `@Builder` calling `this.a1(...)` (restored via `PropertyCache` to
        // `observeComponentCreation2` and `IdentifierCache` to `cardBuilder`).
        let (f_obf_bld, b_obf_bld) = add_fn_in_class(&mut m, cid_ui, "f1", FuncRole::Normal, 1);
        {
            let (cb_fid, cb_b) = add_fn_in_class(&mut m, cid_ui, "", FuncRole::Normal, 3);
            let s_text = m.sym.intern("Text");
            let text_obj = emit_val(
                &mut m,
                cb_b,
                Op::TryGetGlobal {
                    name: s_text,
                    default: None,
                },
            );
            let s_create = m.sym.intern("create");
            let create_fn = emit_val(
                &mut m,
                cb_b,
                Op::LoadProp {
                    object: text_obj,
                    name: s_create,
                },
            );
            let lsym = m.sym.intern("restored-ui");
            let lcid = m.consts.push(Const::String(lsym));
            let lval = emit_val(&mut m, cb_b, Op::LoadConst(lcid));
            let _ = emit_val(
                &mut m,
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
                &mut m,
                cb_b,
                Op::LoadProp {
                    object: text_obj,
                    name: s_pop,
                },
            );
            let _ = emit_val(
                &mut m,
                cb_b,
                Op::Call {
                    callee: pop_fn,
                    this: Some(text_obj),
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, cb_b, Op::Return { value: None });

            let this_v = m.functions[f_obf_bld.index()].params[0];
            let s_obf_obs = m.sym.intern("a1");
            let obs_fn = emit_val(
                &mut m,
                b_obf_bld,
                Op::LoadProp {
                    object: this_v,
                    name: s_obf_obs,
                },
            );
            let df = emit_val(
                &mut m,
                b_obf_bld,
                Op::DefineFunc {
                    body: cb_fid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 2,
                },
            );
            let cl = emit_val(&mut m, b_obf_bld, Op::AllocClosure { func: df });
            let _ = emit_val(
                &mut m,
                b_obf_bld,
                Op::Call {
                    callee: obs_fn,
                    this: Some(this_v),
                    args: vec![cl],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, b_obf_bld, Op::Return { value: None });
        }
        attach_lines(&mut m, f_obf_bld, b_obf_bld, 10, 20);

        // Obfuscated `@Styles` (`f2 -> boxStyles`) and `@Extend(Text)` (`f3 -> __Text__accentText`).
        let (f_obf_sty, b_obf_sty) = add_fn_in_class(&mut m, cid_ui, "f2", FuncRole::Normal, 1);
        emit_styles_body(&mut m, b_obf_sty, 96);
        attach_lines(&mut m, f_obf_sty, b_obf_sty, 25, 30);

        let (f_obf_ext, b_obf_ext) = add_fn_in_class(&mut m, cid_ui, "f3", FuncRole::Normal, 1);
        emit_extend_body(&mut m, b_obf_ext, "Text", "fontSize", 20);
        attach_lines(&mut m, f_obf_ext, b_obf_ext, 35, 40);

        // Plain utility record (`cid_util`): zero ArkUI candidates.
        let (_f_main_util, b_main_util) =
            add_fn_in_class(&mut m, cid_util, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main_util, Op::Return { value: None });
        let (f_util, b_util) = add_fn_in_class(&mut m, cid_util, "u1", FuncRole::Normal, 2);
        let up = m.functions[f_util.index()].params[1];
        emit_void(&mut m, b_util, Op::Return { value: Some(up) });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let nc = NameCache::from_json_str(
            r##"{
                "PropertyCache": {
                    "observeComponentCreation2": "a1"
                },
                "entry/src/main/ets/pages/RestoredBuilders.ets": {
                    "obfName": "entry/src/main/ets/pages/a.ets",
                    "IdentifierCache": {
                        "#cardBuilder:10:20": "f1",
                        "#boxStyles:25:30": "f2",
                        "#__Text__accentText:35:40": "f3"
                    }
                },
                "entry/src/main/ets/utils/PlainUtil.ets": {
                    "obfName": "entry/src/main/ets/utils/b.ets"
                }
            }"##,
        )
        .expect("valid nameCache");
        let overlay = nc.to_symbol_overlay(&m);

        let ext = ArkUiDecompileExtension;
        let scan_any = ext
            .scan_module(&m, Some(&overlay))
            .expect("ArkUiDecompileExtension::scan_module returns Some");
        assert!(ext.scan_approx_heap_bytes(&*scan_any) > 0);
        let ark_scan = scan_any
            .downcast_ref::<ArkUiModuleScan>()
            .expect("ArkUiModuleScan payload");
        assert_ne!(
            ark_scan.flags_of(f_obf_bld) & self::scan::FLAG_MAY_OBSERVE_CREATION,
            0,
            "overlay-restored observeComponentCreation2 property must set FLAG_MAY_OBSERVE_CREATION"
        );
        assert_ne!(
            ark_scan.flags_of(f_obf_sty) & self::scan::FLAG_MAY_PURE_STYLES,
            0
        );
        assert_ne!(
            ark_scan.flags_of(f_obf_ext) & self::scan::FLAG_EXTEND_NAME,
            0,
            "overlay-restored __Text__accentText leaf must set FLAG_EXTEND_NAME"
        );
        assert_eq!(ark_scan.flags_of(f_main_ui), 0);
        assert_eq!(ark_scan.flags_of(f_util), 0);
        assert!(!ark_scan.candidate_top_funcs(cid_ui).is_empty());
        assert!(ark_scan.candidate_top_funcs(cid_util).is_empty());

        let mut opts = arkui_emit_options();
        opts.capture_anchors = true;
        opts.symbol_overlay = Some(Arc::new(overlay));

        let direct_mod = decompile_module(&m, &opts);
        let prepared = PreparedDecompile::new(&m, &opts);
        let prep_mod = prepared
            .try_decompile_module(&m, &opts)
            .expect("PreparedDecompile::try_decompile_module");
        assert!(prepared.approx_heap_bytes() > 0);
        assert_eq!(direct_mod.text, prep_mod.text);
        assert_eq!(direct_mod.stats, prep_mod.stats);
        assert_eq!(direct_mod.anchors, prep_mod.anchors);

        let direct_split = decompile_module_split(&m, &opts);
        assert_eq!(prepared.split_plan().len(), direct_split.files.len());
        for (idx, sf) in direct_split.files.iter().enumerate() {
            let entry_sf = prepared
                .decompile_split_entry(&m, idx, &opts)
                .expect("no anchor overflow")
                .expect("planned split entry");
            assert_eq!(sf.rel_path, entry_sf.rel_path);
            assert_eq!(sf.text, entry_sf.text);
            assert_eq!(sf.stats, entry_sf.stats);
            assert_eq!(sf.anchors, entry_sf.anchors);
        }

        let ui_file = direct_split
            .files
            .iter()
            .find(|f| f.rel_path.ends_with("RestoredBuilders.ets"))
            .expect("restored builders file");
        assert!(ui_file.text.contains("@Builder\nfunction cardBuilder()"));
        assert!(ui_file.text.contains("Text(\"restored-ui\")"));
        assert!(ui_file.text.contains("@Styles\nfunction boxStyles()"));
        assert!(
            ui_file
                .text
                .contains("@Extend(Text)\nfunction accentText()")
        );
        assert!(!ui_file.text.contains("function func_main_0"));
    }

    #[test]
    fn planned_suppressed_let_names_matches_main_suppressed_and_preserves_orphan_lexenv_slot() {
        use erek_ir::Modifiers;
        use erek_ir::function::{Catch, Edge, EdgeKind, TryRegion};
        use erek_ir::op::{DefineClassData, LexEnvKind};

        let mut m = Module::new();
        let s_card = m.sym.intern("CardView");
        let s_inv = m.sym.intern("invokeBuilder");
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/OrphanBuilder;",
            vec![
                ExportDecl::Local {
                    local_name: s_card,
                    export_name: s_card,
                },
                ExportDecl::Local {
                    local_name: s_inv,
                    export_name: s_inv,
                },
            ],
        );

        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        m.functions[f_main.index()].modifiers |= Modifiers::STRICT;
        let b_try = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_main,
                kind: EdgeKind::Normal,
            }],
        });
        let b_catch = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_try,
                kind: EdgeKind::Exceptional,
            }],
        });
        let b_exit = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_try,
                kind: EdgeKind::Normal,
            }],
        });
        let v_exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(b_catch),
            ty: Ty::Any,
        });
        m.functions[f_main.index()]
            .blocks
            .extend([b_try, b_catch, b_exit]);
        m.functions[f_main.index()].try_regions.push(TryRegion {
            protected: vec![b_try],
            catches: vec![Catch {
                handler: b_catch,
                exception: v_exc,
                type_class: None,
            }],
        });

        // 1. `CardView extends ViewPU` (`@Component struct CardView`).
        let (f_card_ctor, b_cctor) = add_fn_in_class(&mut m, cid, "CardView", FuncRole::Normal, 1);
        m.functions[f_card_ctor.index()].kind = FunctionKind::Constructor;
        let p_cthis = m.functions[f_card_ctor.index()].params[0];
        emit_void(
            &mut m,
            b_cctor,
            Op::Return {
                value: Some(p_cthis),
            },
        );
        let (f_card_ir, b_cir) = add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_card_ir, b_cir, "card");

        // 2. V2 `__ob_*`-only `@ObservedV2` class (`UndecStore`, no heritage/decorators).
        let (f_store_ctor, b_sctor) =
            add_fn_in_class(&mut m, cid, "UndecStore", FuncRole::Normal, 1);
        m.functions[f_store_ctor.index()].kind = FunctionKind::Constructor;
        let p_sthis = m.functions[f_store_ctor.index()].params[0];
        let s_ob_cnt = m.sym.intern("__ob_count");
        let c0 = m.consts.push(Const::Int32(0));
        let v0 = emit_val(&mut m, b_sctor, Op::LoadConst(c0));
        emit_void(
            &mut m,
            b_sctor,
            Op::StoreProp {
                object: p_sthis,
                name: s_ob_cnt,
                value: v0,
            },
        );
        emit_void(
            &mut m,
            b_sctor,
            Op::Return {
                value: Some(p_sthis),
            },
        );

        // 3. `@Builder` closure (`myBuilder`) bound to unnamed lexical slot `4` (`v0_4`).
        let (f_builder, b_bld) = add_fn_in_class(&mut m, cid, "myBuilder", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_builder, b_bld, "from-builder");

        // 4. Sibling closure (`invokeBuilder`) reading unnamed lexical slot `4` (`v0_4`).
        let (f_invoker, b_inv) = add_fn_in_class(&mut m, cid, "invokeBuilder", FuncRole::Normal, 1);
        let v_read_bld = emit_val(
            &mut m,
            b_inv,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 4,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m,
            b_inv,
            Op::Call {
                callee: v_read_bld,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_inv, Op::Return { value: None });

        // Populate `func_main_0` (`b_main` pushes unnamed lexenv, enters protected `b_try` so
        // `v0_4` is not a root `Leaf::Decl` and requires module-top
        // `let v0_4; /* orphan lexenv slot (G1) */`):
        let _ = emit_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 5,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b_main, Op::Branch { dest: b_try });

        let s_err_hook = m.sym.intern("reportInitErr");
        let v_err_hook = emit_val(
            &mut m,
            b_catch,
            Op::TryGetGlobal {
                name: s_err_hook,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_catch,
            Op::Call {
                callee: v_err_hook,
                this: None,
                args: vec![v_exc],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_catch, Op::Throw { value: v_exc });
        emit_void(&mut m, b_catch, Op::Unreachable);

        let s_vpu = m.sym.intern("ViewPU");
        let v_vpu = emit_val(
            &mut m,
            b_try,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let s_ir = m.sym.intern("initialRender");
        let c_ir_n = m.consts.push(Const::String(s_ir));
        let c_ir_r = m.consts.push(Const::method_ref(f_card_ir));
        let c_cnt1 = m.consts.push(Const::Int32(1));
        let card_members = m.consts.push_array(vec![c_ir_n, c_ir_r, c_cnt1]);
        let v_card_cls = emit_val(
            &mut m,
            b_try,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_card_ctor,
                heritage: Some(v_vpu),
                members: card_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(
            &mut m,
            b_try,
            Op::StoreModuleVar {
                index: 0,
                value: v_card_cls,
            },
        );

        let empty_members = m.consts.push_array([]);
        let v_store_cls = emit_val(
            &mut m,
            b_try,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_store_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        emit_void(
            &mut m,
            b_try,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_store_cls,
                kind: LexEnvKind::Plain,
            },
        );

        let df_bld = emit_val(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_builder,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_bld = emit_val(&mut m, b_try, Op::AllocClosure { func: df_bld });
        emit_void(
            &mut m,
            b_try,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 4,
                value: cl_bld,
                kind: LexEnvKind::Plain,
            },
        );

        let df_inv = emit_val(
            &mut m,
            b_try,
            Op::DefineFunc {
                body: f_invoker,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_inv = emit_val(&mut m, b_try, Op::AllocClosure { func: df_inv });
        emit_void(
            &mut m,
            b_try,
            Op::StoreModuleVar {
                index: 1,
                value: cl_inv,
            },
        );
        emit_void(&mut m, b_try, Op::Branch { dest: b_exit });
        emit_void(&mut m, b_exit, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        #[derive(Debug)]
        struct PlanParityWrapper {
            main_fid: FuncId,
            blind_children: bool,
            checked_parity: Arc<Mutex<bool>>,
        }
        impl DecompileExtension for PlanParityWrapper {
            fn default_split_ext(&self) -> Option<&'static str> {
                ArkUiDecompileExtension.default_split_ext()
            }
            fn suppress_split_preamble(&self) -> bool {
                ArkUiDecompileExtension.suppress_split_preamble()
            }
            fn retain_inline_prepared(&self) -> bool {
                ArkUiDecompileExtension.retain_inline_prepared()
            }
            fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
                ArkUiDecompileExtension.main_suppressed_let_names(pre)
            }
            fn scan_module(
                &self,
                module: &Module,
                overlay: Option<&erek_ir::SymbolOverlay>,
            ) -> Option<Arc<dyn Any + Send + Sync>> {
                ArkUiDecompileExtension.scan_module(module, overlay)
            }
            fn scan_approx_heap_bytes(&self, scan: &(dyn Any + Send + Sync)) -> u64 {
                ArkUiDecompileExtension.scan_approx_heap_bytes(scan)
            }
            fn analyze_func(
                &self,
                module: &Module,
                scan: Option<&(dyn Any + Send + Sync)>,
                func: FuncId,
                pre: &PreparedFunc,
            ) -> u8 {
                ArkUiDecompileExtension.analyze_func(module, scan, func, pre)
            }
            fn plan_func<'a>(
                &self,
                module: &'a Module,
                scan: Option<&'a (dyn Any + Send + Sync)>,
                func: FuncId,
                pre: &'a PreparedFunc,
                lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
            ) -> Option<Box<dyn Any + Send + Sync>> {
                if func == self.main_fid {
                    let full_plan = ArkUiDecompileExtension
                        .plan_func(module, scan, func, pre, lookup_prepared)
                        .expect("full plan_func");
                    let blind_plan = ArkUiDecompileExtension
                        .plan_func(module, scan, func, pre, &|_| None)
                        .expect("blind plan_func");
                    let main_supp = ArkUiDecompileExtension.main_suppressed_let_names(pre);
                    let full_supp =
                        ArkUiDecompileExtension.planned_suppressed_let_names(&*full_plan, pre);
                    let blind_supp =
                        ArkUiDecompileExtension.planned_suppressed_let_names(&*blind_plan, pre);
                    assert_eq!(full_supp, main_supp);
                    assert_eq!(blind_supp, main_supp);
                    assert!(main_supp.contains("CardView"));
                    assert!(!main_supp.contains("v0_4"));
                    assert!(!main_supp.contains("UndecStore"));
                    *self.checked_parity.lock().unwrap() = true;
                    return Some(if self.blind_children {
                        blind_plan
                    } else {
                        full_plan
                    });
                }
                ArkUiDecompileExtension.plan_func(module, scan, func, pre, lookup_prepared)
            }
            fn planned_suppressed_let_names(
                &self,
                plan: &(dyn Any + Send + Sync),
                pre: &PreparedFunc,
            ) -> BTreeSet<String> {
                ArkUiDecompileExtension.planned_suppressed_let_names(plan, pre)
            }
            fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
                ArkUiDecompileExtension.precompute_components(em, func);
            }
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> bool {
                ArkUiDecompileExtension.try_emit_module_init(em, func, out)
            }
            fn try_emit_top_level_func(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> Option<TopLevelSugarEmit> {
                ArkUiDecompileExtension.try_emit_top_level_func(em, func, out)
            }
        }

        let checked_full = Arc::new(Mutex::new(false));
        let mut opts_full = arkui_emit_options();
        opts_full.extension = Some(Arc::new(PlanParityWrapper {
            main_fid: f_main,
            blind_children: false,
            checked_parity: Arc::clone(&checked_full),
        }));

        let checked_blind = Arc::new(Mutex::new(false));
        let mut opts_blind = arkui_emit_options();
        opts_blind.extension = Some(Arc::new(PlanParityWrapper {
            main_fid: f_main,
            blind_children: true,
            checked_parity: Arc::clone(&checked_blind),
        }));

        let std_mod = decompile_module(&m, &arkui_emit_options());
        let full_mod = decompile_module(&m, &opts_full);
        let blind_mod = decompile_module(&m, &opts_blind);
        assert!(*checked_full.lock().unwrap());
        assert!(*checked_blind.lock().unwrap());
        assert_eq!(std_mod.text, full_mod.text);
        assert_eq!(full_mod.text, blind_mod.text);
        assert!(
            std_mod
                .text
                .contains("let v0_4; /* orphan lexenv slot (G1) */"),
            "orphan lexenv slot v0_4 must be preserved at module top:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("  @Component\n  struct CardView {"),
            "unexpected std_mod.text:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("  @ObservedV2\n  class UndecStore {"),
            "unexpected std_mod.text:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("@Builder\nfunction v0_4()"),
            "unexpected std_mod.text:\n{}",
            std_mod.text
        );

        let std_split = decompile_module_split(&m, &arkui_emit_options());
        let blind_split = decompile_module_split(&m, &opts_blind);
        assert_eq!(std_split.files.len(), 1);
        assert_eq!(std_split.files[0].text, blind_split.files[0].text);
        assert!(
            std_split.files[0]
                .text
                .contains("let v0_4; /* orphan lexenv slot (G1) */"),
            "split output must also preserve orphan lexenv slot v0_4:\n{}",
            std_split.files[0].text
        );
    }

    #[test]
    fn top_level_arkui_struct_skips_redundant_precompute_preserving_batch_arrows_while_nested_structs_still_precompute()
     {
        use erek_ir::Modifiers;
        use erek_ir::function::{Edge, EdgeKind};
        use erek_ir::op::{DefineClassData, LexEnvKind};

        let mut m = Module::new();
        let s_home = m.sym.intern("HomePage");
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/HomePage;",
            vec![ExportDecl::Local {
                local_name: s_home,
                export_name: s_home,
            }],
        );

        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        m.functions[f_main.index()].modifiers |= Modifiers::STRICT;
        let b_if_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_main,
                kind: EdgeKind::Normal,
            }],
        });
        let b_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![
                Edge {
                    from: b_main,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: b_if_then,
                    kind: EdgeKind::Normal,
                },
            ],
        });
        m.functions[f_main.index()]
            .blocks
            .extend([b_if_then, b_join]);

        // 1. Top-level `@Entry @Component struct HomePage` with:
        //    - `initialRender`: `let v0_0 = this; observeComponentCreation2((elmtId, isInit) => {
        //         Button.createWithLabel("Tap"); Button.onClick(() => v0_0.onTap()); Button.pop();
        //      }, Button)`
        //    - `onTap`: `let v0_0 = this; scheduleIdle(function () { v0_0.finishTap(); })`
        let (f_home_ctor, b_hctor) = add_fn_in_class(&mut m, cid, "HomePage", FuncRole::Normal, 1);
        m.functions[f_home_ctor.index()].kind = FunctionKind::Constructor;
        let p_hthis = m.functions[f_home_ctor.index()].params[0];
        emit_void(
            &mut m,
            b_hctor,
            Op::Return {
                value: Some(p_hthis),
            },
        );

        let (f_tap_cb, b_tap_cb) = add_fn_in_class(&mut m, cid, "", FuncRole::Normal, 1);
        m.functions[f_tap_cb.index()].kind = FunctionKind::Arrow;
        let v_tap_this = emit_val(
            &mut m,
            b_tap_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let s_on_tap = m.sym.intern("onTap");
        let v_on_tap_fn = emit_val(
            &mut m,
            b_tap_cb,
            Op::LoadProp {
                object: v_tap_this,
                name: s_on_tap,
            },
        );
        let _ = emit_val(
            &mut m,
            b_tap_cb,
            Op::Call {
                callee: v_on_tap_fn,
                this: Some(v_tap_this),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_tap_cb, Op::Return { value: None });

        let (f_obs_cb, b_obs_cb) = add_fn_in_class(&mut m, cid, "", FuncRole::Normal, 3);
        m.functions[f_obs_cb.index()].kind = FunctionKind::Arrow;
        let s_btn = m.sym.intern("Button");
        let btn_obj = emit_val(
            &mut m,
            b_obs_cb,
            Op::TryGetGlobal {
                name: s_btn,
                default: None,
            },
        );
        let s_cwl = m.sym.intern("createWithLabel");
        let cwl_fn = emit_val(
            &mut m,
            b_obs_cb,
            Op::LoadProp {
                object: btn_obj,
                name: s_cwl,
            },
        );
        let s_tap_lbl = m.sym.intern("Tap");
        let c_tap_lbl = m.consts.push(Const::String(s_tap_lbl));
        let v_tap_lbl = emit_val(&mut m, b_obs_cb, Op::LoadConst(c_tap_lbl));
        let _ = emit_val(
            &mut m,
            b_obs_cb,
            Op::Call {
                callee: cwl_fn,
                this: Some(btn_obj),
                args: vec![v_tap_lbl],
                kind: CallKind::Direct,
            },
        );
        let s_onclick = m.sym.intern("onClick");
        let onclick_fn = emit_val(
            &mut m,
            b_obs_cb,
            Op::LoadProp {
                object: btn_obj,
                name: s_onclick,
            },
        );
        let df_tap = emit_val(
            &mut m,
            b_obs_cb,
            Op::DefineFunc {
                body: f_tap_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_tap = emit_val(&mut m, b_obs_cb, Op::AllocClosure { func: df_tap });
        let _ = emit_val(
            &mut m,
            b_obs_cb,
            Op::Call {
                callee: onclick_fn,
                this: Some(btn_obj),
                args: vec![cl_tap],
                kind: CallKind::Direct,
            },
        );
        let s_pop = m.sym.intern("pop");
        let pop_fn = emit_val(
            &mut m,
            b_obs_cb,
            Op::LoadProp {
                object: btn_obj,
                name: s_pop,
            },
        );
        let _ = emit_val(
            &mut m,
            b_obs_cb,
            Op::Call {
                callee: pop_fn,
                this: Some(btn_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_obs_cb, Op::Return { value: None });

        let (f_home_ir, b_hir) = add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        let p_ir_this = m.functions[f_home_ir.index()].params[0];
        let _ = emit_val(
            &mut m,
            b_hir,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_hir,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_ir_this,
                kind: LexEnvKind::Plain,
            },
        );
        let s_obs = m.sym.intern("observeComponentCreation2");
        let obs_fn = emit_val(
            &mut m,
            b_hir,
            Op::LoadProp {
                object: p_ir_this,
                name: s_obs,
            },
        );
        let df_obs = emit_val(
            &mut m,
            b_hir,
            Op::DefineFunc {
                body: f_obs_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl_obs = emit_val(&mut m, b_hir, Op::AllocClosure { func: df_obs });
        let outer_btn = emit_val(
            &mut m,
            b_hir,
            Op::TryGetGlobal {
                name: s_btn,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_hir,
            Op::Call {
                callee: obs_fn,
                this: Some(p_ir_this),
                args: vec![cl_obs, outer_btn],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_hir, Op::Return { value: None });

        let (f_idle_cb, b_idle_cb) = add_fn_in_class(&mut m, cid, "", FuncRole::Normal, 1);
        m.functions[f_idle_cb.index()].kind = FunctionKind::Function;
        let v_idle_this = emit_val(
            &mut m,
            b_idle_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let s_finish = m.sym.intern("finishTap");
        let v_finish_fn = emit_val(
            &mut m,
            b_idle_cb,
            Op::LoadProp {
                object: v_idle_this,
                name: s_finish,
            },
        );
        let _ = emit_val(
            &mut m,
            b_idle_cb,
            Op::Call {
                callee: v_finish_fn,
                this: Some(v_idle_this),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_idle_cb, Op::Return { value: None });

        let (f_home_ontap, b_hontap) = add_fn_in_class(&mut m, cid, "onTap", FuncRole::Normal, 1);
        let p_ontap_this = m.functions[f_home_ontap.index()].params[0];
        let _ = emit_val(
            &mut m,
            b_hontap,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_hontap,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_ontap_this,
                kind: LexEnvKind::Plain,
            },
        );
        let df_idle = emit_val(
            &mut m,
            b_hontap,
            Op::DefineFunc {
                body: f_idle_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_idle = emit_val(&mut m, b_hontap, Op::AllocClosure { func: df_idle });
        let s_sched = m.sym.intern("scheduleIdle");
        let v_sched = emit_val(
            &mut m,
            b_hontap,
            Op::TryGetGlobal {
                name: s_sched,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_hontap,
            Op::Call {
                callee: v_sched,
                this: None,
                args: vec![cl_idle],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_hontap, Op::Return { value: None });

        // 2. Nested `@Component struct IfNestedCard` inside verbatim `if (SHOW_DEBUG) { ... }`.
        let (f_if_ctor, b_if_ctor) =
            add_fn_in_class(&mut m, cid, "IfNestedCard", FuncRole::Normal, 1);
        m.functions[f_if_ctor.index()].kind = FunctionKind::Constructor;
        let p_if_this = m.functions[f_if_ctor.index()].params[0];
        emit_void(
            &mut m,
            b_if_ctor,
            Op::Return {
                value: Some(p_if_this),
            },
        );
        let (f_if_ir, b_if_ir) = add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_if_ir, b_if_ir, "if-nested");

        // 3. Nested `@Component struct HelperNestedCard` inside a helper closure `mountDebug`.
        let (f_hlp_ctor, b_hlp_ctor) =
            add_fn_in_class(&mut m, cid, "HelperNestedCard", FuncRole::Normal, 1);
        m.functions[f_hlp_ctor.index()].kind = FunctionKind::Constructor;
        let p_hlp_this = m.functions[f_hlp_ctor.index()].params[0];
        emit_void(
            &mut m,
            b_hlp_ctor,
            Op::Return {
                value: Some(p_hlp_this),
            },
        );
        let (f_hlp_ir, b_hlp_ir) =
            add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_hlp_ir, b_hlp_ir, "helper-nested");

        let s_vpu = m.sym.intern("ViewPU");
        let s_ir = m.sym.intern("initialRender");
        let c_ir_n = m.consts.push(Const::String(s_ir));
        let c_ontap_n = m.consts.push(Const::String(s_on_tap));
        let c_cnt1 = m.consts.push(Const::Int32(1));
        let c_cnt2 = m.consts.push(Const::Int32(2));

        let (f_mount_helper, b_mhlp) =
            add_fn_in_class(&mut m, cid, "mountDebug", FuncRole::Normal, 1);
        let v_vpu_hlp = emit_val(
            &mut m,
            b_mhlp,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let c_hlp_ir_r = m.consts.push(Const::method_ref(f_hlp_ir));
        let hlp_members = m.consts.push_array(vec![c_ir_n, c_hlp_ir_r, c_cnt1]);
        let v_hlp_cls = emit_val(
            &mut m,
            b_mhlp,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_hlp_ctor,
                heritage: Some(v_vpu_hlp),
                members: hlp_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(
            &mut m,
            b_mhlp,
            Op::Return {
                value: Some(v_hlp_cls),
            },
        );

        // Populate `func_main_0`:
        let v_vpu_main = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let c_home_ir_r = m.consts.push(Const::method_ref(f_home_ir));
        let c_home_ontap_r = m.consts.push(Const::method_ref(f_home_ontap));
        let home_members =
            m.consts
                .push_array(vec![c_ir_n, c_home_ir_r, c_ontap_n, c_home_ontap_r, c_cnt2]);
        let v_home_cls = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_home_ctor,
                heritage: Some(v_vpu_main),
                members: home_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: v_home_cls,
            },
        );
        let s_load_doc = m.sym.intern("loadDocument");
        let v_load_doc = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_load_doc,
                default: None,
            },
        );
        let v_home_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_home_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_load_doc,
                this: None,
                args: vec![v_home_inst],
                kind: CallKind::Direct,
            },
        );
        let s_dbg_flag = m.sym.intern("SHOW_DEBUG");
        let v_dbg_flag = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_dbg_flag,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::CondBranch {
                cond: v_dbg_flag,
                true_dest: b_if_then,
                false_dest: b_join,
            },
        );

        let v_vpu_if = emit_val(
            &mut m,
            b_if_then,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let c_if_ir_r = m.consts.push(Const::method_ref(f_if_ir));
        let if_members = m.consts.push_array(vec![c_ir_n, c_if_ir_r, c_cnt1]);
        let v_if_cls = emit_val(
            &mut m,
            b_if_then,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_if_ctor,
                heritage: Some(v_vpu_if),
                members: if_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let s_reg_dbg = m.sym.intern("registerDebugCard");
        let v_reg_dbg = emit_val(
            &mut m,
            b_if_then,
            Op::TryGetGlobal {
                name: s_reg_dbg,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_if_then,
            Op::Call {
                callee: v_reg_dbg,
                this: None,
                args: vec![v_if_cls],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_if_then, Op::Branch { dest: b_join });

        let df_mhlp = emit_val(
            &mut m,
            b_join,
            Op::DefineFunc {
                body: f_mount_helper,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_mhlp = emit_val(&mut m, b_join, Op::AllocClosure { func: df_mhlp });
        let s_run_hlp = m.sym.intern("installHelper");
        let v_run_hlp = emit_val(
            &mut m,
            b_join,
            Op::TryGetGlobal {
                name: s_run_hlp,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_join,
            Op::Call {
                callee: v_run_hlp,
                this: None,
                args: vec![cl_mhlp],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_join, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        #[derive(Debug)]
        struct PrecomputeCacheProbe {
            main_fid: FuncId,
            home_ctor: FuncId,
            if_ctor: FuncId,
            helper_ctor: FuncId,
            verified: Arc<Mutex<bool>>,
        }
        impl DecompileExtension for PrecomputeCacheProbe {
            fn default_split_ext(&self) -> Option<&'static str> {
                ArkUiDecompileExtension.default_split_ext()
            }
            fn suppress_split_preamble(&self) -> bool {
                ArkUiDecompileExtension.suppress_split_preamble()
            }
            fn retain_inline_prepared(&self) -> bool {
                ArkUiDecompileExtension.retain_inline_prepared()
            }
            fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
                ArkUiDecompileExtension.main_suppressed_let_names(pre)
            }
            fn scan_module(
                &self,
                module: &Module,
                overlay: Option<&erek_ir::SymbolOverlay>,
            ) -> Option<Arc<dyn Any + Send + Sync>> {
                ArkUiDecompileExtension.scan_module(module, overlay)
            }
            fn scan_approx_heap_bytes(&self, scan: &(dyn Any + Send + Sync)) -> u64 {
                ArkUiDecompileExtension.scan_approx_heap_bytes(scan)
            }
            fn analyze_func(
                &self,
                module: &Module,
                scan: Option<&(dyn Any + Send + Sync)>,
                func: FuncId,
                pre: &PreparedFunc,
            ) -> u8 {
                ArkUiDecompileExtension.analyze_func(module, scan, func, pre)
            }
            fn plan_func<'a>(
                &self,
                module: &'a Module,
                scan: Option<&'a (dyn Any + Send + Sync)>,
                func: FuncId,
                pre: &'a PreparedFunc,
                lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
            ) -> Option<Box<dyn Any + Send + Sync>> {
                ArkUiDecompileExtension.plan_func(module, scan, func, pre, lookup_prepared)
            }
            fn planned_suppressed_let_names(
                &self,
                plan: &(dyn Any + Send + Sync),
                pre: &PreparedFunc,
            ) -> BTreeSet<String> {
                ArkUiDecompileExtension.planned_suppressed_let_names(plan, pre)
            }
            fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
                ArkUiDecompileExtension.precompute_components(em, func);
                if func == self.main_fid {
                    assert!(
                        !em.has_sugar_component(self.home_ctor, "HomePage"),
                        "top-level HomePage must NOT be pre-rendered into sugar_components"
                    );
                    assert!(
                        em.has_sugar_component(self.if_ctor, "IfNestedCard"),
                        "verbatim If-nested struct must be precomputed into sugar_components"
                    );
                    assert!(
                        em.has_sugar_component(self.helper_ctor, "HelperNestedCard"),
                        "helper-function nested struct must be precomputed into sugar_components"
                    );
                    *self.verified.lock().unwrap() = true;
                }
            }
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> bool {
                ArkUiDecompileExtension.try_emit_module_init(em, func, out)
            }
            fn try_emit_top_level_func(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> Option<TopLevelSugarEmit> {
                ArkUiDecompileExtension.try_emit_top_level_func(em, func, out)
            }
        }

        let verified = Arc::new(Mutex::new(false));
        let mut probe_opts = arkui_emit_options();
        probe_opts.extension = Some(Arc::new(PrecomputeCacheProbe {
            main_fid: f_main,
            home_ctor: f_home_ctor,
            if_ctor: f_if_ctor,
            helper_ctor: f_hlp_ctor,
            verified: Arc::clone(&verified),
        }));

        let probed = decompile_module(&m, &probe_opts);
        let std_mod = decompile_module(&m, &arkui_emit_options());
        assert!(*verified.lock().unwrap());
        assert_eq!(probed.text, std_mod.text);
        assert!(
            std_mod
                .text
                .contains("@Entry\n@Component\nstruct HomePage {"),
            "unexpected output:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains(".onClick(() =>") && std_mod.text.contains("this.onTap();"),
            "Button.onClick arrow callback capturing lexical this must be preserved:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("= () =>")
                && std_mod.text.contains("this.finishTap();")
                && std_mod.text.contains("scheduleIdle("),
            "struct method arrow callback capturing lexical this must be preserved:\n{}",
            std_mod.text
        );
        assert!(
            !std_mod.text.contains("v0_0"),
            "desugared lexical-this slot v0_0 must not leak via serial re-prepare:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("struct IfNestedCard {"),
            "verbatim If-nested @Component must render as struct:\n{}",
            std_mod.text
        );
        assert!(
            std_mod.text.contains("struct HelperNestedCard {"),
            "helper-function nested @Component must render as struct:\n{}",
            std_mod.text
        );

        let split = decompile_module_split(&m, &arkui_emit_options());
        assert_eq!(split.files.len(), 1);
        assert!(
            split.files[0]
                .text
                .contains("@Entry\n@Component\nstruct HomePage {")
        );
        assert!(
            split.files[0].text.contains(".onClick(() =>")
                && split.files[0].text.contains("this.onTap();")
        );
        assert!(
            split.files[0].text.contains("= () =>")
                && split.files[0].text.contains("this.finishTap();")
                && split.files[0].text.contains("scheduleIdle(")
        );
        assert!(!split.files[0].text.contains("v0_0"));
        assert!(split.files[0].text.contains("struct IfNestedCard {"));
        assert!(split.files[0].text.contains("struct HelperNestedCard {"));
    }

    #[test]
    fn unicode_styles_import_and_const_value_operand_match_scan_and_noscan() {
        use erek_ir::module::{ImportDecl, ModuleRequest};
        use erek_ir::op::ModuleVarKind;

        let mut m = Module::new();
        let dsym = m
            .sym
            .intern("L@bundle:com.demo/entry/ets/pages/UnicodeStyles;");
        let cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(dsym, dsym));

        let s_arkui = m.sym.intern("@kit.ArkUI");
        let s_unicode_common = m.sym.intern("_\u{200C}Common__");
        let s_exported_common = m.sym.intern("__Common__");
        assert_eq!(s_unicode_common, m.sym.intern("_\u{200C}Common__"));
        assert_ne!(
            "_\u{200C}Common__".len(),
            "__Common__".len(),
            "raw UTF-8 byte length must differ from sanitized ASCII length"
        );
        let _ = m.add_module_record(ModuleRecord {
            name: dsym,
            owner_class: Some(cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: s_arkui,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    local_name: s_unicode_common,
                    import_name: s_exported_common,
                    module_request: s_arkui,
                }],
                exports: Vec::new(),
            }),
        });

        let (_f_main, b_main) =
            add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main, Op::Return { value: None });

        // 1. Zero-param `@Styles` function referencing `"_\u{200C}Common__"` ONLY through
        //    `Op::LoadModuleVar { index: 0, kind: External }` (sanitizes to `"__Common__"`).
        let (f_ustyles, b_usty) =
            add_fn_in_class(&mut m, cid, "unicodeCardStyles", FuncRole::Normal, 1);
        let common_obj = emit_val(
            &mut m,
            b_usty,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let s_width = m.sym.intern("width");
        let width_fn = emit_val(
            &mut m,
            b_usty,
            Op::LoadProp {
                object: common_obj,
                name: s_width,
            },
        );
        let c_w1 = m.consts.push(Const::Int32(1));
        let v_w1 = emit_val(&mut m, b_usty, Op::LoadConst(c_w1));
        let _ = emit_val(
            &mut m,
            b_usty,
            Op::Call {
                callee: width_fn,
                this: Some(common_obj),
                args: vec![v_w1],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_usty, Op::Return { value: None });

        // 2. Direct `ValueDef::Const` operands without `Op::LoadConst`:
        //    - `f_const_probe` references `Const::method_ref(f_obs_stub)` (`"observeComponentCreation2"`)
        //      and `Const::method_ref(f_factory)` (which contains `Op::DefineClass` for an ArkUI
        //      `@Component struct ConstOperandCard`) SOLELY through `ValueDef::Const` operands.
        //    - `ArkUiModuleScan` must fold both `const_flags` (`FLAG_MAY_OBSERVE_CREATION`) and
        //      `const_methods` (`FLAG_SUBTREE_HAS_DEFINE_CLASS`) so `precompute_arkui_components`
        //      traverses `f_main -> f_const_probe -> f_factory` and recovers `struct ConstOperandCard`
        //      identically with and without `ArkUiModuleScan`.
        let (f_obs_stub, b_ostub) = add_fn_in_class(
            &mut m,
            cid,
            "observeComponentCreation2",
            FuncRole::Normal,
            3,
        );
        emit_void(&mut m, b_ostub, Op::Return { value: None });

        let (f_card_ctor, b_cctor) =
            add_fn_in_class(&mut m, cid, "ConstOperandCard", FuncRole::Normal, 1);
        emit_void(&mut m, b_cctor, Op::Return { value: None });
        let (f_card_render, b_cren) =
            add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        emit_builder_body(&mut m, f_card_render, b_cren, "hi");

        let s_ir = m.sym.intern("initialRender");
        let c_ir_n = m.consts.push(Const::String(s_ir));
        let c_ir_r = m.consts.push(Const::method_ref(f_card_render));
        let c_cnt1 = m.consts.push(Const::Int32(1));
        let card_members = m.consts.push_array([c_ir_n, c_ir_r, c_cnt1]);

        let (f_factory, b_fac) = add_fn_in_class(&mut m, cid, "buildCard", FuncRole::Normal, 1);
        let s_vpu = m.sym.intern("ViewPU");
        let v_vpu = emit_val(
            &mut m,
            b_fac,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let v_card_cls = emit_val(
            &mut m,
            b_fac,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_card_ctor,
                heritage: Some(v_vpu),
                members: card_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        emit_void(
            &mut m,
            b_fac,
            Op::Return {
                value: Some(v_card_cls),
            },
        );

        let (f_const_probe, b_cprb) =
            add_fn_in_class(&mut m, cid, "constOpWrapper", FuncRole::Normal, 1);
        let c_obs_mref = m.consts.push(Const::method_ref(f_obs_stub));
        let v_obs_const = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Const(c_obs_mref),
            ty: Ty::Any,
        });
        let c_fac_mref = m.consts.push(Const::method_ref(f_factory));
        let v_fac_const = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Const(c_fac_mref),
            ty: Ty::Any,
        });
        let s_run = m.sym.intern("registerFactory");
        let v_run = emit_val(
            &mut m,
            b_cprb,
            Op::TryGetGlobal {
                name: s_run,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_cprb,
            Op::Call {
                callee: v_run,
                this: None,
                args: vec![v_fac_const, v_obs_const],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_cprb, Op::Return { value: None });

        // Call `f_const_probe` as an inline closure inside `func_main_0` so `func_main_0`
        // visits `f_const_probe` only when `FLAG_SUBTREE_HAS_DEFINE_CLASS` is set on it!
        m.blocks[b_main.index()].insts.clear();
        let v_probe_df = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_const_probe,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_probe_df,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let scan = scan::ArkUiModuleScan::build(&m, None);
        assert_ne!(
            scan.flags_of(f_ustyles) & scan::FLAG_MAY_PURE_STYLES,
            0,
            "Unicode ESM import local sanitizing to __Common__ must set FLAG_MAY_PURE_STYLES"
        );
        assert_ne!(
            scan.flags_of(f_const_probe) & scan::FLAG_MAY_OBSERVE_CREATION,
            0,
            "direct ValueDef::Const operand must set FLAG_MAY_OBSERVE_CREATION"
        );
        assert_ne!(
            scan.flags_of(f_const_probe) & scan::FLAG_SUBTREE_HAS_DEFINE_CLASS,
            0,
            "direct ValueDef::Const MethodRef operand must propagate FLAG_SUBTREE_HAS_DEFINE_CLASS"
        );

        #[derive(Debug)]
        struct NoScanArkUiExt;
        impl DecompileExtension for NoScanArkUiExt {
            fn default_split_ext(&self) -> Option<&'static str> {
                ArkUiDecompileExtension.default_split_ext()
            }
            fn suppress_split_preamble(&self) -> bool {
                ArkUiDecompileExtension.suppress_split_preamble()
            }
            fn retain_inline_prepared(&self) -> bool {
                ArkUiDecompileExtension.retain_inline_prepared()
            }
            fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
                ArkUiDecompileExtension.main_suppressed_let_names(pre)
            }
            fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
                ArkUiDecompileExtension.precompute_components(em, func);
            }
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> bool {
                ArkUiDecompileExtension.try_emit_module_init(em, func, out)
            }
            fn try_emit_top_level_func(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> Option<TopLevelSugarEmit> {
                ArkUiDecompileExtension.try_emit_top_level_func(em, func, out)
            }
        }

        let with_scan_opts = arkui_emit_options();
        let mut no_scan_opts = arkui_emit_options();
        no_scan_opts.extension = Some(Arc::new(NoScanArkUiExt));

        let with_scan = decompile_module(&m, &with_scan_opts);
        let without_scan = decompile_module(&m, &no_scan_opts);
        assert_eq!(with_scan.text, without_scan.text);
        assert!(
            with_scan
                .text
                .contains("@Styles\nfunction unicodeCardStyles()"),
            "Unicode __Common__ import must recover @Styles:\n{}",
            with_scan.text
        );
        assert!(
            with_scan.text.contains("struct ConstOperandCard {"),
            "ValueDef::Const MethodRef operand must propagate DefineClass subtree flag:\n{}",
            with_scan.text
        );

        let split_with_scan = decompile_module_split(&m, &with_scan_opts);
        let split_without_scan = decompile_module_split(&m, &no_scan_opts);
        assert_eq!(split_with_scan.files, split_without_scan.files);
    }

    #[test]
    fn repeated_multi_method_const_and_deep_nested_overlay_match_strip_consumed() {
        use erek_decompile::sugar::{ArrayElem, extract_ts_decorators};

        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/DeepOverlay;",
            Vec::new(),
        );
        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);

        // Build a 32-method object literal shape constant referenced 32 times in `f_main`, where
        // method #31 defines a nested `Op::DefineClass`. Stamp deduplication in `ArkUiModuleScan`
        // must propagate `FLAG_SUBTREE_HAS_DEFINE_CLASS` to `f_main` linearly.
        let mut obj_entries = Vec::with_capacity(32);
        for idx in 0..32 {
            let (f_m, b_m) =
                add_fn_in_class(&mut m, cid, &format!("slotFn_{idx}"), FuncRole::Normal, 1);
            if idx == 31 {
                let (f_inner_ctor, b_ic) =
                    add_fn_in_class(&mut m, cid, "InnerCls", FuncRole::Normal, 1);
                emit_void(&mut m, b_ic, Op::Return { value: None });
                let empty_m = m.consts.push_array([]);
                let _ = emit_val(
                    &mut m,
                    b_m,
                    Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                        ctor: f_inner_ctor,
                        heritage: None,
                        members: empty_m,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
            }
            emit_void(&mut m, b_m, Op::Return { value: None });
            let ksym = m.sym.intern(&format!("m_{idx}"));
            let kcid = m.consts.push(Const::String(ksym));
            let vcid = m.consts.push(Const::method_ref(f_m));
            obj_entries.push(erek_ir::consts::ObjectEntry {
                key: kcid,
                value: vcid,
            });
        }
        let shared_obj = m.consts.push_object(obj_entries);
        for _ in 0..32 {
            let _ = emit_val(&mut m, b_main, Op::AllocObject { shape: shared_obj });
        }
        emit_void(&mut m, b_main, Op::Return { value: None });

        let (f_deep_ctor, b_dc) = add_fn_in_class(&mut m, cid, "DeepBox", FuncRole::Normal, 1);
        emit_void(&mut m, b_dc, Op::Return { value: None });
        let empty_arr = m.consts.push_array([]);

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let scan_res = scan::ArkUiModuleScan::build(&m, None);
        assert_ne!(
            scan_res.flags_of(f_main) & scan::FLAG_SUBTREE_HAS_DEFINE_CLASS,
            0
        );

        // Build a 64-level nested `Block` + `If` tree containing a decorated single-use
        // temporary class fold (`const _tmpDeep = class ...; DeepBox = _tmpDeep; __decorate(...)`)
        // and verify `MainBodyOverlay::materialize_node` matches `ClassDecoratorPlan::strip_consumed`
        // byte-for-byte with zero per-branch path cloning!
        let ident = |s: &str| Expr::Ident(s.to_string());
        let mut cur_nodes = vec![SNode::Stmts(vec![
            Leaf::Raw(Stmt::Declare {
                name: "_tmpDeep".to_string(),
                mutable: false,
                value: Expr::Class {
                    ctor: f_deep_ctor,
                    name: "_".to_string(),
                    heritage: None,
                    member_buffer: empty_arr,
                    members: Vec::new(),
                    sendable: false,
                },
                value_id: ValueId::new(1),
            }),
            Leaf::Assign {
                target: "DeepBox".to_string(),
                value: ident("_tmpDeep"),
            },
            Leaf::Raw(Stmt::Expr(Expr::Call {
                callee: Box::new(ident("__decorate")),
                this: None,
                args: vec![
                    Expr::ArrayBuild {
                        elements: vec![ArrayElem::Item(ident("ObservedV2"))],
                    },
                    ident("DeepBox"),
                ],
                kind: CallKind::Direct,
            })),
        ])];
        for depth in 0..32 {
            cur_nodes = vec![SNode::Block(cur_nodes)];
            if depth == 31 {
                cur_nodes.push(SNode::If {
                    cond: ident("flag"),
                    then: vec![SNode::While {
                        label: None,
                        cond: Some(ident("loopCond")),
                        body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(ident("tick")))])],
                    }],
                    otherwise: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(ident("tock")))])],
                });
            }
        }
        let raw_root = vec![SNode::Block(cur_nodes)];
        let overlay =
            scan::MainBodyOverlay::from_dec_plan(&raw_root, extract_ts_decorators(&raw_root, &[]));
        let materialized: Vec<SNode> = raw_root
            .iter()
            .enumerate()
            .filter_map(|(i, n)| overlay.materialize_node(&[], true, i, n))
            .collect();

        let mut cloned_body = raw_root.clone();
        let ref_plan = extract_ts_decorators(&cloned_body, &[]);
        ref_plan.strip_consumed(&mut cloned_body);
        assert_eq!(materialized, cloned_body);
    }

    #[test]
    fn deep_512_nested_blocks_around_arkui_component_emit_linearly() {
        use std::sync::Mutex;

        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/Nested512Blocks;",
            Vec::new(),
        );
        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);
        emit_void(&mut m, b_main, Op::Return { value: None });

        let (f_ctor, b_ctor) = add_fn_in_class(&mut m, cid, "Nested512Card", FuncRole::Normal, 3);
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let (f_ir, b_ir) = add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 3);
        emit_void(&mut m, b_ir, Op::Return { value: None });

        let s_ir = m.sym.intern("initialRender");
        let c_ir_k = m.consts.push(Const::String(s_ir));
        let c_ir_m = m.consts.push(Const::method_ref(f_ir));
        let c_cnt = m.consts.push(Const::Int32(1));
        let cls_buf = m.consts.push_array([c_ir_k, c_ir_m, c_cnt]);

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let ident = |s: &str| Expr::Ident(s.to_string());
        let mut cur_nodes = vec![
            SNode::Stmts(vec![
                Leaf::Decl {
                    name: "Nested512Card".to_string(),
                    mutable: true,
                    value: Some(Expr::Class {
                        ctor: f_ctor,
                        name: "Nested512Card".to_string(),
                        heritage: Some(Box::new(ident("ViewPU"))),
                        member_buffer: cls_buf,
                        members: vec![erek_decompile::sugar::ClassMember {
                            name: "initialRender".to_string(),
                            func: f_ir,
                            attrs: Some(erek_decompile::sugar::MemberAttrs {
                                is_static: false,
                                kind: FunctionKind::Function,
                            }),
                        }],
                        sendable: false,
                    }),
                },
                Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee: Box::new(ident("loadDocument")),
                    this: None,
                    args: vec![Expr::Call {
                        callee: Box::new(ident("Nested512Card")),
                        this: None,
                        args: Vec::new(),
                        kind: CallKind::New,
                    }],
                    kind: CallKind::Direct,
                })),
            ]),
            SNode::Block(vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(
                Expr::Call {
                    callee: Box::new(ident("keepInactiveBlockSideEffect")),
                    this: None,
                    args: Vec::new(),
                    kind: CallKind::Direct,
                },
            ))])]),
        ];
        for _ in 0..512 {
            cur_nodes = vec![SNode::Block(cur_nodes)];
        }

        #[derive(Debug)]
        struct Deep512BlocksProbe {
            main_fid: FuncId,
            raw_body: Vec<SNode>,
            emitted: Arc<Mutex<String>>,
        }
        impl DecompileExtension for Deep512BlocksProbe {
            fn try_emit_module_init(
                &self,
                em: &mut Emitter<'_>,
                func: FuncId,
                out: &mut String,
            ) -> bool {
                if func != self.main_fid {
                    return false;
                }
                let mut inspector = EmitterChildInspector { em };
                let plan = build_main_arkui_plan_with_inspector(&self.raw_body, &mut inspector);
                assert!(plan.has_arkui_construct);
                let active_seqs = precompute_active_arkui_seqs(&self.raw_body, &plan.env, &plan);
                assert_eq!(
                    active_seqs.len(),
                    513,
                    "root + 512 active nested Block slices must be marked active, excluding inactive sibling Block"
                );
                let mut buf = String::new();
                emit_arkui_main_nodes(em, &self.raw_body, 0, &plan.env, &plan, &mut buf);
                out.push_str(&buf);
                *self.emitted.lock().unwrap() = buf;
                true
            }
        }

        let emitted = Arc::new(Mutex::new(String::new()));
        let opts = EmitOptions {
            extension: Some(Arc::new(Deep512BlocksProbe {
                main_fid: f_main,
                raw_body: cur_nodes,
                emitted: Arc::clone(&emitted),
            })),
            ..arkui_emit_options()
        };
        let handle = std::thread::Builder::new()
            .name("arkui-512-blocks".to_string())
            .stack_size(256 * 1024)
            .spawn(move || decompile_module(&m, &opts))
            .expect("spawn 256 KiB thread");
        let dec = handle.join().expect("join 256 KiB thread");
        assert!(
            dec.text
                .contains("@Entry\n@Component\nstruct Nested512Card {"),
            "512 nested Blocks around ArkUI component must unwrap to @Entry @Component struct:\n{}",
            dec.text
        );
        assert!(
            dec.text.contains("keepInactiveBlockSideEffect()"),
            "inactive sibling Block must still emit verbatim:\n{}",
            dec.text
        );
    }

    #[test]
    fn bipartite_const_hub_propagates_define_class_across_512_shared_object_literal_parents() {
        use erek_ir::consts::ObjectEntry;
        use erek_ir::op::DefineClassData;

        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/SharedConst512;",
            Vec::new(),
        );
        let (f_inner_ctor, b_inner_ctor) =
            add_fn_in_class(&mut m, cid, "InnerCls", FuncRole::Normal, 3);
        emit_void(&mut m, b_inner_ctor, Op::Return { value: None });

        let c_zero = m.consts.push(Const::Int32(0));
        let empty_cls_buf = m.consts.push_array([c_zero]);

        let mut entries = Vec::with_capacity(512);
        for idx in 0..512 {
            let (fm, bm) =
                add_fn_in_class(&mut m, cid, &format!("method_{idx}"), FuncRole::Normal, 3);
            if idx == 511 {
                let _ = emit_val(
                    &mut m,
                    bm,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: f_inner_ctor,
                        heritage: None,
                        members: empty_cls_buf,
                        member_attrs: Vec::new(),
                        count: 0,
                    })),
                );
            }
            emit_void(&mut m, bm, Op::Return { value: None });
            let k_sym = m.sym.intern(&format!("m_{idx}"));
            let k_cid = m.consts.push(Const::String(k_sym));
            let v_cid = m.consts.push(Const::method_ref(fm));
            entries.push(ObjectEntry::new(k_cid, v_cid));
        }
        let shared_obj_cid = m.consts.push_object(entries);
        let empty_obj_cid = m.consts.push_object([]);

        let mut parents = Vec::with_capacity(512);
        for idx in 0..512 {
            let (fp, bp) =
                add_fn_in_class(&mut m, cid, &format!("parent_{idx}"), FuncRole::Normal, 3);
            let _ = emit_val(
                &mut m,
                bp,
                Op::AllocObject {
                    shape: shared_obj_cid,
                },
            );
            emit_void(&mut m, bp, Op::Return { value: None });
            parents.push(fp);
        }
        let (f_plain, b_plain) =
            add_fn_in_class(&mut m, cid, "unrelated_parent", FuncRole::Normal, 3);
        let _ = emit_val(
            &mut m,
            b_plain,
            Op::AllocObject {
                shape: empty_obj_cid,
            },
        );
        emit_void(&mut m, b_plain, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let scan_res = scan::ArkUiModuleScan::build(&m, None);
        for &fp in &parents {
            assert_ne!(
                scan_res.flags_of(fp) & scan::FLAG_SUBTREE_HAS_DEFINE_CLASS,
                0,
                "parent {fp:?} referencing shared 512-method ObjectLiteral must inherit FLAG_SUBTREE_HAS_DEFINE_CLASS"
            );
        }
        assert_eq!(
            scan_res.flags_of(f_plain) & scan::FLAG_SUBTREE_HAS_DEFINE_CLASS,
            0,
            "unrelated parent without MethodRef constant must stay clear of FLAG_SUBTREE_HAS_DEFINE_CLASS"
        );
    }

    #[test]
    fn short_circuit_or_duplicated_anonymous_ui_closure_retains_desugared_this_in_both_branches() {
        use erek_ir::function::{Edge, EdgeKind};
        use erek_ir::op::{DefineClassData, LexEnvKind};

        let mut m = Module::new();
        let cid = add_record_class(
            &mut m,
            "L@bundle:com.demo/entry/ets/pages/ShortCircuitOrRow;",
            Vec::new(),
        );

        let s_vpu = m.sym.intern("ViewPU");
        let s_ir = m.sym.intern("initialRender");
        let s_obs = m.sym.intern("observeComponentCreation2");
        let s_if_branch = m.sym.intern("ifElseBranchUpdateFunction");
        let s_if = m.sym.intern("If");
        let s_row = m.sym.intern("Row");
        let s_create = m.sym.intern("create");
        let s_pop = m.sym.intern("pop");
        let s_width = m.sym.intern("width");
        let s_a = m.sym.intern("a");
        let s_c = m.sym.intern("c");
        let s_w = m.sym.intern("w");
        let s_load_doc = m.sym.intern("loadDocument");

        let (f_main, b_main) = add_fn_in_class(&mut m, cid, "func_main_0", FuncRole::ModuleInit, 1);

        let (f_ctor, b_ctor) =
            add_fn_in_class(&mut m, cid, "ShortCircuitRowCard", FuncRole::Normal, 1);
        m.functions[f_ctor.index()].kind = FunctionKind::Constructor;
        let p_ctor_this = m.functions[f_ctor.index()].params[0];
        emit_void(
            &mut m,
            b_ctor,
            Op::Return {
                value: Some(p_ctor_this),
            },
        );

        // Compiler-anonymous inner `Row` creation closure `#~@0>@1*#` reading captured
        // `this` from depth-0 slot 1 (`v0_1` prior to lexical-`this` desugaring).
        let (f_row_cb, b_row_cb) = add_fn_in_class(&mut m, cid, "#~@0>@1*#", FuncRole::Normal, 3);
        m.functions[f_row_cb.index()].kind = FunctionKind::Arrow;
        let v_cap_row_this = emit_val(
            &mut m,
            b_row_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_row_obj = emit_val(
            &mut m,
            b_row_cb,
            Op::TryGetGlobal {
                name: s_row,
                default: None,
            },
        );
        let v_row_create = emit_val(
            &mut m,
            b_row_cb,
            Op::LoadProp {
                object: v_row_obj,
                name: s_create,
            },
        );
        let _ = emit_val(
            &mut m,
            b_row_cb,
            Op::Call {
                callee: v_row_create,
                this: Some(v_row_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let v_prop_w = emit_val(
            &mut m,
            b_row_cb,
            Op::LoadProp {
                object: v_cap_row_this,
                name: s_w,
            },
        );
        let v_row_width = emit_val(
            &mut m,
            b_row_cb,
            Op::LoadProp {
                object: v_row_obj,
                name: s_width,
            },
        );
        let _ = emit_val(
            &mut m,
            b_row_cb,
            Op::Call {
                callee: v_row_width,
                this: Some(v_row_obj),
                args: vec![v_prop_w],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_row_cb, Op::Return { value: None });

        // Branch-0 closure `() => { v0_1.observeComponentCreation2(#~@0>@1*#, Row); Row.pop(); }`.
        let (f_br0_cb, b_br0) = add_fn_in_class(&mut m, cid, "#~@0>@0*#", FuncRole::Normal, 1);
        m.functions[f_br0_cb.index()].kind = FunctionKind::Arrow;
        let v_br0_this = emit_val(
            &mut m,
            b_br0,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_br0_obs = emit_val(
            &mut m,
            b_br0,
            Op::LoadProp {
                object: v_br0_this,
                name: s_obs,
            },
        );
        let df_row = emit_val(
            &mut m,
            b_br0,
            Op::DefineFunc {
                body: f_row_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl_row = emit_val(&mut m, b_br0, Op::AllocClosure { func: df_row });
        let v_br0_row = emit_val(
            &mut m,
            b_br0,
            Op::TryGetGlobal {
                name: s_row,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_br0,
            Op::Call {
                callee: v_br0_obs,
                this: Some(v_br0_this),
                args: vec![cl_row, v_br0_row],
                kind: CallKind::Direct,
            },
        );
        let v_row_pop_obj = emit_val(
            &mut m,
            b_br0,
            Op::TryGetGlobal {
                name: s_row,
                default: None,
            },
        );
        let v_row_pop_fn = emit_val(
            &mut m,
            b_br0,
            Op::LoadProp {
                object: v_row_pop_obj,
                name: s_pop,
            },
        );
        let _ = emit_val(
            &mut m,
            b_br0,
            Op::Call {
                callee: v_row_pop_fn,
                this: Some(v_row_pop_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_br0, Op::Return { value: None });

        // Empty else branch-1 closure `() => {}`.
        let (f_br1_cb, b_br1) = add_fn_in_class(&mut m, cid, "#~@0>@2*#", FuncRole::Normal, 1);
        m.functions[f_br1_cb.index()].kind = FunctionKind::Arrow;
        emit_void(&mut m, b_br1, Op::Return { value: None });

        // `If` creation closure with short-circuit `if (v0_1.a || v0_1.c)` CFG diamond
        // (`b_if_entry -> b_if_then | b_if_rhs`, `b_if_rhs -> b_if_then | b_if_else`),
        // causing Stage-B recovery to duplicate `b_if_then` across both arms!
        let (f_if_cb, b_if_entry) = add_fn_in_class(&mut m, cid, "#~@0>@3*#", FuncRole::Normal, 3);
        m.functions[f_if_cb.index()].kind = FunctionKind::Arrow;
        let b_if_rhs = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_if_then = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_if_else = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_if_join = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.functions[f_if_cb.index()]
            .blocks
            .extend([b_if_rhs, b_if_then, b_if_else, b_if_join]);

        let v_if_obj = emit_val(
            &mut m,
            b_if_entry,
            Op::TryGetGlobal {
                name: s_if,
                default: None,
            },
        );
        let v_if_create = emit_val(
            &mut m,
            b_if_entry,
            Op::LoadProp {
                object: v_if_obj,
                name: s_create,
            },
        );
        let _ = emit_val(
            &mut m,
            b_if_entry,
            Op::Call {
                callee: v_if_create,
                this: Some(v_if_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        let v_if_this0 = emit_val(
            &mut m,
            b_if_entry,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cond_a = emit_val(
            &mut m,
            b_if_entry,
            Op::LoadProp {
                object: v_if_this0,
                name: s_a,
            },
        );
        emit_void(
            &mut m,
            b_if_entry,
            Op::CondBranch {
                cond: v_cond_a,
                true_dest: b_if_then,
                false_dest: b_if_rhs,
            },
        );

        let v_if_this1 = emit_val(
            &mut m,
            b_if_rhs,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_cond_c = emit_val(
            &mut m,
            b_if_rhs,
            Op::LoadProp {
                object: v_if_this1,
                name: s_c,
            },
        );
        emit_void(
            &mut m,
            b_if_rhs,
            Op::CondBranch {
                cond: v_cond_c,
                true_dest: b_if_then,
                false_dest: b_if_else,
            },
        );

        let c_zero = m.consts.push(Const::Int32(0));
        let c_one = m.consts.push(Const::Int32(1));
        let v_then_this = emit_val(
            &mut m,
            b_if_then,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_then_br_fn = emit_val(
            &mut m,
            b_if_then,
            Op::LoadProp {
                object: v_then_this,
                name: s_if_branch,
            },
        );
        let v_zero = emit_val(&mut m, b_if_then, Op::LoadConst(c_zero));
        let df_br0 = emit_val(
            &mut m,
            b_if_then,
            Op::DefineFunc {
                body: f_br0_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_br0 = emit_val(&mut m, b_if_then, Op::AllocClosure { func: df_br0 });
        let _ = emit_val(
            &mut m,
            b_if_then,
            Op::Call {
                callee: v_then_br_fn,
                this: Some(v_then_this),
                args: vec![v_zero, cl_br0],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_if_then, Op::Branch { dest: b_if_join });

        let v_else_this = emit_val(
            &mut m,
            b_if_else,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let v_else_br_fn = emit_val(
            &mut m,
            b_if_else,
            Op::LoadProp {
                object: v_else_this,
                name: s_if_branch,
            },
        );
        let v_one = emit_val(&mut m, b_if_else, Op::LoadConst(c_one));
        let df_br1 = emit_val(
            &mut m,
            b_if_else,
            Op::DefineFunc {
                body: f_br1_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_br1 = emit_val(&mut m, b_if_else, Op::AllocClosure { func: df_br1 });
        let _ = emit_val(
            &mut m,
            b_if_else,
            Op::Call {
                callee: v_else_br_fn,
                this: Some(v_else_this),
                args: vec![v_one, cl_br1],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_if_else, Op::Branch { dest: b_if_join });
        emit_void(&mut m, b_if_join, Op::Return { value: None });

        m.blocks[b_if_rhs.index()].preds = vec![Edge {
            from: b_if_entry,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_if_then.index()].preds = vec![
            Edge {
                from: b_if_entry,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_if_rhs,
                kind: EdgeKind::Normal,
            },
        ];
        m.blocks[b_if_else.index()].preds = vec![Edge {
            from: b_if_rhs,
            kind: EdgeKind::Normal,
        }];
        m.blocks[b_if_join.index()].preds = vec![
            Edge {
                from: b_if_then,
                kind: EdgeKind::Normal,
            },
            Edge {
                from: b_if_else,
                kind: EdgeKind::Normal,
            },
        ];

        // `initialRender`: creates 2-slot lex env and stores `this` into slot 1 (`v0_1 = this`).
        let (f_ir, b_ir) = add_fn_in_class(&mut m, cid, "initialRender", FuncRole::Normal, 1);
        let p_ir_this = m.functions[f_ir.index()].params[0];
        let _ = emit_val(
            &mut m,
            b_ir,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_ir,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: p_ir_this,
                kind: LexEnvKind::Plain,
            },
        );
        let v_ir_obs = emit_val(
            &mut m,
            b_ir,
            Op::LoadProp {
                object: p_ir_this,
                name: s_obs,
            },
        );
        let df_if = emit_val(
            &mut m,
            b_ir,
            Op::DefineFunc {
                body: f_if_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl_if = emit_val(&mut m, b_ir, Op::AllocClosure { func: df_if });
        let v_ir_if_obj = emit_val(
            &mut m,
            b_ir,
            Op::TryGetGlobal {
                name: s_if,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            b_ir,
            Op::Call {
                callee: v_ir_obs,
                this: Some(p_ir_this),
                args: vec![cl_if, v_ir_if_obj],
                kind: CallKind::Direct,
            },
        );
        let v_if_pop_obj = emit_val(
            &mut m,
            b_ir,
            Op::TryGetGlobal {
                name: s_if,
                default: None,
            },
        );
        let v_if_pop_fn = emit_val(
            &mut m,
            b_ir,
            Op::LoadProp {
                object: v_if_pop_obj,
                name: s_pop,
            },
        );
        let _ = emit_val(
            &mut m,
            b_ir,
            Op::Call {
                callee: v_if_pop_fn,
                this: Some(v_if_pop_obj),
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_ir, Op::Return { value: None });

        // `func_main_0`: defines `ShortCircuitRowCard extends ViewPU` and calls `loadDocument`.
        let v_vpu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_vpu,
                default: None,
            },
        );
        let c_ir_k = m.consts.push(Const::String(s_ir));
        let c_ir_m = m.consts.push(Const::method_ref(f_ir));
        let c_cnt1 = m.consts.push(Const::Int32(1));
        let cls_members = m.consts.push_array([c_ir_k, c_ir_m, c_cnt1]);
        let v_cls = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(v_vpu),
                members: cls_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let v_ld = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_load_doc,
                default: None,
            },
        );
        let v_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let _ = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: v_ld,
                this: None,
                args: vec![v_inst],
                kind: CallKind::Direct,
            },
        );
        let _ = f_main;
        emit_void(&mut m, b_main, Op::Return { value: None });

        let rep = verify_module(&m);
        assert!(rep.is_ok(), "{rep:?}");

        let dec = decompile_module(&m, &arkui_emit_options());
        let width_matches = dec.text.matches(".width(this.w)").count();
        assert_eq!(
            width_matches, 2,
            "both duplicated short-circuit UI branches must emit `.width(this.w)`:\n{}",
            dec.text
        );
        assert!(
            !dec.text.contains("v0_1"),
            "captured lexical `this` slot `v0_1` must never leak in `--arkui` output:\n{}",
            dec.text
        );
    }
}
