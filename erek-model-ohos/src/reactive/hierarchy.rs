//! Shared OpenHarmony / ArkUI `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog`
//! and Stage/FA lifecycle (`UIAbility`, `*ExtensionAbility`, `AbilityStage`)
//! class hierarchy discovery and iterative Euler-tour interval engine (`#180`).
//!
//! Built once at the end of [`super::arkui_v2::scan_arkui_v2`] (skipping
//! [`FuncRole::SyntheticHarness`] functions for tail-harness cache invariance)
//! and consumed directly by both `reactive` (`ReactiveModelIndex`) and `taint`
//! (`LocalViewHierarchy`) without re-running carrier or class-graph solvers.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
#[cfg(feature = "taint")]
use std::sync::Arc;

use erek_analysis::callgraph::reactive::{AttachedClassAccessor, ReactiveAccessorBridge};
use erek_analysis::dataflow::const_strings::{
    AccessorKey, AccessorPair, Placement, peel_movs_and_hole_checks,
};
use erek_analysis::dataflow::{
    May, MayDomain, OpenFlags, SlotFlow, SlotFlowBuilder, SlotKey, StaticLexEnvIndex,
    const_string_sym,
};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::module::ImportDecl;
use erek_ir::{
    CallKind, ClassId, EnvBase, FuncId, FuncRole, InstId, LexEnvKind, Module, Op, Sym, ValueDef,
    ValueId,
};

use crate::ohmurl::OhmUrl;

use super::accessors::{
    CallableCarrierIndex, EscapedClasses, EscapedClsInputs, EscapedProtoMutations,
    NamespaceCarrierIndex, NonViewOwnerInputs, PeeledVals, ProtoMayFact, compute_escaped_cls_sites,
    compute_non_self_return_class_sites, compute_non_view_owned_funcs,
};
#[cfg(feature = "taint")]
use super::arkui_v2::ClassPropTarget;
use super::arkui_v2::{OverflowDefinePropertyGroup, V2StoreConnectSpec};
use super::view_methods::classify_wrapper_ctor_name;

/// Discovered `Op::DefineClass` / `Op::DefineSendableClass` site in deterministic
/// module scan order (`N20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrderedClassSite {
    pub(crate) cls_site: InstId,
    pub(crate) enc_fid: FuncId,
    pub(crate) ctor: FuncId,
    pub(crate) heritage: Option<ValueId>,
}

/// Classification of an unshadowed external SDK base class (`ViewPU` vs OHOS lifecycle).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SdkBaseKind {
    /// Declarative ArkUI component base (`ViewPU`, `View`, `ViewV2`, `BaseCustomDialog`).
    ArkUiView,
    /// OpenHarmony Stage/FA `UIAbility`, `Ability`, `*ExtensionAbility`, or `AbilityStage`.
    OhosLifecycle,
}

/// Whether `name` is an ArkUI declarative component base class (`ViewPU`, `View`,
/// `ViewV2`, `BaseCustomDialog`).
#[must_use]
#[inline]
pub(crate) fn is_arkui_view_sdk_base_name(name: &str) -> bool {
    crate::generated::arkui_tables::classify_arkui_view_base(name).is_some()
}

/// Whether `name` is an OpenHarmony Stage/FA SDK lifecycle base class
/// (`UIAbility`, `Ability`, `*ExtensionAbility`, `DataShareExtAbility`, `AbilityStage`).
#[must_use]
#[inline]
pub(crate) fn is_ohos_lifecycle_sdk_base_name(name: &str) -> bool {
    matches!(
        name,
        "UIAbility"
            | "Ability"
            | "AbilityStage"
            | "ExtensionAbility"
            | "DataShareExtAbility"
            | "MediaControlExtensionAbility"
    ) || (name.len() > "ExtensionAbility".len() && name.ends_with("ExtensionAbility"))
}

/// Whether `name` is a native ArkUI or OHOS lifecycle class/wrapper/decorator/singleton
/// symbol injected by ACE Engine / ArkRuntime (shadowed only by explicit global writes to `name`).
#[must_use]
pub(crate) fn is_arkui_core_global_ident(name: &str) -> bool {
    is_arkui_view_sdk_base_name(name)
        || crate::generated::arkui_tables::is_arkui_state_mgmt_v2_global(name)
        || crate::generated::arkui_tables::classify_arkui_decorator_ident(name).is_some()
        || classify_wrapper_ctor_name(name).is_some()
        || is_ohos_lifecycle_sdk_base_name(name)
        || matches!(
            name,
            "ObservedObject"
                | "SubscriberManager"
                | "AppStorage"
                | "LocalStorage"
                | "loadDocument"
                | "registerNamedRoute"
        )
}

#[inline]
fn is_arkui_or_storage_sdk_ident_name(name: &str) -> bool {
    is_arkui_view_sdk_base_name(name)
        || crate::generated::arkui_tables::is_arkui_state_mgmt_v2_global(name)
        || crate::generated::arkui_tables::classify_arkui_decorator_ident(name).is_some()
        || matches!(
            name,
            "AppStorage"
                | "LocalStorage"
                | "LazyForEach"
                | "Context"
                | "SubscriberManager"
                | "ObservedObject"
        )
}

#[inline]
fn match_sdk_base_name(name: &str) -> Option<SdkBaseKind> {
    if is_arkui_view_sdk_base_name(name) {
        Some(SdkBaseKind::ArkUiView)
    } else if is_ohos_lifecycle_sdk_base_name(name) {
        Some(SdkBaseKind::OhosLifecycle)
    } else {
        None
    }
}

/// Whether `raw_spec` names an external OpenHarmony / HarmonyOS NEXT / ArkUI SDK module.
#[must_use]
#[inline]
pub(crate) fn is_external_sdk_specifier(raw_spec: &str) -> bool {
    let trimmed = raw_spec.trim();
    if OhmUrl::is_sdk_specifier(trimmed) || trimmed.starts_with("@arkoala/") {
        return true;
    }
    let peeled = OhmUrl::peel_import_path(trimmed);
    OhmUrl::is_sdk_specifier(peeled)
        || peeled.starts_with("@ohos.")
        || peeled.starts_with("@kit.")
        || peeled.starts_with("@system.")
        || peeled.starts_with("@arkts.")
        || peeled.starts_with("@hms.")
}

fn is_global_obj_peeled(module: &Module, pv: ValueId) -> bool {
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|val| val.def) else {
        return false;
    };
    match module.inst(iid).map(|i| &i.op) {
        Some(Op::LoadGlobalObject) => true,
        Some(Op::TryGetGlobal { name, .. }) => matches!(
            module.sym.resolve(*name),
            Some("globalThis" | "global" | "window" | "self")
        ),
        _ => false,
    }
}

fn import_decl_at(module: &Module, f_cid: ClassId, index: u32) -> Option<&ImportDecl> {
    let idx = index as usize;
    if let Some(esm) = module.class_es_module(f_cid) {
        esm.imports.get(idx)
    } else if module.classes.get(f_cid.index()).is_none_or(|cls| {
        cls.role.is_global() || module.sym.resolve(cls.descriptor) == Some("L_GLOBAL;")
    }) {
        module.imports.get(idx)
    } else {
        None
    }
}

fn namespace_external_spec_str<'m>(
    module: &'m Module,
    links: &ModuleLinkTable,
    f_cid: ClassId,
    index: u32,
) -> Option<&'m str> {
    if let Some(spec_sym) = links.namespace_external(f_cid, index) {
        return module.sym.resolve(spec_sym);
    }
    module
        .class_es_module(f_cid)
        .and_then(|em| em.module_requests.get(index as usize))
        .and_then(|mr| module.sym.resolve(mr.specifier))
}

/// Resolve `val` in record `f_cid` to an unshadowed external/global SDK base class
/// ([`SdkBaseKind::ArkUiView`] or [`SdkBaseKind::OhosLifecycle`]).
#[must_use]
pub(crate) fn resolve_sdk_base_kind_with(
    module: &Module,
    links: &ModuleLinkTable,
    f_cid: ClassId,
    val: ValueId,
    is_global_shadowed: impl Fn(Sym) -> bool,
) -> Option<SdkBaseKind> {
    resolve_sdk_base_ident_with(module, links, f_cid, val, is_global_shadowed).map(|(k, _)| k)
}

fn resolve_sdk_base_ident_with<'m>(
    module: &'m Module,
    links: &ModuleLinkTable,
    f_cid: ClassId,
    val: ValueId,
    is_global_shadowed: impl Fn(Sym) -> bool,
) -> Option<(SdkBaseKind, &'m str)> {
    let pv = peel_movs_and_hole_checks(module, val);
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    let match_name =
        |s: &'m str| -> Option<(SdkBaseKind, &'m str)> { match_sdk_base_name(s).map(|k| (k, s)) };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name: gname, .. } => {
            if is_global_shadowed(*gname) {
                return None;
            }
            module.sym.resolve(*gname).and_then(match_name)
        }
        Op::LoadProp { object, name } => {
            let prop_s = module.sym.resolve(*name)?;
            let po = peel_movs_and_hole_checks(module, *object);
            if is_global_obj_peeled(module, po) {
                if is_global_shadowed(*name) {
                    return None;
                }
                return match_name(prop_s);
            }
            let ValueDef::Inst(oiid) = module.value(po)?.def else {
                return None;
            };
            match &module.inst(oiid)?.op {
                Op::GetModuleNamespace { index } => {
                    if links.namespace_target(f_cid, *index).is_some() {
                        return None;
                    }
                    if prop_s != "default" {
                        let (kind, leaf) = match_name(prop_s)?;
                        if kind == SdkBaseKind::OhosLifecycle {
                            let raw_spec =
                                namespace_external_spec_str(module, links, f_cid, *index)?;
                            if !is_external_sdk_specifier(raw_spec) {
                                return None;
                            }
                        }
                        Some((kind, leaf))
                    } else {
                        let raw_spec = namespace_external_spec_str(module, links, f_cid, *index)?;
                        let tail = OhmUrl::peel_import_path(raw_spec)
                            .rsplit(['.', ':', '/'])
                            .next()?;
                        let (kind, leaf) = match_name(tail)?;
                        if kind == SdkBaseKind::OhosLifecycle
                            && !is_external_sdk_specifier(raw_spec)
                        {
                            return None;
                        }
                        Some((kind, leaf))
                    }
                }
                Op::LoadModuleVar { index, kind: mkind } if !mkind.is_local() => {
                    let ext = links.external_load(f_cid, *index)?;
                    if !ext.slots.is_empty() || !ext.namespace_classes.is_empty() {
                        return None;
                    }
                    if prop_s != "default" {
                        let (kind, leaf) = match_name(prop_s)?;
                        if kind == SdkBaseKind::OhosLifecycle {
                            if ext.external_imports.is_empty() {
                                return None;
                            }
                            for &(spec_sym, _) in &ext.external_imports {
                                let raw_spec = module.sym.resolve(spec_sym)?;
                                if !is_external_sdk_specifier(raw_spec) {
                                    return None;
                                }
                            }
                        }
                        Some((kind, leaf))
                    } else {
                        if ext.external_imports.is_empty() {
                            return None;
                        }
                        let mut agreed: Option<(SdkBaseKind, &'m str)> = None;
                        for &(spec_sym, imp_sym) in &ext.external_imports {
                            let raw_spec = module.sym.resolve(spec_sym)?;
                            let imp_str = module.sym.resolve(imp_sym).unwrap_or("");
                            let (cand_kind, cand_leaf) =
                                if !imp_str.is_empty() && imp_str != "default" && imp_str != "*" {
                                    match_name(imp_str)?
                                } else {
                                    let tail = OhmUrl::peel_import_path(raw_spec)
                                        .rsplit(['.', ':', '/'])
                                        .next()?;
                                    match_name(tail)?
                                };
                            if cand_kind == SdkBaseKind::OhosLifecycle
                                && !is_external_sdk_specifier(raw_spec)
                            {
                                return None;
                            }
                            if let Some((prev_k, prev_l)) = agreed {
                                if prev_k != cand_kind {
                                    return None;
                                }
                                let _ = prev_l;
                            } else {
                                agreed = Some((cand_kind, cand_leaf));
                            }
                        }
                        agreed
                    }
                }
                _ => None,
            }
        }
        Op::LoadModuleVar { index, kind } if !kind.is_local() => {
            let ext = links.external_load(f_cid, *index)?;
            if !ext.slots.is_empty() || !ext.namespace_classes.is_empty() {
                return None;
            }
            if !ext.external_imports.is_empty() {
                let mut agreed: Option<(SdkBaseKind, &'m str)> = None;
                for &(spec_sym, imp_sym) in &ext.external_imports {
                    let raw_spec = module.sym.resolve(spec_sym).unwrap_or("");
                    let imp_str = module.sym.resolve(imp_sym).unwrap_or("");
                    let (cand_kind, cand_leaf) =
                        if !imp_str.is_empty() && imp_str != "default" && imp_str != "*" {
                            match_name(imp_str)?
                        } else {
                            OhmUrl::peel_import_path(raw_spec)
                                .rsplit(['.', ':', '/'])
                                .next()
                                .and_then(match_name)
                                .or_else(|| {
                                    let imp = import_decl_at(module, f_cid, *index)?;
                                    match imp {
                                        ImportDecl::Regular { local_name, .. } => {
                                            module.sym.resolve(*local_name).and_then(match_name)
                                        }
                                        ImportDecl::Namespace { .. } => None,
                                    }
                                })?
                        };
                    if cand_kind == SdkBaseKind::OhosLifecycle
                        && !is_external_sdk_specifier(raw_spec)
                    {
                        return None;
                    }
                    if let Some((prev_k, _)) = agreed {
                        if prev_k != cand_kind {
                            return None;
                        }
                    } else {
                        agreed = Some((cand_kind, cand_leaf));
                    }
                }
                return agreed;
            }
            let imp = import_decl_at(module, f_cid, *index)?;
            let (sym, req_sym) = match imp {
                ImportDecl::Regular {
                    import_name,
                    local_name,
                    module_request,
                } => {
                    let s = if module.sym.resolve(*import_name) == Some("default") {
                        *local_name
                    } else {
                        *import_name
                    };
                    (s, *module_request)
                }
                ImportDecl::Namespace {
                    local_name,
                    module_request,
                } => (*local_name, *module_request),
            };
            let (cand_kind, cand_leaf) = module.sym.resolve(sym).and_then(match_name)?;
            if cand_kind == SdkBaseKind::OhosLifecycle {
                let raw_spec = module.sym.resolve(req_sym)?;
                if !is_external_sdk_specifier(raw_spec) {
                    return None;
                }
            }
            Some((cand_kind, cand_leaf))
        }
        _ => None,
    }
}

/// Recognize unshadowed ArkUI runtime globals / external SDK imports (`AppStorage`,
/// `LocalStorage`, `ViewPU`, `ViewV2`, `Observed`, `ObservedV2`, `UIUtils`,
/// `SubscriberManager`, `Context`, `LazyForEach`, `ObservedObject`, ArkUI decorators).
#[must_use]
pub(crate) fn resolve_arkui_core_sdk_ident_with<'m>(
    module: &'m Module,
    links: &ModuleLinkTable,
    f_cid: ClassId,
    val: ValueId,
    is_global_shadowed: impl Fn(Sym) -> bool,
) -> Option<&'m str> {
    let pv = peel_movs_and_hole_checks(module, val);
    let ValueDef::Inst(iid) = module.value(pv)?.def else {
        return None;
    };
    let match_arkui_sym = |sym: Sym| -> Option<&'m str> {
        let s = module.sym.resolve(sym)?;
        is_arkui_or_storage_sdk_ident_name(s).then_some(s)
    };
    let match_arkui_str =
        |s: &'m str| -> Option<&'m str> { is_arkui_or_storage_sdk_ident_name(s).then_some(s) };
    match &module.inst(iid)?.op {
        Op::TryGetGlobal { name: gname, .. } => {
            if is_global_shadowed(*gname) {
                return None;
            }
            match_arkui_sym(*gname)
        }
        Op::LoadProp { object, name } => {
            let po = peel_movs_and_hole_checks(module, *object);
            if is_global_obj_peeled(module, po) {
                if is_global_shadowed(*name) {
                    return None;
                }
                return match_arkui_sym(*name);
            }
            let ValueDef::Inst(oiid) = module.value(po)?.def else {
                return None;
            };
            match &module.inst(oiid)?.op {
                Op::GetModuleNamespace { index } => {
                    if links.namespace_target(f_cid, *index).is_some() {
                        return None;
                    }
                    if module.sym.resolve(*name) == Some("default") {
                        let raw_spec = namespace_external_spec_str(module, links, f_cid, *index)?;
                        let tail = OhmUrl::peel_import_path(raw_spec)
                            .rsplit(['.', ':', '/'])
                            .next()?;
                        return match_arkui_str(tail);
                    }
                    match_arkui_sym(*name)
                }
                Op::LoadModuleVar { index, kind: mkind } if !mkind.is_local() => {
                    let ext = links.external_load(f_cid, *index)?;
                    if !ext.slots.is_empty() || !ext.namespace_classes.is_empty() {
                        return None;
                    }
                    if module.sym.resolve(*name) == Some("default") {
                        for &(spec_sym, _) in &ext.external_imports {
                            if let Some(raw_spec) = module.sym.resolve(spec_sym)
                                && let Some(tail) = OhmUrl::peel_import_path(raw_spec)
                                    .rsplit(['.', ':', '/'])
                                    .next()
                                && let Some(found) = match_arkui_str(tail)
                            {
                                return Some(found);
                            }
                        }
                        return None;
                    }
                    match_arkui_sym(*name)
                }
                _ => None,
            }
        }
        Op::LoadModuleVar { index, kind } if !kind.is_local() => {
            let ext = links.external_load(f_cid, *index)?;
            if !ext.slots.is_empty() || !ext.namespace_classes.is_empty() {
                return None;
            }
            if !ext.external_imports.is_empty() {
                let mut agreed: Option<&'m str> = None;
                for &(spec_sym, imp_sym) in &ext.external_imports {
                    let cand = if module.sym.resolve(imp_sym) == Some("default") {
                        import_decl_at(module, f_cid, *index)
                            .and_then(|imp| match imp {
                                ImportDecl::Regular { local_name, .. }
                                | ImportDecl::Namespace { local_name, .. } => {
                                    match_arkui_sym(*local_name)
                                }
                            })
                            .or_else(|| {
                                let raw_spec = module.sym.resolve(spec_sym)?;
                                let tail = OhmUrl::peel_import_path(raw_spec)
                                    .rsplit(['.', ':', '/'])
                                    .next()?;
                                match_arkui_str(tail)
                            })?
                    } else {
                        match_arkui_sym(imp_sym)?
                    };
                    if let Some(prev) = agreed {
                        if prev != cand {
                            return None;
                        }
                    } else {
                        agreed = Some(cand);
                    }
                }
                return agreed;
            }
            let imp = import_decl_at(module, f_cid, *index)?;
            let sym = match imp {
                ImportDecl::Regular {
                    import_name,
                    local_name,
                    ..
                } => {
                    if module.sym.resolve(*import_name) == Some("default") {
                        *local_name
                    } else {
                        *import_name
                    }
                }
                ImportDecl::Namespace { local_name, .. } => *local_name,
            };
            match_arkui_sym(sym)
        }
        _ => None,
    }
}

/// Build deterministic (`N20`) `parent_class_site -> sorted child_class_sites` map.
#[must_use]
pub(crate) fn build_class_sub_sites(
    class_super_site: &HashMap<InstId, InstId>,
) -> BTreeMap<InstId, Vec<InstId>> {
    let mut class_sub_sites: BTreeMap<InstId, Vec<InstId>> = BTreeMap::new();
    for (&sub, &sup) in class_super_site {
        class_sub_sites.entry(sup).or_default().push(sub);
    }
    for subs in class_sub_sites.values_mut() {
        subs.sort_unstable_by_key(|id| id.raw());
        subs.dedup();
    }
    class_sub_sites
}

// ============================================================================
// Prepared Whole-Module OHOS View & Lifecycle Class Hierarchy (`#180`)
// ============================================================================

/// Inputs borrowed from [`super::arkui_v2::scan_arkui_v2`] to construct
/// [`OhosPreparedViewHierarchy`] once without re-running carrier solvers.
pub(crate) struct PreparedHierarchyInputs<'a> {
    pub(crate) peeled: &'a PeeledVals,
    pub(crate) module: &'a Module,
    pub(crate) links: &'a ModuleLinkTable,
    pub(crate) lex_env: &'a StaticLexEnvIndex,
    pub(crate) ns_carriers: &'a NamespaceCarrierIndex,
    pub(crate) callable_carriers: Option<&'a CallableCarrierIndex>,
    pub(crate) val_cls: &'a HashMap<ValueId, Vec<InstId>>,
    pub(crate) saturated_val_cls: &'a HashSet<ValueId>,
    pub(crate) may_unknown_cls: &'a HashSet<ValueId>,
    pub(crate) overflow_cls_sites: &'a [InstId],
    pub(crate) proto_to_cls: &'a HashMap<ValueId, InstId>,
    pub(crate) proto_may_cls: DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) class_decorator_1arg_calls: &'a HashSet<InstId>,
    pub(crate) tslib_class_decorate_2arg_calls: &'a BTreeMap<InstId, ValueId>,
    pub(crate) clean_tslib_class_decorate_calls: &'a BTreeMap<InstId, ValueId>,
    pub(crate) view_decorated_classes: &'a BTreeSet<InstId>,
    pub(crate) decorator_bookkeeping_calls: &'a HashSet<InstId>,
    pub(crate) non_escaping_define_property_calls: &'a HashSet<InstId>,
    pub(crate) ui_utils_identity_calls: &'a BTreeMap<InstId, ValueId>,
    pub(crate) v2_store_connects: &'a BTreeMap<InstId, V2StoreConnectSpec>,
    pub(crate) define_property_accessors: &'a [AttachedClassAccessor],
    pub(crate) define_property_methods: &'a BTreeMap<(InstId, Sym), Vec<FuncId>>,
    pub(crate) overflow_define_property_groups: &'a [OverflowDefinePropertyGroup],
}

/// Canonical pre-indexed OpenHarmony `ViewPU` / `View` / `ViewV2` / `BaseCustomDialog`
/// and Stage/FA lifecycle class hierarchy cached on [`super::arkui_v2::ArkUiV2Scan`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct OhosPreparedViewHierarchy {
    pub(crate) class_sites_ordered: Vec<OrderedClassSite>,
    pub(crate) ctor_to_class_site: HashMap<FuncId, InstId>,
    pub(crate) explicit_global_written_syms: HashSet<Sym>,
    pub(crate) has_dyn_global_store: bool,
    pub(crate) observed_decorator_calls: HashSet<InstId>,
    pub(crate) proto_may_cls: DetHashMap<ValueId, ProtoMayFact>,
    pub(crate) sdk_view_protos: HashSet<ValueId>,
    pub(crate) view_class_sites: HashSet<InstId>,
    pub(crate) sdk_lifecycle_class_sites: HashSet<InstId>,
    pub(crate) sdk_base_class_sites: HashSet<InstId>,
    pub(crate) direct_sdk_base_classes: HashSet<InstId>,
    pub(crate) ambiguous_super_classes: HashSet<InstId>,
    pub(crate) class_super_site: HashMap<InstId, InstId>,
    pub(crate) class_sub_sites: BTreeMap<InstId, Vec<InstId>>,
    pub(crate) escaped_cls: EscapedClasses,
    pub(crate) non_self_return_class_sites: HashSet<InstId>,
    pub(crate) non_view_owned_funcs: HashSet<FuncId>,
    pub(crate) raw_non_view_funcs: HashSet<FuncId>,
    pub(crate) open_namespace_slots: HashSet<ModuleSlotRef>,
    pub(crate) sdk_ident_carriers: HashMap<ValueId, String>,
}

impl OhosPreparedViewHierarchy {
    #[must_use]
    pub(crate) fn build(inp: PreparedHierarchyInputs<'_>) -> Self {
        let peeled = inp.peeled;
        let module = inp.module;
        let links = inp.links;
        let lex_env = inp.lex_env;
        let ns_carriers = inp.ns_carriers;
        let roots = peeled.guard_roots();

        let mut explicit_global_written_syms: HashSet<Sym> = HashSet::new();
        let mut has_dyn_global_store = false;
        let mut class_sites_ordered: Vec<OrderedClassSite> = Vec::new();
        let mut ctor_to_class_site: HashMap<FuncId, InstId> = HashMap::new();
        let observed_decorator_calls: HashSet<InstId> = inp.class_decorator_1arg_calls.clone();
        let mut carrier_insts: Vec<(ClassId, InstId)> = Vec::new();

        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreGlobal { name, .. }
                        | Op::StoreGlobalRecord { name, .. }
                        | Op::TryStoreGlobal { name, .. } => {
                            explicit_global_written_syms.insert(*name);
                        }
                        Op::StoreProp { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. }
                        | Op::DefineMethod { object, name, .. } => {
                            if is_global_obj_peeled(module, peeled.get(*object)) {
                                explicit_global_written_syms.insert(*name);
                            }
                        }
                        Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. }
                        | Op::DefineGetterSetterByValue {
                            obj: object, key, ..
                        }
                        | Op::DeleteProp { object, key } => {
                            if is_global_obj_peeled(module, peeled.get(*object)) {
                                if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                                    explicit_global_written_syms.insert(ksym);
                                } else {
                                    has_dyn_global_store = true;
                                }
                            }
                        }
                        Op::CopyDataProps { dst: object, .. }
                        | Op::SetObjectWithProto { obj: object, .. }
                            if is_global_obj_peeled(module, peeled.get(*object)) =>
                        {
                            has_dyn_global_store = true;
                        }
                        _ => {}
                    }

                    match &inst.op {
                        Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                            class_sites_ordered.push(OrderedClassSite {
                                cls_site: iid,
                                enc_fid: fid,
                                ctor: cls.ctor,
                                heritage: cls.heritage,
                            });
                            ctor_to_class_site.insert(cls.ctor, iid);
                        }
                        Op::Mov { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Phi { .. }
                        | Op::LoadModuleVar { .. } => {
                            if inst.result.is_some() {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                            if inst.result.is_some()
                                && ns_carriers
                                    .resolve_export_lookup(peeled, module, links, &inst.op)
                                    .is_some()
                            {
                                carrier_insts.push((f_cid, iid));
                            }
                        }
                        Op::PutLexVar { kind, .. } if *kind != LexEnvKind::Patch => {
                            carrier_insts.push((f_cid, iid));
                        }
                        Op::GetLexVar { kind, .. }
                            if *kind != LexEnvKind::Patch && inst.result.is_some() =>
                        {
                            carrier_insts.push((f_cid, iid));
                        }
                        Op::StoreModuleVar { .. } => {
                            carrier_insts.push((f_cid, iid));
                        }
                        Op::Call {
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if inst.result.is_some()
                            && (observed_decorator_calls.contains(&iid)
                                || inp.tslib_class_decorate_2arg_calls.contains_key(&iid)) =>
                        {
                            carrier_insts.push((f_cid, iid));
                        }
                        _ => {}
                    }
                }
            }
        }

        // Seed SDK base kinds (`ArkUiView` / `OhosLifecycle`) and exact core SDK identifiers
        // (`"ViewPU"`, `"UIAbility"`, `"AppStorage"`, `"LocalStorage"`, ...).
        let mut sdk_seeds: Vec<(ValueId, SdkBaseKind)> = Vec::new();
        let mut ident_seeds: Vec<(ValueId, String)> = Vec::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let Some(res) = inst.result else { continue };
                    if !matches!(
                        inst.op,
                        Op::TryGetGlobal { .. } | Op::LoadProp { .. } | Op::LoadModuleVar { .. }
                    ) {
                        continue;
                    }
                    if let Some((sk, leaf)) =
                        resolve_sdk_base_ident_with(module, links, f_cid, res, |sym| {
                            explicit_global_written_syms.contains(&sym)
                        })
                    {
                        sdk_seeds.push((res, sk));
                        ident_seeds.push((res, leaf.to_owned()));
                    } else if let Some(core_ident) =
                        super::view_methods::resolve_clean_sdk_ident_peeled(
                            peeled,
                            module,
                            links,
                            &explicit_global_written_syms,
                            &explicit_global_written_syms,
                            fid,
                            res,
                        )
                        .filter(|s| {
                            is_arkui_core_global_ident(s) && !is_ohos_lifecycle_sdk_base_name(s)
                        })
                    {
                        ident_seeds.push((res, core_ident));
                    }
                }
            }
        }

        let sdk_flow: SlotFlow<May<SdkBaseKind>> = if sdk_seeds.is_empty() {
            SlotFlow::default()
        } else {
            let mut sdk_builder: SlotFlowBuilder<May<SdkBaseKind>> = SlotFlowBuilder::new();
            for &(r, sk) in &sdk_seeds {
                sdk_builder.seed_base_value(r, May::singleton(sk));
            }
            for &(f_cid, iid) in &carrier_insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::CheckCast { .. } | Op::EtsNullCheck { .. }) {
                    continue;
                }
                if sdk_builder
                    .add_standard_inst(module, links, lex_env, roots, f_cid, iid, inst, false)
                {
                    continue;
                }
                match &inst.op {
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result {
                            if let Some(lu) =
                                ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                            {
                                sdk_builder.add_export_slots_load(
                                    lu.slots.as_slice(),
                                    lu.ext_unresolved,
                                    r,
                                );
                            } else {
                                sdk_builder.mark_derived_value(r);
                                sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Call { args, .. } if observed_decorator_calls.contains(&iid) => {
                        if let Some(r) = inst.result {
                            if let [arg0] = args.as_slice() {
                                sdk_builder.add_copy(*arg0, r);
                            } else {
                                sdk_builder.mark_derived_value(r);
                                sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                            }
                        }
                    }
                    Op::Call { .. } => {
                        if inp.tslib_class_decorate_2arg_calls.contains_key(&iid)
                            && let Some(r) = inst.result
                        {
                            sdk_builder.mark_derived_value(r);
                            sdk_builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                        }
                    }
                    _ => {}
                }
            }
            let sdk_domain: MayDomain<SdkBaseKind> = MayDomain::closed_world(1);
            sdk_builder.solve(module, roots, &sdk_domain)
        };

        let sdk_ident_carriers: HashMap<ValueId, String> = if ident_seeds.is_empty() {
            HashMap::new()
        } else {
            let mut id_builder: SlotFlowBuilder<May<String>> = SlotFlowBuilder::new();
            for (res, ident) in ident_seeds {
                id_builder.seed_base_value(res, May::singleton(ident));
            }
            let multi_esm = links.has_multi_record_esm();
            for &(class_id, iid) in &carrier_insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                        if let Some(r) = inst.result {
                            id_builder.add_copy(*src, r);
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            id_builder.add_phi(entries, r);
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        id_builder.add_lex_put_eids(
                            module,
                            roots,
                            class_id,
                            *kind,
                            *slot,
                            *value,
                            lex_env.env_ids_at(iid),
                        );
                    }
                    Op::GetLexVar {
                        env, slot, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            id_builder.add_lex_get_eids(
                                class_id,
                                *kind,
                                *slot,
                                matches!(env, EnvBase::Value(_)),
                                r,
                                lex_env.env_ids_at(iid),
                            );
                        }
                    }
                    Op::StoreModuleVar { index, value } if multi_esm => {
                        id_builder.add_module_store(module, roots, class_id, *index, *value);
                    }
                    Op::LoadModuleVar { index, kind } if multi_esm => {
                        if let Some(r) = inst.result {
                            id_builder.add_module_load(links, class_id, *index, kind.is_local(), r);
                        }
                    }
                    Op::LoadProp { .. } | Op::LoadPropDyn { .. } => {
                        if let Some(r) = inst.result
                            && let Some(lu) =
                                ns_carriers.resolve_export_lookup(peeled, module, links, &inst.op)
                        {
                            id_builder.add_export_slots_load(
                                lu.slots.as_slice(),
                                lu.ext_unresolved,
                                r,
                            );
                        }
                    }
                    _ => {}
                }
            }
            let domain: MayDomain<String> = MayDomain::closed_world(1);
            let flow = id_builder.solve(module, roots, &domain);
            flow.iter_values()
                .filter_map(|(v, fact)| fact.exact().map(|s| (v, s.clone())))
                .collect()
        };

        let is_cls_saturated = |v: ValueId, pv: ValueId| -> bool {
            inp.saturated_val_cls.contains(&v) || inp.saturated_val_cls.contains(&pv)
        };
        let is_cls_uncertain = |v: ValueId, pv: ValueId| -> bool {
            is_cls_saturated(v, pv)
                || inp.may_unknown_cls.contains(&v)
                || inp.may_unknown_cls.contains(&pv)
        };

        let mut view_class_sites: HashSet<InstId> =
            inp.view_decorated_classes.iter().copied().collect();
        let mut sdk_lifecycle_class_sites: HashSet<InstId> = HashSet::new();
        let mut sdk_base_class_sites: HashSet<InstId> =
            inp.view_decorated_classes.iter().copied().collect();
        let mut direct_sdk_base_classes: HashSet<InstId> = HashSet::new();
        let mut ambiguous_super_classes: HashSet<InstId> = HashSet::new();
        let mut class_super_site: HashMap<InstId, InstId> = HashMap::new();

        for site in &class_sites_ordered {
            let Some(hv) = site.heritage else { continue };
            let phv = peeled.get(hv);
            let f_cid = links
                .func_class(site.enc_fid)
                .or_else(|| module.func(site.enc_fid).map(|f| f.class_id))
                .unwrap_or(ClassId::new(0));
            let cls_cands = inp.val_cls.get(&hv).or_else(|| inp.val_cls.get(&phv));
            let hv_sat = is_cls_saturated(hv, phv);
            let hv_uncertain = is_cls_uncertain(hv, phv);
            let sdk_kind_opt = sdk_flow.exact_value(roots, hv).or_else(|| {
                resolve_sdk_base_kind_with(module, links, f_cid, phv, |sym| {
                    explicit_global_written_syms.contains(&sym)
                })
            });
            if cls_cands.is_some_and(|cs| !cs.is_empty()) || hv_sat {
                if sdk_kind_opt.is_none()
                    && !hv_uncertain
                    && let Some(cs) = cls_cands
                    && let [sup_site] = cs.as_slice()
                    && *sup_site != site.cls_site
                {
                    class_super_site.insert(site.cls_site, *sup_site);
                } else {
                    ambiguous_super_classes.insert(site.cls_site);
                }
            } else if let Some(sk) = sdk_kind_opt {
                direct_sdk_base_classes.insert(site.cls_site);
                sdk_base_class_sites.insert(site.cls_site);
                match sk {
                    SdkBaseKind::ArkUiView => {
                        view_class_sites.insert(site.cls_site);
                    }
                    SdkBaseKind::OhosLifecycle => {
                        sdk_lifecycle_class_sites.insert(site.cls_site);
                    }
                }
            }
        }

        let class_sub_sites = build_class_sub_sites(&class_super_site);
        if !class_sub_sites.is_empty() {
            let propagate_down = |set: &mut HashSet<InstId>| {
                let mut stack: Vec<InstId> = set.iter().copied().collect();
                stack.sort_unstable_by_key(|id| id.raw());
                while let Some(cur) = stack.pop() {
                    if let Some(subs) = class_sub_sites.get(&cur) {
                        for &sub in subs {
                            if set.insert(sub) {
                                stack.push(sub);
                            }
                        }
                    }
                }
            };
            propagate_down(&mut view_class_sites);
            propagate_down(&mut sdk_lifecycle_class_sites);
            propagate_down(&mut sdk_base_class_sites);
        }

        let mut sdk_view_protos: HashSet<ValueId> = HashSet::new();
        if !sdk_base_class_sites.is_empty() {
            for (fi, fd) in module.functions.iter().enumerate() {
                if fd.blocks.is_empty() || fd.role == FuncRole::SyntheticHarness {
                    continue;
                }
                let fid = FuncId::new(fi as u32);
                let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
                for &b in &fd.blocks {
                    let Some(bb) = module.block(b) else { continue };
                    for &iid in &bb.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        match &inst.op {
                            Op::LoadProp { object, name }
                                if module.sym.resolve(*name) == Some("prototype") =>
                            {
                                let pobj = peeled.get(*object);
                                if let Some(r) = inst.result
                                    && !inp.proto_to_cls.contains_key(&r)
                                    && sdk_flow
                                        .exact_value(roots, *object)
                                        .or_else(|| {
                                            resolve_sdk_base_kind_with(
                                                module,
                                                links,
                                                f_cid,
                                                pobj,
                                                |sym| explicit_global_written_syms.contains(&sym),
                                            )
                                        })
                                        .is_some()
                                {
                                    sdk_view_protos.insert(r);
                                }
                            }
                            Op::Mov { src } => {
                                if let Some(r) = inst.result
                                    && sdk_view_protos.contains(src)
                                {
                                    sdk_view_protos.insert(r);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let proto_may_cls = inp.proto_may_cls;
        let escaped_cls = match inp.callable_carriers {
            Some(callable_carriers) => {
                let mut safe_1arg = observed_decorator_calls.clone();
                safe_1arg.extend(inp.ui_utils_identity_calls.keys().copied());
                compute_escaped_cls_sites(&EscapedClsInputs {
                    peeled,
                    module,
                    links,
                    lex_env,
                    ns_carriers,
                    callable_carriers,
                    val_cls: inp.val_cls,
                    saturated_val_cls: inp.saturated_val_cls,
                    proto_may_cls: &proto_may_cls,
                    safe_1arg_class_calls: &safe_1arg,
                    clean_tslib_2arg_calls: inp.clean_tslib_class_decorate_calls,
                    v2_bookkeeping_calls: inp.decorator_bookkeeping_calls,
                    non_escaping_proto_calls: inp.non_escaping_define_property_calls,
                    v2_store_connects: inp.v2_store_connects,
                    skip_func: None,
                    skip_harness: true,
                })
            }
            None => EscapedClasses::default(),
        };

        let non_self_return_class_sites = compute_non_self_return_class_sites(
            peeled,
            module,
            &class_sites_ordered,
            &class_super_site,
            inp.callable_carriers.map(|cc| &cc.ctor_may_ret_non_self),
        );

        let (non_view_owned_funcs, raw_non_view_funcs) =
            compute_non_view_owned_funcs(&NonViewOwnerInputs {
                peeled,
                module,
                links,
                lex_env,
                ns_carriers,
                class_sites_ordered: &class_sites_ordered,
                view_class_sites: &view_class_sites,
                escaped_cls: &escaped_cls,
                proto_to_cls: inp.proto_to_cls,
                proto_may_cls: &proto_may_cls,
                val_cls: inp.val_cls,
                saturated_val_cls: inp.saturated_val_cls,
                overflow_cls_sites: inp.overflow_cls_sites,
                decorator_bookkeeping_calls: inp.decorator_bookkeeping_calls,
                non_escaping_define_property_calls: inp.non_escaping_define_property_calls,
                define_property_accessors: inp.define_property_accessors,
                define_property_methods: inp.define_property_methods,
                overflow_define_property_groups: inp.overflow_define_property_groups,
                skip_func: None,
            });

        let open_namespace_slots = ns_carriers.clone_open_namespace_slots();

        Self {
            class_sites_ordered,
            ctor_to_class_site,
            explicit_global_written_syms,
            has_dyn_global_store,
            observed_decorator_calls,
            proto_may_cls,
            sdk_view_protos,
            view_class_sites,
            sdk_lifecycle_class_sites,
            sdk_base_class_sites,
            direct_sdk_base_classes,
            ambiguous_super_classes,
            class_super_site,
            class_sub_sites,
            escaped_cls,
            non_self_return_class_sites,
            non_view_owned_funcs,
            raw_non_view_funcs,
            open_namespace_slots,
            sdk_ident_carriers,
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn is_open_exported_slot(&self, slot: ModuleSlotRef) -> bool {
        self.open_namespace_slots.contains(&slot)
    }

    /// Approximate heap memory retained by `self` in bytes (32/64-bit safe).
    #[must_use]
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
        let node_ovh = (2 * std::mem::size_of::<usize>()) as u128;
        let btree_bytes = |len: usize, kv_size: usize| -> u128 {
            (len as u128).saturating_mul((kv_size as u128).saturating_add(node_ovh))
        };
        let hash_bytes = |cap: usize, kv_size: usize| -> u128 {
            (cap as u128).saturating_mul((kv_size + 1) as u128)
        };
        let vec_bytes = |cap: usize, elem_size: usize| -> u128 {
            (cap as u128).saturating_mul(elem_size as u128)
        };

        let mut total = vec_bytes(
            self.class_sites_ordered.capacity(),
            std::mem::size_of::<OrderedClassSite>(),
        )
        .saturating_add(hash_bytes(
            self.ctor_to_class_site.capacity(),
            std::mem::size_of::<(FuncId, InstId)>(),
        ))
        .saturating_add(hash_bytes(
            self.explicit_global_written_syms.capacity(),
            std::mem::size_of::<Sym>(),
        ))
        .saturating_add(hash_bytes(
            self.observed_decorator_calls.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.proto_may_cls.capacity(),
            std::mem::size_of::<(ValueId, ProtoMayFact)>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_view_protos.capacity(),
            std::mem::size_of::<ValueId>(),
        ))
        .saturating_add(hash_bytes(
            self.view_class_sites.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_lifecycle_class_sites.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_base_class_sites.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.direct_sdk_base_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.ambiguous_super_classes.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.class_super_site.capacity(),
            std::mem::size_of::<(InstId, InstId)>(),
        ))
        .saturating_add(btree_bytes(
            self.class_sub_sites.len(),
            std::mem::size_of::<(InstId, Vec<InstId>)>(),
        ))
        .saturating_add(hash_bytes(
            self.escaped_cls.sites.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.non_self_return_class_sites.capacity(),
            std::mem::size_of::<InstId>(),
        ))
        .saturating_add(hash_bytes(
            self.non_view_owned_funcs.capacity(),
            std::mem::size_of::<FuncId>(),
        ))
        .saturating_add(hash_bytes(
            self.raw_non_view_funcs.capacity(),
            std::mem::size_of::<FuncId>(),
        ))
        .saturating_add(hash_bytes(
            self.open_namespace_slots.capacity(),
            std::mem::size_of::<ModuleSlotRef>(),
        ))
        .saturating_add(hash_bytes(
            self.sdk_ident_carriers.capacity(),
            std::mem::size_of::<(ValueId, String)>(),
        ));

        for pf in self.proto_may_cls.values() {
            total = total.saturating_add(vec_bytes(
                pf.sites.capacity(),
                std::mem::size_of::<InstId>(),
            ));
        }
        for subs in self.class_sub_sites.values() {
            total = total.saturating_add(vec_bytes(subs.capacity(), std::mem::size_of::<InstId>()));
        }
        for s in self.sdk_ident_carriers.values() {
            total = total.saturating_add(vec_bytes(s.capacity(), 1));
        }

        u64::try_from(total).unwrap_or(u64::MAX)
    }
}

// ============================================================================
// Shared Iterative Euler-Tour & Coalesced Interval Engine (`#180`)
// ============================================================================

/// Half-open `[lo, hi)` (`lo < hi`) Euler-tour interval (`D = 0`, `N20`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct EulerSpan {
    pub(crate) lo: u32,
    pub(crate) hi: u32,
}

/// Sort and coalesce half-open `[lo, hi)` (`lo < hi`) Euler intervals into disjoint ranges.
#[must_use]
pub(crate) fn coalesce_intervals(mut raw: Vec<EulerSpan>) -> Box<[EulerSpan]> {
    raw.retain(|s| s.lo < s.hi);
    if raw.is_empty() {
        return Box::new([]);
    }
    raw.sort_unstable();
    let mut merged: Vec<EulerSpan> = Vec::with_capacity(raw.len());
    for span in raw {
        if let Some(last) = merged.last_mut()
            && span.lo <= last.hi
        {
            last.hi = last.hi.max(span.hi);
        } else {
            merged.push(span);
        }
    }
    merged.into_boxed_slice()
}

/// Binary-search whether any sorted disjoint [`EulerSpan`] overlaps `[lo, hi)`.
#[must_use]
#[inline]
pub(crate) fn intervals_overlap(intervals: &[EulerSpan], lo: u32, hi: u32) -> bool {
    if lo >= hi {
        return false;
    }
    let idx = intervals.partition_point(|s| s.hi <= lo);
    intervals.get(idx).is_some_and(|s| s.lo < hi)
}

#[derive(Clone, Copy)]
struct EulerDfsFrame {
    node: u32,
    next_child: u32,
}

/// Pre-indexed iterative cycle-breaking Euler-tour class inheritance forest (`0` recursion).
#[derive(Default)]
pub(crate) struct OhosViewForest {
    pub(crate) cls_to_idx: DetHashMap<InstId, u32>,
    pub(crate) tin: Box<[u32]>,
    pub(crate) tout: Box<[u32]>,
    pub(crate) family_dirty: Box<[bool]>,
    pub(crate) family_escaped: Box<[bool]>,
    pub(crate) strict_super_chain_clean: Box<[bool]>,
    pub(crate) strict_anc_escaped: Box<[bool]>,
    #[cfg_attr(
        not(feature = "taint"),
        expect(
            dead_code,
            reason = "consumed by OhosMethodIntervals under feature = \"taint\""
        )
    )]
    pub(crate) sub_has_view: Box<[bool]>,
}

impl OhosViewForest {
    #[must_use]
    pub(crate) fn build(
        mut all_sites: Vec<InstId>,
        class_super_site: &HashMap<InstId, InstId>,
        view_class_sites: &HashSet<InstId>,
        direct_sdk_base_classes: Option<&HashSet<InstId>>,
        is_escaped: impl Fn(InstId) -> bool,
        is_proto_mutated: impl Fn(InstId) -> bool,
        is_dyn_overridden: impl Fn(InstId) -> bool,
    ) -> Self {
        all_sites.sort_unstable_by_key(|id| id.raw());
        all_sites.dedup();

        let n = all_sites.len();
        let mut cls_to_idx: DetHashMap<InstId, u32> = DetHashMap::default();
        for (i, &cs) in all_sites.iter().enumerate() {
            if let Ok(u) = u32::try_from(i) {
                cls_to_idx.insert(cs, u);
            }
        }

        let mut forest_parent: Vec<Option<u32>> = vec![None; n];
        let mut is_cycle_node: Vec<bool> = vec![false; n];
        let mut visit_state: Vec<u8> = vec![0; n];
        let mut path: Vec<u32> = Vec::new();

        for start in 0..n {
            if visit_state[start] != 0 {
                continue;
            }
            path.clear();
            let mut cur = start;
            loop {
                visit_state[cur] = 1;
                path.push(cur as u32);
                let Some(sup_u) = class_super_site
                    .get(&all_sites[cur])
                    .and_then(|s| cls_to_idx.get(s).copied())
                else {
                    break;
                };
                let sup_i = sup_u as usize;
                match visit_state[sup_i] {
                    0 => {
                        forest_parent[cur] = Some(sup_u);
                        cur = sup_i;
                    }
                    1 => {
                        if let Some(cyc_pos) = path.iter().position(|&p| p == sup_u) {
                            for &cyc_u in &path[cyc_pos..] {
                                is_cycle_node[cyc_u as usize] = true;
                            }
                        }
                        break;
                    }
                    _ => {
                        forest_parent[cur] = Some(sup_u);
                        break;
                    }
                }
            }
            for &u in &path {
                visit_state[u as usize] = 2;
            }
        }

        let is_escaped_node: Vec<bool> = (0..n).map(|i| is_escaped(all_sites[i])).collect();
        let is_proto_mut_node: Vec<bool> = (0..n).map(|i| is_proto_mutated(all_sites[i])).collect();
        let is_dyn_ov_node: Vec<bool> = (0..n).map(|i| is_dyn_overridden(all_sites[i])).collect();
        let is_dirty_node: Vec<bool> = (0..n)
            .map(|i| is_cycle_node[i] || is_proto_mut_node[i] || is_dyn_ov_node[i])
            .collect();

        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (u, &p_opt) in forest_parent.iter().enumerate() {
            if let Some(p) = p_opt
                && let Ok(uu) = u32::try_from(u)
            {
                children[p as usize].push(uu);
            }
        }

        let mut tin: Vec<u32> = vec![0; n];
        let mut tout: Vec<u32> = vec![0; n];
        let mut anc_dirty: Vec<bool> = vec![false; n];
        let mut sub_dirty: Vec<bool> = is_dirty_node.clone();
        let mut anc_escaped: Vec<bool> = vec![false; n];
        let mut sub_escaped: Vec<bool> = is_escaped_node.clone();
        let mut sub_has_view: Vec<bool> = (0..n)
            .map(|i| view_class_sites.contains(&all_sites[i]))
            .collect();
        let mut strict_super_chain_clean: Vec<bool> = vec![false; n];
        let mut strict_anc_escaped: Vec<bool> = vec![false; n];
        let mut timer = 0u32;
        let mut dfs: Vec<EulerDfsFrame> = Vec::new();

        for (root, &p_opt) in forest_parent.iter().enumerate() {
            if p_opt.is_some() {
                continue;
            }
            let Ok(root_u) = u32::try_from(root) else {
                continue;
            };
            dfs.push(EulerDfsFrame {
                node: root_u,
                next_child: 0,
            });
            while let Some(frame) = dfs.last_mut() {
                let ui = frame.node as usize;
                if frame.next_child == 0 {
                    tin[ui] = timer;
                    timer += 1;
                    let cur_cs = all_sites[ui];
                    anc_dirty[ui] = is_dirty_node[ui]
                        || forest_parent[ui].is_some_and(|p| anc_dirty[p as usize]);
                    anc_escaped[ui] = is_escaped_node[ui]
                        || forest_parent[ui].is_some_and(|p| anc_escaped[p as usize]);
                    strict_super_chain_clean[ui] = if is_cycle_node[ui] || is_proto_mut_node[ui] {
                        false
                    } else if let Some(p) = forest_parent[ui] {
                        let pi = p as usize;
                        strict_super_chain_clean[pi] && !is_dyn_ov_node[pi]
                    } else {
                        direct_sdk_base_classes.is_none_or(|d| d.contains(&cur_cs))
                    };
                    strict_anc_escaped[ui] = forest_parent[ui].is_some_and(|p| {
                        let pi = p as usize;
                        strict_anc_escaped[pi] || is_escaped_node[pi]
                    });
                }
                if (frame.next_child as usize) < children[ui].len() {
                    let child = children[ui][frame.next_child as usize];
                    frame.next_child += 1;
                    dfs.push(EulerDfsFrame {
                        node: child,
                        next_child: 0,
                    });
                } else {
                    tout[ui] = timer;
                    if let Some(p) = forest_parent[ui] {
                        let pi = p as usize;
                        sub_dirty[pi] |= sub_dirty[ui];
                        sub_escaped[pi] |= sub_escaped[ui];
                        sub_has_view[pi] |= sub_has_view[ui];
                    }
                    dfs.pop();
                }
            }
        }

        let family_dirty: Box<[bool]> = (0..n).map(|i| anc_dirty[i] || sub_dirty[i]).collect();
        let family_escaped: Box<[bool]> =
            (0..n).map(|i| anc_escaped[i] || sub_escaped[i]).collect();

        Self {
            cls_to_idx,
            tin: tin.into_boxed_slice(),
            tout: tout.into_boxed_slice(),
            family_dirty,
            family_escaped,
            strict_super_chain_clean: strict_super_chain_clean.into_boxed_slice(),
            strict_anc_escaped: strict_anc_escaped.into_boxed_slice(),
            sub_has_view: sub_has_view.into_boxed_slice(),
        }
    }

    #[must_use]
    #[inline]
    pub(crate) fn span_of(&self, cls_site: InstId) -> Option<EulerSpan> {
        let &u = self.cls_to_idx.get(&cls_site)?;
        let ui = u as usize;
        Some(EulerSpan {
            lo: self.tin[ui],
            hi: self.tout[ui],
        })
    }
}

/// Coalesced member-override interval tables over an [`OhosViewForest`].
#[derive(Default)]
pub(crate) struct OhosOverrideIntervals {
    pub(crate) definite_override_intervals: DetHashMap<Sym, Box<[EulerSpan]>>,
    pub(crate) inclusive_override_intervals: DetHashMap<Sym, Box<[EulerSpan]>>,
    pub(crate) strict_desc_override_intervals: DetHashMap<Sym, Box<[EulerSpan]>>,
    pub(crate) escaped_proto_syms: DetHashSet<Sym>,
    pub(crate) escaped_proto_dirty: bool,
    pub(crate) all_classes_escaped: bool,
    pub(crate) global_overridden_syms: HashSet<Sym>,
    pub(crate) global_dirty: bool,
}

/// Combined [`OhosViewForest`] + [`OhosOverrideIntervals`] member-override index
/// shared across `reactive` (`view_methods` and `storage`) in `finalize_bridges_and_escaped_views`.
#[derive(Default)]
pub(crate) struct OhosMemberHierarchyIndex {
    pub(crate) forest: OhosViewForest,
    pub(crate) overrides: OhosOverrideIntervals,
}

impl OhosMemberHierarchyIndex {
    #[expect(
        clippy::too_many_arguments,
        reason = "builds shared Euler forest + coalesced member intervals over finalized class/bridge/accessor tables"
    )]
    #[must_use]
    pub(crate) fn build_for_reactive(
        hier: &OhosPreparedViewHierarchy,
        escaped_proto: &EscapedProtoMutations,
        own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
        may_own_non_bridge_inst_members: &HashSet<(InstId, Sym)>,
        global_own_non_bridge_inst_member_syms: &HashSet<Sym>,
        opaque_inst_member_classes: &HashSet<InstId>,
        global_opaque_inst_members: bool,
        bridges_by_class_prop: &HashMap<(InstId, Sym), ReactiveAccessorBridge>,
        accessor_lookup: &HashMap<AccessorKey, AccessorPair>,
    ) -> Self {
        let all_sites: Vec<InstId> = hier
            .class_sites_ordered
            .iter()
            .map(|s| s.cls_site)
            .chain(hier.class_super_site.keys().copied())
            .chain(hier.class_super_site.values().copied())
            .chain(hier.escaped_cls.sites.iter().copied())
            .chain(own_non_bridge_inst_members.iter().map(|&(cs, _)| cs))
            .chain(may_own_non_bridge_inst_members.iter().map(|&(cs, _)| cs))
            .chain(opaque_inst_member_classes.iter().copied())
            .chain(bridges_by_class_prop.keys().map(|&(cs, _)| cs))
            .chain(
                accessor_lookup
                    .keys()
                    .filter(|k| k.placement == Placement::Instance)
                    .map(|k| k.class_site),
            )
            .collect();

        let is_esc = |cs: InstId| hier.escaped_cls.contains(cs);
        let is_opaque = |cs: InstId| {
            opaque_inst_member_classes.contains(&cs) || (is_esc(cs) && escaped_proto.opaque)
        };
        let forest = OhosViewForest::build(
            all_sites,
            &hier.class_super_site,
            &hier.view_class_sites,
            Some(&hier.direct_sdk_base_classes),
            is_esc,
            is_opaque,
            is_opaque,
        );

        let mut raw_definite: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        let mut raw_inclusive: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        let mut raw_strict_desc: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        let mut record_member = |cs: InstId, prop: Sym, is_definite: bool| {
            if let Some(span) = forest.span_of(cs) {
                if is_definite {
                    raw_definite.entry(prop).or_default().push(span);
                }
                raw_inclusive.entry(prop).or_default().push(span);
                let strict_lo = span.lo.saturating_add(1);
                if strict_lo < span.hi {
                    raw_strict_desc.entry(prop).or_default().push(EulerSpan {
                        lo: strict_lo,
                        hi: span.hi,
                    });
                }
            }
        };
        for &(cs, prop) in own_non_bridge_inst_members {
            record_member(cs, prop, true);
        }
        for &(cs, prop) in bridges_by_class_prop.keys() {
            record_member(cs, prop, true);
        }
        for k in accessor_lookup.keys() {
            if k.placement == Placement::Instance {
                record_member(
                    k.class_site,
                    k.prop,
                    own_non_bridge_inst_members.contains(&(k.class_site, k.prop)),
                );
            }
        }
        for &(cs, prop) in may_own_non_bridge_inst_members {
            record_member(cs, prop, false);
        }

        let overrides = OhosOverrideIntervals {
            definite_override_intervals: raw_definite
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            inclusive_override_intervals: raw_inclusive
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            strict_desc_override_intervals: raw_strict_desc
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            escaped_proto_syms: escaped_proto.syms.clone(),
            escaped_proto_dirty: escaped_proto.opaque,
            all_classes_escaped: hier.escaped_cls.all_escaped,
            global_overridden_syms: global_own_non_bridge_inst_member_syms.clone(),
            global_dirty: global_opaque_inst_members,
        };

        Self { forest, overrides }
    }

    /// Whether `start_site` or any ancestor (`Ancestors ∪ {self}`) definitely defines `prop`.
    #[must_use]
    pub(crate) fn is_method_overridden_on_or_above(&self, start_site: InstId, prop: Sym) -> bool {
        let Some(&u) = self.forest.cls_to_idx.get(&start_site) else {
            return false;
        };
        let tin_u = self.forest.tin[u as usize];
        self.overrides
            .definite_override_intervals
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }

    /// Whether `start_site`, any ancestor, or any descendant (`Ancestors ∪ Descendants`,
    /// including may-overrides and escaped/opaque mutations) may define `prop`.
    #[must_use]
    pub(crate) fn is_method_overridden_in_hierarchy(&self, start_site: InstId, prop: Sym) -> bool {
        if self.overrides.global_dirty
            || self.overrides.global_overridden_syms.contains(&prop)
            || (self.overrides.all_classes_escaped
                && (self.overrides.escaped_proto_dirty
                    || self.overrides.escaped_proto_syms.contains(&prop)))
        {
            return true;
        }
        let Some(&u) = self.forest.cls_to_idx.get(&start_site) else {
            return false;
        };
        let ui = u as usize;
        if self.forest.family_dirty[ui]
            || (self.forest.family_escaped[ui] && self.overrides.escaped_proto_syms.contains(&prop))
        {
            return true;
        }
        self.overrides
            .inclusive_override_intervals
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, self.forest.tin[ui], self.forest.tout[ui]))
    }

    #[must_use]
    #[inline]
    pub(crate) fn family_defines_member(&self, start_site: InstId, prop: Sym) -> bool {
        self.is_method_overridden_in_hierarchy(start_site, prop)
    }

    /// Variant of [`Self::is_method_overridden_in_hierarchy`] incorporating optional
    /// instance-level `this.<sdk_method> = fn` / `this[dynKey] = fn` writes discovered
    /// inside View methods without rebuilding [`OhosViewForest`].
    #[must_use]
    pub(crate) fn is_method_overridden_with_extra(
        &self,
        start_site: InstId,
        prop: Sym,
        extra_intervals: &DetHashMap<Sym, Box<[EulerSpan]>>,
        extra_opaque_spans: &[EulerSpan],
        extra_global_props: &HashSet<Sym>,
        extra_global_opaque: bool,
    ) -> bool {
        if extra_global_opaque
            || extra_global_props.contains(&prop)
            || self.is_method_overridden_in_hierarchy(start_site, prop)
        {
            return true;
        }
        let Some(span) = self.forest.span_of(start_site) else {
            return false;
        };
        if !extra_opaque_spans.is_empty() && intervals_overlap(extra_opaque_spans, span.lo, span.hi)
        {
            return true;
        }
        extra_intervals
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, span.lo, span.hi))
    }

    /// Whether `start_site` has a clean strict-superclass chain omitting `prop`.
    #[must_use]
    pub(crate) fn is_method_defined_in_strict_superclasses(
        &self,
        start_site: InstId,
        prop: Sym,
    ) -> bool {
        if self.overrides.global_dirty || self.overrides.global_overridden_syms.contains(&prop) {
            return true;
        }
        let Some(&u) = self.forest.cls_to_idx.get(&start_site) else {
            return true;
        };
        let ui = u as usize;
        if !self.forest.strict_super_chain_clean[ui]
            || (self.forest.strict_anc_escaped[ui]
                && (self.overrides.escaped_proto_dirty
                    || self.overrides.escaped_proto_syms.contains(&prop)))
        {
            return true;
        }
        let tin_u = self.forest.tin[ui];
        self.overrides
            .strict_desc_override_intervals
            .get(&prop)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }
}

/// Disjoint Euler-tour interval mapping `tin` to the nearest ancestor method definer chain.
#[cfg(feature = "taint")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NearestMethodInterval {
    pub(crate) lo: u32,
    pub(crate) hi: u32,
    pub(crate) chain_idx: u32,
}

/// Linked-list node along a class hierarchy's may-definer chain for a method symbol.
#[cfg(feature = "taint")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MethodDefinerNode {
    pub(crate) cls_site: InstId,
    pub(crate) prev_idx: Option<u32>,
}

/// Subtree `(tin, cls_site)` entry for descendant method target enumeration.
#[cfg(feature = "taint")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct MethodTinSite {
    pub(crate) tin: u32,
    pub(crate) cls_site: InstId,
}

/// Subtree `(tin, overflow_group_id)` entry for factored `O(W + C)` method groups.
#[cfg(feature = "taint")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct OverflowMethodTin {
    pub(crate) tin: u32,
    pub(crate) group_id: u32,
}

/// Pre-indexed nearest-ancestor and descendant method-target intervals over [`OhosViewForest`].
#[cfg(feature = "taint")]
#[derive(Default)]
pub(crate) struct OhosMethodIntervals {
    pub(crate) inclusive_method_intervals: DetHashMap<Sym, Box<[EulerSpan]>>,
    pub(crate) nearest_method_intervals: DetHashMap<Sym, Box<[NearestMethodInterval]>>,
    pub(crate) method_definer_chains: DetHashMap<Sym, Box<[MethodDefinerNode]>>,
    pub(crate) method_tins: DetHashMap<Sym, Box<[MethodTinSite]>>,
    pub(crate) overflow_sub_tins: DetHashMap<Sym, Box<[OverflowMethodTin]>>,
    pub(crate) saturated_all_view_methods: DetHashMap<Sym, Box<[FuncId]>>,
    pub(crate) saturated_all_view_overflow_groups: DetHashMap<Sym, Box<[u32]>>,
}

#[cfg(feature = "taint")]
#[derive(Clone, Copy)]
struct RawMethodDefiner {
    lo: u32,
    hi: u32,
    cls_site: InstId,
}

#[cfg(feature = "taint")]
impl OhosMethodIntervals {
    #[expect(
        clippy::too_many_arguments,
        reason = "builds nearest-ancestor + descendant method intervals and saturated View pools in one pass"
    )]
    #[must_use]
    pub(crate) fn build(
        forest: &OhosViewForest,
        view_class_sites: &HashSet<InstId>,
        has_saturated_view_funcs: bool,
        definite_method_sites: &HashSet<(InstId, Sym)>,
        inst_methods_by_class: &HashMap<(InstId, Sym), Vec<FuncId>>,
        overflow_direct_groups: &BTreeMap<ClassPropTarget, Vec<u32>>,
        saturated_proto_methods_by_sym: &DetHashMap<Sym, Vec<FuncId>>,
        saturated_view_prop_closures: &DetHashMap<Sym, Vec<FuncId>>,
        escaped_proto_methods_by_sym: &DetHashMap<Sym, Vec<FuncId>>,
        escaped_view_prop_closures: &DetHashMap<Sym, Vec<FuncId>>,
    ) -> Self {
        let mut raw_method_tins: DetHashMap<Sym, Vec<MethodTinSite>> = DetHashMap::default();
        let mut raw_method_definers: DetHashMap<Sym, Vec<RawMethodDefiner>> = DetHashMap::default();
        let mut raw_method_intervals: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();

        for &(cs, prop) in inst_methods_by_class.keys() {
            if let Some(span) = forest.span_of(cs) {
                raw_method_tins
                    .entry(prop)
                    .or_default()
                    .push(MethodTinSite {
                        tin: span.lo,
                        cls_site: cs,
                    });
                raw_method_definers
                    .entry(prop)
                    .or_default()
                    .push(RawMethodDefiner {
                        lo: span.lo,
                        hi: span.hi,
                        cls_site: cs,
                    });
                raw_method_intervals.entry(prop).or_default().push(span);
            }
        }

        let mut method_tins: DetHashMap<Sym, Box<[MethodTinSite]>> = DetHashMap::default();
        for (prop, mut list) in raw_method_tins {
            list.sort_unstable_by_key(|e| e.tin);
            list.dedup_by_key(|e| e.tin);
            method_tins.insert(prop, list.into_boxed_slice());
        }

        let mut nearest_method_intervals: DetHashMap<Sym, Box<[NearestMethodInterval]>> =
            DetHashMap::default();
        let mut method_definer_chains: DetHashMap<Sym, Box<[MethodDefinerNode]>> =
            DetHashMap::default();
        let mut active_stack: Vec<NearestMethodInterval> = Vec::new();
        for (prop, mut definers) in raw_method_definers {
            definers.sort_unstable_by_key(|d| (d.lo, std::cmp::Reverse(d.hi)));
            definers.dedup_by_key(|d| d.lo);
            active_stack.clear();
            let mut chain_nodes: Vec<MethodDefinerNode> = Vec::with_capacity(definers.len());
            let mut segments: Vec<NearestMethodInterval> = Vec::with_capacity(definers.len() * 2);
            for def in definers {
                if def.lo >= def.hi {
                    continue;
                }
                while let Some(&top) = active_stack.last() {
                    if top.hi <= def.lo {
                        if top.lo < top.hi {
                            segments.push(top);
                        }
                        active_stack.pop();
                    } else {
                        break;
                    }
                }
                let parent_chain_idx = if definite_method_sites.contains(&(def.cls_site, prop)) {
                    None
                } else {
                    active_stack.last().map(|top| top.chain_idx)
                };
                let Ok(cur_chain_idx) = u32::try_from(chain_nodes.len()) else {
                    continue;
                };
                chain_nodes.push(MethodDefinerNode {
                    cls_site: def.cls_site,
                    prev_idx: parent_chain_idx,
                });
                if let Some(top) = active_stack.last_mut() {
                    if top.lo < def.lo {
                        segments.push(NearestMethodInterval {
                            lo: top.lo,
                            hi: def.lo,
                            chain_idx: top.chain_idx,
                        });
                    }
                    top.lo = def.hi;
                }
                active_stack.push(NearestMethodInterval {
                    lo: def.lo,
                    hi: def.hi,
                    chain_idx: cur_chain_idx,
                });
            }
            while let Some(top) = active_stack.pop() {
                if top.lo < top.hi {
                    segments.push(top);
                }
            }
            nearest_method_intervals.insert(prop, segments.into_boxed_slice());
            method_definer_chains.insert(prop, chain_nodes.into_boxed_slice());
        }

        let inclusive_method_intervals: DetHashMap<Sym, Box<[EulerSpan]>> = raw_method_intervals
            .into_iter()
            .map(|(p, raw)| (p, coalesce_intervals(raw)))
            .collect();

        let mut raw_overflow_sub_tins: BTreeMap<Sym, Vec<OverflowMethodTin>> = BTreeMap::new();
        for (target, gids) in overflow_direct_groups {
            if let Some(&u) = forest.cls_to_idx.get(&target.class_site) {
                let t_in = forest.tin[u as usize];
                let list = raw_overflow_sub_tins.entry(target.prop).or_default();
                for &gid in gids {
                    list.push(OverflowMethodTin {
                        tin: t_in,
                        group_id: gid,
                    });
                }
            }
        }
        let mut overflow_sub_tins: DetHashMap<Sym, Box<[OverflowMethodTin]>> =
            DetHashMap::default();
        for (prop, mut list) in raw_overflow_sub_tins {
            list.sort_unstable();
            list.dedup();
            overflow_sub_tins.insert(prop, list.into_boxed_slice());
        }

        let mut saturated_all_view_methods: DetHashMap<Sym, Box<[FuncId]>> = DetHashMap::default();
        let mut saturated_all_view_overflow_groups: DetHashMap<Sym, Box<[u32]>> =
            DetHashMap::default();
        if has_saturated_view_funcs {
            let mut acc: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
            for (&(cs, prop), fids) in inst_methods_by_class {
                let in_view_family = view_class_sites.contains(&cs)
                    || forest
                        .cls_to_idx
                        .get(&cs)
                        .is_some_and(|&u| forest.sub_has_view[u as usize]);
                if in_view_family {
                    acc.entry(prop).or_default().extend(fids.iter().copied());
                }
            }
            if !overflow_direct_groups.is_empty() {
                let mut ov_gids_by_prop: BTreeMap<Sym, Vec<u32>> = BTreeMap::new();
                for (target, gids) in overflow_direct_groups {
                    let in_view_family = view_class_sites.contains(&target.class_site)
                        || forest
                            .cls_to_idx
                            .get(&target.class_site)
                            .is_some_and(|&u| forest.sub_has_view[u as usize]);
                    if in_view_family {
                        ov_gids_by_prop
                            .entry(target.prop)
                            .or_default()
                            .extend(gids.iter().copied());
                    }
                }
                for (prop, mut gids) in ov_gids_by_prop {
                    gids.sort_unstable();
                    gids.dedup();
                    saturated_all_view_overflow_groups.insert(prop, gids.into_boxed_slice());
                }
            }
            for map in [
                saturated_proto_methods_by_sym,
                saturated_view_prop_closures,
                escaped_proto_methods_by_sym,
                escaped_view_prop_closures,
            ] {
                for (&prop, fids) in map {
                    acc.entry(prop).or_default().extend(fids.iter().copied());
                }
            }
            for (prop, mut fids) in acc {
                fids.sort_unstable_by_key(|f| f.raw());
                fids.dedup();
                saturated_all_view_methods.insert(prop, fids.into_boxed_slice());
            }
        }

        Self {
            inclusive_method_intervals,
            nearest_method_intervals,
            method_definer_chains,
            method_tins,
            overflow_sub_tins,
            saturated_all_view_methods,
            saturated_all_view_overflow_groups,
        }
    }

    pub(crate) fn extend_saturated_view_targets(
        &self,
        overflow_method_groups: &[Arc<[FuncId]>],
        method_sym: Sym,
        mut on_func: impl FnMut(FuncId),
    ) {
        if let Some(fids) = self.saturated_all_view_methods.get(&method_sym) {
            for &fid in fids.iter() {
                on_func(fid);
            }
        }
        if let Some(gids) = self.saturated_all_view_overflow_groups.get(&method_sym) {
            for &gid in gids.iter() {
                if let Some(grp_fids) = overflow_method_groups.get(gid as usize) {
                    for &fid in grp_fids.iter() {
                        on_func(fid);
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "resolves nearest-ancestor + descendant + overflow + saturated/escaped View method targets"
    )]
    #[must_use]
    pub(crate) fn resolve_targets(
        &self,
        forest: &OhosViewForest,
        class_super_site: &HashMap<InstId, InstId>,
        view_class_sites: &HashSet<InstId>,
        is_cls_escaped: bool,
        inst_methods_by_class: &HashMap<(InstId, Sym), Vec<FuncId>>,
        overflow_method_groups: &[Arc<[FuncId]>],
        overflow_direct_groups: &BTreeMap<ClassPropTarget, Vec<u32>>,
        saturated_proto_methods_by_sym: &DetHashMap<Sym, Vec<FuncId>>,
        saturated_view_prop_closures: &DetHashMap<Sym, Vec<FuncId>>,
        escaped_proto_methods_by_sym: &DetHashMap<Sym, Vec<FuncId>>,
        escaped_view_prop_closures: &DetHashMap<Sym, Vec<FuncId>>,
        cls_site: InstId,
        method_sym: Sym,
    ) -> Vec<FuncId> {
        let mut out: BTreeSet<FuncId> = BTreeSet::new();
        let u_opt = forest.cls_to_idx.get(&cls_site).copied();
        if let Some(u) = u_opt {
            let lo = forest.tin[u as usize];
            let hi = forest.tout[u as usize];
            if self
                .inclusive_method_intervals
                .get(&method_sym)
                .is_some_and(|iv| intervals_overlap(iv, lo, hi))
            {
                if let Some(segments) = self.nearest_method_intervals.get(&method_sym)
                    && let Some(chain) = self.method_definer_chains.get(&method_sym)
                {
                    let idx = segments.partition_point(|seg| seg.hi <= lo);
                    if let Some(seg) = segments.get(idx)
                        && seg.lo <= lo
                        && lo < seg.hi
                    {
                        let mut cur_chain = Some(seg.chain_idx);
                        while let Some(cidx) = cur_chain {
                            let Some(&node) = chain.get(cidx as usize) else {
                                break;
                            };
                            if let Some(ms) =
                                inst_methods_by_class.get(&(node.cls_site, method_sym))
                            {
                                out.extend(ms.iter().copied());
                            }
                            cur_chain = node.prev_idx;
                        }
                    }
                }
                if let Some(list) = self.method_tins.get(&method_sym) {
                    let start = list.partition_point(|e| e.tin <= lo);
                    for entry in &list[start..] {
                        if entry.tin >= hi {
                            break;
                        }
                        if let Some(ms) = inst_methods_by_class.get(&(entry.cls_site, method_sym)) {
                            out.extend(ms.iter().copied());
                        }
                    }
                }
            }
        }
        if !overflow_method_groups.is_empty() {
            let mut matched_gids: Vec<u32> = Vec::new();
            let mut visited_anc: BTreeSet<InstId> = BTreeSet::new();
            let mut cur_anc = Some(cls_site);
            while let Some(anc_cs) = cur_anc {
                if !visited_anc.insert(anc_cs) {
                    break;
                }
                let key = ClassPropTarget {
                    class_site: anc_cs,
                    prop: method_sym,
                };
                if let Some(gids) = overflow_direct_groups.get(&key) {
                    matched_gids.extend(gids.iter().copied());
                }
                cur_anc = class_super_site.get(&anc_cs).copied();
            }
            if let Some(u) = u_opt
                && let Some(sub_list) = self.overflow_sub_tins.get(&method_sym)
            {
                let lo = forest.tin[u as usize];
                let hi = forest.tout[u as usize];
                let start = sub_list.partition_point(|e| e.tin <= lo);
                for entry in &sub_list[start..] {
                    if entry.tin >= hi {
                        break;
                    }
                    matched_gids.push(entry.group_id);
                }
            }
            if !matched_gids.is_empty() {
                matched_gids.sort_unstable();
                matched_gids.dedup();
                for gid in matched_gids {
                    if let Some(grp_methods) = overflow_method_groups.get(gid as usize) {
                        out.extend(grp_methods.iter().copied());
                    }
                }
            }
        }
        if let Some(ms) = saturated_proto_methods_by_sym.get(&method_sym) {
            out.extend(ms.iter().copied());
        }
        if view_class_sites.contains(&cls_site)
            && let Some(ms) = saturated_view_prop_closures.get(&method_sym)
        {
            out.extend(ms.iter().copied());
        }
        let fam_escaped =
            is_cls_escaped || u_opt.is_some_and(|u| forest.family_escaped[u as usize]);
        if fam_escaped {
            if let Some(ms) = escaped_proto_methods_by_sym.get(&method_sym) {
                out.extend(ms.iter().copied());
            }
            if let Some(ms) = escaped_view_prop_closures.get(&method_sym) {
                out.extend(ms.iter().copied());
            }
        }
        out.into_iter().collect()
    }
}
