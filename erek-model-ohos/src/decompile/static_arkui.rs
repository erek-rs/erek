//! Static ArkTS 1.2 (`Dialect::StaticArkTS`, `ets2panda` `ui-plugins`) ArkUI
//! component `struct` and `@Observed` / `@ObservedV2` class syntax-sugar
//! recovery (`#68` §3.3).
//!
//! Completely isolated from `Dialect::DynamicEcma` `ViewPU` / `ViewV2` recovery:
//! - Recognizes static ArkUI component classes via `Larkui/annotations/...` /
//!   `L@ohos/arkui/...` / `L@kit/ArkUI/...` decorators (`@Component`,
//!   `@ComponentV2`, `@CustomDialog`, `@Entry`, `@Preview`, `@Reusable`,
//!   `@ReusableV2`) and `CustomComponent` / `CustomComponentV2` /
//!   `BaseCustomDialog` inheritance, plus `@Observed` / `@ObservedV2` models.
//! - Suppresses compiler-synthesized `__Options_<StructName>` companion types
//!   when paired with a recognized static ArkUI component `struct` in the same
//!   module.
//! - Folds `__backing_<prop>` / `%%property-<prop>` fields and synthetic
//!   `%%get-<prop>` / `%%set-<prop>` accessors back into typed reactive field
//!   declarations (`@Local count: int = 0;`), hoisting initializers from
//!   `FieldData::initial_value`, `<ctor>`, and `__initializeStruct`.
//! - Folds `_build` delegation into idiomatic `build() { ... }` (without
//!   `: void`) and emits typed user methods, lifecycle hooks, `@Builder`,
//!   `@Monitor`, and `@Computed get` accessors with zero recursion and
//!   deterministic `N20` ordering.

use std::collections::{BTreeMap, BTreeSet};

use erek_decompile::sugar::{
    ArrayElem, Emitter, Expr, Leaf, Lit, LogicalOp, OptionalStep, RecoveredFunc, SNode, Stmt,
    escaped_temps, expr_children, expr_children_mut, format_static_class_ty,
    format_static_descriptor, format_static_ty, is_legal_ident, is_static_async_func, leaf_exprs,
    lit_of, render_string, sanitize, sanitize_static_field_name, sym_str,
};
use erek_ir::function::FunctionData;
use erek_ir::id::{ClassId, FieldId, FuncId, ValueId};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, ClassRole, Dialect, FieldData, FuncRole, FunctionKind,
    Modifiers, Module,
};
use erek_ir::op::{CallKind, EtsAsyncKind, Op};
use erek_ir::ty::{StaticTy, Ty};

use crate::generated::arkui_tables::{
    ArkUiDecoratorKind, ArkUiViewVersion, classify_arkui_decorator_ident,
    classify_arkui_v1_wrapper, classify_arkui_view_base, is_arkui_view_bookkeeping_method,
    is_synthetic_view_method,
};
use crate::ohmurl::OhmUrl;

use super::fields::clean_component_name;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaticArkUiTarget {
    ComponentStruct { default_primary: ArkUiDecoratorKind },
    ObservedClass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParsedAnnotation {
    SkipInternal,
    ArkUi {
        kind: ArkUiDecoratorKind,
        at_name: &'static str,
    },
    User {
        at_name: String,
    },
}

/// Whether `class_id` is a compiler-synthesized companion option-carrier
/// (`__Options_<StructName>`) for a recognized static ArkUI component `struct`
/// in the exact same package of `module` (`#68` §3.3).
#[must_use]
pub(super) fn suppress_static_arkui_class(module: &Module, class_id: ClassId) -> bool {
    let Some(cls) = module.class(class_id) else {
        return false;
    };
    if cls.is_external() || cls.role.is_metadata() || !is_static_arkts_class(module, cls) {
        return false;
    }
    if extract_options_carrier_target(module, cls).is_none() {
        return false;
    }
    for (idx, other_cls) in module.classes.iter().enumerate() {
        let other_cid = ClassId::new(idx as u32);
        if is_companion_options_carrier_for_component(module, class_id, cls, other_cid, other_cls) {
            return true;
        }
    }
    false
}

/// Attempt to emit a `Dialect::StaticArkTS` `ClassRole::Normal` class as an
/// ArkUI 1.2 declarative `struct` or `@Observed` / `@ObservedV2` model class.
pub(super) fn try_emit_static_arkui_class(
    em: &mut Emitter<'_>,
    class_id: ClassId,
    out: &mut String,
) -> bool {
    let module = em.module();
    let Some(cls) = module.class(class_id) else {
        return false;
    };
    let Some(target) = classify_static_arkui_target(module, cls) else {
        return false;
    };
    match target {
        StaticArkUiTarget::ComponentStruct { default_primary } => {
            emit_static_component_struct(em, class_id, default_primary, out);
            true
        }
        StaticArkUiTarget::ObservedClass => {
            emit_static_observed_class(em, class_id, out);
            true
        }
    }
}

// ── Dialect, Descriptor & Target Classification ──────────────────────────────

fn is_static_arkts_class(module: &Module, cls: &ClassData) -> bool {
    let mut saw_method = false;
    for &fid in &cls.methods {
        if let Some(fd) = module.func(fid) {
            saw_method = true;
            if module.func_dialect(fd) == Dialect::StaticArkTS {
                return true;
            }
        }
    }
    !saw_method && module.dialect == Dialect::StaticArkTS
}

fn descriptor_leaf_name(raw_desc: &str) -> &str {
    let stripped = OhmUrl::strip_descriptor(raw_desc);
    let peeled = OhmUrl::peel_ohmurl_path(stripped);
    let after_slash = peeled.rsplit('/').next().unwrap_or(peeled);
    let after_dollar = match after_slash.rsplit_once('$') {
        Some((_, tail)) if !tail.is_empty() => tail,
        _ => after_slash,
    };
    after_dollar.rsplit('.').next().unwrap_or(after_dollar)
}

fn clean_static_decl_name(module: &Module, cls: &ClassData) -> String {
    let desc = sym_str(module, cls.descriptor);
    let leaf = descriptor_leaf_name(&desc);
    if !leaf.is_empty() {
        let cleaned = clean_component_name(leaf);
        if !cleaned.is_empty() {
            return cleaned;
        }
    }
    let name = sym_str(module, cls.name);
    let name_leaf = descriptor_leaf_name(&name);
    let cleaned = clean_component_name(name_leaf);
    if cleaned.is_empty() {
        "Component".to_string()
    } else {
        cleaned
    }
}

fn extract_options_carrier_target(module: &Module, cls: &ClassData) -> Option<String> {
    let desc = sym_str(module, cls.descriptor);
    let name = sym_str(module, cls.name);
    for cand in [descriptor_leaf_name(&desc), descriptor_leaf_name(&name)] {
        if let Some(rest) = cand
            .strip_prefix("__Options_")
            .or_else(|| cand.strip_prefix("$$Options_"))
            && !rest.is_empty()
        {
            let clean = clean_component_name(rest);
            if !clean.is_empty() {
                return Some(clean);
            }
        }
    }
    None
}

fn static_class_package_prefix(module: &Module, cls: &ClassData) -> String {
    let desc = sym_str(module, cls.descriptor);
    let source = if desc.is_empty() {
        sym_str(module, cls.name)
    } else {
        desc
    };
    let stripped = OhmUrl::strip_descriptor(&source);
    let peeled = OhmUrl::peel_ohmurl_path(stripped);
    match peeled.rsplit_once('/') {
        Some((pkg, _)) => pkg.to_string(),
        None => String::new(),
    }
}

fn component_references_options_class(
    module: &Module,
    comp_cls: &ClassData,
    options_cid: ClassId,
) -> bool {
    for &fid in &comp_cls.methods {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        let mname = sym_str(module, fd.name);
        if fd.kind != FunctionKind::Constructor
            && !matches!(
                mname.as_str(),
                "<ctor>" | "__initializeStruct" | "__updateStruct"
            )
        {
            continue;
        }
        if let Some(sig) = &fd.sig
            && sig
                .param_tys
                .iter()
                .any(|ty| matches!(ty, Ty::Static(StaticTy::Reference(cid)) if *cid == options_cid))
        {
            return true;
        }
        for &vid in &fd.params {
            if let Some(val) = module.value(vid)
                && matches!(val.ty, Ty::Static(StaticTy::Reference(cid)) if cid == options_cid)
            {
                return true;
            }
        }
    }
    false
}

fn is_companion_options_carrier_for_component(
    module: &Module,
    options_cid: ClassId,
    options_cls: &ClassData,
    comp_cid: ClassId,
    comp_cls: &ClassData,
) -> bool {
    if options_cid == comp_cid
        || options_cls.is_external()
        || options_cls.role.is_metadata()
        || !is_static_arkts_class(module, options_cls)
    {
        return false;
    }
    let Some(target_name) = extract_options_carrier_target(module, options_cls) else {
        return false;
    };
    if !matches!(
        classify_static_arkui_target(module, comp_cls),
        Some(StaticArkUiTarget::ComponentStruct { .. })
    ) {
        return false;
    }
    if clean_static_decl_name(module, comp_cls) != target_name {
        return false;
    }
    if static_class_package_prefix(module, options_cls)
        != static_class_package_prefix(module, comp_cls)
    {
        return false;
    }
    options_cls
        .modifiers
        .intersects(Modifiers::INTERFACE.union(Modifiers::SYNTHETIC))
        || component_references_options_class(module, comp_cls, options_cid)
}

fn has_lambda_carrier_name(s: &str) -> bool {
    s.contains("%%lambda-")
        || s.contains("LambdaObject")
        || s.contains("$lambda$")
        || s.contains("%%partial-")
}

fn is_arkui_framework_super_origin(stripped: &str) -> bool {
    stripped.starts_with("arkui/")
        || stripped.starts_with("arkui.")
        || stripped.starts_with("@ohos/arkui")
        || stripped.starts_with("@ohos.arkui")
        || stripped.starts_with("@ohos:arkui")
        || stripped.starts_with("ohos/arkui")
        || stripped.starts_with("@kit/ArkUI")
        || stripped.starts_with("@kit.ArkUI")
        || stripped.starts_with("@kit:ArkUI")
        || stripped.starts_with("@arkoala/")
}

fn classify_static_view_super(
    module: &Module,
    super_cls: &ClassData,
) -> Option<ArkUiDecoratorKind> {
    if !super_cls.is_external() {
        return None;
    }
    let desc = sym_str(module, super_cls.descriptor);
    let stripped = OhmUrl::strip_descriptor(&desc);
    if !is_arkui_framework_super_origin(stripped) {
        return None;
    }
    let leaf = {
        let l = descriptor_leaf_name(&desc);
        if l.is_empty() {
            sym_str(module, super_cls.name)
        } else {
            l.to_string()
        }
    };
    match leaf.as_str() {
        "CustomComponentV2" => Some(ArkUiDecoratorKind::ComponentV2),
        "CustomComponent" => Some(ArkUiDecoratorKind::Component),
        "BaseCustomDialog" => Some(ArkUiDecoratorKind::CustomDialog),
        other => match classify_arkui_view_base(other) {
            Some(ArkUiViewVersion::V2) => Some(ArkUiDecoratorKind::ComponentV2),
            Some(ArkUiViewVersion::V1) => Some(ArkUiDecoratorKind::Component),
            None => None,
        },
    }
}

fn classify_static_arkui_target(module: &Module, cls: &ClassData) -> Option<StaticArkUiTarget> {
    if cls.is_external()
        || cls.role != ClassRole::Normal
        || cls.modifiers.intersects(
            Modifiers::INTERFACE
                .union(Modifiers::ANNOTATION)
                .union(Modifiers::ENUM),
        )
        || !is_static_arkts_class(module, cls)
        || extract_options_carrier_target(module, cls).is_some()
    {
        return None;
    }
    let desc = sym_str(module, cls.descriptor);
    let name = sym_str(module, cls.name);
    if has_lambda_carrier_name(&desc) || has_lambda_carrier_name(&name) {
        return None;
    }

    let mut explicit_primary: Option<ArkUiDecoratorKind> = None;
    let mut has_observed = false;
    for ann in &cls.annotations {
        if let ParsedAnnotation::ArkUi { kind, .. } = classify_static_annotation(module, ann) {
            match kind {
                ArkUiDecoratorKind::Component
                | ArkUiDecoratorKind::ComponentV2
                | ArkUiDecoratorKind::CustomDialog => {
                    if explicit_primary.is_none() || kind == ArkUiDecoratorKind::ComponentV2 {
                        explicit_primary = Some(kind);
                    }
                }
                ArkUiDecoratorKind::Observed | ArkUiDecoratorKind::ObservedV2 => {
                    has_observed = true;
                }
                _ => {}
            }
        }
    }

    let super_default = cls
        .super_class
        .and_then(|scid| module.class(scid))
        .and_then(|scls| classify_static_view_super(module, scls));

    if let Some(primary) = explicit_primary.or(super_default) {
        return Some(StaticArkUiTarget::ComponentStruct {
            default_primary: primary,
        });
    }
    if has_observed {
        return Some(StaticArkUiTarget::ObservedClass);
    }
    None
}

// ── Annotation Classification & Formatting ───────────────────────────────────

fn is_skipped_internal_annotation_desc(desc: &str, stripped: &str) -> bool {
    desc.ends_with("/annotation/Async;")
        || stripped.starts_with("arkruntime/annotation/")
        || stripped.starts_with("std/annotations/")
        || stripped.starts_with("std/annotation/")
        || stripped.starts_with("std/core/")
        || stripped.starts_with("ets/annotation/")
        || stripped.starts_with("arkts/annotation/")
        || stripped.starts_with("_ES")
}

fn is_arkui_annotation_origin(stripped: &str, acls: &ClassData) -> bool {
    if !acls.is_external() {
        return false;
    }
    stripped.starts_with("arkui/")
        || stripped.starts_with("arkui.")
        || stripped.starts_with("@ohos.arkui")
        || stripped.starts_with("@ohos:arkui")
        || stripped.starts_with("ohos/arkui")
        || stripped.starts_with("@kit.ArkUI")
        || stripped.starts_with("@kit:ArkUI")
        || stripped.starts_with("@arkoala/")
        || ((stripped.starts_with("@ohos/") || stripped.starts_with("@kit/"))
            && OhmUrl::is_sdk_specifier(stripped))
        || stripped.starts_with("@ohos.")
        || stripped.starts_with("@ohos:")
        || stripped.starts_with("@kit.")
        || stripped.starts_with("@kit:")
}

fn classify_static_annotation(module: &Module, ann: &Annotation) -> ParsedAnnotation {
    let Some(acls) = module.class(ann.class) else {
        return ParsedAnnotation::SkipInternal;
    };
    let desc = sym_str(module, acls.descriptor);
    let stripped = OhmUrl::strip_descriptor(&desc);
    if is_skipped_internal_annotation_desc(&desc, stripped) {
        return ParsedAnnotation::SkipInternal;
    }
    if is_arkui_annotation_origin(stripped, acls) {
        let short_owned;
        let short = {
            let l = descriptor_leaf_name(&desc);
            if l.is_empty() {
                short_owned = sym_str(module, acls.name);
                short_owned.as_str()
            } else {
                l
            }
        };
        match short {
            "PropRef" => {
                return ParsedAnnotation::ArkUi {
                    kind: ArkUiDecoratorKind::Prop,
                    at_name: "@PropRef",
                };
            }
            "StoragePropRef" => {
                return ParsedAnnotation::ArkUi {
                    kind: ArkUiDecoratorKind::StorageProp,
                    at_name: "@StoragePropRef",
                };
            }
            "LocalStoragePropRef" => {
                return ParsedAnnotation::ArkUi {
                    kind: ArkUiDecoratorKind::LocalStorageProp,
                    at_name: "@LocalStoragePropRef",
                };
            }
            other => {
                if let Some((kind, at_name)) = classify_arkui_decorator_ident(other).or_else(|| {
                    other
                        .strip_suffix("Annotation")
                        .and_then(classify_arkui_decorator_ident)
                }) {
                    return ParsedAnnotation::ArkUi { kind, at_name };
                }
            }
        }
    }
    let ty_name = format_static_class_ty(module, ann.class);
    ParsedAnnotation::User {
        at_name: format!("@{ty_name}"),
    }
}

fn format_ann_elem_key(raw: &str) -> String {
    if is_legal_ident(raw) {
        raw.to_string()
    } else {
        render_string(raw)
    }
}

fn format_number_bits(bits: u64) -> String {
    let v = f64::from_bits(bits);
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    if v == 0.0 && v.is_sign_negative() {
        return "-0".to_string();
    }
    if v.fract() == 0.0 && v >= (i64::MIN as f64) && v < (i64::MAX as f64) {
        return (v as i64).to_string();
    }
    v.to_string()
}

/// Format a [`Lit`] constant iteratively on an explicit heap workstack (`0` recursion).
fn format_lit_iterative(module: &Module, root: &Lit) -> String {
    enum LitTask<'a> {
        Eval(&'a Lit),
        Raw(&'static str),
        RawOwned(String),
    }

    let mut out = String::new();
    let mut stack = vec![LitTask::Eval(root)];
    while let Some(task) = stack.pop() {
        match task {
            LitTask::Raw(s) => out.push_str(s),
            LitTask::RawOwned(s) => out.push_str(&s),
            LitTask::Eval(lit) => match lit {
                Lit::Undefined | Lit::Hole => out.push_str("undefined"),
                Lit::Null => out.push_str("null"),
                Lit::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Lit::Int64(n) => out.push_str(&n.to_string()),
                Lit::UInt64(n) => out.push_str(&n.to_string()),
                Lit::BigInt(s) => {
                    out.push_str(s);
                    out.push('n');
                }
                Lit::Number(bits) => out.push_str(&format_number_bits(*bits)),
                Lit::String(s) => out.push_str(&render_string(s)),
                Lit::Utf16(units) => {
                    out.push_str(&render_string(&String::from_utf16_lossy(units)));
                }
                Lit::MethodRef(fid) => {
                    let fname = module
                        .func(*fid)
                        .map(|fd| sanitize(&sym_str(module, fd.name)))
                        .unwrap_or_else(|| "undefined".to_string());
                    out.push_str(&fname);
                }
                Lit::Array(items) => {
                    out.push('[');
                    stack.push(LitTask::Raw("]"));
                    for (idx, item) in items.iter().enumerate().rev() {
                        stack.push(LitTask::Eval(item));
                        if idx > 0 {
                            stack.push(LitTask::Raw(", "));
                        }
                    }
                }
                Lit::Object(entries) => {
                    if entries.is_empty() {
                        out.push_str("{}");
                    } else {
                        out.push_str("{ ");
                        stack.push(LitTask::Raw(" }"));
                        for (idx, (k, v)) in entries.iter().enumerate().rev() {
                            stack.push(LitTask::Eval(v));
                            let key_s = match k {
                                Lit::String(ks) => format_ann_elem_key(ks),
                                other => render_scalar_lit_fallback(other),
                            };
                            stack.push(LitTask::RawOwned(format!("{key_s}: ")));
                            if idx > 0 {
                                stack.push(LitTask::Raw(", "));
                            }
                        }
                    }
                }
            },
        }
    }
    out
}

fn render_scalar_lit_fallback(lit: &Lit) -> String {
    match lit {
        Lit::Int64(n) => n.to_string(),
        Lit::UInt64(n) => n.to_string(),
        Lit::Number(bits) => format_number_bits(*bits),
        Lit::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Lit::String(s) => render_string(s),
        _ => render_string("key"),
    }
}

fn format_ann_value(module: &Module, av: &AnnValue) -> String {
    match av {
        AnnValue::Const(cid) => lit_of(module, *cid)
            .map(|l| format_lit_iterative(module, &l))
            .unwrap_or_else(|| "undefined".to_string()),
        AnnValue::Class(cid) => format_static_class_ty(module, *cid),
        AnnValue::Field(cid, fid) => {
            let fname = module
                .class(*cid)
                .and_then(|c| c.fields.get(fid.index()))
                .map(|f| sanitize_static_field_name(&sym_str(module, f.name)))
                .unwrap_or_else(|| format!("field_{}", fid.index()));
            format!("{}.{fname}", format_static_class_ty(module, *cid))
        }
        AnnValue::Name(sym) => render_string(&sym_str(module, *sym)),
    }
}

fn is_positional_single_arg_decorator(kind: Option<ArkUiDecoratorKind>, key: &str) -> bool {
    if key == "value" {
        return true;
    }
    match kind {
        Some(
            ArkUiDecoratorKind::Monitor
            | ArkUiDecoratorKind::SyncMonitor
            | ArkUiDecoratorKind::Watch
            | ArkUiDecoratorKind::StorageLink
            | ArkUiDecoratorKind::StorageProp
            | ArkUiDecoratorKind::LocalStorageLink
            | ArkUiDecoratorKind::LocalStorageProp
            | ArkUiDecoratorKind::Type
            | ArkUiDecoratorKind::Consume
            | ArkUiDecoratorKind::Consumer,
        ) => true,
        Some(ArkUiDecoratorKind::Provide | ArkUiDecoratorKind::Provider) => {
            matches!(key, "alias" | "aliasName")
        }
        _ => false,
    }
}

fn format_static_annotation_text(
    module: &Module,
    ann: &Annotation,
    kind: Option<ArkUiDecoratorKind>,
    at_name: &str,
) -> String {
    if ann.elements.is_empty() {
        return at_name.to_string();
    }
    if ann.elements.len() == 1 {
        let (k_sym, av) = &ann.elements[0];
        let key = sym_str(module, *k_sym);
        if matches!(
            kind,
            Some(ArkUiDecoratorKind::Monitor | ArkUiDecoratorKind::SyncMonitor)
        ) && let AnnValue::Const(cid) = av
            && let Some(Lit::Array(ref items)) = lit_of(module, *cid)
            && !items.is_empty()
        {
            let args: Vec<String> = items
                .iter()
                .map(|it| format_lit_iterative(module, it))
                .collect();
            return format!("{at_name}({})", args.join(", "));
        }
        if is_positional_single_arg_decorator(kind, &key) {
            return format!("{at_name}({})", format_ann_value(module, av));
        }
    }
    let elems: Vec<String> = ann
        .elements
        .iter()
        .map(|(k_sym, av)| {
            let ks = sym_str(module, *k_sym);
            format!(
                "{}: {}",
                format_ann_elem_key(&ks),
                format_ann_value(module, av)
            )
        })
        .collect();
    format!("{at_name}({{ {} }})", elems.join(", "))
}

fn class_decorator_rank(kind: ArkUiDecoratorKind) -> u8 {
    match kind {
        ArkUiDecoratorKind::Entry => 0,
        ArkUiDecoratorKind::Preview => 1,
        ArkUiDecoratorKind::Reusable | ArkUiDecoratorKind::ReusableV2 => 2,
        ArkUiDecoratorKind::CustomDialog => 3,
        ArkUiDecoratorKind::Component | ArkUiDecoratorKind::ComponentV2 => 4,
        ArkUiDecoratorKind::Observed | ArkUiDecoratorKind::ObservedV2 => 5,
        ArkUiDecoratorKind::Sendable => 6,
        _ => 7,
    }
}

fn is_arkui_field_decorator_kind(kind: ArkUiDecoratorKind) -> bool {
    matches!(
        kind,
        ArkUiDecoratorKind::State
            | ArkUiDecoratorKind::Prop
            | ArkUiDecoratorKind::Link
            | ArkUiDecoratorKind::ObjectLink
            | ArkUiDecoratorKind::Provide
            | ArkUiDecoratorKind::Consume
            | ArkUiDecoratorKind::Provider
            | ArkUiDecoratorKind::Consumer
            | ArkUiDecoratorKind::Local
            | ArkUiDecoratorKind::Param
            | ArkUiDecoratorKind::Once
            | ArkUiDecoratorKind::Event
            | ArkUiDecoratorKind::Trace
            | ArkUiDecoratorKind::Track
            | ArkUiDecoratorKind::Require
            | ArkUiDecoratorKind::Watch
            | ArkUiDecoratorKind::StorageLink
            | ArkUiDecoratorKind::StorageProp
            | ArkUiDecoratorKind::LocalStorageLink
            | ArkUiDecoratorKind::LocalStorageProp
            | ArkUiDecoratorKind::BuilderParam
            | ArkUiDecoratorKind::Type
            | ArkUiDecoratorKind::Env
            | ArkUiDecoratorKind::CustomEnv
    )
}

fn field_decorator_rank(kind: ArkUiDecoratorKind, has_param: bool) -> u8 {
    if has_param {
        match kind {
            ArkUiDecoratorKind::Param => 0,
            ArkUiDecoratorKind::Once => 1,
            ArkUiDecoratorKind::Require => 2,
            ArkUiDecoratorKind::Type => 3,
            ArkUiDecoratorKind::Watch => 10,
            _ => 4,
        }
    } else {
        match kind {
            ArkUiDecoratorKind::Require => 0,
            ArkUiDecoratorKind::State
            | ArkUiDecoratorKind::Prop
            | ArkUiDecoratorKind::Link
            | ArkUiDecoratorKind::ObjectLink
            | ArkUiDecoratorKind::Provide
            | ArkUiDecoratorKind::Consume
            | ArkUiDecoratorKind::Provider
            | ArkUiDecoratorKind::Consumer
            | ArkUiDecoratorKind::Local
            | ArkUiDecoratorKind::Param
            | ArkUiDecoratorKind::Event
            | ArkUiDecoratorKind::Trace
            | ArkUiDecoratorKind::Track
            | ArkUiDecoratorKind::StorageLink
            | ArkUiDecoratorKind::StorageProp
            | ArkUiDecoratorKind::LocalStorageLink
            | ArkUiDecoratorKind::LocalStorageProp
            | ArkUiDecoratorKind::BuilderParam
            | ArkUiDecoratorKind::Env
            | ArkUiDecoratorKind::CustomEnv => 1,
            ArkUiDecoratorKind::Once => 2,
            ArkUiDecoratorKind::Type => 3,
            ArkUiDecoratorKind::Watch => 10,
            _ => 4,
        }
    }
}

// ── Reactive Wrapper Unwrapping & Property Planning ──────────────────────────

fn is_arkui_state_wrapper_class_desc(desc: &str) -> bool {
    let stripped = OhmUrl::strip_descriptor(desc);
    let leaf = descriptor_leaf_name(desc);
    let base_leaf = leaf.split('<').next().unwrap_or(leaf);
    if base_leaf.ends_with("DecoratedVariable")
        || base_leaf.ends_with("DecoratedVariableBase")
        || matches!(
            base_leaf,
            "MutableState"
                | "ReadonlyState"
                | "IMutableStateMeta"
                | "SubscribedAbstractProperty"
                | "DecoratedV1VariableBase"
                | "DecoratedV2VariableBase"
        )
        || classify_arkui_v1_wrapper(base_leaf).is_some()
    {
        return true;
    }
    (stripped.starts_with("arkui/stateManagement/")
        || stripped.starts_with("@ohos/arkui/stateManagement/")
        || stripped.starts_with("@ohos.arkui.StateManagement"))
        && (base_leaf.contains("Decorated")
            || base_leaf.contains("State")
            || base_leaf.contains("Property")
            || (base_leaf.starts_with('I') && base_leaf.ends_with("Variable")))
}

fn is_arkui_state_wrapper_ty(module: &Module, ty: &Ty) -> bool {
    let Ty::Static(StaticTy::Reference(cid)) = ty else {
        return false;
    };
    let Some(cls) = module.class(*cid) else {
        return false;
    };
    let desc = sym_str(module, cls.descriptor);
    if !desc.is_empty() && is_arkui_state_wrapper_class_desc(&desc) {
        return true;
    }
    let name = sym_str(module, cls.name);
    !name.is_empty() && is_arkui_state_wrapper_class_desc(&name)
}

fn try_unwrap_specialized_wrapper_ty(module: &Module, ty: &Ty) -> Option<String> {
    let Ty::Static(StaticTy::Reference(cid)) = ty else {
        return None;
    };
    let cls = module.class(*cid)?;
    let desc = sym_str(module, cls.descriptor);
    if !is_arkui_state_wrapper_class_desc(&desc) {
        return None;
    }
    let stripped = OhmUrl::strip_descriptor(&desc);
    // Support `<Inner>` generic suffix if preserved in a forensic/synthetic descriptor.
    if let Some((_, after_lt)) = stripped.split_once('<')
        && let Some((inner, _)) = after_lt.rsplit_once('>')
    {
        let trimmed = inner.trim();
        if !trimmed.is_empty() {
            return Some(format_static_descriptor(trimmed));
        }
    }
    None
}

fn is_erased_object_or_any_ty(module: &Module, ty: &Ty) -> bool {
    match ty {
        Ty::Any | Ty::Unknown => true,
        Ty::Static(StaticTy::Reference(cid)) => module
            .class(*cid)
            .is_some_and(|c| sym_str(module, c.descriptor) == "Lstd/core/Object;"),
        _ => false,
    }
}

fn find_companion_options_prop_ty(
    module: &Module,
    comp_cid: ClassId,
    comp_cls: &ClassData,
    raw_prop: &str,
) -> Option<String> {
    for (idx, cls) in module.classes.iter().enumerate() {
        let cand_cid = ClassId::new(idx as u32);
        if !is_companion_options_carrier_for_component(module, cand_cid, cls, comp_cid, comp_cls) {
            continue;
        }
        let getter_name = format!("%%get-{raw_prop}");
        for &fid in &cls.methods {
            if let Some(fd) = module.func(fid)
                && sym_str(module, fd.name) == getter_name
                && let Some(rty) = fd.sig.as_ref().and_then(|s| s.return_ty.as_ref())
            {
                let formatted = strip_optional_undefined_union(&format_static_ty(module, rty));
                if !formatted.is_empty() && formatted != "void" && formatted != "Object" {
                    return Some(formatted);
                }
            }
        }
        for fld in &cls.fields {
            let fnm = sym_str(module, fld.name);
            let peeled = fnm.strip_prefix("%%property-").unwrap_or(&fnm);
            if peeled == raw_prop {
                let formatted = strip_optional_undefined_union(&format_static_ty(module, &fld.ty));
                if !formatted.is_empty() && formatted != "void" && formatted != "Object" {
                    return Some(formatted);
                }
            }
        }
    }
    None
}

fn strip_optional_undefined_union(ty_str: &str) -> String {
    let parts: Vec<&str> = ty_str
        .split('|')
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "undefined" && *p != "null")
        .collect();
    if parts.is_empty() {
        ty_str.trim().to_string()
    } else {
        parts.join(" | ")
    }
}

struct PlannedProp<'a> {
    raw_prop: String,
    clean_name: String,
    direct_field: Option<(FieldId, &'a FieldData)>,
    backing_field: Option<(FieldId, &'a FieldData, bool)>, // bool: true = `__backing_*`, false = `%%property-*`
    getter_fid: Option<FuncId>,
    setter_fid: Option<FuncId>,
}

struct ResolvedStaticField {
    clean_name: String,
    user_anns: Vec<String>,
    arkui_decs: Vec<String>,
    vis_kw: &'static str,
    static_kw: &'static str,
    readonly_kw: &'static str,
    ty_str: String,
    init_str: Option<String>,
}

#[derive(Default)]
struct ResolvedFieldPlan {
    fields: Vec<ResolvedStaticField>,
    suppressed_accessors: BTreeSet<FuncId>,
    extra_method_decs: BTreeMap<FuncId, Vec<String>>,
    folded_backing_to_prop: BTreeMap<String, String>,
    consumed_ctor_hoists: BTreeMap<String, String>,
}

fn is_skip_internal_arkui_field(raw_fname: &str, fld: &FieldData) -> bool {
    if raw_fname.starts_with("__options_has_") {
        return true;
    }
    if fld.is_synthetic()
        && !raw_fname.starts_with("__backing_")
        && !raw_fname.starts_with("%%property-")
        && (raw_fname.starts_with("__arkui_")
            || raw_fname.starts_with("__v2_")
            || raw_fname.starts_with("__meta")
            || raw_fname.starts_with("___"))
    {
        return true;
    }
    false
}

fn is_trivial_passthrough_accessor(em: &mut Emitter<'_>, fid: FuncId, is_setter: bool) -> bool {
    let Some(fd) = em.module().func(fid) else {
        return false;
    };
    if fd.is_synthetic() {
        return true;
    }
    if fd.is_bodyless() {
        return false;
    }
    let body = em.peek_prepared(fid, false).body().to_vec();
    let non_elided = collect_single_block_non_elided_leaves(&body);
    let Some(leaves) = non_elided else {
        return false;
    };
    if is_setter {
        match leaves.as_slice() {
            [
                Leaf::Raw(Stmt::StoreProp {
                    object: Expr::Ident(r),
                    ..
                }),
            ]
            | [
                Leaf::Raw(Stmt::StoreProp {
                    object: Expr::Ident(r),
                    ..
                }),
                Leaf::Raw(Stmt::Return(None)),
            ] => r == "this",
            _ => false,
        }
    } else {
        matches!(
            leaves.as_slice(),
            [Leaf::Raw(Stmt::Return(Some(Expr::PropName { object, .. })))]
                if matches!(object.as_ref(), Expr::Ident(r) if r == "this")
        )
    }
}

fn collect_single_block_non_elided_leaves(body: &[SNode]) -> Option<Vec<&Leaf>> {
    if body.len() != 1 {
        return None;
    }
    let SNode::Stmts(leaves) = &body[0] else {
        return None;
    };
    Some(
        leaves
            .iter()
            .filter(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
            .collect(),
    )
}

struct FieldPlanInputs<'a> {
    hoisted_static_inits: &'a BTreeMap<String, String>,
    ctor_hoisted_inits: &'a BTreeMap<String, String>,
    init_struct_hoisted_inits: &'a BTreeMap<String, String>,
    pre_suppressed_fids: &'a BTreeSet<FuncId>,
}

fn lookup_hoisted_entry<'a>(
    map: &'a BTreeMap<String, String>,
    clean_name: &str,
    raw_prop: &str,
    raw_backing_key: Option<&str>,
) -> Option<(&'a str, &'a String)> {
    if let Some((k, v)) = map.get_key_value(clean_name) {
        return Some((k.as_str(), v));
    }
    if let Some((k, v)) = map.get_key_value(raw_prop) {
        return Some((k.as_str(), v));
    }
    if let Some(bk) = raw_backing_key
        && let Some((k, v)) = map.get_key_value(bk)
    {
        return Some((k.as_str(), v));
    }
    None
}

#[allow(
    clippy::too_many_lines,
    reason = "cohesive property-folding planner merges direct fields, __backing_*/%%property-* fields, %%get-*/%%set-* accessors, types, and initializers in one deterministic pass"
)]
fn plan_and_resolve_fields(
    em: &mut Emitter<'_>,
    class_id: ClassId,
    inputs: &FieldPlanInputs<'_>,
) -> ResolvedFieldPlan {
    let Some(cls) = em.module().class(class_id).cloned() else {
        return ResolvedFieldPlan::default();
    };

    let mut getters_by_prop: BTreeMap<String, FuncId> = BTreeMap::new();
    let mut setters_by_prop: BTreeMap<String, FuncId> = BTreeMap::new();
    let mut computed_props: BTreeSet<String> = BTreeSet::new();
    let mut extra_method_decs: BTreeMap<FuncId, Vec<String>> = BTreeMap::new();

    for &fid in &cls.methods {
        let Some(fd) = em.module().func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(em.module(), fd.name);
        if let Some(prop) = mname.strip_prefix("%%get-")
            && !prop.is_empty()
        {
            getters_by_prop.entry(prop.to_string()).or_insert(fid);
            for ann in &fd.annotations {
                if let ParsedAnnotation::ArkUi {
                    kind: ArkUiDecoratorKind::Computed,
                    ..
                } = classify_static_annotation(em.module(), ann)
                {
                    computed_props.insert(prop.to_string());
                }
            }
        } else if let Some(prop) = mname.strip_prefix("%%set-")
            && !prop.is_empty()
        {
            setters_by_prop.entry(prop.to_string()).or_insert(fid);
        }
    }

    // Check if `@Computed` was placed on `__backing_<prop>` rather than `%%get-<prop>`.
    for fld in &cls.fields {
        if fld.is_external() {
            continue;
        }
        let raw_fname = sym_str(em.module(), fld.name);
        let Some(prop) = raw_fname
            .strip_prefix("__backing_")
            .or_else(|| raw_fname.strip_prefix("%%property-"))
        else {
            continue;
        };
        if prop.is_empty() {
            continue;
        }
        for ann in &fld.annotations {
            if let ParsedAnnotation::ArkUi {
                kind: ArkUiDecoratorKind::Computed,
                at_name,
            } = classify_static_annotation(em.module(), ann)
            {
                computed_props.insert(prop.to_string());
                if let Some(&gfid) = getters_by_prop.get(prop) {
                    let formatted = format_static_annotation_text(
                        em.module(),
                        ann,
                        Some(ArkUiDecoratorKind::Computed),
                        at_name,
                    );
                    let entry = extra_method_decs.entry(gfid).or_default();
                    if !entry.contains(&formatted) {
                        entry.push(formatted);
                    }
                }
            }
        }
    }

    let mut planned: Vec<PlannedProp<'_>> = Vec::new();
    let mut prop_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    // Map sanitized raw backing field names (`__backing_count`, `__property_count`) -> clean prop (`count`)
    // ONLY for properties that were actually folded into a field declaration.
    let mut folded_backing_to_prop: BTreeMap<String, String> = BTreeMap::new();
    let mut unfolded_backing_fields: Vec<&FieldData> = Vec::new();

    for (fi, fld) in cls.fields.iter().enumerate() {
        if fld.is_external() {
            continue;
        }
        let field_id = FieldId::new(fi as u32);
        let raw_fname = sym_str(em.module(), fld.name);
        if is_skip_internal_arkui_field(&raw_fname, fld) {
            continue;
        }
        if let Some(prop) = raw_fname.strip_prefix("__backing_")
            && !prop.is_empty()
        {
            if computed_props.contains(prop) {
                unfolded_backing_fields.push(fld);
                continue;
            }
            let clean = sanitize_static_field_name(prop);
            let idx = *prop_to_idx.entry(prop.to_string()).or_insert_with(|| {
                let i = planned.len();
                planned.push(PlannedProp {
                    raw_prop: prop.to_string(),
                    clean_name: clean,
                    direct_field: None,
                    backing_field: None,
                    getter_fid: getters_by_prop.get(prop).copied(),
                    setter_fid: setters_by_prop.get(prop).copied(),
                });
                i
            });
            planned[idx].backing_field = Some((field_id, fld, true));
            continue;
        }
        if let Some(prop) = raw_fname.strip_prefix("%%property-")
            && !prop.is_empty()
        {
            if computed_props.contains(prop) {
                unfolded_backing_fields.push(fld);
                continue;
            }
            let clean = sanitize_static_field_name(prop);
            let idx = *prop_to_idx.entry(prop.to_string()).or_insert_with(|| {
                let i = planned.len();
                planned.push(PlannedProp {
                    raw_prop: prop.to_string(),
                    clean_name: clean,
                    direct_field: None,
                    backing_field: None,
                    getter_fid: getters_by_prop.get(prop).copied(),
                    setter_fid: setters_by_prop.get(prop).copied(),
                });
                i
            });
            if planned[idx].backing_field.is_none() {
                planned[idx].backing_field = Some((field_id, fld, false));
            }
            continue;
        }

        if computed_props.contains(&raw_fname) {
            continue;
        }
        let clean = sanitize_static_field_name(&raw_fname);
        let idx = *prop_to_idx.entry(raw_fname.clone()).or_insert_with(|| {
            let i = planned.len();
            planned.push(PlannedProp {
                raw_prop: raw_fname,
                clean_name: clean,
                direct_field: None,
                backing_field: None,
                getter_fid: None,
                setter_fid: None,
            });
            i
        });
        planned[idx].direct_field = Some((field_id, fld));
        if planned[idx].getter_fid.is_none() {
            planned[idx].getter_fid = getters_by_prop.get(&planned[idx].raw_prop).copied();
        }
        if planned[idx].setter_fid.is_none() {
            planned[idx].setter_fid = setters_by_prop.get(&planned[idx].raw_prop).copied();
        }
    }

    // Also capture accessor-only reactive properties (`%%get-<prop>` carrying `@Local`/`@Param`/etc.
    // without a local backing field).
    for &fid in &cls.methods {
        let Some(fd) = em.module().func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(em.module(), fd.name);
        let Some(prop) = mname.strip_prefix("%%get-") else {
            continue;
        };
        if prop.is_empty() || computed_props.contains(prop) || prop_to_idx.contains_key(prop) {
            continue;
        }
        let has_field_dec = fd.annotations.iter().any(|ann| {
            matches!(
                classify_static_annotation(em.module(), ann),
                ParsedAnnotation::ArkUi { kind, .. } if is_arkui_field_decorator_kind(kind)
            )
        }) || setters_by_prop
            .get(prop)
            .and_then(|&sfid| em.module().func(sfid))
            .is_some_and(|sfd| {
                sfd.annotations.iter().any(|ann| {
                    matches!(
                        classify_static_annotation(em.module(), ann),
                        ParsedAnnotation::ArkUi { kind, .. } if is_arkui_field_decorator_kind(kind)
                    )
                })
            });
        if has_field_dec {
            let i = planned.len();
            prop_to_idx.insert(prop.to_string(), i);
            planned.push(PlannedProp {
                raw_prop: prop.to_string(),
                clean_name: sanitize_static_field_name(prop),
                direct_field: None,
                backing_field: None,
                getter_fid: Some(fid),
                setter_fid: setters_by_prop.get(prop).copied(),
            });
        }
    }

    let mut resolved_fields: Vec<ResolvedStaticField> = Vec::new();
    let mut suppressed_accessors: BTreeSet<FuncId> = BTreeSet::new();
    let mut consumed_ctor_hoists: BTreeMap<String, String> = BTreeMap::new();

    for prop in planned {
        let mut user_anns: Vec<String> = Vec::new();
        let mut arkui_pairs: Vec<(ArkUiDecoratorKind, String)> = Vec::new();

        let mut collect_site_anns = |module: &Module, anns: &[Annotation]| {
            for ann in anns {
                match classify_static_annotation(module, ann) {
                    ParsedAnnotation::SkipInternal => {}
                    ParsedAnnotation::ArkUi { kind, at_name } => {
                        if kind == ArkUiDecoratorKind::Computed {
                            continue;
                        }
                        let text = format_static_annotation_text(module, ann, Some(kind), at_name);
                        if !arkui_pairs.iter().any(|(_, existing)| existing == &text) {
                            arkui_pairs.push((kind, text));
                        }
                    }
                    ParsedAnnotation::User { at_name } => {
                        let text = format_static_annotation_text(module, ann, None, &at_name);
                        if !user_anns.contains(&text) {
                            user_anns.push(text);
                        }
                    }
                }
            }
        };

        if let Some((_, dfld)) = prop.direct_field {
            collect_site_anns(em.module(), &dfld.annotations);
        }
        if let Some((_, bfld, _)) = prop.backing_field {
            collect_site_anns(em.module(), &bfld.annotations);
        }
        if let Some(gfid) = prop.getter_fid
            && let Some(gfd) = em.module().func(gfid)
        {
            collect_site_anns(em.module(), &gfd.annotations);
        }
        if let Some(sfid) = prop.setter_fid
            && let Some(sfd) = em.module().func(sfid)
        {
            collect_site_anns(em.module(), &sfd.annotations);
        }

        let is_backing_underscore = prop.backing_field.is_some_and(|(_, _, is_ub)| is_ub);
        let is_property_percent = prop.backing_field.is_some_and(|(_, _, is_ub)| !is_ub);
        let has_arkui_dec = !arkui_pairs.is_empty();

        // When a backing field (`%%property-<prop>` or unannotated `__backing_<prop>`) has
        // non-trivial user getter/setter bodies and zero ArkUI field decorators, preserve
        // the custom `get` / `set` methods instead of collapsing them into a plain field.
        if (is_property_percent || is_backing_underscore)
            && prop.direct_field.is_none()
            && !has_arkui_dec
            && (prop.getter_fid.is_some() || prop.setter_fid.is_some())
        {
            let getter_trivial = prop
                .getter_fid
                .is_none_or(|gfid| is_trivial_passthrough_accessor(em, gfid, false));
            let setter_trivial = prop
                .setter_fid
                .is_none_or(|sfid| is_trivial_passthrough_accessor(em, sfid, true));
            if !getter_trivial || !setter_trivial {
                if let Some((_, bfld, _)) = prop.backing_field {
                    unfolded_backing_fields.push(bfld);
                }
                continue;
            }
        }

        if let Some((_, bfld, _)) = prop.backing_field {
            let raw_bf = sym_str(em.module(), bfld.name);
            folded_backing_to_prop
                .insert(sanitize_static_field_name(&raw_bf), prop.clean_name.clone());
        }
        if is_backing_underscore
            || is_property_percent
            || has_arkui_dec
            || (prop.direct_field.is_none() && prop.getter_fid.is_some())
        {
            if let Some(gfid) = prop.getter_fid {
                suppressed_accessors.insert(gfid);
            }
            if let Some(sfid) = prop.setter_fid {
                suppressed_accessors.insert(sfid);
            }
        }

        let has_param = arkui_pairs
            .iter()
            .any(|(k, _)| *k == ArkUiDecoratorKind::Param);
        arkui_pairs.sort_by_key(|(k, _)| field_decorator_rank(*k, has_param));
        let arkui_decs: Vec<String> = arkui_pairs.into_iter().map(|(_, s)| s).collect();

        // Resolve true ArkTS 1.2 property type.
        let module = em.module();
        let getter_ret_ty = prop
            .getter_fid
            .and_then(|gfid| module.func(gfid))
            .and_then(|fd| fd.sig.as_ref())
            .and_then(|s| s.return_ty.as_ref())
            .filter(|rty| {
                !matches!(rty, Ty::Static(StaticTy::Void))
                    && !is_arkui_state_wrapper_ty(module, rty)
            });
        let setter_val_ty = prop
            .setter_fid
            .and_then(|sfid| module.func(sfid))
            .and_then(|fd| {
                let hidden = usize::from(!fd.modifiers.contains(Modifiers::STATIC));
                static_method_param_ty(module, fd, hidden, hidden)
            })
            .filter(|pty| {
                !matches!(pty, Ty::Static(StaticTy::Void))
                    && !is_arkui_state_wrapper_ty(module, pty)
            });

        let primary_fld = prop
            .direct_field
            .map(|(_, f)| f)
            .or_else(|| prop.backing_field.map(|(_, f, _)| f));

        let ty_str = if let Some(fld) = primary_fld {
            let fld_is_wrapper = is_arkui_state_wrapper_ty(module, &fld.ty);
            let fld_is_erased = is_erased_object_or_any_ty(module, &fld.ty);
            if fld_is_wrapper || fld_is_erased {
                if let Some(gty) = getter_ret_ty.filter(|t| !is_erased_object_or_any_ty(module, t))
                {
                    em.format_static_ty(gty)
                } else if let Some(sty) =
                    setter_val_ty.filter(|t| !is_erased_object_or_any_ty(module, t))
                {
                    em.format_static_ty(sty)
                } else if let Some(unwrapped) = try_unwrap_specialized_wrapper_ty(module, &fld.ty) {
                    unwrapped
                } else if let Some(opt_ty) =
                    find_companion_options_prop_ty(module, class_id, &cls, &prop.raw_prop)
                {
                    opt_ty
                } else if let Some(gty) = getter_ret_ty.or(setter_val_ty) {
                    em.format_static_ty(gty)
                } else {
                    em.format_static_ty(&fld.ty)
                }
            } else if let Some(gty) =
                getter_ret_ty.filter(|t| !is_erased_object_or_any_ty(module, t))
            {
                em.format_static_ty(gty)
            } else {
                em.format_static_ty(&fld.ty)
            }
        } else if let Some(gty) = getter_ret_ty.or(setter_val_ty) {
            em.format_static_ty(gty)
        } else {
            find_companion_options_prop_ty(module, class_id, &cls, &prop.raw_prop)
                .unwrap_or_else(|| "Object".to_string())
        };

        // Resolve visibility, `static`, and `readonly` modifiers.
        let accessor_mods = prop
            .getter_fid
            .and_then(|gfid| module.func(gfid))
            .or_else(|| prop.setter_fid.and_then(|sfid| module.func(sfid)))
            .map(|fd| fd.modifiers);
        let vis_mods = if let Some(am) = accessor_mods {
            am
        } else if let Some((_, dfld)) = prop.direct_field {
            dfld.modifiers
        } else if !has_arkui_dec && let Some((_, bfld, false)) = prop.backing_field {
            bfld.modifiers
        } else {
            Modifiers::NONE
        };
        let vis_kw = if vis_mods.contains(Modifiers::PRIVATE) {
            "private "
        } else if vis_mods.contains(Modifiers::PROTECTED) {
            "protected "
        } else {
            ""
        };

        let is_static = primary_fld.is_some_and(|f| f.modifiers.contains(Modifiers::STATIC))
            || accessor_mods.is_some_and(|m| m.contains(Modifiers::STATIC));
        let static_kw = if is_static { "static " } else { "" };

        let is_readonly = !has_arkui_dec
            && prop.setter_fid.is_none()
            && prop.direct_field.is_some_and(|(_, dfld)| {
                dfld.modifiers
                    .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
            });
        let readonly_kw = if is_readonly { "readonly " } else { "" };

        // Resolve hoisted constant / literal initializer and track exact `<ctor>` consumption.
        let raw_backing_key = prop
            .backing_field
            .map(|(_, bfld, _)| sanitize_static_field_name(&sym_str(module, bfld.name)));
        let ctor_match = if is_static {
            None
        } else {
            lookup_hoisted_entry(
                inputs.ctor_hoisted_inits,
                &prop.clean_name,
                &prop.raw_prop,
                raw_backing_key.as_deref(),
            )
        };
        let const_init = prop
            .direct_field
            .and_then(|(_, dfld)| format_field_const_init_for_ty(module, dfld, &ty_str))
            .or_else(|| {
                prop.backing_field
                    .and_then(|(_, bfld, _)| format_field_const_init_for_ty(module, bfld, &ty_str))
            });

        let init_str = if let Some(ci) = const_init {
            if let Some((mkey, mraw)) = ctor_match
                && coerce_typed_literal_init(&ty_str, mraw.clone()) == ci
            {
                consumed_ctor_hoists.insert(mkey.to_string(), mraw.clone());
            }
            Some(ci)
        } else if is_static {
            inputs
                .hoisted_static_inits
                .get(&prop.clean_name)
                .or_else(|| inputs.hoisted_static_inits.get(&prop.raw_prop))
                .cloned()
                .map(|s| coerce_typed_literal_init(&ty_str, s))
        } else if let Some((mkey, mraw)) = ctor_match {
            consumed_ctor_hoists.insert(mkey.to_string(), mraw.clone());
            Some(coerce_typed_literal_init(&ty_str, mraw.clone()))
        } else {
            lookup_hoisted_entry(
                inputs.init_struct_hoisted_inits,
                &prop.clean_name,
                &prop.raw_prop,
                raw_backing_key.as_deref(),
            )
            .map(|(_, mraw)| coerce_typed_literal_init(&ty_str, mraw.clone()))
        };

        // If `ty_str` fell back to wrapper type name (e.g. `StateDecoratedVariable` when
        // no `%%get-*` signature existed) and `init_str` is a primitive literal, refine type.
        let final_ty_str = if primary_fld.is_some_and(|f| is_arkui_state_wrapper_ty(module, &f.ty))
            && getter_ret_ty.is_none()
            && setter_val_ty.is_none()
            && let Some(ref init_v) = init_str
            && let Some(inferred) = infer_arkts_prim_ty_from_init(init_v)
        {
            inferred.to_string()
        } else {
            ty_str
        };

        resolved_fields.push(ResolvedStaticField {
            clean_name: prop.clean_name,
            user_anns,
            arkui_decs,
            vis_kw,
            static_kw,
            readonly_kw,
            ty_str: final_ty_str,
            init_str,
        });
    }

    // Retain any unfolded backing field (`%%property-<prop>` / `__backing_<prop>`) that is
    // still referenced as `this.<sanitized_backing>` by at least one surviving method
    // (such as a non-folded custom `get` / `set` accessor).
    if !unfolded_backing_fields.is_empty() {
        let candidate_names: BTreeSet<String> = unfolded_backing_fields
            .iter()
            .map(|bfld| sanitize_static_field_name(&sym_str(em.module(), bfld.name)))
            .collect();
        let mut referenced_backing: BTreeSet<String> = BTreeSet::new();
        for &fid in &cls.methods {
            if inputs.pre_suppressed_fids.contains(&fid) || suppressed_accessors.contains(&fid) {
                continue;
            }
            let skip = em.module().func(fid).is_none_or(|fd| {
                fd.is_external()
                    || fd.is_bodyless()
                    || (fd.is_synthetic()
                        && sym_str(em.module(), fd.name).starts_with("lambda_invoke"))
            });
            if skip {
                continue;
            }
            let body = em.peek_prepared(fid, false).body().to_vec();
            collect_referenced_this_props_in_nodes(
                &body,
                &candidate_names,
                &mut referenced_backing,
            );
        }

        let module = em.module();
        for bfld in unfolded_backing_fields {
            let bname = sanitize_static_field_name(&sym_str(module, bfld.name));
            if !referenced_backing.contains(&bname)
                || resolved_fields.iter().any(|rf| rf.clean_name == bname)
            {
                continue;
            }
            let vis_kw = if bfld.modifiers.contains(Modifiers::PRIVATE) {
                "private "
            } else if bfld.modifiers.contains(Modifiers::PROTECTED) {
                "protected "
            } else {
                ""
            };
            let is_static = bfld.modifiers.contains(Modifiers::STATIC);
            let static_kw = if is_static { "static " } else { "" };
            let readonly_kw = if bfld
                .modifiers
                .intersects(Modifiers::READONLY.union(Modifiers::FINAL))
            {
                "readonly "
            } else {
                ""
            };
            let ty_str = em.format_static_ty(&bfld.ty);
            let const_init = format_field_const_init_for_ty(module, bfld, &ty_str);
            let init_str = if let Some(ci) = const_init {
                if !is_static
                    && let Some((mkey, mraw)) = inputs.ctor_hoisted_inits.get_key_value(&bname)
                    && coerce_typed_literal_init(&ty_str, mraw.clone()) == ci
                {
                    consumed_ctor_hoists.insert(mkey.clone(), mraw.clone());
                }
                Some(ci)
            } else if is_static {
                inputs
                    .hoisted_static_inits
                    .get(&bname)
                    .cloned()
                    .map(|s| coerce_typed_literal_init(&ty_str, s))
            } else if let Some((mkey, mraw)) = inputs.ctor_hoisted_inits.get_key_value(&bname) {
                consumed_ctor_hoists.insert(mkey.clone(), mraw.clone());
                Some(coerce_typed_literal_init(&ty_str, mraw.clone()))
            } else {
                inputs
                    .init_struct_hoisted_inits
                    .get(&bname)
                    .cloned()
                    .map(|s| coerce_typed_literal_init(&ty_str, s))
            };
            resolved_fields.push(ResolvedStaticField {
                clean_name: bname,
                user_anns: Vec::new(),
                arkui_decs: Vec::new(),
                vis_kw,
                static_kw,
                readonly_kw,
                ty_str,
                init_str,
            });
        }
    }

    ResolvedFieldPlan {
        fields: resolved_fields,
        suppressed_accessors,
        extra_method_decs,
        folded_backing_to_prop,
        consumed_ctor_hoists,
    }
}

fn coerce_typed_literal_init(ty_str: &str, init: String) -> String {
    if ty_str == "boolean" {
        if init == "0" || init == "0.0" {
            return "false".to_string();
        }
        if init == "1" || init == "1.0" {
            return "true".to_string();
        }
    }
    if matches!(
        ty_str,
        "int" | "long" | "short" | "byte" | "uint" | "ulong" | "ubyte" | "char"
    ) && let Some(int_stem) = init.strip_suffix(".0")
    {
        let digits = int_stem.strip_prefix('-').unwrap_or(int_stem);
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            return int_stem.to_string();
        }
    }
    init
}

fn infer_arkts_prim_ty_from_init(init: &str) -> Option<&'static str> {
    if init == "true" || init == "false" {
        return Some("boolean");
    }
    if init.starts_with('"') || init.starts_with('\'') {
        return Some("string");
    }
    let digits = init.strip_prefix('-').unwrap_or(init);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return Some("int");
    }
    if !digits.is_empty()
        && digits.contains('.')
        && digits.bytes().all(|b| b.is_ascii_digit() || b == b'.')
    {
        return Some("double");
    }
    None
}

fn format_field_const_init_for_ty(
    module: &Module,
    fld: &FieldData,
    ty_str: &str,
) -> Option<String> {
    let cid = fld.initial_value?;
    let lit = lit_of(module, cid)?;
    if ty_str == "boolean" || matches!(fld.ty, Ty::Static(StaticTy::U1)) {
        match lit {
            Lit::Bool(b) => return Some(if b { "true" } else { "false" }.to_string()),
            Lit::Int64(n) => return Some(if n != 0 { "true" } else { "false" }.to_string()),
            Lit::UInt64(n) => return Some(if n != 0 { "true" } else { "false" }.to_string()),
            Lit::Number(bits) => {
                let v = f64::from_bits(bits);
                return Some(if v != 0.0 { "true" } else { "false" }.to_string());
            }
            _ => {}
        }
    }
    Some(format_lit_iterative(module, &lit))
}

// ── Initializer Hoisting from `<cctor>`, `<ctor>`, and `__initializeStruct` ──

fn is_pure_static_field_init_expr(root: &Expr, disallowed: &BTreeSet<String>) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(Lit::Hole) => return false,
            Expr::Lit(_) => {}
            Expr::ArrayBuild { elements } => {
                for el in elements {
                    if matches!(el, ArrayElem::Spread(_)) {
                        return false;
                    }
                }
            }
            Expr::ObjectBuild { entries } => {
                for entry in entries {
                    if !matches!(entry, erek_decompile::sugar::ObjEntry::KeyValue(..)) {
                        return false;
                    }
                }
            }
            Expr::ObjectLit { .. } => {}
            Expr::Unary { .. }
            | Expr::Binary { .. }
            | Expr::TypeAs { .. }
            | Expr::NonNull { .. } => {}
            Expr::PropName { object, .. } => {
                // Allow static enum/namespace constant chains like `Color.Blue` or `ns.Color.Blue`,
                // strictly rejecting any function-local `Expr::Temp`, `this`, `super`, formal
                // parameters, or constructor-local `Declare` bindings in `disallowed`.
                let mut base = object.as_ref();
                while let Expr::PropName { object: inner, .. } = base {
                    base = inner.as_ref();
                }
                if let Expr::Ident(id) = base {
                    if disallowed.contains(id) || id == "this" || id == "super" {
                        return false;
                    }
                    continue;
                }
                return false;
            }
            Expr::Temp { .. } => return false,
            Expr::Ident(id) => {
                if disallowed.contains(id) || id == "this" || id == "super" {
                    return false;
                }
                // Bare non-parameter identifiers in static initializers are only safe for
                // `undefined` / `Infinity` / `NaN`.
                if !matches!(id.as_str(), "undefined" | "Infinity" | "NaN") {
                    return false;
                }
            }
            _ => return false,
        }
        stack.extend(expr_children(cur));
    }
    true
}

/// Iteratively substitute pure straight-line local `const` bindings from `env`
/// throughout `raw` (including nested subexpressions) on an explicit heap
/// workstack with bounded depth (`<= 16`, zero recursion).
fn substitute_pure_env_in_expr(raw: &Expr, env: &BTreeMap<String, Expr>) -> Expr {
    let mut root = raw.clone();
    if env.is_empty() {
        return root;
    }
    let mut stack: Vec<(&mut Expr, usize)> = vec![(&mut root, 0)];
    while let Some((cur, depth)) = stack.pop() {
        if depth < 16 {
            let replacement = match cur {
                Expr::Ident(name) | Expr::Temp { name, .. } => env.get(name).cloned(),
                _ => None,
            };
            if let Some(rep) = replacement {
                *cur = rep;
                stack.push((cur, depth + 1));
                continue;
            }
        }
        let next_depth = depth + 1;
        for child in expr_children_mut(cur) {
            stack.push((child, next_depth));
        }
    }
    root
}

fn is_state_wrapper_factory_callee(callee: &Expr) -> bool {
    match callee {
        Expr::PropName { name, .. } => {
            (name.starts_with("make") && name.len() > 4) || name == "of" || name == "stateOf"
        }
        Expr::Ident(name) => {
            name == "stateOf"
                || name.ends_with("DecoratedVariable")
                || classify_arkui_v1_wrapper(name).is_some()
        }
        _ => false,
    }
}

fn extract_hoistable_init_expr(
    raw_expr: &Expr,
    disallowed: &BTreeSet<String>,
    env: &BTreeMap<String, Expr>,
    allow_init_struct_default_unwrap: bool,
) -> Option<Expr> {
    let mut cur = substitute_pure_env_in_expr(raw_expr, env);
    for _ in 0..8 {
        if let Expr::TypeAs { expr, .. } | Expr::NonNull { expr } = &cur {
            cur = (**expr).clone();
            continue;
        }
        if is_pure_static_field_init_expr(&cur, disallowed) {
            return Some(cur);
        }
        match &cur {
            Expr::Call { callee, args, .. } if is_state_wrapper_factory_callee(callee) => {
                if let Some(last) = args.last() {
                    cur = last.clone();
                    continue;
                }
            }
            Expr::Logical {
                op: LogicalOp::Nullish,
                right,
                ..
            } if allow_init_struct_default_unwrap => {
                cur = (**right).clone();
                continue;
            }
            _ => {}
        }
        break;
    }
    None
}

/// Collect hoistable `this.<prop> = <pure_init>` assignments strictly from the
/// top-level straight-line `SNode::Stmts` prefix of `<ctor>` or `__initializeStruct`
/// (allowing only leading `Stmt::Elided`, a leading `super(...)`, pure local `const`
/// bindings, and synthetic `__options_has_*` flags; stopping immediately at the
/// first control-flow node, impure statement, or re-assignment).
fn collect_hoisted_inits_from_func(
    em: &mut Emitter<'_>,
    fid: FuncId,
    allow_init_struct_default_unwrap: bool,
    known_field_keys: &BTreeSet<String>,
    out_inits: &mut BTreeMap<String, String>,
) {
    let Some(fd) = em.module().func(fid) else {
        return;
    };
    if fd.is_bodyless() {
        return;
    }
    let pre = em.peek_prepared(fid, false);
    let params = pre.rf().params.clone();
    let body = pre.body().to_vec();
    let Some(SNode::Stmts(leaves)) = body.first() else {
        return;
    };
    let mut disallowed: BTreeSet<String> = params.into_iter().filter(|p| p != "this").collect();

    let mut prefix_pure_env: BTreeMap<String, Expr> = BTreeMap::new();
    let mut seen_fields: BTreeSet<String> = BTreeSet::new();
    let mut local_hoisted: Vec<(String, Expr)> = Vec::new();
    let mut seen_non_elided_before_super = false;

    for leaf in leaves {
        match leaf {
            Leaf::Raw(Stmt::Elided { .. }) => {}
            Leaf::Raw(Stmt::Return(None)) => break,
            Leaf::Raw(Stmt::Expr(Expr::Call {
                kind: CallKind::Super,
                ..
            })) if !seen_non_elided_before_super => {
                seen_non_elided_before_super = true;
            }
            Leaf::Decl {
                name,
                value: Some(val),
                ..
            }
            | Leaf::Raw(Stmt::Declare {
                name, value: val, ..
            }) => {
                seen_non_elided_before_super = true;
                let rv = substitute_pure_env_in_expr(val, &prefix_pure_env);
                let is_pure = is_pure_static_field_init_expr(&rv, &disallowed);
                disallowed.insert(name.clone());
                if is_pure {
                    prefix_pure_env.insert(name.clone(), rv);
                } else {
                    break;
                }
            }
            Leaf::Decl {
                name, value: None, ..
            }
            | Leaf::Raw(Stmt::PhiDecl { name, .. }) => {
                disallowed.insert(name.clone());
                break;
            }
            Leaf::Raw(Stmt::StoreProp {
                object: Expr::Ident(recv),
                name,
                value,
                own: false,
                ..
            }) if recv == "this" => {
                seen_non_elided_before_super = true;
                if name.starts_with("__options_has_") {
                    let rv = substitute_pure_env_in_expr(value, &prefix_pure_env);
                    if is_pure_static_field_init_expr(&rv, &disallowed) {
                        continue;
                    }
                    break;
                }
                if !known_field_keys.contains(name) {
                    break;
                }
                if seen_fields.contains(name) {
                    local_hoisted.retain(|(k, _)| k != name);
                    break;
                }
                if let Some(init_e) = extract_hoistable_init_expr(
                    value,
                    &disallowed,
                    &prefix_pure_env,
                    allow_init_struct_default_unwrap,
                ) {
                    seen_fields.insert(name.clone());
                    local_hoisted.push((name.clone(), init_e));
                } else {
                    break;
                }
            }
            _ => break,
        }
    }

    for (fname, init_e) in local_hoisted {
        if let std::collections::btree_map::Entry::Vacant(slot) = out_inits.entry(fname) {
            slot.insert(em.estr(&init_e));
        }
    }
}

fn has_executable_snodes(nodes: &[SNode]) -> bool {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    if leaves
                        .iter()
                        .any(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })))
                    {
                        return true;
                    }
                }
                SNode::If { .. }
                | SNode::While { .. }
                | SNode::DoWhile { .. }
                | SNode::ForOf { .. }
                | SNode::ForIn { .. }
                | SNode::Switch { .. }
                | SNode::Try { .. }
                | SNode::Break { .. }
                | SNode::Continue { .. } => return true,
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Honest(_) => return true,
            }
        }
    }
    false
}

fn strip_trailing_void_return(body: &mut Vec<SNode>) {
    if let Some(SNode::Stmts(leaves)) = body.last_mut() {
        let last_non_elided = leaves
            .iter()
            .rposition(|l| !matches!(l, Leaf::Raw(Stmt::Elided { .. })));
        if let Some(pos) = last_non_elided
            && matches!(leaves[pos], Leaf::Raw(Stmt::Return(None)))
        {
            leaves.remove(pos);
            if leaves.is_empty() {
                body.pop();
            }
        }
    }
}

fn hoist_cctor_static_inits_and_keep_residual(
    em: &mut Emitter<'_>,
    class_name: &str,
    static_field_names: &BTreeSet<String>,
    cctor_fid: FuncId,
    hoisted: &mut BTreeMap<String, String>,
) -> Option<String> {
    let is_non_empty = em
        .module()
        .func(cctor_fid)
        .is_some_and(|fd| !fd.is_bodyless());
    if !is_non_empty {
        return None;
    }
    let (_rf, mut cbody) = em.func_nodes(cctor_fid, false);
    strip_trailing_void_return(&mut cbody);

    let empty_disallowed = BTreeSet::new();
    if let Some(SNode::Stmts(leaves)) = cbody.first_mut() {
        let mut i = 0usize;
        while i < leaves.len() {
            match &leaves[i] {
                Leaf::Raw(Stmt::Elided { .. }) => {
                    i += 1;
                }
                Leaf::Raw(Stmt::StoreProp {
                    object: Expr::Ident(owner),
                    name,
                    value,
                    own: false,
                    ..
                }) if owner == class_name
                    && static_field_names.contains(name)
                    && !hoisted.contains_key(name)
                    && is_pure_static_field_init_expr(value, &empty_disallowed) =>
                {
                    let fname = name.clone();
                    let val_clone = value.clone();
                    let rendered = em.estr(&val_clone);
                    hoisted.insert(fname, rendered);
                    leaves.remove(i);
                }
                _ => break,
            }
        }
        if leaves.is_empty() {
            cbody.remove(0);
        }
    }

    if !has_executable_snodes(&cbody) {
        return None;
    }
    em.stats_mut().functions += 1;
    em.stats_mut().class_methods += 1;
    let mut buf = String::from("  static {\n");
    em.emit_nodes(&cbody, 2, &mut buf);
    buf.push_str("  }\n");
    Some(buf)
}

// ── Component `struct` & `@Observed* class` Emission ─────────────────────────

fn collect_known_field_store_keys(module: &Module, cls: &ClassData) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    for fld in &cls.fields {
        if fld.is_external() {
            continue;
        }
        let raw = sym_str(module, fld.name);
        if is_skip_internal_arkui_field(&raw, fld) {
            continue;
        }
        keys.insert(sanitize_static_field_name(&raw));
        if let Some(p) = raw
            .strip_prefix("__backing_")
            .or_else(|| raw.strip_prefix("%%property-"))
            && !p.is_empty()
        {
            keys.insert(sanitize_static_field_name(p));
        }
    }
    for &fid in &cls.methods {
        if let Some(fd) = module.func(fid)
            && !fd.is_external()
            && let Some(p) = sym_str(module, fd.name).strip_prefix("%%get-")
            && !p.is_empty()
        {
            keys.insert(sanitize_static_field_name(p));
        }
    }
    keys
}

fn emit_resolved_static_fields(fields: &[ResolvedStaticField], pad: &str, out: &mut String) {
    for fld in fields {
        for uann in &fld.user_anns {
            out.push_str(&format!("{pad}{uann}\n"));
        }
        let dec_prefix = if fld.arkui_decs.is_empty() {
            String::new()
        } else {
            format!("{} ", fld.arkui_decs.join(" "))
        };
        if let Some(ref init) = fld.init_str {
            out.push_str(&format!(
                "{pad}{dec_prefix}{}{}{}{}: {} = {init};\n",
                fld.vis_kw, fld.static_kw, fld.readonly_kw, fld.clean_name, fld.ty_str
            ));
        } else {
            out.push_str(&format!(
                "{pad}{dec_prefix}{}{}{}{}: {};\n",
                fld.vis_kw, fld.static_kw, fld.readonly_kw, fld.clean_name, fld.ty_str
            ));
        }
    }
}

fn expr_references_any_ident(root: &Expr, target_names: &BTreeSet<String>) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::Ident(name) | Expr::Temp { name, .. } = cur
            && target_names.contains(name)
        {
            return true;
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn nodes_reference_any_ident(nodes: &[SNode], target_names: &BTreeSet<String>) -> bool {
    if target_names.is_empty() {
        return false;
    }
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Assign { target, .. }
                            | Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Raw(Stmt::LexStore { name: target, .. })
                                if target_names.contains(target) =>
                            {
                                return true;
                            }
                            _ => {}
                        }
                        if leaf_exprs(l)
                            .into_iter()
                            .any(|e| expr_references_any_ident(e, target_names))
                        {
                            return true;
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_references_any_ident(cond, target_names) {
                        return true;
                    }
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if cond
                        .as_ref()
                        .is_some_and(|c| expr_references_any_ident(c, target_names))
                    {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_references_any_ident(cond, target_names) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    if expr_references_any_ident(iter, target_names) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    if expr_references_any_ident(obj, target_names) {
                        return true;
                    }
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_references_any_ident(disc, target_names) {
                        return true;
                    }
                    for c in cases {
                        if c.tests
                            .iter()
                            .any(|t| expr_references_any_ident(t, target_names))
                        {
                            return true;
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}

fn is_single_this_underscore_build_delegation(body: &[SNode]) -> bool {
    let Some(mut non_elided) = collect_single_block_non_elided_leaves(body) else {
        return false;
    };
    if matches!(non_elided.last(), Some(Leaf::Raw(Stmt::Return(None)))) {
        non_elided.pop();
    }
    if non_elided.len() != 1 {
        return false;
    }
    let call_expr = match non_elided[0] {
        Leaf::Raw(Stmt::Expr(e) | Stmt::Return(Some(e))) => e,
        _ => return false,
    };
    let Expr::Call {
        kind: CallKind::Direct | CallKind::Dynamic,
        callee,
        this,
        args,
        ..
    } = call_expr
    else {
        return false;
    };
    let Expr::PropName { object, name, .. } = callee.as_ref() else {
        return false;
    };
    name == "_build"
        && matches!(object.as_ref(), Expr::Ident(r) if r == "this")
        && this
            .as_deref()
            .is_none_or(|t| matches!(t, Expr::Ident(r) if r == "this"))
        && args
            .iter()
            .all(|a| matches!(a, Expr::Ident(_) | Expr::Temp { .. } | Expr::Lit(_)))
}

fn can_fold_underscore_build_into_build(
    em: &mut Emitter<'_>,
    build_fid: Option<FuncId>,
    ubuild_fid: FuncId,
) -> bool {
    let Some(ufd) = em.module().func(ubuild_fid) else {
        return false;
    };
    if ufd.is_external()
        || ufd.modifiers.contains(Modifiers::STATIC)
        || (build_fid.is_some() && ufd.is_bodyless())
    {
        return false;
    }
    if !ufd.is_bodyless() {
        let pre_u = em.peek_prepared(ubuild_fid, false);
        let rf_u = pre_u.rf();
        let start = rf_u.hidden_params.min(rf_u.params.len());
        let extra_params: BTreeSet<String> = rf_u.params[start..].iter().cloned().collect();
        if !extra_params.is_empty() && nodes_reference_any_ident(pre_u.body(), &extra_params) {
            return false;
        }
    }
    if let Some(bfid) = build_fid {
        let Some(bfd) = em.module().func(bfid) else {
            return false;
        };
        if bfd.is_bodyless() {
            return false;
        }
        let pre_b = em.peek_prepared(bfid, false);
        return is_single_this_underscore_build_delegation(pre_b.body());
    }
    true
}

fn is_suppressed_static_struct_plumbing_method(fd: &FunctionData, mname: &str) -> bool {
    if matches!(
        mname,
        "__initializeStruct"
            | "__updateStruct"
            | "__toRecord"
            | "__disposeStruct"
            | "_disposeStruct"
            | "__popRecycleElmtIdFromRenderStack__Internal"
            | "__pushRecycleElmtIdToRenderStack__Internal"
            | "__reInitializeConsume__Internal"
            | "__resetStateVarsOnReuse__Internal"
            | "__setReusableMemOptStrategy__Internal"
    ) {
        return true;
    }
    fd.is_synthetic()
        && (is_synthetic_view_method(mname) || is_arkui_view_bookkeeping_method(mname))
}

fn emit_static_component_struct(
    em: &mut Emitter<'_>,
    class_id: ClassId,
    default_primary: ArkUiDecoratorKind,
    out: &mut String,
) {
    let cls = match em.module().class(class_id) {
        Some(c) => c.clone(),
        None => return,
    };
    em.stats_mut().classes += 1;

    let struct_name = clean_static_decl_name(em.module(), &cls);
    emit_sorted_class_annotations(em.module(), &cls.annotations, Some(default_primary), out);

    let export_kw = if cls.modifiers.contains(Modifiers::PUBLIC) {
        "export "
    } else {
        ""
    };
    out.push_str(&format!("{export_kw}struct {struct_name} {{\n"));

    let mut cctor_fid: Option<FuncId> = None;
    let mut ctor_fids: Vec<FuncId> = Vec::new();
    let mut init_struct_fid: Option<FuncId> = None;
    let mut build_fid: Option<FuncId> = None;
    let mut ubuild_fid: Option<FuncId> = None;
    let mut pre_suppressed_fids: BTreeSet<FuncId> = BTreeSet::new();

    for &fid in &cls.methods {
        let Some(fd) = em.module().func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(em.module(), fd.name);
        if fd.is_synthetic() && mname.starts_with("lambda_invoke") {
            pre_suppressed_fids.insert(fid);
            continue;
        }
        if fd.role == FuncRole::ClassStaticInit || mname == "<cctor>" {
            cctor_fid = Some(fid);
            pre_suppressed_fids.insert(fid);
        } else if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
            ctor_fids.push(fid);
        } else if !fd.modifiers.contains(Modifiers::STATIC)
            && is_suppressed_static_struct_plumbing_method(fd, &mname)
        {
            if mname == "__initializeStruct" {
                init_struct_fid = Some(fid);
            }
            pre_suppressed_fids.insert(fid);
        } else if mname == "build" && !fd.modifiers.contains(Modifiers::STATIC) {
            build_fid = Some(fid);
        } else if mname == "_build" && !fd.modifiers.contains(Modifiers::STATIC) {
            ubuild_fid = Some(fid);
        }
    }

    // Determine how `build` and `_build` pair up strictly.
    let (effective_build_body_fid, fold_ubuild_into_build) = match (build_fid, ubuild_fid) {
        (Some(bfid), Some(ufid)) => {
            if can_fold_underscore_build_into_build(em, Some(bfid), ufid) {
                pre_suppressed_fids.insert(bfid);
                (Some(ufid), true)
            } else {
                (Some(bfid), false)
            }
        }
        (None, Some(ufid)) => {
            if can_fold_underscore_build_into_build(em, None, ufid) {
                (Some(ufid), true)
            } else {
                (None, false)
            }
        }
        (Some(bfid), None) => (Some(bfid), false),
        (None, None) => (None, false),
    };

    let static_field_names: BTreeSet<String> = cls
        .fields
        .iter()
        .filter(|f| !f.is_external() && f.modifiers.contains(Modifiers::STATIC))
        .map(|f| sanitize_static_field_name(&sym_str(em.module(), f.name)))
        .collect();
    let known_field_keys = collect_known_field_store_keys(em.module(), &cls);

    let mut hoisted_static_inits: BTreeMap<String, String> = BTreeMap::new();
    let residual_static_block = cctor_fid.and_then(|cfid| {
        hoist_cctor_static_inits_and_keep_residual(
            em,
            &struct_name,
            &static_field_names,
            cfid,
            &mut hoisted_static_inits,
        )
    });

    let mut ctor_hoisted_inits: BTreeMap<String, String> = BTreeMap::new();
    if ctor_fids.len() == 1 {
        collect_hoisted_inits_from_func(
            em,
            ctor_fids[0],
            false,
            &known_field_keys,
            &mut ctor_hoisted_inits,
        );
    }
    let mut init_struct_hoisted_inits: BTreeMap<String, String> = BTreeMap::new();
    if let Some(ifid) = init_struct_fid {
        collect_hoisted_inits_from_func(
            em,
            ifid,
            true,
            &known_field_keys,
            &mut init_struct_hoisted_inits,
        );
    }

    let field_plan = plan_and_resolve_fields(
        em,
        class_id,
        &FieldPlanInputs {
            hoisted_static_inits: &hoisted_static_inits,
            ctor_hoisted_inits: &ctor_hoisted_inits,
            init_struct_hoisted_inits: &init_struct_hoisted_inits,
            pre_suppressed_fids: &pre_suppressed_fids,
        },
    );

    emit_resolved_static_fields(&field_plan.fields, "  ", out);

    if let Some(static_block) = residual_static_block {
        out.push_str(&static_block);
    }

    // Preserve any non-trivial user/conditional logic remaining in `<ctor>` on a `struct`
    // rather than silently dropping it.
    let empty_inits = BTreeMap::new();
    for (ci, &ctor_fid) in ctor_fids.iter().enumerate() {
        let Some(fd) = em.module().func(ctor_fid).cloned() else {
            continue;
        };
        if fd.is_bodyless() {
            continue;
        }
        let strip_map = if ctor_fids.len() == 1 && ci == 0 {
            &field_plan.consumed_ctor_hoists
        } else {
            &empty_inits
        };
        emit_ctor_if_non_trivial(
            em,
            &cls,
            &fd,
            ctor_fid,
            strip_map,
            &field_plan.folded_backing_to_prop,
            true,
            out,
        );
    }

    let mut emitted_build = false;

    for &fid in &cls.methods {
        if field_plan.suppressed_accessors.contains(&fid) {
            continue;
        }
        let Some(fd) = em.module().func(fid).cloned() else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(em.module(), fd.name);
        if fd.is_synthetic() && mname.starts_with("lambda_invoke") {
            continue;
        }
        if fd.role == FuncRole::ClassStaticInit
            || fd.kind == FunctionKind::Constructor
            || matches!(mname.as_str(), "<cctor>" | "<ctor>")
        {
            continue;
        }
        let is_static = fd.modifiers.contains(Modifiers::STATIC);
        if !is_static && is_suppressed_static_struct_plumbing_method(&fd, &mname) {
            continue;
        }
        if !is_static && (mname == "build" || (fold_ubuild_into_build && mname == "_build")) {
            if !emitted_build && let Some(target_bfid) = effective_build_body_fid {
                emitted_build = true;
                emit_static_build_method(em, target_bfid, &field_plan.folded_backing_to_prop, out);
            }
            continue;
        }

        let extra_decs = field_plan
            .extra_method_decs
            .get(&fid)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        emit_static_member_method(
            em,
            &fd,
            fid,
            extra_decs,
            &field_plan.folded_backing_to_prop,
            out,
        );
    }

    out.push_str("}\n");
}

fn emit_static_observed_class(em: &mut Emitter<'_>, class_id: ClassId, out: &mut String) {
    let cls = match em.module().class(class_id) {
        Some(c) => c.clone(),
        None => return,
    };
    em.stats_mut().classes += 1;

    let class_name = clean_static_decl_name(em.module(), &cls);
    emit_sorted_class_annotations(em.module(), &cls.annotations, None, out);

    let export_kw = if cls.modifiers.contains(Modifiers::PUBLIC) {
        "export "
    } else {
        ""
    };
    let mod_kw = if cls.modifiers.contains(Modifiers::ABSTRACT) {
        "abstract "
    } else if cls.modifiers.contains(Modifiers::FINAL) {
        "final "
    } else {
        ""
    };
    let extends_clause = cls
        .super_class
        .filter(|&scid| {
            em.module()
                .class(scid)
                .is_none_or(|scls| sym_str(em.module(), scls.descriptor) != "Lstd/core/Object;")
        })
        .map(|scid| format!(" extends {}", em.format_static_class_ty(scid)))
        .unwrap_or_default();
    let impl_names: Vec<String> = cls
        .interfaces
        .iter()
        .filter(|&&icid| {
            em.module()
                .class(icid)
                .is_none_or(|icls| sym_str(em.module(), icls.descriptor) != "Lstd/core/Object;")
        })
        .map(|&icid| em.format_static_class_ty(icid))
        .collect();
    let implements_clause = if impl_names.is_empty() {
        String::new()
    } else {
        format!(" implements {}", impl_names.join(", "))
    };

    out.push_str(&format!(
        "{export_kw}{mod_kw}class {class_name}{extends_clause}{implements_clause} {{\n"
    ));

    let mut cctor_fid: Option<FuncId> = None;
    let mut ctor_fids: Vec<FuncId> = Vec::new();
    let mut member_fids: Vec<FuncId> = Vec::new();
    let mut pre_suppressed_fids: BTreeSet<FuncId> = BTreeSet::new();

    for &fid in &cls.methods {
        let Some(fd) = em.module().func(fid) else {
            continue;
        };
        if fd.is_external() {
            continue;
        }
        let mname = sym_str(em.module(), fd.name);
        if fd.is_synthetic() && mname.starts_with("lambda_invoke") {
            pre_suppressed_fids.insert(fid);
            continue;
        }
        if fd.role == FuncRole::ClassStaticInit || mname == "<cctor>" {
            cctor_fid = Some(fid);
            pre_suppressed_fids.insert(fid);
        } else if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
            ctor_fids.push(fid);
        } else {
            member_fids.push(fid);
        }
    }

    let static_field_names: BTreeSet<String> = cls
        .fields
        .iter()
        .filter(|f| !f.is_external() && f.modifiers.contains(Modifiers::STATIC))
        .map(|f| sanitize_static_field_name(&sym_str(em.module(), f.name)))
        .collect();
    let known_field_keys = collect_known_field_store_keys(em.module(), &cls);

    let mut hoisted_static_inits: BTreeMap<String, String> = BTreeMap::new();
    let residual_static_block = cctor_fid.and_then(|cfid| {
        hoist_cctor_static_inits_and_keep_residual(
            em,
            &class_name,
            &static_field_names,
            cfid,
            &mut hoisted_static_inits,
        )
    });

    let mut ctor_hoisted_inits: BTreeMap<String, String> = BTreeMap::new();
    if ctor_fids.len() == 1 {
        collect_hoisted_inits_from_func(
            em,
            ctor_fids[0],
            false,
            &known_field_keys,
            &mut ctor_hoisted_inits,
        );
    }
    let empty_inits = BTreeMap::new();

    let field_plan = plan_and_resolve_fields(
        em,
        class_id,
        &FieldPlanInputs {
            hoisted_static_inits: &hoisted_static_inits,
            ctor_hoisted_inits: &ctor_hoisted_inits,
            init_struct_hoisted_inits: &empty_inits,
            pre_suppressed_fids: &pre_suppressed_fids,
        },
    );

    emit_resolved_static_fields(&field_plan.fields, "  ", out);

    if let Some(static_block) = residual_static_block {
        out.push_str(&static_block);
    }

    // Emit user constructors on `@Observed* class` (omitting empty synthetic default ctors).
    for (ci, &ctor_fid) in ctor_fids.iter().enumerate() {
        let Some(fd) = em.module().func(ctor_fid).cloned() else {
            continue;
        };
        if fd.is_bodyless() {
            emit_static_member_method(
                em,
                &fd,
                ctor_fid,
                &[],
                &field_plan.folded_backing_to_prop,
                out,
            );
            continue;
        }
        let should_strip_hoisted = ctor_fids.len() == 1 && ci == 0;
        emit_ctor_if_non_trivial(
            em,
            &cls,
            &fd,
            ctor_fid,
            if should_strip_hoisted {
                &field_plan.consumed_ctor_hoists
            } else {
                &empty_inits
            },
            &field_plan.folded_backing_to_prop,
            false,
            out,
        );
    }

    for fid in member_fids {
        if field_plan.suppressed_accessors.contains(&fid) {
            continue;
        }
        let Some(fd) = em.module().func(fid).cloned() else {
            continue;
        };
        let extra_decs = field_plan
            .extra_method_decs
            .get(&fid)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        emit_static_member_method(
            em,
            &fd,
            fid,
            extra_decs,
            &field_plan.folded_backing_to_prop,
            out,
        );
    }

    out.push_str("}\n");
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared constructor prologue stripper and emitter across ComponentStruct and ObservedClass"
)]
fn emit_ctor_if_non_trivial(
    em: &mut Emitter<'_>,
    cls: &ClassData,
    fd: &FunctionData,
    ctor_fid: FuncId,
    consumed_hoisted_inits: &BTreeMap<String, String>,
    folded_backing_to_prop: &BTreeMap<String, String>,
    is_component_struct: bool,
    out: &mut String,
) {
    let pre = em.peek_prepared(ctor_fid, false);
    let rf_snapshot = pre.rf().clone();
    let mut body = pre.body().to_vec();
    strip_trailing_void_return(&mut body);

    if (!consumed_hoisted_inits.is_empty() || is_component_struct)
        && let Some(SNode::Stmts(_)) = body.first()
    {
        let mut disallowed: BTreeSet<String> = rf_snapshot
            .params
            .iter()
            .filter(|p| p.as_str() != "this")
            .cloned()
            .collect();
        let mut prefix_pure_env: BTreeMap<String, Expr> = BTreeMap::new();
        let mut candidate_dead_decls: Vec<String> = Vec::new();
        let mut stripped_any_store = false;
        if let Some(SNode::Stmts(leaves)) = body.first_mut() {
            let mut stripped_keys = BTreeSet::new();
            let mut seen_non_elided_before_super = false;
            let mut i = 0usize;
            while i < leaves.len() {
                match &leaves[i] {
                    Leaf::Raw(Stmt::Elided { .. }) => i += 1,
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        kind: CallKind::Super,
                        ..
                    })) if !seen_non_elided_before_super => {
                        seen_non_elided_before_super = true;
                        i += 1;
                    }
                    Leaf::Decl {
                        name,
                        value: Some(val),
                        ..
                    }
                    | Leaf::Raw(Stmt::Declare {
                        name, value: val, ..
                    }) => {
                        seen_non_elided_before_super = true;
                        let rv = substitute_pure_env_in_expr(val, &prefix_pure_env);
                        let is_pure = is_pure_static_field_init_expr(&rv, &disallowed);
                        disallowed.insert(name.clone());
                        if is_pure {
                            prefix_pure_env.insert(name.clone(), rv);
                            candidate_dead_decls.push(name.clone());
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    Leaf::Raw(Stmt::StoreProp {
                        object: Expr::Ident(recv),
                        name,
                        value,
                        own: false,
                        ..
                    }) if recv == "this" => {
                        seen_non_elided_before_super = true;
                        if is_component_struct && name.starts_with("__options_has_") {
                            let rv = substitute_pure_env_in_expr(value, &prefix_pure_env);
                            if is_pure_static_field_init_expr(&rv, &disallowed) {
                                leaves.remove(i);
                                stripped_any_store = true;
                                continue;
                            }
                            break;
                        }
                        let exact_match = !stripped_keys.contains(name)
                            && consumed_hoisted_inits
                                .get(name)
                                .is_some_and(|expected_raw| {
                                    extract_hoistable_init_expr(
                                        value,
                                        &disallowed,
                                        &prefix_pure_env,
                                        false,
                                    )
                                    .is_some_and(|init_e| &em.estr(&init_e) == expected_raw)
                                });
                        if exact_match {
                            stripped_keys.insert(name.clone());
                            leaves.remove(i);
                            stripped_any_store = true;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            if leaves.is_empty() {
                body.remove(0);
            }
        }

        // Sweep any pure prefix `const` declarations whose sole uses were hoisted stores.
        if stripped_any_store && !candidate_dead_decls.is_empty() {
            for decl_name in candidate_dead_decls.into_iter().rev() {
                let target = BTreeSet::from([decl_name.clone()]);
                let used_in_rest = body
                    .get(1..)
                    .is_some_and(|tail| nodes_reference_any_ident(tail, &target));
                if used_in_rest {
                    continue;
                }
                if let Some(SNode::Stmts(leaves)) = body.first_mut() {
                    let Some(decl_idx) = leaves.iter().position(|l| {
                        matches!(
                            l,
                            Leaf::Decl { name, .. } | Leaf::Raw(Stmt::Declare { name, .. })
                                if name == &decl_name
                        )
                    }) else {
                        continue;
                    };
                    let used_elsewhere_in_first = leaves.iter().enumerate().any(|(idx, l)| {
                        idx != decl_idx
                            && (matches!(
                                l,
                                Leaf::Assign { target: t, .. }
                                    | Leaf::Raw(Stmt::PhiAssign { target: t, .. })
                                    | Leaf::Raw(Stmt::LexStore { name: t, .. })
                                    if t == &decl_name
                            ) || leaf_exprs(l)
                                .into_iter()
                                .any(|e| expr_references_any_ident(e, &target)))
                    });
                    if !used_elsewhere_in_first {
                        leaves.remove(decl_idx);
                        if leaves.is_empty() {
                            body.remove(0);
                        }
                    }
                }
            }
        }
    }

    // Check if only an empty default ctor remains.
    let has_explicit_super = !is_component_struct
        && cls.super_class.is_some_and(|scid| {
            em.module()
                .class(scid)
                .is_none_or(|scls| sym_str(em.module(), scls.descriptor) != "Lstd/core/Object;")
        });
    let is_empty_or_bare_super = if !has_executable_snodes(&body) {
        !has_explicit_super
    } else if let Some(non_elided) = collect_single_block_non_elided_leaves(&body) {
        non_elided.is_empty()
            || (non_elided.len() == 1
                && matches!(
                    non_elided[0],
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        kind: CallKind::Super,
                        args,
                        ..
                    })) if args.is_empty()
                ))
    } else {
        false
    };
    if is_component_struct {
        if fd.annotations.is_empty() && is_empty_or_bare_super {
            return;
        }
    } else if fd.params.len() <= 1 && fd.annotations.is_empty() && is_empty_or_bare_super {
        return;
    }

    // Consume from batch cache for stats parity, rewrite `this.__backing_*` at the AST level,
    // and emit remaining constructor statements.
    let _ = em.func_nodes(ctor_fid, false);
    if is_component_struct
        && let Some(SNode::Stmts(leaves)) = body.first_mut()
        && let Some(pos) = leaves.iter().position(|l| {
            matches!(
                l,
                Leaf::Raw(Stmt::Expr(Expr::Call {
                    kind: CallKind::Super,
                    args,
                    ..
                })) if args.is_empty()
            )
        })
    {
        leaves.remove(pos);
        if leaves.is_empty() {
            body.remove(0);
        }
    }
    rewrite_this_backing_in_nodes(&mut body, folded_backing_to_prop);
    em.stats_mut().functions += 1;
    em.stats_mut().class_methods += 1;
    emit_method_annotations(em.module(), &fd.annotations, &[], "  ", out);
    let header = format_static_member_header(em, fd, ctor_fid, &rf_snapshot, false);
    out.push_str(&format!("  {header} {{\n"));
    emit_prepared_nodes_in_static_scope(em, &rf_snapshot, &body, 2, out);
    out.push_str("  }\n");
}

fn emit_sorted_class_annotations(
    module: &Module,
    anns: &[Annotation],
    default_primary: Option<ArkUiDecoratorKind>,
    out: &mut String,
) {
    let mut user_lines: Vec<String> = Vec::new();
    let mut arkui_lines: Vec<(ArkUiDecoratorKind, String)> = Vec::new();
    let mut has_explicit_primary = false;

    for ann in anns {
        match classify_static_annotation(module, ann) {
            ParsedAnnotation::SkipInternal => {}
            ParsedAnnotation::ArkUi { kind, at_name } => {
                if matches!(
                    kind,
                    ArkUiDecoratorKind::Component
                        | ArkUiDecoratorKind::ComponentV2
                        | ArkUiDecoratorKind::CustomDialog
                ) {
                    has_explicit_primary = true;
                }
                let text = format_static_annotation_text(module, ann, Some(kind), at_name);
                if !arkui_lines.iter().any(|(_, s)| s == &text) {
                    arkui_lines.push((kind, text));
                }
            }
            ParsedAnnotation::User { at_name } => {
                let text = format_static_annotation_text(module, ann, None, &at_name);
                if !user_lines.contains(&text) {
                    user_lines.push(text);
                }
            }
        }
    }

    if !has_explicit_primary && let Some(def_kind) = default_primary {
        let def_text = match def_kind {
            ArkUiDecoratorKind::ComponentV2 => "@ComponentV2",
            ArkUiDecoratorKind::CustomDialog => "@CustomDialog",
            _ => "@Component",
        };
        arkui_lines.push((def_kind, def_text.to_string()));
    }

    arkui_lines.sort_by_key(|(k, _)| class_decorator_rank(*k));

    for u in user_lines {
        out.push_str(&u);
        out.push('\n');
    }
    for (_, a) in arkui_lines {
        out.push_str(&a);
        out.push('\n');
    }
}

// ── Method Header & Body Emission ────────────────────────────────────────────

fn emit_static_build_method(
    em: &mut Emitter<'_>,
    build_body_fid: FuncId,
    folded_backing_to_prop: &BTreeMap<String, String>,
    out: &mut String,
) {
    em.stats_mut().functions += 1;
    em.stats_mut().class_methods += 1;
    if em
        .module()
        .func(build_body_fid)
        .is_none_or(FunctionData::is_bodyless)
    {
        out.push_str("  build() {\n  }\n");
        return;
    }
    out.push_str("  build() {\n");
    emit_static_body_with_backing_rewrite(em, build_body_fid, folded_backing_to_prop, 2, out);
    out.push_str("  }\n");
}

fn emit_method_annotations(
    module: &Module,
    anns: &[Annotation],
    extra_leading_decs: &[String],
    pad: &str,
    out: &mut String,
) {
    let mut emitted: Vec<String> = Vec::new();
    for extra in extra_leading_decs {
        if !emitted.contains(extra) {
            emitted.push(extra.clone());
        }
    }
    for ann in anns {
        match classify_static_annotation(module, ann) {
            ParsedAnnotation::SkipInternal => {}
            ParsedAnnotation::ArkUi { kind, at_name } => {
                let text = format_static_annotation_text(module, ann, Some(kind), at_name);
                if !emitted.contains(&text) {
                    emitted.push(text);
                }
            }
            ParsedAnnotation::User { at_name } => {
                let text = format_static_annotation_text(module, ann, None, &at_name);
                if !emitted.contains(&text) {
                    emitted.push(text);
                }
            }
        }
    }
    for line in emitted {
        out.push_str(&format!("{pad}{line}\n"));
    }
}

fn emit_static_member_method(
    em: &mut Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    extra_leading_decs: &[String],
    folded_backing_to_prop: &BTreeMap<String, String>,
    out: &mut String,
) {
    em.stats_mut().functions += 1;
    em.stats_mut().class_methods += 1;
    emit_method_annotations(em.module(), &fd.annotations, extra_leading_decs, "  ", out);

    let has_builder_dec = fd.annotations.iter().any(|ann| {
        matches!(
            classify_static_annotation(em.module(), ann),
            ParsedAnnotation::ArkUi {
                kind: ArkUiDecoratorKind::Builder | ArkUiDecoratorKind::LocalBuilder,
                ..
            }
        )
    });

    if fd.is_bodyless()
        || fd
            .modifiers
            .intersects(Modifiers::ABSTRACT.union(Modifiers::NATIVE))
    {
        let rf = em.peek_prepared(fid, false).rf().clone();
        let header = format_static_member_header(em, fd, fid, &rf, has_builder_dec);
        out.push_str(&format!("  {header};\n"));
        return;
    }

    let rf = em.peek_prepared(fid, false).rf().clone();
    let header = format_static_member_header(em, fd, fid, &rf, has_builder_dec);
    out.push_str(&format!("  {header} {{\n"));
    emit_static_body_with_backing_rewrite(em, fid, folded_backing_to_prop, 2, out);
    out.push_str("  }\n");
}

fn is_synthetic_memo_param(module: &Module, param_name: &str, ty_opt: Option<&Ty>) -> bool {
    if matches!(param_name, "__memo_context" | "__memo_id") {
        return true;
    }
    if let Some(Ty::Static(StaticTy::Reference(cid))) = ty_opt
        && let Some(cls) = module.class(*cid)
    {
        let desc_s = sym_str(module, cls.descriptor);
        let leaf = descriptor_leaf_name(&desc_s);
        if matches!(
            leaf,
            "__memo_context_type" | "__memo_id_type" | "StateContext"
        ) {
            return true;
        }
    }
    false
}

fn format_static_member_header(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    rf: &RecoveredFunc,
    strip_memo_params: bool,
) -> String {
    let module = em.module();
    let raw_name = sym_str(module, fd.name);
    let vis = if fd.modifiers.contains(Modifiers::PRIVATE) {
        "private "
    } else if fd.modifiers.contains(Modifiers::PROTECTED) {
        "protected "
    } else {
        ""
    };
    let is_ctor = fd.kind == FunctionKind::Constructor || raw_name == "<ctor>";
    let static_kw = if !is_ctor && fd.modifiers.contains(Modifiers::STATIC) {
        "static "
    } else {
        ""
    };
    let abstract_kw = if fd.modifiers.contains(Modifiers::ABSTRACT) {
        "abstract "
    } else {
        ""
    };
    let native_kw = if fd.modifiers.contains(Modifiers::NATIVE) {
        "native "
    } else {
        ""
    };

    let (params, ret) = format_static_method_params_and_ret(em, fd, fid, rf, strip_memo_params);

    if is_ctor {
        return format!("{vis}constructor({params})");
    }
    if let Some(prop) = raw_name.strip_prefix("%%get-")
        && !prop.is_empty()
    {
        let p = sanitize_static_field_name(prop);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}get {p}({params}){ret}");
    }
    if fd.kind == FunctionKind::Getter {
        let p = sanitize_static_field_name(&raw_name);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}get {p}({params}){ret}");
    }
    if let Some(prop) = raw_name.strip_prefix("%%set-")
        && !prop.is_empty()
    {
        let p = sanitize_static_field_name(prop);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}set {p}({params})");
    }
    if fd.kind == FunctionKind::Setter {
        let p = sanitize_static_field_name(&raw_name);
        return format!("{vis}{static_kw}{abstract_kw}{native_kw}set {p}({params})");
    }

    let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
        || is_static_async_func(module, fid);
    let async_kw = if is_async { "async " } else { "" };
    let clean_name = if is_legal_ident(&raw_name) {
        raw_name
    } else {
        sanitize(&raw_name)
    };
    format!("{vis}{static_kw}{abstract_kw}{native_kw}{async_kw}{clean_name}({params}){ret}")
}

fn static_method_param_ty<'a>(
    module: &'a Module,
    fd: &'a FunctionData,
    hidden_params: usize,
    slot_idx: usize,
) -> Option<&'a Ty> {
    if let Some(sig) = &fd.sig {
        let sig_ty = if sig.param_tys.len() == fd.params.len() || hidden_params == 0 {
            sig.param_tys.get(slot_idx)
        } else if !fd.params.is_empty() && sig.param_tys.len() + hidden_params == fd.params.len() {
            slot_idx
                .checked_sub(hidden_params)
                .and_then(|idx| sig.param_tys.get(idx))
        } else if fd.params.is_empty()
            && sig.param_tys.len() <= slot_idx
            && slot_idx >= hidden_params
        {
            sig.param_tys.get(slot_idx - hidden_params)
        } else {
            sig.param_tys.get(slot_idx)
        };
        if sig_ty.is_some() {
            return sig_ty;
        }
    }
    fd.params
        .get(slot_idx)
        .and_then(|&vid| module.value(vid))
        .map(|v| &v.ty)
}

fn format_static_method_params_and_ret(
    em: &Emitter<'_>,
    fd: &FunctionData,
    fid: FuncId,
    rf: &RecoveredFunc,
    strip_memo_params: bool,
) -> (String, String) {
    let module = em.module();
    let start = rf.hidden_params.min(rf.params.len());
    let visible = &rf.params[start..];
    let sig_opt = fd.sig.as_ref();
    let is_varargs = fd.modifiers.contains(Modifiers::VARARGS);

    let mut formatted_params = Vec::with_capacity(visible.len());
    for (i, p) in visible.iter().enumerate() {
        let slot_idx = start + i;
        let ty_opt = static_method_param_ty(module, fd, start, slot_idx);
        if strip_memo_params && is_synthetic_memo_param(module, p, ty_opt) {
            continue;
        }
        let ty_s = match ty_opt {
            Some(ty) => em.format_static_ty(ty),
            None => "Object".to_string(),
        };
        if is_varargs && i + 1 == visible.len() && ty_s.ends_with("[]") {
            formatted_params.push(format!("...{p}: {ty_s}"));
        } else {
            formatted_params.push(format!("{p}: {ty_s}"));
        }
    }
    let params = formatted_params.join(", ");

    let raw_name = sym_str(module, fd.name);
    let is_ctor = fd.kind == FunctionKind::Constructor || raw_name == "<ctor>";
    let is_setter = fd.kind == FunctionKind::Setter || raw_name.starts_with("%%set-");
    if is_ctor || is_setter {
        return (params, String::new());
    }

    let is_async = matches!(rf.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
        || is_static_async_func(module, fid);
    let ret = if is_async {
        format!(
            ": {}",
            format_static_async_ret_ty(em, fd, sig_opt.and_then(|s| s.return_ty.as_ref()))
        )
    } else if let Some(rty) = sig_opt.and_then(|s| s.return_ty.as_ref()) {
        format!(": {}", em.format_static_ty(rty))
    } else {
        format!(": {}", infer_unannotated_return_ty(em, fd))
    };
    (params, ret)
}

fn format_static_async_ret_ty(
    em: &Emitter<'_>,
    fd: &FunctionData,
    declared_ret: Option<&Ty>,
) -> String {
    let module = em.module();
    if let Some(ret_ty) = declared_ret {
        match ret_ty {
            Ty::Static(StaticTy::Reference(cid)) => {
                let desc = module
                    .class(*cid)
                    .map(|c| sym_str(module, c.descriptor))
                    .unwrap_or_default();
                let is_erased = desc == "Lstd/core/Promise;"
                    || desc == "Lescompat/Promise;"
                    || desc.ends_with("/Coroutine;");
                if !is_erased {
                    let inner = em.format_static_ty(ret_ty);
                    return if inner.starts_with("Promise<") {
                        inner
                    } else {
                        format!("Promise<{inner}>")
                    };
                }
            }
            _ => return format!("Promise<{}>", em.format_static_ty(ret_ty)),
        }
    }

    let mut saw_resolve = false;
    let mut non_void_tys: Vec<String> = Vec::new();
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::EtsAsyncOp {
                kind: EtsAsyncKind::Resolve,
                arg: Some(v),
            } = &inst.op
            {
                saw_resolve = true;
                if is_null_or_undef_sentinel(module, *v) {
                    continue;
                }
                if let Some(val) = module.value(*v) {
                    let formatted = em.format_static_ty(&val.ty);
                    if formatted != "void" && !non_void_tys.contains(&formatted) {
                        non_void_tys.push(formatted);
                    }
                }
            }
        }
    }
    if non_void_tys.is_empty() {
        if saw_resolve {
            "Promise<void>".to_string()
        } else {
            "Promise<Object>".to_string()
        }
    } else {
        format!("Promise<{}>", non_void_tys.join(" | "))
    }
}

fn is_null_or_undef_sentinel(module: &Module, mut v: ValueId) -> bool {
    for _ in 0..16 {
        let Some(val) = module.value(v) else {
            return false;
        };
        match val.def {
            erek_ir::ValueDef::Const(cid) => {
                return matches!(
                    module.consts.get(cid),
                    Some(erek_ir::Const::Undefined | erek_ir::Const::Null)
                );
            }
            erek_ir::ValueDef::Inst(iid) => {
                let Some(inst) = module.inst(iid) else {
                    return false;
                };
                match &inst.op {
                    Op::Mov { src } => v = *src,
                    Op::EtsNullValue => return true,
                    Op::LoadConst(cid) => {
                        return matches!(
                            module.consts.get(*cid),
                            Some(erek_ir::Const::Undefined | erek_ir::Const::Null)
                        );
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    false
}

fn infer_unannotated_return_ty(em: &Emitter<'_>, fd: &FunctionData) -> String {
    let module = em.module();
    let mut tys: Vec<String> = Vec::new();
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            if let Some(inst) = module.inst(iid)
                && let Op::Return { value: Some(v) } = &inst.op
                && let Some(val) = module.value(*v)
            {
                let s = em.format_static_ty(&val.ty);
                if s != "void" && !tys.contains(&s) {
                    tys.push(s);
                }
            }
        }
    }
    if tys.is_empty() {
        "void".to_string()
    } else {
        tys.join(" | ")
    }
}

fn is_void_static_method(module: &Module, func_id: FuncId) -> bool {
    let Some(fd) = module.func(func_id) else {
        return false;
    };
    if is_static_async_func(module, func_id) {
        return false;
    }
    if let Some(Some(rty)) = fd.sig.as_ref().map(|s| s.return_ty.as_ref()) {
        return matches!(rty, Ty::Static(StaticTy::Void))
            || format_static_ty(module, rty) == "void";
    }
    for &bid in &fd.blocks {
        if let Some(bl) = module.block(bid) {
            for &iid in &bl.insts {
                if let Some(inst) = module.inst(iid)
                    && matches!(inst.op, Op::Return { value: Some(_) })
                {
                    return false;
                }
            }
        }
    }
    true
}

fn infer_declared_temp_static_ty_local(
    module: &Module,
    body: &[SNode],
    target_name: &str,
) -> Option<String> {
    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(
                            Stmt::Declare { name, value_id, .. } | Stmt::PhiDecl { name, value_id },
                        ) = l
                            && name == target_name
                            && let Some(val) = module.value(*value_id)
                        {
                            let s = format_static_ty(module, &val.ty);
                            if s != "void" {
                                return Some(s);
                            }
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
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
    None
}

fn emit_static_body_with_backing_rewrite(
    em: &mut Emitter<'_>,
    func_id: FuncId,
    folded_backing_to_prop: &BTreeMap<String, String>,
    indent: usize,
    out: &mut String,
) {
    let strip_ret = is_void_static_method(em.module(), func_id);
    let (rf, mut body) = em.func_nodes(func_id, false);
    if strip_ret {
        strip_trailing_void_return(&mut body);
    }
    rewrite_this_backing_in_nodes(&mut body, folded_backing_to_prop);
    emit_prepared_nodes_in_static_scope(em, &rf, &body, indent, out);
}

fn emit_prepared_nodes_in_static_scope(
    em: &mut Emitter<'_>,
    rf: &RecoveredFunc,
    body: &[SNode],
    indent: usize,
    out: &mut String,
) {
    let prev_class_depth = em.class_depth();
    let prev_kind = em.current_kind();
    let prev_fb = em.current_fn_has_fallback();
    let hoisted = escaped_temps(body);
    let prev_hoisted = std::mem::replace(em.hoisted_mut(), hoisted.clone());

    em.set_class_depth(prev_class_depth + 1);
    em.set_current_kind(rf.kind);
    em.set_current_fn_has_fallback(false);

    let pad = "  ".repeat(indent);
    for h in &hoisted {
        if let Some(ty_s) = infer_declared_temp_static_ty_local(em.module(), body, h) {
            out.push_str(&format!("{pad}let {h}: {ty_s};\n"));
        } else {
            out.push_str(&format!("{pad}let {h};\n"));
        }
    }

    em.emit_nodes(body, indent, out);

    if em.current_fn_has_fallback() {
        em.stats_mut().functions_with_fallbacks += 1;
    }
    *em.hoisted_mut() = prev_hoisted;
    em.set_current_fn_has_fallback(prev_fb);
    em.set_current_kind(prev_kind);
    em.set_class_depth(prev_class_depth);
}

fn collect_referenced_this_props_in_expr(
    root: &Expr,
    candidates: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::PropName { object, name, .. }
                if matches!(object.as_ref(), Expr::Ident(r) if r == "this")
                    && candidates.contains(name) =>
            {
                out.insert(name.clone());
            }
            Expr::OptionalChain { base, steps } if matches!(base.as_ref(), Expr::Ident(r) if r == "this") => {
                if let Some(OptionalStep::PropName { name, .. }) = steps.first()
                    && candidates.contains(name)
                {
                    out.insert(name.clone());
                }
            }
            _ => {}
        }
        stack.extend(expr_children(cur));
    }
}

fn collect_referenced_this_props_in_nodes(
    nodes: &[SNode],
    candidates: &BTreeSet<String>,
    out: &mut BTreeSet<String>,
) {
    if candidates.is_empty() {
        return;
    }
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        if let Leaf::Raw(Stmt::StoreProp { object, name, .. }) = l
                            && matches!(object, Expr::Ident(r) if r == "this")
                            && candidates.contains(name)
                        {
                            out.insert(name.clone());
                        }
                        for e in leaf_exprs(l) {
                            collect_referenced_this_props_in_expr(e, candidates, out);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_referenced_this_props_in_expr(cond, candidates, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_referenced_this_props_in_expr(c, candidates, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_referenced_this_props_in_expr(cond, candidates, out);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_referenced_this_props_in_expr(iter, candidates, out);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_referenced_this_props_in_expr(obj, candidates, out);
                    stack.push(body);
                }
                SNode::Labeled { body, .. } | SNode::Block(body) => stack.push(body),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_referenced_this_props_in_expr(disc, candidates, out);
                    for c in cases {
                        for t in &c.tests {
                            collect_referenced_this_props_in_expr(t, candidates, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn rewrite_this_backing_in_expr(
    root: &mut Expr,
    folded_backing_to_prop: &BTreeMap<String, String>,
) {
    if folded_backing_to_prop.is_empty() {
        return;
    }
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::PropName {
                object,
                name,
                dot_legal,
            } if matches!(object.as_ref(), Expr::Ident(r) if r == "this") => {
                if let Some(clean) = folded_backing_to_prop.get(name.as_str()) {
                    *name = clean.clone();
                    *dot_legal = is_legal_ident(name);
                }
            }
            Expr::OptionalChain { base, steps } if matches!(base.as_ref(), Expr::Ident(r) if r == "this") => {
                if let Some(OptionalStep::PropName {
                    name, dot_legal, ..
                }) = steps.first_mut()
                    && let Some(clean) = folded_backing_to_prop.get(name.as_str())
                {
                    *name = clean.clone();
                    *dot_legal = is_legal_ident(name);
                }
            }
            _ => {}
        }
        stack.extend(expr_children_mut(cur));
    }
}

fn rewrite_this_backing_in_leaf(
    leaf: &mut Leaf,
    folded_backing_to_prop: &BTreeMap<String, String>,
) {
    match leaf {
        Leaf::Raw(stmt) => match stmt {
            Stmt::Declare { value, .. } | Stmt::PhiAssign { value, .. } => {
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::Expr(e) => rewrite_this_backing_in_expr(e, folded_backing_to_prop),
            Stmt::StoreProp {
                object,
                name,
                dot_legal,
                value,
                ..
            } => {
                if matches!(object, Expr::Ident(r) if r == "this")
                    && let Some(clean) = folded_backing_to_prop.get(name.as_str())
                {
                    *name = clean.clone();
                    *dot_legal = is_legal_ident(name);
                }
                rewrite_this_backing_in_expr(object, folded_backing_to_prop);
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::StoreIndex {
                object,
                index,
                value,
                ..
            } => {
                rewrite_this_backing_in_expr(object, folded_backing_to_prop);
                rewrite_this_backing_in_expr(index, folded_backing_to_prop);
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::StoreDyn {
                object, key, value, ..
            } => {
                rewrite_this_backing_in_expr(object, folded_backing_to_prop);
                rewrite_this_backing_in_expr(key, folded_backing_to_prop);
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::DefineMethod { object, func, .. } => {
                rewrite_this_backing_in_expr(object, folded_backing_to_prop);
                rewrite_this_backing_in_expr(func, folded_backing_to_prop);
            }
            Stmt::StorePrivate { object, value, .. } => {
                rewrite_this_backing_in_expr(object, folded_backing_to_prop);
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::StoreSuper { key, value, .. } => {
                if let Some(k) = key {
                    rewrite_this_backing_in_expr(k, folded_backing_to_prop);
                }
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. } => {
                rewrite_this_backing_in_expr(value, folded_backing_to_prop);
            }
            Stmt::Throw(e) | Stmt::ThrowIfNotObject { value: e, .. } => {
                rewrite_this_backing_in_expr(e, folded_backing_to_prop);
            }
            Stmt::Return(Some(e)) => rewrite_this_backing_in_expr(e, folded_backing_to_prop),
            Stmt::CondBranch { cond, .. } => {
                rewrite_this_backing_in_expr(cond, folded_backing_to_prop);
            }
            Stmt::Switch { disc, cases, .. } => {
                rewrite_this_backing_in_expr(disc, folded_backing_to_prop);
                for (ce, _) in cases {
                    rewrite_this_backing_in_expr(ce, folded_backing_to_prop);
                }
            }
            _ => {}
        },
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => {
            rewrite_this_backing_in_expr(obj, folded_backing_to_prop);
        }
        Leaf::Decl {
            value: Some(val), ..
        } => rewrite_this_backing_in_expr(val, folded_backing_to_prop),
        Leaf::Decl { value: None, .. } => {}
        Leaf::Assign { value, .. } => {
            rewrite_this_backing_in_expr(value, folded_backing_to_prop);
        }
    }
}

/// AST-level rewrite scoping `__backing_<prop>` / `%%property-<prop>` replacements
/// strictly to `this.<backing>` member reads/writes (including inside template
/// interpolations via [`expr_children_mut`]), never renaming bare local variables.
fn rewrite_this_backing_in_nodes(
    nodes: &mut [SNode],
    folded_backing_to_prop: &BTreeMap<String, String>,
) {
    if folded_backing_to_prop.is_empty() {
        return;
    }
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
                for leaf in leaves {
                    rewrite_this_backing_in_leaf(leaf, folded_backing_to_prop);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                rewrite_this_backing_in_expr(cond, folded_backing_to_prop);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    rewrite_this_backing_in_expr(c, folded_backing_to_prop);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                rewrite_this_backing_in_expr(cond, folded_backing_to_prop);
                nstack.push(body);
            }
            SNode::ForOf { iter, body, .. } => {
                rewrite_this_backing_in_expr(iter, folded_backing_to_prop);
                nstack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                rewrite_this_backing_in_expr(obj, folded_backing_to_prop);
                nstack.push(body);
            }
            SNode::Labeled { body, .. } | SNode::Block(body) => nstack.push(body),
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
                rewrite_this_backing_in_expr(disc, folded_backing_to_prop);
                for c in cases {
                    for t in &mut c.tests {
                        rewrite_this_backing_in_expr(t, folded_backing_to_prop);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_this_backing_rewrites_template_interpolations_without_touching_bare_locals() {
        let mut folded = BTreeMap::new();
        folded.insert("__backing_count".to_string(), "count".to_string());

        let mut nodes = vec![SNode::Stmts(vec![
            Leaf::Decl {
                mutable: false,
                name: "__backing_count".to_string(),
                value: Some(Expr::Lit(Lit::Int64(42))),
            },
            Leaf::Raw(Stmt::Return(Some(Expr::TaggedTemplate {
                tag: Box::new(Expr::Ident("fmt".to_string())),
                quasis: vec!["count=".to_string(), ",local=".to_string(), String::new()],
                exprs: vec![
                    Expr::PropName {
                        object: Box::new(Expr::Ident("this".to_string())),
                        name: "__backing_count".to_string(),
                        dot_legal: true,
                    },
                    Expr::Ident("__backing_count".to_string()),
                ],
            }))),
        ])];

        rewrite_this_backing_in_nodes(&mut nodes, &folded);

        let SNode::Stmts(ref leaves) = nodes[0] else {
            panic!("expected Stmts");
        };
        assert!(matches!(
            &leaves[0],
            Leaf::Decl { name, .. } if name == "__backing_count"
        ));
        let Leaf::Raw(Stmt::Return(Some(Expr::TaggedTemplate { exprs, .. }))) = &leaves[1] else {
            panic!("expected TaggedTemplate return");
        };
        assert!(matches!(
            &exprs[0],
            Expr::PropName { object, name, dot_legal: true }
                if matches!(object.as_ref(), Expr::Ident(r) if r == "this") && name == "count"
        ));
        assert!(matches!(
            &exprs[1],
            Expr::Ident(name) if name == "__backing_count"
        ));
    }

    #[test]
    fn pure_static_field_init_rejects_ssa_temps_and_disallowed_ctor_locals_in_prop_receivers() {
        let mut disallowed = BTreeSet::new();
        let temp_prop = Expr::PropName {
            object: Box::new(Expr::Temp {
                value: ValueId::new(1),
                name: "t0".to_string(),
            }),
            name: "y".to_string(),
            dot_legal: true,
        };
        assert!(
            !is_pure_static_field_init_expr(&temp_prop, &disallowed),
            "Expr::Temp receiver in `t0.y` must never be treated as a class-scope enum/namespace"
        );

        let enum_prop = Expr::PropName {
            object: Box::new(Expr::Ident("Color".to_string())),
            name: "Blue".to_string(),
            dot_legal: true,
        };
        assert!(is_pure_static_field_init_expr(&enum_prop, &disallowed));

        disallowed.insert("localCfg".to_string());
        let local_prop = Expr::PropName {
            object: Box::new(Expr::Ident("localCfg".to_string())),
            name: "y".to_string(),
            dot_legal: true,
        };
        assert!(
            !is_pure_static_field_init_expr(&local_prop, &disallowed),
            "constructor-local variable in `disallowed` must never pass as a pure field initializer"
        );
    }
}
