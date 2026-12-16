//! OpenHarmony / HarmonyOS NEXT [`PlatformNameRules`] implementation
//! (`@ohos.*` / `@kit.*` / `@arkts.*` / `@hms.*` specifier & binding
//! canonicalization, multi-step SDK factory & property return handles,
//! `UIAbilityContext` / `__ohos_want__` aliases, `ViewPU` / `ViewV2`
//! intrinsics, `WebviewController.registerJavaScriptProxy`, and telemetry/UI
//! non-escaping call predicates; `#109`, `#130`).

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::OnceLock;

use erek_taint::platform::{CallbackPayloadSlot, JsBridgeRegistrationSpec, PlatformNameRules};

use crate::generated::sdk_tables::{
    ARKUI_POP_VOID_CALLEES, KIT_ALIASES, SDK_FACTORY_RETURNS, SDK_KNOWN_MODULES,
    SDK_PROMISE_CALLEES, SDK_PROPERTY_RETURNS, STATIC_ONLY_KIT_ALIASES,
};
use crate::lifecycle::OhosSymbols;
use crate::ohmurl::{OhmUrl, OhmUrlKind};

const DEVICE_INFO_TAINTED_PROPS: &[&str] = &["ODID", "udid", "serial", "AAID"];

const OHOS_JSBRIDGE_REGISTRARS: &[JsBridgeRegistrationSpec] = &[JsBridgeRegistrationSpec {
    leaf_name: "registerJavaScriptProxy",
    canonical_callee: "@ohos.web.webview.WebviewController.registerJavaScriptProxy",
    proxy_obj_arg: 0,
    method_list_arg: Some(2),
}];

fn format_dotted_sdk(prefix: &str, import_path: &str) -> String {
    if import_path.contains('/') {
        let mut out = String::with_capacity(prefix.len() + import_path.len());
        out.push_str(prefix);
        for b in import_path.chars() {
            out.push(if b == '/' { '.' } else { b });
        }
        out
    } else {
        format!("{prefix}{import_path}")
    }
}

/// Normalize OpenHarmony SDK / OHM URL specifiers (`@ohos:foo` / `@ohos/foo` -> `@ohos.foo`,
/// `@hms:foo` / `@hms/foo` -> `@hms.foo`, `@kit:foo` / `@kit/foo` -> `@kit.foo`,
/// `@arkts:foo` / `@arkts/foo` -> `@arkts.foo`, `@system:foo` / `@system/foo` -> `@system.foo`,
/// `@normalized:...` -> logical `import_path`) via [`OhmUrl`].
#[must_use]
pub fn normalize_sdk_specifier(raw: &str) -> Cow<'_, str> {
    if let Some(ohm) = OhmUrl::parse(raw) {
        return match ohm.kind {
            OhmUrlKind::OhosSdk => {
                if raw.starts_with("@ohos.") && !ohm.import_path.contains('/') {
                    Cow::Borrowed(raw)
                } else {
                    Cow::Owned(format_dotted_sdk("@ohos.", ohm.import_path))
                }
            }
            OhmUrlKind::HmsSdk => {
                if raw.starts_with("@hms.") && !ohm.import_path.contains('/') {
                    Cow::Borrowed(raw)
                } else {
                    Cow::Owned(format_dotted_sdk("@hms.", ohm.import_path))
                }
            }
            OhmUrlKind::KitSdk => {
                if raw.starts_with("@kit.") && !ohm.import_path.contains('/') {
                    Cow::Borrowed(raw)
                } else {
                    Cow::Owned(format_dotted_sdk("@kit.", ohm.import_path))
                }
            }
            OhmUrlKind::ArktsSdk => {
                if raw.starts_with("@arkts.") && !ohm.import_path.contains('/') {
                    Cow::Borrowed(raw)
                } else {
                    Cow::Owned(format_dotted_sdk("@arkts.", ohm.import_path))
                }
            }
            OhmUrlKind::SystemSdk => {
                if raw.starts_with("@system.") && !ohm.import_path.contains('/') {
                    Cow::Borrowed(raw)
                } else {
                    Cow::Owned(format_dotted_sdk("@system.", ohm.import_path))
                }
            }
            OhmUrlKind::Native => Cow::Borrowed(raw),
            OhmUrlKind::Normalized { .. }
            | OhmUrlKind::Bundle
            | OhmUrlKind::Package
            | OhmUrlKind::App => Cow::Borrowed(ohm.import_path),
        };
    }
    Cow::Borrowed(raw)
}

/// Map HarmonyOS NEXT `@kit.*` named bindings onto canonical `@ohos.*` /
/// `@arkts.*` / `@hms.*` module/symbol prefixes via binary search over [`KIT_ALIASES`].
#[must_use]
pub fn kit_canonical_alias(spec: &str, binding: &str) -> Option<&'static str> {
    KIT_ALIASES
        .binary_search_by_key(&(spec, binding), |&(s, b, _)| (s, b))
        .ok()
        .map(|idx| KIT_ALIASES[idx].2)
}

/// Rewrite a `@kit.<KitName>.<binding>[.<rest>]` candidate onto its canonical
/// SDK target via [`kit_canonical_alias`], or borrow `cand` unchanged.
#[must_use]
pub fn canonicalize_kit_callee(cand: &str) -> Cow<'_, str> {
    if let Some(after_kit) = cand.strip_prefix("@kit.")
        && let Some(dot1) = after_kit.find('.')
    {
        let spec_end = "@kit.".len() + dot1;
        let kit_spec = &cand[..spec_end];
        let after_spec = &after_kit[dot1 + 1..];
        let (binding, rest) = match after_spec.find('.') {
            Some(dot2) => (&after_spec[..dot2], Some(&after_spec[dot2 + 1..])),
            None => (after_spec, None),
        };
        if let Some(target) = kit_canonical_alias(kit_spec, binding) {
            return match rest {
                Some(r) => Cow::Owned(format!("{target}.{r}")),
                None => Cow::Borrowed(target),
            };
        }
    }
    Cow::Borrowed(cand)
}

fn kit_static_or_dynamic_alias(spec: &str, binding: &str) -> Option<&'static str> {
    kit_canonical_alias(spec, binding).or_else(|| {
        STATIC_ONLY_KIT_ALIASES
            .binary_search_by_key(&(spec, binding), |&(s, b, _)| (s, b))
            .ok()
            .map(|idx| STATIC_ONLY_KIT_ALIASES[idx].2)
    })
}

fn canonicalize_static_kit_callee(cand: &str) -> Cow<'_, str> {
    if let Some(after_kit) = cand.strip_prefix("@kit.")
        && let Some(dot1) = after_kit.find('.')
    {
        let spec_end = "@kit.".len() + dot1;
        let kit_spec = &cand[..spec_end];
        let after_spec = &after_kit[dot1 + 1..];
        let (binding, rest) = match after_spec.find('.') {
            Some(dot2) => (&after_spec[..dot2], Some(&after_spec[dot2 + 1..])),
            None => (after_spec, None),
        };
        if let Some(target) = kit_static_or_dynamic_alias(kit_spec, binding) {
            return match rest {
                Some(r) => Cow::Owned(format!("{target}.{r}")),
                None => Cow::Borrowed(target),
            };
        }
    }
    Cow::Borrowed(cand)
}

#[inline]
fn push_unique_static_cand(out: &mut Vec<String>, cand: String) {
    if !out.contains(&cand) {
        out.push(cand);
    }
}

fn parse_static_sdk_scheme(stripped: &str) -> Option<(&'static str, &str)> {
    for (prefix, scheme_dot) in [
        ("@ohos/", "@ohos."),
        ("@ohos.", "@ohos."),
        ("@ohos:", "@ohos."),
        ("ohos/", "@ohos."),
        ("ohos.", "@ohos."),
        ("ohos:", "@ohos."),
        ("@kit/", "@kit."),
        ("@kit.", "@kit."),
        ("@kit:", "@kit."),
        ("kit/", "@kit."),
        ("kit.", "@kit."),
        ("kit:", "@kit."),
        ("@arkts/", "@arkts."),
        ("@arkts.", "@arkts."),
        ("@arkts:", "@arkts."),
        ("arkts/", "@arkts."),
        ("arkts.", "@arkts."),
        ("arkts:", "@arkts."),
        ("@hms/", "@hms."),
        ("@hms.", "@hms."),
        ("@hms:", "@hms."),
        ("hms/", "@hms."),
        ("hms.", "@hms."),
        ("hms:", "@hms."),
        ("@system/", "@system."),
        ("@system.", "@system."),
        ("@system:", "@system."),
        ("system/", "@system."),
        ("system.", "@system."),
        ("system:", "@system."),
    ] {
        if let Some(rest) = stripped.strip_prefix(prefix)
            && !rest.is_empty()
        {
            return Some((scheme_dot, rest));
        }
    }
    None
}

fn push_ohos_static_cand_with_aliases(
    cand: String,
    method_name: &str,
    allow_class_collapse: bool,
    out: &mut Vec<String>,
) {
    let canon_kit = canonicalize_static_kit_callee(&cand).into_owned();
    push_unique_static_cand(out, cand.clone());
    if canon_kit != cand {
        push_unique_static_cand(out, canon_kit.clone());
    }
    for base in [&cand, &canon_kit] {
        if let Some(tail) = base
            .strip_prefix("@ohos.app.ability.common.UIAbilityContext.")
            .or_else(|| base.strip_prefix("@ohos.app.ability.UIAbilityContext."))
        {
            push_unique_static_cand(out, format!("UIAbilityContext.{tail}"));
        }
    }
    if allow_class_collapse {
        let method_suffix_len = method_name.len() + 1;
        for base in [&cand, &canon_kit] {
            if base.starts_with("@kit.") || base.len() <= method_suffix_len {
                continue;
            }
            if !base.ends_with(method_name)
                || base.as_bytes().get(base.len() - method_suffix_len) != Some(&b'.')
            {
                continue;
            }
            let without_method = &base[..base.len() - method_suffix_len];
            if SDK_KNOWN_MODULES.binary_search(&without_method).is_ok() {
                continue;
            }
            let Some(first_dot) = without_method.find('.') else {
                continue;
            };
            let scheme_dot = &without_method[..=first_dot];
            let after_scheme = &without_method[first_dot + 1..];
            if let Some((mod_prefix, _cls_seg)) = after_scheme.rsplit_once('.')
                && !mod_prefix.is_empty()
            {
                push_unique_static_cand(out, format!("{scheme_dot}{mod_prefix}.{method_name}"));
            }
        }
    }
}

fn emit_ohos_static_callee_candidates(
    class_descriptor: &str,
    method_name: &str,
    out: &mut Vec<String>,
) {
    if method_name.is_empty() {
        return;
    }
    let stripped = OhmUrl::strip_descriptor(class_descriptor.trim());
    let Some((scheme_dot, rest)) = parse_static_sdk_scheme(stripped) else {
        return;
    };
    let mut segs: Vec<&str> = rest
        .split(['/', '.', ':', '$'])
        .filter(|s| !s.is_empty())
        .collect();
    let was_etsglobal = if segs.last() == Some(&"ETSGLOBAL") {
        segs.pop();
        true
    } else {
        false
    };
    if segs.is_empty() {
        return;
    }

    let full_cand = format!("{scheme_dot}{}.{method_name}", segs.join("."));
    push_ohos_static_cand_with_aliases(full_cand, method_name, !was_etsglobal, out);

    // Handle `ets2panda` namespace-nested SDK classes (e.g. `L@ohos/net/http/http$HttpRequest;`
    // or `L@ohos/net/http/http;::createHttp`) where the module leaf is duplicated as a namespace class.
    if !was_etsglobal && segs.len() >= 2 && segs[segs.len() - 2] == segs[segs.len() - 1] {
        let ns_collapsed = format!(
            "{scheme_dot}{}.{method_name}",
            segs[..segs.len() - 1].join(".")
        );
        push_ohos_static_cand_with_aliases(ns_collapsed, method_name, false, out);
    } else if !was_etsglobal && segs.len() >= 3 && segs[segs.len() - 3] == segs[segs.len() - 2] {
        let mut dedup = Vec::with_capacity(segs.len() - 1);
        dedup.extend_from_slice(&segs[..segs.len() - 2]);
        dedup.push(segs[segs.len() - 1]);
        let dedup_cand = format!("{scheme_dot}{}.{method_name}", dedup.join("."));
        push_ohos_static_cand_with_aliases(dedup_cand, method_name, true, out);
    }

    if !was_etsglobal && scheme_dot == "@kit." && segs.len() >= 3 {
        let kit_mod_collapsed = format!(
            "{scheme_dot}{}.{method_name}",
            segs[..segs.len() - 1].join(".")
        );
        push_ohos_static_cand_with_aliases(kit_mod_collapsed, method_name, false, out);
    }
}

fn normalize_sdk_member(cand: &str) -> Cow<'_, str> {
    let canon = canonicalize_kit_callee(cand);
    if let Some(rest) = canon
        .as_ref()
        .strip_prefix("@ohos.app.ability.common.UIAbilityContext.")
    {
        return Cow::Owned(format!("UIAbilityContext.{rest}"));
    }
    canon
}

/// Map two-step OpenHarmony SDK factory calls to their canonical receiver prefix.
#[must_use]
pub fn sdk_factory_return_type(callee_name: &str) -> Option<&'static str> {
    let canon = normalize_sdk_member(callee_name);
    SDK_FACTORY_RETURNS
        .binary_search_by_key(&canon.as_ref(), |&(c, _, _)| c)
        .ok()
        .map(|idx| SDK_FACTORY_RETURNS[idx].1)
}

/// Resolve the [`CallbackPayloadSlot`] (`Formal(1)` for `AsyncCallback<T>`, `Formal(0)`
/// for `Callback<T>`, `None` when the factory carries no handle-bearing callback parameter,
/// or `Unknown` when `callee_name` is not in [`SDK_FACTORY_RETURNS`]).
#[must_use]
pub fn sdk_factory_callback_payload_formal(callee_name: &str) -> CallbackPayloadSlot {
    let canon = normalize_sdk_member(callee_name);
    match SDK_FACTORY_RETURNS.binary_search_by_key(&canon.as_ref(), |&(c, _, _)| c) {
        Ok(idx) => match SDK_FACTORY_RETURNS[idx].2 {
            Some(f) => CallbackPayloadSlot::Formal(usize::from(f)),
            None => CallbackPayloadSlot::None,
        },
        Err(_) => CallbackPayloadSlot::Unknown,
    }
}

/// Map a qualified OpenHarmony SDK property access (such as `"UIAbilityContext.eventHub"`
/// or `"@ohos.url.URL.params"`) onto its canonical returned SDK handle prefix.
#[must_use]
pub fn sdk_property_return_type(qualified_prop: &str) -> Option<&'static str> {
    let canon = normalize_sdk_member(qualified_prop);
    SDK_PROPERTY_RETURNS
        .binary_search_by_key(&canon.as_ref(), |&(p, _)| p)
        .ok()
        .map(|idx| SDK_PROPERTY_RETURNS[idx].1)
}

fn aliasing_prop_leaves() -> &'static HashSet<&'static str> {
    static LEAVES: OnceLock<HashSet<&'static str>> = OnceLock::new();
    LEAVES.get_or_init(|| {
        let mut set = HashSet::with_capacity(64);
        set.insert("context");
        for &(_, bind, target) in KIT_ALIASES {
            if target.rsplit('.').next() != Some(bind) {
                set.insert(bind);
            }
        }
        set
    })
}

fn belongs_to_known_sdk_surface(canon: &str) -> bool {
    if canon.starts_with("@hms.")
        || canon.starts_with("UIAbilityContext.")
        || canon == "UIAbilityContext"
        || canon.starts_with("@ohos.app.ability.UIAbilityContext.")
        || canon == "@ohos.app.ability.UIAbilityContext"
    {
        return true;
    }
    if !(canon.starts_with("@ohos.") || canon.starts_with("@arkts.")) {
        return false;
    }
    if SDK_KNOWN_MODULES.binary_search(&canon).is_ok() {
        return true;
    }
    let Some(first_dot) = canon.find('.') else {
        return false;
    };
    let mut offset = first_dot + 1;
    let mut checked = 0usize;
    while checked < 4
        && let Some(rel_dot) = canon[offset..].find('.')
    {
        let prefix_end = offset + rel_dot;
        if SDK_KNOWN_MODULES
            .binary_search(&&canon[..prefix_end])
            .is_ok()
        {
            return true;
        }
        offset = prefix_end + 1;
        checked += 1;
    }
    false
}

fn is_ohos_logging_name(cand: &str) -> bool {
    let is_hilog_m = |m: &str| {
        matches!(
            m,
            "debug" | "info" | "warn" | "error" | "fatal" | "isLoggable"
        )
    };
    let is_hitrace_m = |m: &str| {
        matches!(
            m,
            "startTrace"
                | "finishTrace"
                | "traceByValue"
                | "startSyncTrace"
                | "finishSyncTrace"
                | "startAsyncTrace"
                | "finishAsyncTrace"
        )
    };
    let is_bytrace_m = |m: &str| matches!(m, "startTrace" | "finishTrace" | "traceByValue");
    let canon = canonicalize_kit_callee(cand);
    let c = canon.as_ref();
    c == "@ohos.hiSysEvent.write"
        || c.strip_prefix("@ohos.hilog.").is_some_and(is_hilog_m)
        || cand
            .strip_prefix("@kit.PerformanceAnalysisKit.")
            .is_some_and(is_hilog_m)
        || c.strip_prefix("@ohos.hiTraceMeter.")
            .is_some_and(is_hitrace_m)
        || c.strip_prefix("@ohos.bytrace.").is_some_and(is_bytrace_m)
}

fn is_arkui_stack_void(cand: &str, arg_count: usize, arg0_non_heap: bool) -> bool {
    if arg_count == 0 {
        ARKUI_POP_VOID_CALLEES.binary_search(&cand).is_ok()
    } else if arg_count == 1 {
        matches!(cand, "ViewPU.create" | "ViewV2.create" | "View.create")
            || (cand == "If.branchId" && arg0_non_heap)
    } else {
        false
    }
}

/// Cold-path OpenHarmony / HarmonyOS NEXT / ArkUI [`PlatformNameRules`] implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct OhosNameRules;

impl PlatformNameRules for OhosNameRules {
    fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        normalize_sdk_specifier(raw)
    }

    fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
        match (norm_spec, binding) {
            (
                "@ohos.app.ability.UIAbilityContext" | "@ohos.app.ability.common.UIAbilityContext",
                "startAbility",
            ) => Some("UIAbilityContext.startAbility"),
            (
                "@ohos.app.ability.UIAbilityContext" | "@ohos.app.ability.common.UIAbilityContext",
                "startAbilityForResult",
            ) => Some("UIAbilityContext.startAbilityForResult"),
            (
                "@ohos.app.ability.UIAbilityContext" | "@ohos.app.ability.common.UIAbilityContext",
                "connectServiceExtensionAbility",
            ) => Some("UIAbilityContext.connectServiceExtensionAbility"),
            _ => kit_canonical_alias(norm_spec, binding),
        }
    }

    fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
        sdk_factory_return_type(callee_cand)
    }

    fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
        sdk_property_return_type(qualified_prop)
    }

    fn factory_callback_payload_formal(
        &self,
        callee_cand: &str,
        declared_visible_formals: usize,
    ) -> CallbackPayloadSlot {
        let _ = declared_visible_formals;
        sdk_factory_callback_payload_formal(callee_cand)
    }

    fn global_alias(&self, global_name: &str) -> Option<&'static str> {
        (global_name == OhosSymbols::CONTEXT_GLOBAL).then_some("UIAbilityContext")
    }

    fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
        match prop_leaf {
            "context" => Some("UIAbilityContext"),
            _ => None,
        }
    }

    fn intrinsic_method_prefix(&self, method_leaf: &str) -> Option<&'static str> {
        matches!(
            method_leaf,
            "observeComponentCreation2"
                | "observeComponentCreation"
                | "observeRecycleComponentCreation"
                | "ifElseBranchUpdateFunction"
                | "forEachUpdateFunction"
        )
        .then_some("ViewPU")
    }

    fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
        cand.starts_with("@ohos.")
            || cand.starts_with("@kit.")
            || cand.starts_with("@arkts.")
            || cand.starts_with("@hms.")
            || cand == "UIAbilityContext"
    }

    fn may_alias_class_prop_leaf(&self, leaf: &str) -> bool {
        aliasing_prop_leaves().contains(leaf)
    }

    fn returns_async_promise_unless_callback(&self, cand: &str) -> bool {
        let canon = normalize_sdk_member(cand);
        let c = canon.as_ref();
        if SDK_PROMISE_CALLEES.binary_search(&c).is_ok() {
            return true;
        }
        if belongs_to_known_sdk_surface(c) {
            return false;
        }
        (c.starts_with("@ohos.") || c.starts_with("@kit.")) && !c.ends_with("Sync")
    }

    fn default_import_tainted_props(
        &self,
        canon_spec: &str,
        requested_import: Option<&str>,
        actual_binding: Option<&str>,
    ) -> Option<&'static [&'static str]> {
        (canon_spec == "@ohos.deviceInfo"
            && matches!(requested_import, None | Some("deviceInfo"))
            && actual_binding.is_none_or(|b| matches!(b, "default" | "*" | "deviceInfo")))
        .then_some(DEVICE_INFO_TAINTED_PROPS)
    }

    fn is_non_escaping_call(&self, cand: &str, arg_count: usize, arg0_non_heap: bool) -> bool {
        is_ohos_logging_name(cand) || is_arkui_stack_void(cand, arg_count, arg0_non_heap)
    }

    fn is_non_storing_ui_callee(&self, name: &str) -> bool {
        matches!(
            name,
            "Context.animateTo"
                | "Context.animateToImmediately"
                | "ViewPU.create"
                | "ViewV2.create"
                | "View.create"
                | "BaseCustomDialog.create"
                | "SubscriberManager.Get"
                | "ViewPU.observeComponentCreation"
                | "ViewPU.observeComponentCreation2"
                | "ViewPU.observeRecycleComponentCreation"
                | "ViewPU.ifElseBranchUpdateFunction"
                | "ViewPU.forEachUpdateFunction"
                | "ViewPU.declareWatch"
                | "ViewV2.observeComponentCreation"
                | "ViewV2.observeComponentCreation2"
                | "ViewV2.observeRecycleComponentCreation"
                | "ViewV2.ifElseBranchUpdateFunction"
                | "ViewV2.forEachUpdateFunction"
                | "ViewV2.declareWatch"
        )
    }

    fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
        OHOS_JSBRIDGE_REGISTRARS
    }

    fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
        if global_name == OhosSymbols::WANT_GLOBAL {
            2
        } else {
            0
        }
    }

    fn is_unshadowable_sdk_global(&self, global_name: &str) -> bool {
        matches!(
            global_name,
            "AppStorage" | "LocalStorage" | "Environment" | "PersistentStorage" | "console"
        )
    }

    fn is_channel_has_method_name(&self, method_name: &str) -> bool {
        matches!(method_name, "has" | "Has" | "hasProp" | "HasProp")
    }

    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        _is_static: bool,
        _is_native: bool,
        out: &mut Vec<String>,
    ) {
        emit_ohos_static_callee_candidates(class_descriptor, method_name, out);
    }
}

/// Cold-path OpenHarmony + RNOH `TurboModule` host [`PlatformNameRules`]
/// extending [`OhosNameRules`] with `this.ctx` (`RNOHTurboModuleContext`) and
/// `uiAbilityContext` / `abilityContext` receiver aliases for cross-VM host/guest
/// bridge taint composition (`#125`).
#[derive(Clone, Copy, Debug, Default)]
pub struct OhosBridgeHostNameRules;

impl PlatformNameRules for OhosBridgeHostNameRules {
    fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        OhosNameRules.normalize_specifier(raw)
    }

    fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
        match (norm_spec, binding) {
            ("RNOHTurboModuleContext", "uiAbilityContext" | "abilityContext") => {
                Some("@ohos.app.ability.UIAbilityContext")
            }
            ("RNOHTurboModuleContext", "startAbility") => Some("UIAbilityContext.startAbility"),
            ("RNOHTurboModuleContext", "startAbilityForResult") => {
                Some("UIAbilityContext.startAbilityForResult")
            }
            ("RNOHTurboModuleContext", "connectServiceExtensionAbility") => {
                Some("UIAbilityContext.connectServiceExtensionAbility")
            }
            _ => OhosNameRules.canonical_import_alias(norm_spec, binding),
        }
    }

    fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
        OhosNameRules.factory_return_type(callee_cand)
    }

    fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
        if let Some(prop) = qualified_prop.strip_prefix("RNOHTurboModuleContext.") {
            return match prop {
                "uiAbilityContext" | "abilityContext" => Some("@ohos.app.ability.UIAbilityContext"),
                "eventHub" => Some("@ohos.app.ability.common.EventHub"),
                "resourceManager" => Some("@ohos.resourceManager.ResourceManager"),
                "windowStage" => Some("@ohos.window.WindowStage"),
                _ => None,
            };
        }
        OhosNameRules.property_return_type(qualified_prop)
    }

    fn factory_callback_payload_formal(
        &self,
        callee_cand: &str,
        declared_visible_formals: usize,
    ) -> CallbackPayloadSlot {
        OhosNameRules.factory_callback_payload_formal(callee_cand, declared_visible_formals)
    }

    fn global_alias(&self, global_name: &str) -> Option<&'static str> {
        OhosNameRules.global_alias(global_name)
    }

    fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
        OhosNameRules.global_alias_cow(global_name)
    }

    fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
        match prop_leaf {
            "uiAbilityContext" | "abilityContext" => Some("@ohos.app.ability.UIAbilityContext"),
            "ctx" => Some("RNOHTurboModuleContext"),
            _ => OhosNameRules.this_prop_receiver_alias(prop_leaf),
        }
    }

    fn intrinsic_method_prefix(&self, method_leaf: &str) -> Option<&'static str> {
        OhosNameRules.intrinsic_method_prefix(method_leaf)
    }

    fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
        cand == "RNOHTurboModuleContext" || OhosNameRules.is_sdk_receiver_candidate(cand)
    }

    fn may_alias_class_prop_leaf(&self, leaf: &str) -> bool {
        matches!(
            leaf,
            "ctx" | "uiAbilityContext" | "abilityContext" | "rnInstance"
        ) || OhosNameRules.may_alias_class_prop_leaf(leaf)
    }

    fn returns_async_promise_unless_callback(&self, cand: &str) -> bool {
        OhosNameRules.returns_async_promise_unless_callback(cand)
    }

    fn default_import_tainted_props(
        &self,
        canon_spec: &str,
        requested_import: Option<&str>,
        actual_binding: Option<&str>,
    ) -> Option<&'static [&'static str]> {
        OhosNameRules.default_import_tainted_props(canon_spec, requested_import, actual_binding)
    }

    fn is_non_escaping_call(&self, cand: &str, arg_count: usize, arg0_non_heap: bool) -> bool {
        OhosNameRules.is_non_escaping_call(cand, arg_count, arg0_non_heap)
    }

    fn is_non_storing_ui_callee(&self, name: &str) -> bool {
        OhosNameRules.is_non_storing_ui_callee(name)
    }

    fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
        OhosNameRules.jsbridge_registrars()
    }

    fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
        OhosNameRules.global_source_wildcard_depth(global_name)
    }

    fn is_unshadowable_sdk_global(&self, global_name: &str) -> bool {
        OhosNameRules.is_unshadowable_sdk_global(global_name)
    }

    fn is_channel_has_method_name(&self, method_name: &str) -> bool {
        OhosNameRules.is_channel_has_method_name(method_name)
    }

    fn static_callee_candidates(
        &self,
        class_descriptor: &str,
        method_name: &str,
        is_static: bool,
        is_native: bool,
        out: &mut Vec<String>,
    ) {
        let stripped = OhmUrl::strip_descriptor(class_descriptor.trim());
        let leaf = stripped.rsplit(['/', '.', '$']).next().unwrap_or(stripped);
        if leaf == "RNOHTurboModuleContext"
            && let Some(alias) = self.canonical_import_alias("RNOHTurboModuleContext", method_name)
        {
            push_unique_static_cand(out, alias.to_owned());
        }
        OhosNameRules.static_callee_candidates(
            class_descriptor,
            method_name,
            is_static,
            is_native,
            out,
        );
    }
}
