//! Canonical OpenHarmony OHM URL (`OHMUrl`) parser and `OHOS_SPECIFIER_POLICY`
//! cross-module specifier resolver (`#94`, `#125`).
//!
//! OpenHarmony / ArkCompiler `.abc` containers and `--merge-abc` module records
//! encode module specifiers and record class descriptors across several OHM URL
//! forms (`arkcompiler_ets_runtime` `ModulePathHelper`):
//!
//! - **5-field normalized**:
//!   `@normalized:<is_native>&<module_name>&<bundle_name>&<import_path>&<version>`
//!   (for example, `@normalized:N&entry&com.demo&entry/src/main/ets/Helper&1.0.0`
//!   or native `@normalized:Y&entry&com.demo&libentry.so&1.0.0`).
//! - **4-field / 3-field normalized**:
//!   `@normalized:N&<module_name>&<bundle_or_import_path>&<version>` and
//!   `@normalized:N&<module_name>&<import_path>`.
//! - **Bare `&`-prefixed record names** (emitted as class names inside merged
//!   `.abc` files with the leading `@normalized:N` stripped):
//!   `&<module_name>&<bundle_name>&<import_path>&<version>`,
//!   `&<module_name>&<import_path>&<version>`, and `&<import_path>&<version>&`.
//! - **Bundle / package / app specifiers**:
//!   `@bundle:<bundle>/<module>/<path>`, `@package:<pkg_modules_path>`,
//!   `@app:<bundle>/<module>/<target>`.
//! - **System / SDK / native specifiers**:
//!   `@ohos:<name>`, `@ohos.<name>`, `@ohos/<sdk_path>`, `@hms:<name>`,
//!   `@hms.<name>`, `@hms/<path>`, `@kit.<name>`, `@kit:<name>`, `@kit/<path>`,
//!   `@arkts.<name>`, `@arkts:<name>`, `@arkts/<path>`, `@system:<name>`,
//!   `@system.<name>`, `@system/<path>`, and `@native:<name>`.

/// Classification of an OpenHarmony OHM URL scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OhmUrlKind {
    /// `@normalized:{Y|N}&...` or bare `&...` normalized OHM URL.
    Normalized {
        /// `true` when the leading native flag is `"Y"` (native `.so` module).
        is_native: bool,
    },
    /// `@bundle:<bundle>/<module>/<path>`.
    Bundle,
    /// `@package:<pkg_modules_path>`.
    Package,
    /// `@app:<bundle>/<module>/<target>`.
    App,
    /// `@ohos:<name>`, `@ohos.<name>`, or slash-form static SDK `@ohos/<sdk_path>`.
    OhosSdk,
    /// `@hms:<name>`, `@hms.<name>`, or `@hms/<path>`.
    HmsSdk,
    /// `@kit.<name>`, `@kit:<name>`, or `@kit/<path>`.
    KitSdk,
    /// `@arkts.<name>`, `@arkts:<name>`, or `@arkts/<path>`.
    ArktsSdk,
    /// `@system:<name>`, `@system.<name>`, or `@system/<path>`.
    SystemSdk,
    /// `@native:<name>`.
    Native,
}

/// Zero-copy parsed OpenHarmony OHM URL (`#94`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OhmUrl<'a> {
    /// Recognized OHM URL scheme.
    pub kind: OhmUrlKind,
    /// Module / HAR / HSP name when present (`"entry"`, `"har_net"`, …), else `""`.
    pub module_name: &'a str,
    /// Bundle name when present (`"com.demo.app"`, …), else `""`.
    pub bundle_name: &'a str,
    /// Logical import path or SDK target (`"entry/src/main/ets/Helper"`, `"net.http"`, …).
    pub import_path: &'a str,
    /// Optional version segment (`Some("1.0.0")`) when non-empty.
    pub version: Option<&'a str>,
}

impl<'a> OhmUrl<'a> {
    /// Strip surrounding Panda class-descriptor delimiters (`L...;`) when present.
    #[must_use]
    #[inline]
    pub fn strip_descriptor(raw: &str) -> &str {
        raw.strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(raw)
    }

    /// Parse an OHM URL from a module specifier or bare record name.
    ///
    /// Returns `None` for ordinary relative/bare ECMAScript specifiers
    /// (`"./foo"`, `"../bar"`, `"L_GLOBAL;"`, dot-encoded class names, …).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        if let Some(rest) = raw.strip_prefix("@normalized:") {
            return parse_normalized_body(rest);
        }
        if let Some(rest) = raw.strip_prefix('&') {
            return parse_bare_ampersand_body(rest);
        }
        if let Some(rest) = raw.strip_prefix("@bundle:") {
            if rest.is_empty() {
                return None;
            }
            let mut segs = rest.splitn(3, '/');
            let bundle_name = segs.next().unwrap_or("");
            let module_name = segs.next().unwrap_or("");
            return Some(Self {
                kind: OhmUrlKind::Bundle,
                module_name,
                bundle_name,
                import_path: rest,
                version: None,
            });
        }
        if let Some(rest) = raw.strip_prefix("@package:") {
            if rest.is_empty() {
                return None;
            }
            return Some(Self {
                kind: OhmUrlKind::Package,
                module_name: "",
                bundle_name: "",
                import_path: rest,
                version: None,
            });
        }
        if let Some(rest) = raw.strip_prefix("@app:") {
            if rest.is_empty() {
                return None;
            }
            let mut segs = rest.splitn(3, '/');
            let bundle_name = segs.next().unwrap_or("");
            let module_name = segs.next().unwrap_or("");
            return Some(Self {
                kind: OhmUrlKind::App,
                module_name,
                bundle_name,
                import_path: rest,
                version: None,
            });
        }
        for (prefix, kind) in [
            ("@ohos:", OhmUrlKind::OhosSdk),
            ("@ohos.", OhmUrlKind::OhosSdk),
            ("@hms:", OhmUrlKind::HmsSdk),
            ("@hms.", OhmUrlKind::HmsSdk),
            ("@kit:", OhmUrlKind::KitSdk),
            ("@kit.", OhmUrlKind::KitSdk),
            ("@arkts:", OhmUrlKind::ArktsSdk),
            ("@arkts.", OhmUrlKind::ArktsSdk),
            ("@system:", OhmUrlKind::SystemSdk),
            ("@system.", OhmUrlKind::SystemSdk),
            ("@native:", OhmUrlKind::Native),
        ] {
            if let Some(rest) = raw.strip_prefix(prefix) {
                if rest.is_empty() {
                    return None;
                }
                return Some(Self {
                    kind,
                    module_name: "",
                    bundle_name: "",
                    import_path: rest,
                    version: None,
                });
            }
        }
        if let Some((kind, rest)) = parse_validated_slash_sdk(raw) {
            return Some(Self {
                kind,
                module_name: "",
                bundle_name: "",
                import_path: rest,
                version: None,
            });
        }
        None
    }

    /// Parse an OHM URL from either a `L...;` class descriptor or a raw specifier.
    #[must_use]
    #[inline]
    pub fn parse_descriptor(raw: &'a str) -> Option<Self> {
        Self::parse(Self::strip_descriptor(raw))
    }

    /// Whether this URL designates an external system SDK or native `.so`
    /// target outside user JS/ArkTS bytecode bundles.
    #[must_use]
    #[inline]
    pub const fn is_external_sdk(&self) -> bool {
        matches!(
            self.kind,
            OhmUrlKind::Normalized { is_native: true }
                | OhmUrlKind::OhosSdk
                | OhmUrlKind::HmsSdk
                | OhmUrlKind::KitSdk
                | OhmUrlKind::ArktsSdk
                | OhmUrlKind::SystemSdk
                | OhmUrlKind::Native
        )
    }

    /// Whether `raw` is an external OpenHarmony/HarmonyOS SDK or `@normalized:Y&...` native specifier.
    #[must_use]
    pub fn is_sdk_specifier(raw: &str) -> bool {
        if raw.starts_with("@normalized:Y&") {
            return true;
        }
        OhmUrl::parse(raw).is_some_and(|u| u.is_external_sdk())
    }

    /// Whether this URL is an internal container OHM URL (`@bundle:`, `@package:`,
    /// or non-native `@normalized:N&...` / `&...`) eligible for intra-bundle
    /// path peeling and relative-import rewriting.
    #[must_use]
    #[inline]
    pub const fn is_internal_bundle_url(&self) -> bool {
        matches!(
            self.kind,
            OhmUrlKind::Normalized { is_native: false } | OhmUrlKind::Bundle | OhmUrlKind::Package
        )
    }

    /// Unwrap `@bundle:`, `@package:`, `@normalized:`, or bare `&...` OHM URL
    /// prefixes to their underlying logical module path, returning `raw`
    /// unchanged for non-OHM paths.
    #[must_use]
    pub fn peel_import_path(raw: &str) -> &str {
        if let Some(parsed) = OhmUrl::parse(raw)
            && matches!(
                parsed.kind,
                OhmUrlKind::Bundle | OhmUrlKind::Package | OhmUrlKind::Normalized { .. }
            )
        {
            return parsed.import_path;
        }
        if let Some(rest) = raw.strip_prefix("@normalized:") {
            return rest;
        }
        raw
    }

    /// Alias for [`Self::peel_import_path`] matching `SpecifierPolicy::peel_logical_path`.
    #[must_use]
    #[inline]
    pub fn peel_ohmurl_path(raw: &str) -> &str {
        OhmUrl::peel_import_path(raw)
    }
}

fn non_empty_opt(s: &str) -> Option<&str> {
    (!s.is_empty()).then_some(s)
}

/// Sorted `@hms.*` SDK module prefixes present in `sdk_tables::KIT_ALIASES` /
/// `semantics.toml` (for slash-form `L@hms/...;` static descriptor validation).
const KNOWN_HMS_SDK_MODULES: &[&str] = &[
    "@hms.core.account",
    "@hms.core.push",
    "@hms.core.scan",
    "@hms.multimedia.MediaControlExtensionAbility",
    "@hms.security.ifaa",
];

/// Sorted `@system.<mod>` legacy FA SDK module names present in
/// `sdk_tables::KIT_ALIASES` (for slash-form `L@system/...;` descriptor validation).
const KNOWN_SYSTEM_SDK_SUBMODULES: &[&str] = &[
    "app",
    "battery",
    "bluetooth",
    "brightness",
    "cipher",
    "configuration",
    "device",
    "geolocation",
    "mediaquery",
    "notification",
    "package",
    "prompt",
    "request",
    "router",
    "sensor",
    "vibrator",
];

/// Validate slash-form `@ohos/...`, `@arkts/...`, `@kit/...`, `@hms/...`, and
/// `@system/...` specifiers against [`crate::generated::sdk_tables`], rejecting
/// third-party scoped OHPM packages (`@ohos/axios`, `@ohos/hypium`,
/// `@hms/custom-pkg`, `@kit/my-ui`, `@arkts/custom`, `@system/custom`).
fn parse_validated_slash_sdk(raw: &str) -> Option<(OhmUrlKind, &str)> {
    if let Some(rest) = raw.strip_prefix("@ohos/") {
        if !rest.is_empty()
            && (matches_sorted_module_table(
                crate::generated::sdk_tables::SDK_KNOWN_MODULES,
                "@ohos.",
                rest,
            ) || is_known_static_ohos_arkui_or_interop_path(rest))
        {
            return Some((OhmUrlKind::OhosSdk, rest));
        }
        return None;
    }
    if let Some(rest) = raw.strip_prefix("@arkts/") {
        if !rest.is_empty()
            && matches_sorted_module_table(
                crate::generated::sdk_tables::SDK_KNOWN_MODULES,
                "@arkts.",
                rest,
            )
        {
            return Some((OhmUrlKind::ArktsSdk, rest));
        }
        return None;
    }
    if let Some(rest) = raw.strip_prefix("@kit/") {
        let first_seg = rest.split('/').next().unwrap_or("");
        if !first_seg.is_empty() && is_known_kit_name(first_seg) {
            return Some((OhmUrlKind::KitSdk, rest));
        }
        return None;
    }
    if let Some(rest) = raw.strip_prefix("@hms/") {
        if !rest.is_empty()
            && (matches_sorted_module_table(
                crate::generated::sdk_tables::SDK_KNOWN_MODULES,
                "@hms.",
                rest,
            ) || matches_sorted_module_table(KNOWN_HMS_SDK_MODULES, "@hms.", rest))
        {
            return Some((OhmUrlKind::HmsSdk, rest));
        }
        return None;
    }
    if let Some(rest) = raw.strip_prefix("@system/") {
        let first_seg = rest.split('/').next().unwrap_or("");
        if !first_seg.is_empty()
            && (KNOWN_SYSTEM_SDK_SUBMODULES
                .binary_search(&first_seg)
                .is_ok()
                || matches_sorted_module_table(
                    crate::generated::sdk_tables::SDK_KNOWN_MODULES,
                    "@system.",
                    rest,
                ))
        {
            return Some((OhmUrlKind::SystemSdk, rest));
        }
        return None;
    }
    None
}

/// Test whether 1..=4 leading `/`-separated segments of `rest`, joined with `.`
/// after `scheme_dot` (e.g. `@ohos.net.http`), match an exact entry in sorted `table`.
fn matches_sorted_module_table(table: &[&str], scheme_dot: &str, rest: &str) -> bool {
    let mut cand = String::with_capacity(scheme_dot.len() + rest.len().min(96));
    cand.push_str(scheme_dot);
    for (depth, seg) in rest.split('/').take(4).enumerate() {
        if seg.is_empty() {
            return false;
        }
        if depth > 0 {
            cand.push('.');
        }
        cand.push_str(seg);
        if table.binary_search(&cand.as_str()).is_ok() {
            return true;
        }
    }
    false
}

fn is_known_static_ohos_arkui_or_interop_path(rest: &str) -> bool {
    if let Some(after_interop) = rest.strip_prefix("interop/") {
        return !after_interop.is_empty() && !after_interop.starts_with('/');
    }
    if let Some(after_arkui) = rest.strip_prefix("arkui/") {
        let sub = after_arkui.split('/').next().unwrap_or("");
        return matches!(
            sub,
            "stateManagement"
                | "component"
                | "components"
                | "annotations"
                | "modifier"
                | "node"
                | "observer"
                | "theme"
                | "shape"
                | "graphics"
                | "interop"
        );
    }
    false
}

fn is_known_kit_name(kit_seg: &str) -> bool {
    let mut cand = String::with_capacity("@kit.".len() + kit_seg.len());
    cand.push_str("@kit.");
    cand.push_str(kit_seg);
    let key = cand.as_str();
    crate::generated::sdk_tables::KIT_ALIASES
        .binary_search_by_key(&key, |&(k, _, _)| k)
        .is_ok()
        || crate::generated::sdk_tables::STATIC_ONLY_KIT_ALIASES
            .binary_search_by_key(&key, |&(k, _, _)| k)
            .is_ok()
}

fn parse_normalized_body(rest: &str) -> Option<OhmUrl<'_>> {
    let parts: Vec<&str> = rest.split('&').collect();
    let is_native = matches!(parts.first().copied(), Some("Y" | "y"));
    let (module_name, bundle_name, import_path, version) = match parts.as_slice() {
        // Canonical 5-field: `<is_native>&<module>&<bundle>&<import_path>&<version>[&...]`
        [_flag, mod_name, bundle_name, import_path, ver, ..] => {
            (*mod_name, *bundle_name, *import_path, non_empty_opt(ver))
        }
        // 4-field forms:
        // - `N&entry&&entry/src/main/ets/Helper` (`p2` empty or `p3` is a `/`-path)
        // - `N&har&com.demo/har/src/main/ets/Api&1.0.0` (`p2` is `<bundle>/<path>`, `p3` is `<ver>`)
        [_flag, mod_name, p2, p3] => {
            if p3.contains('/') || (!p3.is_empty() && p2.is_empty()) {
                (*mod_name, "", *p3, None)
            } else {
                (*mod_name, "", *p2, non_empty_opt(p3))
            }
        }
        // 3-field form: `N&<module>&<import_path>`
        [_flag, mod_name, import_path] => (*mod_name, "", *import_path, None),
        _ => return None,
    };
    if import_path.is_empty() {
        return None;
    }
    Some(OhmUrl {
        kind: OhmUrlKind::Normalized { is_native },
        module_name,
        bundle_name,
        import_path,
        version,
    })
}

fn parse_bare_ampersand_body(rest: &str) -> Option<OhmUrl<'_>> {
    let parts: Vec<&str> = rest.split('&').collect();
    let (module_name, bundle_name, import_path, version) = match parts.as_slice() {
        [p0, p1, p2, p3, ..] => {
            if !p2.is_empty()
                && (p2.contains('/') || !p3.is_empty() || p1.is_empty() || !p1.contains('/'))
            {
                (*p0, *p1, *p2, non_empty_opt(p3))
            } else if p1.contains('/') {
                (*p0, "", *p1, non_empty_opt(p2))
            } else {
                ("", "", *p0, non_empty_opt(p1))
            }
        }
        [p0, p1, ver] => {
            if p1.contains('/') {
                (*p0, "", *p1, non_empty_opt(ver))
            } else {
                ("", "", *p0, non_empty_opt(p1))
            }
        }
        [p0, ver] => ("", "", *p0, non_empty_opt(ver)),
        [p0] => ("", "", *p0, None),
        [] => return None,
    };
    if import_path.is_empty() {
        return None;
    }
    Some(OhmUrl {
        kind: OhmUrlKind::Normalized { is_native: false },
        module_name,
        bundle_name,
        import_path,
        version,
    })
}

#[cfg(feature = "analysis")]
fn ohos_normalized_bundle_parts(
    raw: &str,
) -> Option<erek_analysis::module_link::NormalizedBundleParts<'_>> {
    let parsed = OhmUrl::parse(raw)?;
    if matches!(parsed.kind, OhmUrlKind::Normalized { .. }) && !parsed.import_path.is_empty() {
        Some(erek_analysis::module_link::NormalizedBundleParts {
            module_name: parsed.module_name,
            bundle_name: parsed.bundle_name,
            import_path: parsed.import_path,
        })
    } else {
        None
    }
}

#[cfg(feature = "analysis")]
fn ohos_extract_package_subpath(norm: &str) -> Option<&str> {
    if !(norm.starts_with("pkg_modules/.ohpm/") || norm.contains("/pkg_modules/.ohpm/")) {
        return None;
    }
    let (_, after) = norm.rsplit_once("/pkg_modules/")?;
    (!after.is_empty()).then_some(after)
}

#[cfg(feature = "analysis")]
fn ohos_collapse_package_subpath(path: &str) -> Option<String> {
    for marker in ["/src/main/ets/", "/src/main/js/"] {
        if let Some((prefix, tail)) = path.split_once(marker)
            && !prefix.is_empty()
            && !tail.is_empty()
        {
            return Some(format!("{prefix}/{tail}"));
        }
    }
    None
}

#[cfg(feature = "analysis")]
fn ohos_is_package_path(norm: &str) -> bool {
    norm.starts_with("pkg_modules/") || norm.contains("/pkg_modules/")
}

/// OpenHarmony / HarmonyOS NEXT [`erek_analysis::module_link::SpecifierPolicy`]
/// covering `@normalized:`, `@bundle:`, `@package:pkg_modules/.ohpm/`, `@app:`,
/// `@ohos.*`, `@kit.*`, `@arkts.*`, `@hms.*`, `@system.*`, and `@native:*`.
#[cfg(feature = "analysis")]
pub const OHOS_SPECIFIER_POLICY: erek_analysis::module_link::SpecifierPolicy =
    erek_analysis::module_link::SpecifierPolicy {
        strip_descriptor: OhmUrl::strip_descriptor,
        is_external_sdk: OhmUrl::is_sdk_specifier,
        peel_logical_path: OhmUrl::peel_ohmurl_path,
        normalized_bundle_parts: ohos_normalized_bundle_parts,
        is_package_path: ohos_is_package_path,
        extract_package_subpath: ohos_extract_package_subpath,
        collapse_package_subpath: ohos_collapse_package_subpath,
    };

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_five_field_and_four_field_normalized_ohmurls() {
        let u5 = OhmUrl::parse("@normalized:N&entry&com.demo&entry/src/main/ets/Helper&1.0.0")
            .expect("5-field normalized");
        assert_eq!(u5.kind, OhmUrlKind::Normalized { is_native: false });
        assert_eq!(u5.module_name, "entry");
        assert_eq!(u5.bundle_name, "com.demo");
        assert_eq!(u5.import_path, "entry/src/main/ets/Helper");
        assert_eq!(u5.version, Some("1.0.0"));
        assert!(!u5.is_external_sdk());
        assert!(u5.is_internal_bundle_url());

        let u4_har =
            OhmUrl::parse("@normalized:N&har_net&com.demo.app/har_net/src/main/ets/NetRepo&1.0.0")
                .expect("4-field commercial HAR normalized");
        assert_eq!(u4_har.kind, OhmUrlKind::Normalized { is_native: false });
        assert_eq!(u4_har.module_name, "har_net");
        assert_eq!(u4_har.bundle_name, "");
        assert_eq!(
            u4_har.import_path,
            "com.demo.app/har_net/src/main/ets/NetRepo"
        );
        assert_eq!(u4_har.version, Some("1.0.0"));
        assert_eq!(
            OhmUrl::peel_import_path(
                "@normalized:N&har_net&com.demo.app/har_net/src/main/ets/NetRepo&1.0.0"
            ),
            "com.demo.app/har_net/src/main/ets/NetRepo"
        );

        let u4_empty_bundle =
            OhmUrl::parse("@normalized:N&entry&&entry/src/main/ets/Helper").expect("empty bundle");
        assert_eq!(u4_empty_bundle.module_name, "entry");
        assert_eq!(u4_empty_bundle.bundle_name, "");
        assert_eq!(u4_empty_bundle.import_path, "entry/src/main/ets/Helper");
        assert_eq!(u4_empty_bundle.version, None);

        let native = OhmUrl::parse("@normalized:Y&entry&com.demo&libentry.so&1.0.0")
            .expect("native normalized");
        assert_eq!(native.kind, OhmUrlKind::Normalized { is_native: true });
        assert_eq!(native.import_path, "libentry.so");
        assert!(native.is_external_sdk());
        assert!(!native.is_internal_bundle_url());
    }

    #[test]
    fn parses_bare_ampersand_bundle_package_and_sdk_forms() {
        let bare4 = OhmUrl::parse_descriptor("L&entry&com.demo&entry/src/main/ets/Foo&1.0.0;")
            .expect("bare 4-field descriptor");
        assert_eq!(bare4.module_name, "entry");
        assert_eq!(bare4.bundle_name, "com.demo");
        assert_eq!(bare4.import_path, "entry/src/main/ets/Foo");
        assert_eq!(bare4.version, Some("1.0.0"));

        let bare_har = OhmUrl::parse("&har&com.demo/har/src/main/ets/Api&1.0.0").expect("bare har");
        assert_eq!(bare_har.module_name, "har");
        assert_eq!(bare_har.import_path, "com.demo/har/src/main/ets/Api");
        assert_eq!(bare_har.version, Some("1.0.0"));

        let bare_short = OhmUrl::parse("&com.demo/entry/ets/Foo&1.0.0&").expect("bare short");
        assert_eq!(bare_short.import_path, "com.demo/entry/ets/Foo");
        assert_eq!(bare_short.version, Some("1.0.0"));

        let bundle = OhmUrl::parse("@bundle:com.demo.app/entry/ets/pages/Index").expect("@bundle:");
        assert_eq!(bundle.kind, OhmUrlKind::Bundle);
        assert_eq!(bundle.bundle_name, "com.demo.app");
        assert_eq!(bundle.module_name, "entry");
        assert_eq!(bundle.import_path, "com.demo.app/entry/ets/pages/Index");
        assert!(bundle.is_internal_bundle_url());

        let pkg = OhmUrl::parse(
            "@package:pkg_modules/.ohpm/@ohos+axios@2.2.0/pkg_modules/@ohos/axios/index",
        )
        .expect("@package:");
        assert_eq!(pkg.kind, OhmUrlKind::Package);
        assert!(pkg.is_internal_bundle_url());

        for (spec, expected_kind, expected_target) in [
            ("@ohos:net.http", OhmUrlKind::OhosSdk, "net.http"),
            ("@ohos.security.huks", OhmUrlKind::OhosSdk, "security.huks"),
            (
                "@ohos/net/http/HttpRequest",
                OhmUrlKind::OhosSdk,
                "net/http/HttpRequest",
            ),
            (
                "@ohos/hilog/ETSGLOBAL",
                OhmUrlKind::OhosSdk,
                "hilog/ETSGLOBAL",
            ),
            ("@hms:core.account", OhmUrlKind::HmsSdk, "core.account"),
            ("@hms.core.push", OhmUrlKind::HmsSdk, "core.push"),
            (
                "@hms/core/push/PushService",
                OhmUrlKind::HmsSdk,
                "core/push/PushService",
            ),
            ("@kit.NetworkKit", OhmUrlKind::KitSdk, "NetworkKit"),
            (
                "@kit/ArkUI/Component",
                OhmUrlKind::KitSdk,
                "ArkUI/Component",
            ),
            ("@arkts.collections", OhmUrlKind::ArktsSdk, "collections"),
            (
                "@arkts/collections/Array",
                OhmUrlKind::ArktsSdk,
                "collections/Array",
            ),
            ("@system.app", OhmUrlKind::SystemSdk, "app"),
            (
                "@system/router/Router",
                OhmUrlKind::SystemSdk,
                "router/Router",
            ),
            (
                "@native:system.HashMap",
                OhmUrlKind::Native,
                "system.HashMap",
            ),
        ] {
            let parsed = OhmUrl::parse(spec).expect(spec);
            assert_eq!(parsed.kind, expected_kind);
            assert_eq!(parsed.import_path, expected_target);
            assert!(parsed.is_external_sdk());
            assert!(OhmUrl::is_sdk_specifier(spec));
        }

        assert!(OhmUrl::is_sdk_specifier(
            "@normalized:Y&entry&com.demo&libentry.so&1.0.0"
        ));
        assert!(!OhmUrl::is_sdk_specifier("library.foo.so"));
        assert!(!OhmUrl::is_sdk_specifier("library.so"));
        assert!(!OhmUrl::is_sdk_specifier("libentry.so"));
        assert!(!OhmUrl::is_sdk_specifier("./libentry.so"));
        let static_http =
            OhmUrl::parse_descriptor("L@ohos/net/http/HttpRequest;").expect("slash @ohos SDK");
        assert_eq!(static_http.kind, OhmUrlKind::OhosSdk);
        assert_eq!(static_http.import_path, "net/http/HttpRequest");
        assert!(static_http.is_external_sdk());
        assert!(OhmUrl::is_sdk_specifier("@ohos/net/http/HttpRequest"));
        assert!(!OhmUrl::is_sdk_specifier("@ohos/hypium"));
        assert!(!OhmUrl::is_sdk_specifier("@ohos/axios"));
        assert!(!OhmUrl::is_sdk_specifier("@ohos/net/custom-ohpm/index"));
        assert!(!OhmUrl::is_sdk_specifier("@hms/custom-pkg"));
        assert!(!OhmUrl::is_sdk_specifier("@kit/my-ui"));
        assert!(!OhmUrl::is_sdk_specifier("@arkts/custom-pkg"));
        assert!(!OhmUrl::is_sdk_specifier("@system/custom-pkg"));
        assert!(!OhmUrl::is_sdk_specifier("@hms-core/media"));
        assert!(!OhmUrl::is_sdk_specifier("@arkoala/arkui"));
        assert!(OhmUrl::parse("./local/Helper").is_none());
        assert_eq!(OhmUrl::peel_import_path("./local/Helper"), "./local/Helper");
    }

    #[cfg(feature = "analysis")]
    #[test]
    fn dot_encoded_library_so_descriptors_link_as_internal_user_records() {
        use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
        use erek_ir::id::ClassId;
        use erek_ir::module::{
            ClassData, ClassRole, EsModule, ExportDecl, ImportDecl, Module, ModuleRecord,
            ModuleRecordKind, ModuleRequest,
        };

        let mut m = Module::new();
        let s_val = m.sym.intern("helperVal");
        let s_req_dot = m.sym.intern("library.foo.so");
        let s_req_slash = m.sym.intern("./foo.so");

        let add_esm = |m: &mut Module, desc: &str, name: &str, esm: EsModule| -> ClassId {
            let d = m.sym.intern(desc);
            let n = m.sym.intern(name);
            let cid = ClassId::new(m.classes.len() as u32);
            let mut cls = ClassData::new(d, n);
            cls.role = ClassRole::ModuleRecord;
            m.classes.push(cls);
            m.add_module_record(ModuleRecord {
                name: n,
                owner_class: Some(cid),
                entry_func: None,
                kind: ModuleRecordKind::Esm(esm),
            });
            cid
        };

        let cid_dot = add_esm(
            &mut m,
            "Llibrary.foo.so;",
            "library.foo.so",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_val,
                    export_name: s_val,
                }],
                module_requests: Vec::new(),
            },
        );
        let cid_slash = add_esm(
            &mut m,
            "Llibrary/foo.so;",
            "library/foo.so",
            EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: s_val,
                    export_name: s_val,
                }],
                module_requests: Vec::new(),
            },
        );
        let cid_caller = add_esm(
            &mut m,
            "Llibrary/index;",
            "library/index",
            EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_val,
                        import_name: s_val,
                        module_request: s_req_dot,
                    },
                    ImportDecl::Regular {
                        local_name: s_val,
                        import_name: s_val,
                        module_request: s_req_slash,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: s_req_dot,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: s_req_slash,
                        lazy: false,
                    },
                ],
            },
        );

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let ext_dot = links
            .external_load(cid_caller, 0)
            .expect("dot-encoded record load");
        assert_eq!(
            ext_dot.slots,
            vec![ModuleSlotRef {
                class_id: cid_dot,
                slot: 0,
            }]
        );
        let ext_slash = links
            .external_load(cid_caller, 1)
            .expect("slash-encoded record load");
        assert_eq!(
            ext_slash.slots,
            vec![ModuleSlotRef {
                class_id: cid_slash,
                slot: 0,
            }]
        );
    }
}
