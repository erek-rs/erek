//! React Native, Metro, `TurboModuleRegistry` / `NativeModules`, and Expo
//! module-specifier framing, package-subpath policy, and SDK alias canonicalization.
//!
//! Pure string and specifier helpers in this module depend strictly on `std` and
//! [`erek_ir`] and are always compiled:
//! - [`strip_rn_descriptor`] and [`peel_rn_logical_path`] strip `L...;` class
//!   descriptors and `metro://` / `./` / `/` bundle framing.
//! - [`is_rn_external_sdk`] marks only synthetic native URI schemes (`native://*`,
//!   `turbomodule://*`, `rn-native://*`) as external so bundled
//!   `node_modules/react-native/...` records remain indexed inside
//!   `ModuleLinkTable` and `--split-modules`.
//! - [`is_rn_package_path`], [`extract_rn_package_subpath`], and
//!   [`collapse_rn_package_subpath`] normalize standard `node_modules/`, nested
//!   pnpm virtual-store (`node_modules/.pnpm/<pkg>@<ver>/node_modules/<subpath>`),
//!   and Yarn PnP (`.yarn/`) paths and collapse intra-package build roots
//!   (`lib/module/`, `lib/commonjs/`, `dist/`, `build/`, `src/`).
//! - [`normalize_rn_specifier`], [`rn_canonical_import_alias`], and
//!   [`rn_factory_return_type`] canonicalize `"react-native"` internal modules,
//!   two-step `TurboModuleRegistry.get[Enforcing]` / `__turboModuleProxy` /
//!   `NativeModules.*` lookups, and community/Expo packages (`MMKV`, `WebView`,
//!   `AsyncStorage`, `Clipboard`, `Geolocation`, `expo-linking`,
//!   `expo-secure-store`, `expo-file-system`, `react-native-fs`,
//!   `react-native-device-info`).
//!
//! Under `feature = "analysis"`, `RN_SPECIFIER_POLICY` packages these hooks into
//! an `erek_analysis::module_link::SpecifierPolicy` descriptor.

#[cfg(feature = "analysis")]
use erek_analysis::module_link::{NormalizedBundleParts, SpecifierPolicy};

/// Strip surrounding `L...;` class-descriptor framing when present.
#[must_use]
pub fn strip_rn_descriptor(raw: &str) -> &str {
    raw.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(raw)
}

/// Return `true` only for synthetic external/native React Native URI schemes
/// (`native://*`, `turbomodule://*`, `rn-native://*`).
///
/// Intra-bundle file and `node_modules/` paths (including bundled
/// `node_modules/react-native/...` records) MUST return `false` so
/// `erek_analysis::module_link::ModuleLinkTable` indexes their class/module
/// descriptors rather than skipping them as external host records. Unbundled
/// bare `"react-native"` ESM imports naturally land in `external_imports` when
/// absent from the bundle and link cleanly when present.
#[must_use]
pub fn is_rn_external_sdk(raw: &str) -> bool {
    let stripped = strip_rn_descriptor(raw).trim();
    stripped.starts_with("native://")
        || stripped.starts_with("turbomodule://")
        || stripped.starts_with("rn-native://")
}

/// Peel leading `./`, `/`, or `metro://` bundle framing to a logical intra-bundle path.
#[must_use]
pub fn peel_rn_logical_path(raw: &str) -> &str {
    let mut s = strip_rn_descriptor(raw).trim();
    if let Some(rest) = s.strip_prefix("metro://") {
        s = rest;
    }
    while let Some(rest) = s.strip_prefix("./") {
        s = rest;
    }
    while let Some(rest) = s.strip_prefix('/') {
        s = rest;
    }
    s
}

#[cfg(feature = "analysis")]
fn rn_normalized_bundle_parts(_raw: &str) -> Option<NormalizedBundleParts<'_>> {
    None
}

/// Return `true` when `norm` resides inside `node_modules/` or Yarn `.yarn/` caches.
#[must_use]
pub fn is_rn_package_path(norm: &str) -> bool {
    norm.starts_with("node_modules/")
        || norm.contains("/node_modules/")
        || norm.starts_with(".yarn/")
        || norm.contains("/.yarn/")
}

/// Extract `<pkg>/<subpath>` (or `@scope/<pkg>/<subpath>`) from a normalized
/// `node_modules/` or pnpm virtual-store path.
///
/// Uses `rsplit_once("/node_modules/")` first so nested pnpm paths such as
/// `node_modules/.pnpm/@react-native-async-storage+async-storage@1.23.1/node_modules/@react-native-async-storage/async-storage/lib/module/index.js`
/// resolve to `@react-native-async-storage/async-storage/lib/module/index.js`.
#[must_use]
pub fn extract_rn_package_subpath(norm: &str) -> Option<&str> {
    if let Some((_, tail)) = norm.rsplit_once("/node_modules/")
        && !tail.is_empty()
        && !tail.starts_with(".pnpm/")
    {
        return Some(tail);
    }
    if let Some(tail) = norm.strip_prefix("node_modules/")
        && !tail.is_empty()
        && !tail.starts_with(".pnpm/")
    {
        return Some(tail);
    }
    None
}

/// Collapse intra-package build/source root prefixes (`lib/module/`, `lib/commonjs/`,
/// `lib/`, `dist/`, `build/`, `src/`) inside `<pkg>/<prefix>/<tail>` so bare package
/// imports match compiled package entry points in `erek_analysis::module_link::ModuleLinkTable`.
#[must_use]
pub fn collapse_rn_package_subpath(subpath: &str) -> Option<String> {
    let (pkg_name, rest) = split_npm_package_name(subpath)?;
    const ROOTS: &[&str] = &[
        "lib/module/",
        "lib/commonjs/",
        "lib/typescript/",
        "dist/cjs/",
        "dist/esm/",
        "dist/",
        "lib/",
        "build/",
        "src/",
    ];
    for root in ROOTS {
        if let Some(tail) = rest.strip_prefix(root)
            && !tail.is_empty()
        {
            return Some(format!("{pkg_name}/{tail}"));
        }
    }
    None
}

/// Split `@scope/pkg/rest` or `pkg/rest` into `(pkg_name, rest)`.
#[must_use]
pub(crate) fn split_npm_package_name(subpath: &str) -> Option<(&str, &str)> {
    if subpath.starts_with('@') {
        let (scope, after_scope) = subpath.split_once('/')?;
        if scope.len() <= 1 {
            return None;
        }
        let (name, rest) = after_scope.split_once('/')?;
        if name.is_empty() || rest.is_empty() {
            return None;
        }
        let pkg_len = scope.len() + 1 + name.len();
        Some((&subpath[..pkg_len], rest))
    } else {
        let (name, rest) = subpath.split_once('/')?;
        if name.is_empty() || rest.is_empty() {
            return None;
        }
        Some((name, rest))
    }
}

/// Pluggable React Native / Metro [`SpecifierPolicy`] for [`erek_analysis::module_link::ModuleLinkTable`].
#[cfg(feature = "analysis")]
pub const RN_SPECIFIER_POLICY: SpecifierPolicy = SpecifierPolicy {
    strip_descriptor: strip_rn_descriptor,
    is_external_sdk: is_rn_external_sdk,
    peel_logical_path: peel_rn_logical_path,
    normalized_bundle_parts: rn_normalized_bundle_parts,
    is_package_path: is_rn_package_path,
    extract_package_subpath: extract_rn_package_subpath,
    collapse_package_subpath: collapse_rn_package_subpath,
};

/// Normalize a React Native / Metro / Expo specifier or bundled `node_modules`
/// path onto its canonical module identifier, or `None` if already canonical / user-local.
#[must_use]
pub fn normalize_rn_specifier(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed == "ReactNative" {
        return Some("react-native".to_owned());
    }
    let peeled = peel_rn_logical_path(trimmed);
    let sub = extract_rn_package_subpath(peeled).unwrap_or(peeled);
    let sub_no_ext = strip_js_ext(sub);

    if let Some(rest) = sub_no_ext.strip_prefix("react-native/") {
        return Some(classify_bundled_rn_internal(rest).to_owned());
    }
    if sub_no_ext == "react-native" {
        if trimmed != "react-native" {
            return Some("react-native".to_owned());
        }
        return None;
    }

    if let Some((pkg, _tail)) = split_npm_package_name(sub_no_ext) {
        if let Some(canon) = canonical_npm_package(pkg) {
            if trimmed != canon {
                return Some(canon.to_owned());
            }
            return None;
        }
    } else if let Some(canon) = canonical_npm_package(sub_no_ext)
        && trimmed != canon
    {
        return Some(canon.to_owned());
    }

    None
}

fn classify_bundled_rn_internal(rest: &str) -> &'static str {
    let leaf = rest.rsplit('/').next().unwrap_or(rest);
    match leaf {
        "Linking" | "NativeLinkingManager" => "Linking",
        "NativeModules" => "NativeModules",
        "BatchedBridge" | "MessageQueue" => "BatchedBridge",
        "TurboModuleRegistry" => "TurboModuleRegistry",
        "RCTDeviceEventEmitter" | "DeviceEventEmitter" => "DeviceEventEmitter",
        "NativeEventEmitter" => "NativeEventEmitter",
        "AppRegistry" => "AppRegistry",
        "Clipboard" | "NativeClipboard" => "Clipboard",
        "Share" => "Share",
        "PermissionsAndroid" => "PermissionsAndroid",
        "AppState" => "AppState",
        "AsyncStorage" => "AsyncStorage",
        "Geolocation" => "Geolocation",
        "Systrace" => "Systrace",
        "LogBox" => "LogBox",
        _ => "react-native",
    }
}

fn canonical_npm_package(pkg: &str) -> Option<&'static str> {
    match pkg {
        "@react-native-async-storage/async-storage" => {
            Some("@react-native-async-storage/async-storage")
        }
        "react-native-webview" => Some("react-native-webview"),
        "react-native-mmkv" => Some("react-native-mmkv"),
        "@react-native-clipboard/clipboard" => Some("@react-native-clipboard/clipboard"),
        "expo-linking" => Some("expo-linking"),
        "expo-secure-store" => Some("expo-secure-store"),
        "expo-file-system" => Some("expo-file-system"),
        "react-native-fs" => Some("react-native-fs"),
        "react-native-device-info" => Some("react-native-device-info"),
        "@react-native-community/geolocation" => Some("Geolocation"),
        "axios" => Some("axios"),
        _ => None,
    }
}

fn strip_js_ext(path: &str) -> &str {
    for ext in &[
        ".ios.tsx",
        ".android.tsx",
        ".native.tsx",
        ".ios.ts",
        ".android.ts",
        ".native.ts",
        ".ios.js",
        ".android.js",
        ".native.js",
        ".tsx",
        ".ts",
        ".jsx",
        ".mjs",
        ".cjs",
        ".js",
    ] {
        if let Some(stem) = path.strip_suffix(ext) {
            return stem;
        }
    }
    path
}

/// Map a `(normalized_specifier_or_base, binding_or_prop)` pair onto its
/// canonical React Native / Expo SDK identifier.
#[must_use]
pub fn rn_canonical_import_alias(norm_spec: &str, binding: &str) -> Option<&'static str> {
    match (norm_spec, binding) {
        ("react-native" | "ReactNative", m) => match m {
            "default" => Some("react-native"),
            "Linking" => Some("Linking"),
            "AsyncStorage" => Some("AsyncStorage"),
            "NativeModules" => Some("NativeModules"),
            "BatchedBridge" => Some("BatchedBridge"),
            "TurboModuleRegistry" => Some("TurboModuleRegistry"),
            "DeviceEventEmitter" | "RCTDeviceEventEmitter" => Some("DeviceEventEmitter"),
            "NativeEventEmitter" => Some("NativeEventEmitter"),
            "Clipboard" => Some("Clipboard"),
            "Share" => Some("Share"),
            "PermissionsAndroid" => Some("PermissionsAndroid"),
            "AppRegistry" => Some("AppRegistry"),
            "AppState" => Some("AppState"),
            "Geolocation" => Some("Geolocation"),
            "Systrace" => Some("Systrace"),
            "LogBox" => Some("LogBox"),
            _ => None,
        },
        ("Linking", "default" | "Linking") => Some("Linking"),
        ("NativeModules", "default" | "NativeModules") => Some("NativeModules"),
        ("BatchedBridge", "default" | "BatchedBridge") => Some("BatchedBridge"),
        ("TurboModuleRegistry", "default" | "TurboModuleRegistry") => Some("TurboModuleRegistry"),
        (
            "DeviceEventEmitter" | "RCTDeviceEventEmitter",
            "default" | "DeviceEventEmitter" | "RCTDeviceEventEmitter",
        ) => Some("DeviceEventEmitter"),
        ("NativeEventEmitter", "default" | "NativeEventEmitter") => Some("NativeEventEmitter"),
        ("AppRegistry", "default" | "AppRegistry") => Some("AppRegistry"),
        ("Clipboard", "default" | "Clipboard") => Some("Clipboard"),
        ("Share", "default" | "Share") => Some("Share"),
        ("PermissionsAndroid", "default" | "PermissionsAndroid") => Some("PermissionsAndroid"),
        ("AppState", "default" | "AppState") => Some("AppState"),
        ("AsyncStorage", "default" | "AsyncStorage") => Some("AsyncStorage"),
        ("MMKV", "default" | "MMKV") => Some("MMKV"),
        ("WebView", "default" | "WebView") => Some("WebView"),
        ("Systrace", "default" | "Systrace") => Some("Systrace"),
        ("LogBox", "default" | "LogBox") => Some("LogBox"),
        ("expo-linking", "default") => Some("expo-linking"),
        ("expo-secure-store", "default") => Some("expo-secure-store"),
        ("expo-file-system", "default") => Some("expo-file-system"),
        ("react-native-fs", "default") => Some("react-native-fs"),
        ("react-native-device-info", "default") => Some("react-native-device-info"),
        ("axios", "default") => Some("axios"),
        ("@react-native-async-storage/async-storage", "default" | "AsyncStorage") => {
            Some("AsyncStorage")
        }
        ("@react-native-async-storage/async-storage", "getItem") => Some("AsyncStorage.getItem"),
        ("@react-native-async-storage/async-storage", "setItem" | "multiSet") => {
            Some("AsyncStorage.setItem")
        }
        ("@react-native-async-storage/async-storage", "multiGet") => Some("AsyncStorage.multiGet"),
        ("react-native-webview", "default" | "WebView") => Some("WebView"),
        ("react-native-mmkv", "default" | "MMKV") => Some("MMKV"),
        ("react-native-mmkv", "createMMKV") => Some("MMKV.createMMKV"),
        ("@react-native-clipboard/clipboard", "default" | "Clipboard") => Some("Clipboard"),
        ("@react-native-clipboard/clipboard", "getString") => Some("Clipboard.getString"),
        ("@react-native-clipboard/clipboard", "setString") => Some("Clipboard.setString"),
        ("@react-native-community/geolocation" | "Geolocation", "default" | "Geolocation") => {
            Some("Geolocation")
        }
        ("@react-native-community/geolocation", "getCurrentPosition") => {
            Some("Geolocation.getCurrentPosition")
        }
        ("@react-native-community/geolocation", "watchPosition") => {
            Some("Geolocation.watchPosition")
        }
        ("navigator", "geolocation") => Some("Geolocation"),
        ("expo-linking", "getInitialURL") => Some("expo-linking.getInitialURL"),
        ("expo-linking", "parseInitialURLAsync") => Some("expo-linking.parseInitialURLAsync"),
        ("expo-linking", "openURL") => Some("Linking.openURL"),
        ("expo-linking", "addEventListener") => Some("Linking.addEventListener"),
        ("expo-secure-store", "getItemAsync") => Some("expo-secure-store.getItemAsync"),
        ("expo-secure-store", "setItemAsync") => Some("expo-secure-store.setItemAsync"),
        ("expo-file-system", "writeAsStringAsync") => Some("expo-file-system.writeAsStringAsync"),
        ("expo-file-system", "readAsStringAsync") => Some("expo-file-system.readAsStringAsync"),
        ("react-native-fs", "writeFile" | "appendFile") => Some("react-native-fs.writeFile"),
        ("react-native-fs", "readFile") => Some("react-native-fs.readFile"),
        ("react-native-device-info", "getUniqueId") => Some("react-native-device-info.getUniqueId"),
        ("react-native-device-info", "getDeviceId") => Some("react-native-device-info.getDeviceId"),
        ("NativeModules", m) => match m {
            "Clipboard" | "RNCClipboard" | "NativeClipboard" => Some("Clipboard"),
            "IntentAndroid" | "LinkingManager" | "NativeLinkingManager" => Some("Linking"),
            "AsyncSQLiteDBStorage" | "AsyncLocalStorage" | "RNCAsyncStorage" => {
                Some("AsyncStorage")
            }
            "ShareModule" => Some("Share"),
            "RNCWebView" | "RNCWebViewModule" => Some("WebView"),
            "RNFSManager" => Some("react-native-fs"),
            "RNDeviceInfo" => Some("react-native-device-info"),
            _ => None,
        },
        ("TurboModule", m) => match m {
            "getString" => Some("Clipboard.getString"),
            "setString" => Some("Clipboard.setString"),
            "getInitialURL" => Some("Linking.getInitialURL"),
            "openURL" => Some("Linking.openURL"),
            "sendIntent" => Some("Linking.sendIntent"),
            "getCurrentPosition" => Some("Geolocation.getCurrentPosition"),
            "watchPosition" | "startObserving" => Some("Geolocation.watchPosition"),
            "getItem" => Some("AsyncStorage.getItem"),
            "setItem" | "multiSet" => Some("AsyncStorage.setItem"),
            "multiGet" => Some("AsyncStorage.multiGet"),
            "share" => Some("Share.share"),
            "injectJavaScript" => Some("WebView.injectJavaScript"),
            "postMessage" => Some("WebView.postMessage"),
            "getUniqueId" => Some("react-native-device-info.getUniqueId"),
            "getDeviceId" => Some("react-native-device-info.getDeviceId"),
            "writeFile" => Some("react-native-fs.writeFile"),
            _ => None,
        },
        _ => None,
    }
}

/// Map a two-step React Native / JSI factory call (`TurboModuleRegistry.getEnforcing`,
/// `__turboModuleProxy`, `MMKV.createMMKV`, `axios.create`) onto its returned receiver type.
#[must_use]
pub fn rn_factory_return_type(callee_cand: &str) -> Option<&'static str> {
    match callee_cand {
        "TurboModuleRegistry.get"
        | "TurboModuleRegistry.getEnforcing"
        | "__turboModuleProxy"
        | "global.__turboModuleProxy"
        | "globalThis.__turboModuleProxy" => Some("TurboModule"),
        "MMKV.createMMKV" | "react-native-mmkv.createMMKV" | "createMMKV" => Some("MMKV"),
        "axios.create" => Some("axios"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_sdk_policy_preserves_bundled_rn_paths() {
        assert!(!is_rn_external_sdk(
            "Lnode_modules/react-native/Libraries/Linking/Linking.js;"
        ));
        assert!(!is_rn_external_sdk("react-native"));
        assert!(!is_rn_external_sdk("src/screens/HomeScreen.tsx"));
        assert!(is_rn_external_sdk("native://TurboModule/Clipboard"));
        assert!(is_rn_external_sdk("turbomodule://NativeClipboard"));
        assert!(is_rn_external_sdk("rn-native://IntentAndroid"));
    }

    #[test]
    fn package_path_and_pnpm_extraction() {
        let pnpm = "node_modules/.pnpm/@react-native-async-storage+async-storage@1.23.1/node_modules/@react-native-async-storage/async-storage/lib/module/index.js";
        assert!(is_rn_package_path(pnpm));
        assert!(is_rn_package_path(
            ".yarn/cache/react-native-webview-npm-13.0.zip/node_modules/react-native-webview/index.js"
        ));
        assert!(!is_rn_package_path("src/App.tsx"));

        let sub = extract_rn_package_subpath(pnpm);
        assert_eq!(
            sub,
            Some("@react-native-async-storage/async-storage/lib/module/index.js")
        );
        assert_eq!(
            sub.and_then(collapse_rn_package_subpath).as_deref(),
            Some("@react-native-async-storage/async-storage/index.js")
        );

        let unscoped = "apps/mobile/node_modules/react-native-webview/lib/commonjs/WebView.js";
        let sub2 = extract_rn_package_subpath(unscoped);
        assert_eq!(sub2, Some("react-native-webview/lib/commonjs/WebView.js"));
        assert_eq!(
            sub2.and_then(collapse_rn_package_subpath).as_deref(),
            Some("react-native-webview/WebView.js")
        );
    }

    #[test]
    fn bundled_rn_paths_and_turbomodule_aliases() {
        assert_eq!(
            normalize_rn_specifier("node_modules/react-native/Libraries/Linking/Linking.js")
                .as_deref(),
            Some("Linking")
        );
        assert_eq!(
            normalize_rn_specifier(
                "node_modules/.pnpm/react-native-webview@13.6.0/node_modules/react-native-webview/lib/module/WebView.ios.js"
            )
            .as_deref(),
            Some("react-native-webview")
        );
        assert_eq!(
            rn_factory_return_type("TurboModuleRegistry.getEnforcing"),
            Some("TurboModule")
        );
        assert_eq!(
            rn_canonical_import_alias("TurboModule", "getString"),
            Some("Clipboard.getString")
        );
        assert_eq!(
            rn_canonical_import_alias("NativeModules", "IntentAndroid"),
            Some("Linking")
        );
    }
}
