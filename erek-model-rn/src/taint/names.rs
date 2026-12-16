//! React Native, Metro, `TurboModuleRegistry`, `NativeModules`, and Expo
//! specifier/callee canonicalization rules ([`RnNameRules`]).
//!
//! Supplies cold-path [`PlatformNameRules`] hooks for [`super::RnPlatformModel`]:
//! - Specifier, import-binding, and two-step factory return-type canonicalization
//!   delegated to [`crate::specifier`];
//! - Cross-VM bridge singleton preservation mapping
//!   `__erek_bridge_mod_<Mod>` ([`BRIDGE_MODULE_GLOBAL_PREFIX`]) globals rewritten
//!   by [`erek_analysis::bridge::link_bridge_modules`] back onto
//!   `NativeModules.<Mod>` so `RN008` sink rules fire across hybrid bundles;
//! - Wildcard field-depth seeding (`depth = 2`) on
//!   [`RnSymbols::INITIAL_PROPS_GLOBAL`], [`RnSymbols::DEEP_LINK_GLOBAL`], and
//!   [`RnSymbols::BRIDGE_PAYLOAD_GLOBAL`] (covering nested `props.route.params.*`
//!   and `ev.nativeEvent.data` accesses);
//! - `BatchedBridge.registerCallableModule` [`JsBridgeRegistrationSpec`] exposure,
//!   `Promise`-returning async SDK classification, and non-escaping `Systrace` /
//!   `LogBox` telemetry filtering.

use std::borrow::Cow;

use erek_analysis::bridge::BRIDGE_MODULE_GLOBAL_PREFIX;
use erek_taint::platform::{JsBridgeRegistrationSpec, PlatformNameRules};

use crate::lifecycle::RnSymbols;
pub use crate::specifier::{
    normalize_rn_specifier, rn_canonical_import_alias, rn_factory_return_type,
};

const RN_JSBRIDGE_REGISTRARS: &[JsBridgeRegistrationSpec] = &[JsBridgeRegistrationSpec {
    leaf_name: "registerCallableModule",
    canonical_callee: "BatchedBridge.registerCallableModule",
    proxy_obj_arg: 1,
    method_list_arg: None,
}];

/// Cold-path React Native / Metro / Expo [`PlatformNameRules`] implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct RnNameRules;

impl PlatformNameRules for RnNameRules {
    fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        match normalize_rn_specifier(raw) {
            Some(s) => Cow::Owned(s),
            None => Cow::Borrowed(raw),
        }
    }

    fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
        rn_canonical_import_alias(norm_spec, binding)
    }

    fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
        rn_factory_return_type(callee_cand)
    }

    fn global_alias(&self, global_name: &str) -> Option<&'static str> {
        match global_name {
            "__turboModuleProxy" => Some("__turboModuleProxy"),
            "RN$Bridgeless" => Some("TurboModuleRegistry"),
            _ => None,
        }
    }

    fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
        if let Some(mod_name) = global_name.strip_prefix(BRIDGE_MODULE_GLOBAL_PREFIX)
            && !mod_name.is_empty()
        {
            return Some(Cow::Owned(format!("NativeModules.{mod_name}")));
        }
        self.global_alias(global_name).map(Cow::Borrowed)
    }

    fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
        match prop_leaf {
            "webview" | "webView" | "webViewRef" => Some("WebView"),
            _ => None,
        }
    }

    fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
        matches!(
            cand,
            "TurboModule"
                | "MMKV"
                | "WebView"
                | "NativeEventEmitter"
                | "DeviceEventEmitter"
                | "AsyncStorage"
                | "Clipboard"
                | "Linking"
                | "Geolocation"
                | "navigator.geolocation"
                | "XMLHttpRequest"
                | "WebSocket"
                | "axios"
        ) || cand.starts_with("NativeModules.")
            || cand.starts_with("TurboModule.")
    }

    fn may_alias_class_prop_leaf(&self, leaf: &str) -> bool {
        matches!(
            leaf,
            "default"
                | "geolocation"
                | "RNCClipboard"
                | "NativeClipboard"
                | "IntentAndroid"
                | "LinkingManager"
                | "NativeLinkingManager"
                | "AsyncSQLiteDBStorage"
                | "AsyncLocalStorage"
                | "RNCAsyncStorage"
                | "ShareModule"
                | "RNCWebView"
                | "RNCWebViewModule"
                | "RNFSManager"
                | "RNDeviceInfo"
        )
    }

    fn returns_async_promise_unless_callback(&self, cand: &str) -> bool {
        matches!(
            cand,
            "Linking.getInitialURL"
                | "Linking.openURL"
                | "Linking.canOpenURL"
                | "Linking.sendIntent"
                | "expo-linking.getInitialURL"
                | "expo-linking.parseInitialURLAsync"
                | "Clipboard.getString"
                | "@react-native-clipboard/clipboard.getString"
                | "AsyncStorage.getItem"
                | "AsyncStorage.setItem"
                | "AsyncStorage.multiGet"
                | "@react-native-async-storage/async-storage.getItem"
                | "@react-native-async-storage/async-storage.setItem"
                | "expo-secure-store.getItemAsync"
                | "expo-secure-store.setItemAsync"
                | "expo-file-system.readAsStringAsync"
                | "expo-file-system.writeAsStringAsync"
                | "react-native-fs.readFile"
                | "react-native-fs.writeFile"
                | "react-native-device-info.getUniqueId"
                | "react-native-device-info.getDeviceId"
                | "Share.share"
                | "PermissionsAndroid.request"
                | "PermissionsAndroid.check"
                | "fetch"
                | "axios"
                | "axios.request"
                | "axios.get"
                | "axios.post"
                | "axios.put"
                | "axios.delete"
        )
    }

    fn is_non_escaping_call(&self, cand: &str, _arg_count: usize, _arg0_non_heap: bool) -> bool {
        cand.starts_with("Systrace.")
            || cand.starts_with("LogBox.")
            || matches!(cand, "Systrace" | "LogBox")
    }

    fn is_non_storing_ui_callee(&self, name: &str) -> bool {
        matches!(
            name,
            "AppRegistry.registerComponent"
                | "AppRegistry.registerRunnable"
                | "Systrace.beginEvent"
                | "Systrace.endEvent"
                | "LogBox.ignoreLogs"
                | "LogBox.ignoreAllLogs"
        )
    }

    fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
        RN_JSBRIDGE_REGISTRARS
    }

    fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
        if matches!(
            global_name,
            RnSymbols::INITIAL_PROPS_GLOBAL
                | RnSymbols::DEEP_LINK_GLOBAL
                | RnSymbols::BRIDGE_PAYLOAD_GLOBAL
        ) {
            2
        } else {
            0
        }
    }

    fn is_unshadowable_sdk_global(&self, global_name: &str) -> bool {
        matches!(global_name, "DeviceEventEmitter" | "MMKV")
    }

    fn is_channel_has_method_name(&self, method_name: &str) -> bool {
        matches!(method_name, "contains" | "has" | "listenerCount")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_module_global_prefix_maps_to_native_modules_alias() {
        let rules = RnNameRules;
        assert_eq!(
            rules
                .global_alias_cow("__erek_bridge_mod_LinkingManager")
                .as_deref(),
            Some("NativeModules.LinkingManager")
        );
        assert_eq!(rules.global_alias_cow("__erek_bridge_mod_"), None);
        assert_eq!(
            rules.global_alias_cow("RN$Bridgeless").as_deref(),
            Some("TurboModuleRegistry")
        );
        assert_eq!(
            rules.global_alias_cow("__turboModuleProxy").as_deref(),
            Some("__turboModuleProxy")
        );
    }
}
