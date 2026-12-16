//! Curated React Native, Metro, `TurboModuleRegistry` / `NativeModules`,
//! `WebView`, and Expo taint rule pack ([`rn_preset`]) and `RN001`–`RN008` rule
//! catalog ([`RN_RULES`]).
//!
//! Combines [`RnSymbols`] synthetic lifecycle globals (`GlobalLoad`), React Native
//! & Expo `Promise`/sync return sources (`CallReturn`), positional callback
//! parameter sources (`SourceSpec::CallbackParam` for `Geolocation` and `Linking`
//! listeners), network/XSS/intent/storage/bridge sinks ([`rn_sinks`]), and
//! declarative [`SummaryRule`]s ([`rn_summaries`]).

use std::sync::{Arc, OnceLock};

use erek_taint::driver::{SinkSpec, SourceSpec, TaintConfig};
use erek_taint::platform::TaintPlatformModel;
use erek_taint::summary::{Endpoint, Summary, SummaryRule};

use super::RnPlatformModel;
use crate::lifecycle::RnSymbols;

/// Semantic version of the built-in React Native taint rule pack.
pub const RN_PRESET_VERSION: &str = "1.0.0";

/// Metadata descriptor for a canonical React Native security or privacy taint rule (`RN001`–`RN008`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RnRuleSpec {
    /// Stable rule identifier (`"RN001"`..=`"RN008"`).
    pub id: &'static str,
    /// Concise human-readable rule name.
    pub name: &'static str,
    /// Description of the modeled source-to-sink security or privacy flow.
    pub summary: &'static str,
}

/// Canonical React Native security & privacy taint rule catalog (`RN001`–`RN008`).
pub const RN_RULES: &[RnRuleSpec; 8] = &[
    RnRuleSpec {
        id: "RN001",
        name: "Deep-Link / Initial-URL to Sink",
        summary: "Inbound deep-link URLs or route parameters (`Linking.getInitialURL`, `Linking.addEventListener`, `expo-linking`, `__rn_deep_link__`) flow to network, navigation, or execution sinks.",
    },
    RnRuleSpec {
        id: "RN002",
        name: "WebView onMessage Bridge to Code/Sink",
        summary: "Untrusted `WebView` `onMessage` payloads (`ev.nativeEvent.data` / `__rn_bridge_payload__`) flow to `eval`, `Function`, navigation, or sensitive sinks.",
    },
    RnRuleSpec {
        id: "RN003",
        name: "Clipboard Read Exfiltration",
        summary: "Clipboard contents (`Clipboard.getString`, `@react-native-clipboard/clipboard.getString`) flow to network, deep-link, or sharing sinks.",
    },
    RnRuleSpec {
        id: "RN004",
        name: "AsyncStorage / MMKV / SecureStore Secret Leak",
        summary: "Persistent storage values (`AsyncStorage.getItem`, `MMKV.getString`, `expo-secure-store.getItemAsync`) flow to external network, file, or share sinks.",
    },
    RnRuleSpec {
        id: "RN005",
        name: "Geolocation Callback Exfiltration",
        summary: "Positional location callbacks (`Geolocation.getCurrentPosition`, `Geolocation.watchPosition`, `navigator.geolocation`) flow to network or external sinks.",
    },
    RnRuleSpec {
        id: "RN006",
        name: "Device Identifier Tracking Exfiltration",
        summary: "Hardware/device identifiers (`react-native-device-info.getUniqueId`, `getDeviceId`) flow to network or third-party sinks.",
    },
    RnRuleSpec {
        id: "RN007",
        name: "WebView injectJavaScript / postMessage XSS",
        summary: "Untrusted input or cross-channel data flows into `WebView.injectJavaScript`, `WebView.postMessage`, or `RNCWebView.injectJavaScript`.",
    },
    RnRuleSpec {
        id: "RN008",
        name: "NativeModules / TurboModule Bridge Injection",
        summary: "Untrusted input flows into sensitive `NativeModules.*` / `TurboModuleRegistry` native bridge invocations (`IntentAndroid.openURL`, `sendIntent`, file writes).",
    },
];

/// Return a shared [`Arc<dyn TaintPlatformModel>`] instance for [`RnPlatformModel`].
#[must_use]
pub fn rn_platform_model() -> Arc<dyn TaintPlatformModel> {
    static MODEL: OnceLock<Arc<dyn TaintPlatformModel>> = OnceLock::new();
    Arc::clone(MODEL.get_or_init(|| Arc::new(RnPlatformModel::new())))
}

/// Attach [`RnPlatformModel`] onto `config.platform_model` without adding
/// default sources, sinks, or `extra_summaries`.
pub fn attach_rn_model(config: &mut TaintConfig) {
    config.platform_model = Some(rn_platform_model());
}

/// Build a [`TaintConfig`] preloaded with [`RnPlatformModel`] and the React Native
/// source, sink, and framework summary rule pack.
#[must_use]
pub fn rn_preset() -> TaintConfig {
    let mut cfg = TaintConfig::default();
    apply_rn_preset(&mut cfg);
    cfg
}

/// Merge [`RnPlatformModel`] and the React Native rule pack into an existing
/// [`TaintConfig`] (idempotent with respect to duplicate source/sink/summary entries).
pub fn apply_rn_preset(config: &mut TaintConfig) {
    config.lifecycle_harness = true;
    attach_rn_model(config);
    for src in rn_sources() {
        if !config.sources.contains(&src) {
            config.sources.push(src);
        }
    }
    for snk in rn_sinks() {
        if !config.sinks.contains(&snk) {
            config.sinks.push(snk);
        }
    }
    for rule in rn_summaries() {
        if !config
            .extra_summaries
            .iter()
            .any(|existing| existing.name == rule.name && existing.arity == rule.arity)
        {
            config.extra_summaries.push(rule);
        }
    }
}

/// React Native & Expo untrusted-input and privacy-sensitive taint sources.
#[must_use]
pub fn rn_sources() -> Vec<SourceSpec> {
    let global_sources = [
        RnSymbols::INITIAL_PROPS_GLOBAL,
        RnSymbols::DEEP_LINK_GLOBAL,
        RnSymbols::BRIDGE_PAYLOAD_GLOBAL,
    ];
    let call_sources = [
        // Deep links & inbound URLs
        "Linking.getInitialURL",
        "expo-linking.getInitialURL",
        "expo-linking.parseInitialURLAsync",
        // Clipboard
        "Clipboard.getString",
        "@react-native-clipboard/clipboard.getString",
        // Persistent storage reads
        "AsyncStorage.getItem",
        "AsyncStorage.multiGet",
        "@react-native-async-storage/async-storage.getItem",
        "MMKV.getString",
        "expo-secure-store.getItemAsync",
        // Device identifiers
        "react-native-device-info.getUniqueId",
        "react-native-device-info.getDeviceId",
    ];
    let callback_sources: [(&str, usize); 8] = [
        // Geolocation positional success callbacks (`args[0]` = `successCb(position)`)
        ("Geolocation.getCurrentPosition", 0),
        ("Geolocation.watchPosition", 0),
        ("@react-native-community/geolocation.getCurrentPosition", 0),
        ("@react-native-community/geolocation.watchPosition", 0),
        ("navigator.geolocation.getCurrentPosition", 0),
        ("navigator.geolocation.watchPosition", 0),
        // Deep-link event listeners (`args[1]` = `handler(event)`)
        ("Linking.addEventListener", 1),
        ("expo-linking.addEventListener", 1),
    ];

    let mut out =
        Vec::with_capacity(global_sources.len() + call_sources.len() + callback_sources.len());
    for g in global_sources {
        out.push(SourceSpec::GlobalLoad { name: g.to_owned() });
    }
    for c in call_sources {
        out.push(SourceSpec::CallReturn { name: c.to_owned() });
    }
    for (name, callback_arg) in callback_sources {
        out.push(SourceSpec::CallbackParam {
            name: name.to_owned(),
            callback_arg,
            tainted_params: vec![0],
        });
    }
    out
}

/// React Native & Expo network, code-execution, WebView, intent, storage, and
/// native-bridge taint sinks.
#[must_use]
pub fn rn_sinks() -> Vec<SinkSpec> {
    let call_sinks = [
        // Network exfiltration
        "fetch",
        "XMLHttpRequest.open",
        "XMLHttpRequest.send",
        "WebSocket.send",
        "axios",
        "axios.request",
        "axios.get",
        "axios.post",
        "axios.put",
        "axios.delete",
        // Code execution, XSS & deep-link / intent injection
        "eval",
        "Function",
        "WebView.injectJavaScript",
        "WebView.postMessage",
        "Linking.openURL",
        "Linking.sendIntent",
        // File, storage & native bridge writes
        "AsyncStorage.setItem",
        "@react-native-async-storage/async-storage.setItem",
        "MMKV.set",
        "react-native-fs.writeFile",
        "expo-file-system.writeAsStringAsync",
        "Share.share",
        "NativeModules.IntentAndroid.openURL",
        "NativeModules.IntentAndroid.sendIntent",
        "NativeModules.LinkingManager.openURL",
        "NativeModules.RNCWebView.injectJavaScript",
        "NativeModules.RNCWebViewModule.injectJavaScript",
    ];
    call_sinks
        .into_iter()
        .map(|name| SinkSpec::Call {
            name: name.to_owned(),
        })
        .collect()
}

/// React Native framework callback-spawning and URI/JSON propagation [`SummaryRule`]s
/// keyed by canonical callable name and [`erek_taint::summary::ArityMatch`].
#[must_use]
pub fn rn_summaries() -> Vec<SummaryRule> {
    use Endpoint::{Param, Return};
    vec![
        SummaryRule::any(
            "AppRegistry.registerComponent",
            Summary::new("React Native AppRegistry root component provider").spawn_callback(1),
        ),
        SummaryRule::any(
            "AppRegistry.registerRunnable",
            Summary::new("React Native AppRegistry runnable registration").spawn_callback(1),
        ),
        SummaryRule::any(
            "DeviceEventEmitter.addListener",
            Summary::new("React Native DeviceEventEmitter subscription")
                .spawn_callback(1)
                .exclusive(),
        ),
        SummaryRule::any(
            "NativeEventEmitter.addListener",
            Summary::new("React Native NativeEventEmitter subscription")
                .spawn_callback(1)
                .exclusive(),
        ),
        SummaryRule::any(
            "Linking.addEventListener",
            Summary::new("React Native Linking URL event listener")
                .spawn_callback(1)
                .exclusive(),
        ),
        SummaryRule::any(
            "expo-linking.addEventListener",
            Summary::new("Expo Linking URL event listener")
                .spawn_callback(1)
                .exclusive(),
        ),
        SummaryRule::any(
            "Geolocation.getCurrentPosition",
            Summary::new("React Native Geolocation.getCurrentPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "Geolocation.watchPosition",
            Summary::new("React Native Geolocation.watchPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "@react-native-community/geolocation.getCurrentPosition",
            Summary::new("RN Community Geolocation.getCurrentPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "@react-native-community/geolocation.watchPosition",
            Summary::new("RN Community Geolocation.watchPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "navigator.geolocation.getCurrentPosition",
            Summary::new("W3C/RN navigator.geolocation.getCurrentPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "navigator.geolocation.watchPosition",
            Summary::new("W3C/RN navigator.geolocation.watchPosition callback")
                .spawn_callback(0)
                .exclusive(),
        ),
        SummaryRule::any(
            "AppState.addEventListener",
            Summary::new("React Native AppState event listener")
                .spawn_callback(1)
                .exclusive(),
        ),
        SummaryRule::any(
            "WebView",
            Summary::new("React Native WebView props callback")
                .spawn_callback(u16::MAX)
                .gap_prop_callback(0, "onMessage"),
        ),
        SummaryRule::any(
            "React.createElement",
            Summary::new("React.createElement component & WebView prop callback")
                .spawn_callback(0)
                .gap_prop_callback(1, "onMessage"),
        ),
        SummaryRule::any(
            "jsx",
            Summary::new("React JSX runtime element & WebView prop callback")
                .spawn_callback(0)
                .gap_prop_callback(1, "onMessage"),
        ),
        SummaryRule::any(
            "jsxs",
            Summary::new("React JSX runtime static children element & WebView prop callback")
                .spawn_callback(0)
                .gap_prop_callback(1, "onMessage"),
        ),
        SummaryRule::any(
            "jsxDEV",
            Summary::new("React JSX dev runtime element & WebView prop callback")
                .spawn_callback(0)
                .gap_prop_callback(1, "onMessage"),
        ),
        SummaryRule::exact(
            "encodeURIComponent",
            1,
            Summary::new("URI component encoding preserves taint").flow(Param(0), Return),
        ),
        SummaryRule::exact(
            "decodeURIComponent",
            1,
            Summary::new("URI component decoding preserves taint").flow(Param(0), Return),
        ),
        SummaryRule::exact(
            "encodeURI",
            1,
            Summary::new("URI encoding preserves taint").flow(Param(0), Return),
        ),
        SummaryRule::exact(
            "decodeURI",
            1,
            Summary::new("URI decoding preserves taint").flow(Param(0), Return),
        ),
        SummaryRule::exact(
            "JSON.parse",
            1,
            Summary::new("JSON.parse string taint -> parsed object graph")
                .flow(Param(0), Return)
                .exclusive(),
        ),
        SummaryRule::any(
            "JSON.stringify",
            Summary::new("JSON.stringify value taint -> JSON string")
                .flow(Param(0), Return)
                .exclusive()
                .with_returns_primitive()
                .with_json_stringify_like(),
        ),
        SummaryRule::any(
            "Systrace.beginEvent",
            Summary::new("React Native Systrace telemetry; void").exclusive(),
        ),
        SummaryRule::any(
            "Systrace.endEvent",
            Summary::new("React Native Systrace telemetry; void").exclusive(),
        ),
        SummaryRule::any(
            "LogBox.ignoreLogs",
            Summary::new("React Native LogBox configuration; void").exclusive(),
        ),
        SummaryRule::any(
            "LogBox.ignoreAllLogs",
            Summary::new("React Native LogBox configuration; void").exclusive(),
        ),
    ]
}
