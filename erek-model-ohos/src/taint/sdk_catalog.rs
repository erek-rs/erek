//! Process-shared zero-allocation OpenHarmony SDK & ArkUI [`Summary`] catalog (`#130`).
//!
//! Materializes [`SDK_SUMMARY_SPECS`] and [`ARKUI_EVENT_CALLBACKS`] once in a
//! [`OnceLock`] so [`super::OhosPlatformModel::lookup_framework_summary`] serves
//! all framework summaries in `O(1)` without per-[`erek_taint::TaintConfig`] cloning.

use std::collections::HashMap;
use std::sync::OnceLock;

use erek_analysis::dataflow::heap::{DEFAULT_MAX_FIELD_CHAIN, FieldChain, FieldKey};
use erek_taint::summary::{ArityMatch, Endpoint, Summary, SummaryRule};

use super::names::canonicalize_kit_callee;
use crate::generated::sdk_tables::{
    ARKUI_EVENT_CALLBACKS, SDK_CALLBACK_LEAVES, SDK_SUMMARY_SPECS, SdkEndpointSpec, SdkSummarySpec,
};

pub(super) struct OhosSummaryCatalog {
    by_name: HashMap<&'static str, Vec<(Option<usize>, Summary)>>,
    ordered_keys: Box<[(&'static str, Option<usize>)]>,
    interop_transfer_fallback: Summary,
}

#[derive(Clone, Copy)]
enum InteropSummaryKind {
    Param0ToReturn,
    Param0ToReturnPrimitive,
    BaseToReturn,
    BaseToReturnPrimitive,
    Param1ToBase,
    Param2ToParam0,
    BaseAndAnyParam0ToReturn,
    BaseAndAnyParam1ToReturn,
    AnyParam0ToReturn,
}

fn materialize_interop_summary(kind: InteropSummaryKind) -> Summary {
    match kind {
        InteropSummaryKind::Param0ToReturn => {
            Summary::new("ArkTS 1.2 interop value wrapper/transfer")
                .flow(Endpoint::Param(0), Endpoint::Return)
        }
        InteropSummaryKind::Param0ToReturnPrimitive => {
            Summary::new("ArkTS 1.2 interop primitive read")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .with_returns_primitive()
        }
        InteropSummaryKind::BaseToReturn => {
            Summary::new("ArkTS 1.2 ESValue projection/read").flow(Endpoint::Base, Endpoint::Return)
        }
        InteropSummaryKind::BaseToReturnPrimitive => {
            Summary::new("ArkTS 1.2 ESValue primitive coercion")
                .flow(Endpoint::Base, Endpoint::Return)
                .with_returns_primitive()
        }
        InteropSummaryKind::Param1ToBase => {
            Summary::new("ArkTS 1.2 ESValue property/element write")
                .flow(Endpoint::Param(1), Endpoint::Base)
        }
        InteropSummaryKind::Param2ToParam0 => {
            Summary::new("ArkTS 1.2 JSRuntime property/element write")
                .flow(Endpoint::Param(2), Endpoint::Param(0))
        }
        InteropSummaryKind::BaseAndAnyParam0ToReturn => {
            Summary::new("ArkTS 1.2 interop dynamic invocation fallback")
                .flow(Endpoint::Base, Endpoint::Return)
                .flow(Endpoint::AnyParamFrom(0), Endpoint::Return)
        }
        InteropSummaryKind::BaseAndAnyParam1ToReturn => {
            Summary::new("ArkTS 1.2 ESValue.invokeMethod dynamic invocation fallback")
                .flow(Endpoint::Base, Endpoint::Return)
                .flow(Endpoint::AnyParamFrom(1), Endpoint::Return)
        }
        InteropSummaryKind::AnyParam0ToReturn => {
            Summary::new("ArkTS 1.2 JSRuntime dynamic invocation fallback")
                .flow(Endpoint::AnyParamFrom(0), Endpoint::Return)
        }
    }
}

macro_rules! esvalue_entries {
    ($kind:expr, [$($m:literal),+ $(,)?]) => {
        &[
            $(
                (concat!("std.interop.ESValue.", $m), $kind),
                (concat!("std.interop.js.ESValue.", $m), $kind),
                (concat!("std.interop.esvalue.ESValue.", $m), $kind),
                (concat!("ESValue.", $m), $kind),
            )+
        ]
    };
}

macro_rules! interop_js_entries {
    ($cls:literal, $kind:expr, [$($m:literal),+ $(,)?]) => {
        &[
            $(
                (concat!("std.interop.js.", $cls, ".", $m), $kind),
                (concat!("std.interop.", $cls, ".", $m), $kind),
                (concat!($cls, ".", $m), $kind),
            )+
        ]
    };
}

const INTEROP_SUMMARY_GROUPS: &[&[(&str, InteropSummaryKind)]] = &[
    esvalue_entries!(
        InteropSummaryKind::Param0ToReturn,
        [
            "wrap",
            "wrapBoolean",
            "wrapString",
            "wrapNumber",
            "wrapBigInt",
            "wrapByte",
            "wrapShort",
            "wrapInt",
            "wrapLong",
            "wrapLongLossy",
            "wrapFloat",
            "wrapDouble",
            "from",
        ]
    ),
    esvalue_entries!(
        InteropSummaryKind::BaseToReturn,
        [
            "unwrap",
            "toStaticObject",
            "toPromise",
            "getProperty",
            "getPropertySafe",
            "getIndex",
        ]
    ),
    esvalue_entries!(
        InteropSummaryKind::BaseToReturnPrimitive,
        ["toString", "toNumber", "toBoolean", "toBigInt"]
    ),
    esvalue_entries!(
        InteropSummaryKind::Param1ToBase,
        ["setProperty", "setIndex"]
    ),
    esvalue_entries!(
        InteropSummaryKind::BaseAndAnyParam0ToReturn,
        ["invoke", "invokeWithRecv", "instantiate"]
    ),
    esvalue_entries!(
        InteropSummaryKind::BaseAndAnyParam1ToReturn,
        ["invokeMethod"]
    ),
    interop_js_entries!(
        "JSRuntime",
        InteropSummaryKind::Param0ToReturn,
        [
            "newJSValueBoolean",
            "newJSValueByte",
            "newJSValueChar",
            "newJSValueShort",
            "newJSValueInt",
            "newJSValueInt32",
            "newJSValueLong",
            "newJSValueFloat",
            "newJSValueDouble",
            "newJSValueBigInt",
            "newJSValueString",
            "newJSValueObject",
            "__createLambdaProxy",
            "getValueObject",
            "getProperty",
            "getPropertyJSValue",
            "getPropertyObject",
            "getElementJSValue",
            "getElementObject",
        ]
    ),
    interop_js_entries!(
        "JSRuntime",
        InteropSummaryKind::Param0ToReturnPrimitive,
        [
            "getValueBoolean",
            "getValueInt",
            "getValueInt32",
            "getValueDouble",
            "getValueString",
            "getPropertyBoolean",
            "getPropertyByte",
            "getPropertyChar",
            "getPropertyShort",
            "getPropertyInt",
            "getPropertyInt32",
            "getPropertyLong",
            "getPropertyFloat",
            "getPropertyDouble",
            "getPropertyString",
            "getElementBoolean",
            "getElementByte",
            "getElementChar",
            "getElementShort",
            "getElementInt",
            "getElementInt32",
            "getElementLong",
            "getElementFloat",
            "getElementDouble",
        ]
    ),
    interop_js_entries!(
        "JSRuntime",
        InteropSummaryKind::Param2ToParam0,
        [
            "setProperty",
            "setPropertyJSValue",
            "setPropertyBoolean",
            "setPropertyByte",
            "setPropertyChar",
            "setPropertyShort",
            "setPropertyInt",
            "setPropertyInt32",
            "setPropertyLong",
            "setPropertyFloat",
            "setPropertyDouble",
            "setPropertyString",
            "setPropertyObject",
            "setElementJSValue",
            "setElementBoolean",
            "setElementByte",
            "setElementChar",
            "setElementShort",
            "setElementInt",
            "setElementInt32",
            "setElementLong",
            "setElementFloat",
            "setElementDouble",
            "setElementObject",
        ]
    ),
    interop_js_entries!(
        "JSRuntime",
        InteropSummaryKind::AnyParam0ToReturn,
        ["invoke", "invokeDynamicFunction", "instantiate"]
    ),
    interop_js_entries!(
        "DynamicFunction",
        InteropSummaryKind::Param0ToReturn,
        ["fromJSFunction"]
    ),
    interop_js_entries!(
        "DynamicFunction",
        InteropSummaryKind::BaseAndAnyParam0ToReturn,
        [
            "invoke",
            "invokeDynamic",
            "unsafeCall",
            "invoke0",
            "invoke1",
            "invoke2",
            "invoke3",
            "invoke4",
            "invoke5",
            "invoke6",
            "invoke7",
            "invoke8",
            "invoke9",
            "invoke10",
            "invoke11",
            "invoke12",
            "invoke13",
            "invoke14",
            "invoke15",
            "invoke16",
            "invokeR0",
            "invokeR1",
            "invokeR2",
            "invokeR3",
            "invokeR4",
            "invokeR5",
            "invokeR6",
            "invokeR7",
            "invokeR8",
            "invokeR9",
            "invokeR10",
            "invokeR11",
            "invokeR12",
            "invokeR13",
            "invokeR14",
            "invokeR15",
            "invokeR16",
        ]
    ),
    interop_js_entries!(
        "InteropTransferHelper",
        InteropSummaryKind::Param0ToReturn,
        [
            "transferArrayBufferToDynamic",
            "transferArrayBufferToDynamicImpl",
            "transferArrayBufferToStatic",
            "transferArrayBufferToStaticImpl",
            "transferBigInt64ArrayToDynamic",
            "transferBigInt64ArrayToStatic",
            "transferBigUint64ArrayToDynamic",
            "transferBigUint64ArrayToStatic",
            "transferDataViewToDynamic",
            "transferDataViewToStatic",
            "transferFloat32ArrayToDynamic",
            "transferFloat32ArrayToStatic",
            "transferFloat64ArrayToDynamic",
            "transferFloat64ArrayToStatic",
            "transferInt8ArrayToDynamic",
            "transferInt8ArrayToStatic",
            "transferInt16ArrayToDynamic",
            "transferInt16ArrayToStatic",
            "transferInt32ArrayToDynamic",
            "transferInt32ArrayToStatic",
            "transferUint8ArrayToDynamic",
            "transferUint8ArrayToStatic",
            "transferUint8ClampedArrayToDynamic",
            "transferUint8ClampedArrayToStatic",
            "transferUint16ArrayToDynamic",
            "transferUint16ArrayToStatic",
            "transferUint32ArrayToDynamic",
            "transferUint32ArrayToStatic",
        ]
    ),
];

fn is_interop_transfer_wildcard(name: &str) -> bool {
    let tail = name
        .strip_prefix("std.interop.js.InteropTransferHelper.")
        .or_else(|| name.strip_prefix("std.interop.InteropTransferHelper."))
        .or_else(|| name.strip_prefix("InteropTransferHelper."));
    tail.is_some_and(|m| m.starts_with("transfer") && m.len() > "transfer".len())
}

fn any_index_chain() -> FieldChain {
    FieldChain::new().pushed(FieldKey::AnyIndex, DEFAULT_MAX_FIELD_CHAIN)
}

fn convert_endpoint(ep: SdkEndpointSpec) -> Endpoint {
    match ep {
        SdkEndpointSpec::Base => Endpoint::Base,
        SdkEndpointSpec::Return => Endpoint::Return,
        SdkEndpointSpec::Param(idx) => Endpoint::Param(idx),
        SdkEndpointSpec::AnyParamFrom(start) => Endpoint::AnyParamFrom(start),
        SdkEndpointSpec::FieldAnyIndex => Endpoint::Field(any_index_chain()),
        SdkEndpointSpec::ReturnFieldAnyIndex => Endpoint::ReturnField(any_index_chain()),
    }
}

fn is_first_class_repeat_builder_spec(name: &str) -> bool {
    let tail = name
        .strip_prefix("@ohos.arkui.StateManagement.")
        .unwrap_or(name);
    tail == "Repeat"
        || tail
            .strip_prefix("Repeat.")
            .is_some_and(crate::generated::arkui_tables::is_arkui_repeat_fluent_method)
}

fn materialize_spec(spec: &SdkSummarySpec) -> (Option<usize>, Summary) {
    let mut sum = Summary::new(spec.doc);
    if is_first_class_repeat_builder_spec(spec.name) {
        // `Repeat(arr, ...)` and its fluent builder steps (`.each`, `.template`, `.key`,
        // `.templateId`, `.virtualScroll`, `.totalCount`, `.onMove`, `.render`) are modeled
        // directly by `reactive::arkui_v2` + `taint::view` (`ForEachWrappedUpdate` /
        // `ForEachUpdateInfo` with `wrap_field: Some("item")` vs `None`); keep a clean
        // flow-free summary here so coarse `arr -> builder` alias flows and unwrapped
        // `FieldAnyIndex -> formal 0` gap enters do not escape or unwrap `RepeatItem<T>`.
        return (spec.arity.map(usize::from), sum);
    }
    for fl in spec.flows {
        let from = convert_endpoint(fl.from);
        let to = convert_endpoint(fl.to);
        sum = if fl.is_alias {
            sum.alias_flow(from, to)
        } else {
            sum.flow(from, to)
        };
    }
    for &cl in spec.clears {
        sum = sum.clear(convert_endpoint(cl));
    }
    if spec.exclusive {
        sum = sum.exclusive();
    }
    if spec.returns_primitive {
        sum = sum.with_returns_primitive();
    }
    if spec.json_stringify_like {
        sum = sum.with_json_stringify_like();
    }
    if let Some(cb_param) = spec.callback_param {
        sum = if spec.spawn_always {
            sum.spawn_callback(cb_param)
        } else {
            sum.callback(cb_param)
        };
        for ge in spec.gap_enters {
            sum = sum.gap_enter(convert_endpoint(ge.from), ge.formal);
        }
        if spec.gap_return_any_index {
            sum = sum.gap_return(any_index_chain());
        }
    } else if !spec.prop_callbacks.is_empty() {
        // Object-property-only callback specs (such as `PersistenceV2.globalConnect({ defaultCreator })`)
        // have `callback_param: None`; initialize `CallbackGap` with an out-of-range positional sentinel
        // (`u16::MAX`, `spawn_always: true`) so `gap_prop_callback` attaches and `scan_gap_edges` spawns them.
        sum = sum.spawn_callback(u16::MAX);
    }
    for &(obj_idx, prop_name) in spec.prop_callbacks {
        sum = sum.gap_prop_callback(obj_idx, prop_name);
    }
    (spec.arity.map(usize::from), sum)
}

impl OhosSummaryCatalog {
    fn build() -> Self {
        let interop_count: usize = INTEROP_SUMMARY_GROUPS.iter().map(|g| g.len()).sum();
        let total = SDK_SUMMARY_SPECS.len() + ARKUI_EVENT_CALLBACKS.len() + interop_count;
        let mut by_name: HashMap<&'static str, Vec<(Option<usize>, Summary)>> =
            HashMap::with_capacity(total);
        let mut ordered_keys: Vec<(&'static str, Option<usize>)> = Vec::with_capacity(total);

        for spec in SDK_SUMMARY_SPECS {
            let (arity, summary) = materialize_spec(spec);
            let vec = by_name.entry(spec.name).or_default();
            if let Some(slot) = vec.iter_mut().find(|(a, _)| *a == arity) {
                slot.1 = summary;
            } else {
                vec.push((arity, summary));
                ordered_keys.push((spec.name, arity));
            }
        }

        for &(ev_name, cb_idx) in ARKUI_EVENT_CALLBACKS {
            let summary =
                Summary::new("ArkUI component event callback").spawn_callback(u16::from(cb_idx));
            let vec = by_name.entry(ev_name).or_default();
            if !vec.iter().any(|(a, _)| a.is_none()) {
                vec.push((None, summary));
                ordered_keys.push((ev_name, None));
            }
        }

        for group in INTEROP_SUMMARY_GROUPS {
            for &(interop_name, kind) in *group {
                let summary = materialize_interop_summary(kind);
                let vec = by_name.entry(interop_name).or_default();
                if !vec.iter().any(|(a, _)| a.is_none()) {
                    vec.push((None, summary));
                    ordered_keys.push((interop_name, None));
                }
            }
        }

        for vec in by_name.values_mut() {
            if vec.len() > 1 {
                vec.sort_by_key(|(arity, _)| (arity.is_none(), arity.unwrap_or(0)));
            }
        }

        Self {
            by_name,
            ordered_keys: ordered_keys.into_boxed_slice(),
            interop_transfer_fallback: materialize_interop_summary(
                InteropSummaryKind::Param0ToReturn,
            ),
        }
    }

    #[inline]
    fn lookup_direct(&self, name: &str, argc: usize) -> Option<&Summary> {
        let entries = self.by_name.get(name)?;
        entries
            .iter()
            .find(|(a, _)| *a == Some(argc))
            .or_else(|| entries.iter().find(|(a, _)| a.is_none()))
            .map(|(_, s)| s)
    }

    pub(super) fn lookup(&self, name: &str, argc: usize) -> Option<&Summary> {
        if let Some(s) = self.lookup_direct(name, argc) {
            return Some(s);
        }
        if name.starts_with("@kit.") {
            let canon = canonicalize_kit_callee(name);
            if canon.as_ref() != name {
                return self.lookup_direct(canon.as_ref(), argc);
            }
        }
        if is_interop_transfer_wildcard(name) {
            return Some(&self.interop_transfer_fallback);
        }
        None
    }

    pub(super) fn has_any(&self, name: &str) -> bool {
        if self.by_name.contains_key(name) {
            return true;
        }
        if name.starts_with("@kit.") {
            let canon = canonicalize_kit_callee(name);
            if canon.as_ref() != name {
                return self.by_name.contains_key(canon.as_ref());
            }
        }
        is_interop_transfer_wildcard(name)
    }

    pub(super) fn all_summaries(&self) -> Vec<SummaryRule> {
        let mut out = Vec::with_capacity(self.ordered_keys.len());
        for &(name, arity) in &self.ordered_keys {
            if let Some(entries) = self.by_name.get(name)
                && let Some((_, sum)) = entries.iter().find(|(a, _)| *a == arity)
            {
                out.push(SummaryRule::new(
                    name,
                    ArityMatch::from_option(arity),
                    sum.clone(),
                ));
            }
        }
        out
    }
}

pub(super) fn catalog() -> &'static OhosSummaryCatalog {
    static CATALOG: OnceLock<OhosSummaryCatalog> = OnceLock::new();
    CATALOG.get_or_init(OhosSummaryCatalog::build)
}

pub(super) fn has_callback_leaf(leaf: &str) -> bool {
    if SDK_CALLBACK_LEAVES.binary_search(&leaf).is_ok() {
        return true;
    }
    if leaf.starts_with("@kit.") {
        let canon = canonicalize_kit_callee(leaf);
        if canon.as_ref() != leaf {
            return SDK_CALLBACK_LEAVES.binary_search(&canon.as_ref()).is_ok();
        }
    }
    false
}
