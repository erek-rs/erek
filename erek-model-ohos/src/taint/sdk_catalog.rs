//! Process-shared zero-allocation OpenHarmony SDK & ArkUI [`Summary`] catalog (`#130`).
//!
//! Materializes [`SDK_SUMMARY_SPECS`] and [`ARKUI_EVENT_CALLBACKS`] once in a
//! [`OnceLock`] so [`super::OhosPlatformModel::lookup_framework_summary`] serves
//! all framework summaries in `O(1)` without per-[`erek_taint::TaintConfig`] cloning.

use std::collections::HashMap;
use std::sync::OnceLock;

use erek_analysis::dataflow::heap::{DEFAULT_MAX_FIELD_CHAIN, FieldChain, FieldKey};
use erek_taint::summary::{Endpoint, Summary};

use super::names::canonicalize_kit_callee;
use crate::generated::sdk_tables::{
    ARKUI_EVENT_CALLBACKS, SDK_CALLBACK_LEAVES, SDK_SUMMARY_SPECS, SdkEndpointSpec, SdkSummarySpec,
};

pub(super) struct OhosSummaryCatalog {
    by_name: HashMap<&'static str, Vec<(Option<usize>, Summary)>>,
    ordered_keys: Box<[(&'static str, Option<usize>)]>,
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
        let total = SDK_SUMMARY_SPECS.len() + ARKUI_EVENT_CALLBACKS.len();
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

        for vec in by_name.values_mut() {
            if vec.len() > 1 {
                vec.sort_by_key(|(arity, _)| (arity.is_none(), arity.unwrap_or(0)));
            }
        }

        Self {
            by_name,
            ordered_keys: ordered_keys.into_boxed_slice(),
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
        false
    }

    pub(super) fn all_summaries(&self) -> Vec<(&'static str, Option<usize>, Summary)> {
        let mut out = Vec::with_capacity(self.ordered_keys.len());
        for &(name, arity) in &self.ordered_keys {
            if let Some(entries) = self.by_name.get(name)
                && let Some((_, sum)) = entries.iter().find(|(a, _)| *a == arity)
            {
                out.push((name, arity, sum.clone()));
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
