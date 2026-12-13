//! Consolidated integration test suite for `erek-model-ohos`.

#[cfg(feature = "analysis")]
pub mod common;

mod arkguard_obfuscation;
#[cfg(feature = "analysis")]
mod bridge_ohos;
#[cfg(feature = "decompile")]
mod golden_split_arkui;
#[cfg(feature = "analysis")]
mod lifecycle_ohos;
#[cfg(feature = "analysis")]
mod module_link_ohos;
#[cfg(feature = "analysis")]
mod pta_ohos_and_arkui;
#[cfg(feature = "taint")]
mod sdk_catalog;
#[cfg(feature = "taint")]
mod static_arkts_ohos;
#[cfg(feature = "taint")]
mod taint_ohos_e2e;
#[cfg(feature = "taint")]
mod taint_preset_and_names;
#[cfg(feature = "taint")]
mod taint_reactive;

#[test]
fn ohmurl_core_api_compiles_under_all_feature_profiles() {
    use erek_model_ohos::{OhmUrl, OhmUrlKind};

    let parsed = OhmUrl::parse_descriptor("L@bundle:com.demo.app/entry/ets/pages/Index;")
        .expect("parse @bundle descriptor");
    assert_eq!(parsed.kind, OhmUrlKind::Bundle);
    assert_eq!(parsed.bundle_name, "com.demo.app");
    assert_eq!(parsed.module_name, "entry");
    assert!(parsed.is_internal_bundle_url());
    assert!(OhmUrl::is_sdk_specifier("@ohos.file.fs"));
}
