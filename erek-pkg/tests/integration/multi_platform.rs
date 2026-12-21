//! Multi-platform archive extraction tests (`PkgModule`, `ContainerKind`,
//! `pkg_modules`, and `pkg_modules_with_limits`) across OpenHarmony (`.hap`,
//! `.hsp`, `.hqf`, `.app` + RNOH hybrid bundles), Android (`.apk`, `.aab`),
//! iOS (`.ipa`), and generic ZIP containers.

use std::borrow::Cow;
use std::sync::Arc;

use crate::common::{
    ZipEntry, build_zip, build_zip_ex, crc32, hermes_hbc_payload, panda_abc_payload, push_eocd,
    w16, w32, zip64_eocd_and_locator,
};
use erek_pkg::zip::EntryMeta;
use erek_pkg::{
    BytecodeKind, Compression, ContainerKind, EntryData, Error, Limits, ManifestSummary, PkgModule,
    StoredZipBuilder, ZipArchive, abc_modules, peek_abc_version, peek_hbc_version, pkg_modules,
    pkg_modules_with_limits,
};

const STAGE_MODULE_JSON: &[u8] = br#"{"module":{"name":"rnoh_entry","type":"entry"}}"#;
const PACK_INFO: &[u8] = br#"{"summary":{"modules":[{"name":"rnoh_entry"}]}}"#;

#[test]
fn android_apk_extracts_deflated_hbc_and_skips_oversized_non_bytecode_binaries() {
    let hbc_v96 = hermes_hbc_payload(96, false, 0x42, 2048);
    // Large non-bytecode binaries that exceed the tight per-entry cap below,
    // proving they are skipped prior to reading/inflating.
    let big_dex = vec![0xDEu8; 32 * 1024];
    let big_so = vec![0x7Fu8; 32 * 1024];
    let big_png = vec![0x89u8; 32 * 1024];
    let big_arsc = vec![0x02u8; 32 * 1024];

    let apk = build_zip(&[
        ZipEntry::deflated("AndroidManifest.xml", b"\x03\x00\x08\x00binary-axml-header"),
        ZipEntry::stored("resources.arsc", &big_arsc),
        ZipEntry::deflated("classes.dex", &big_dex),
        ZipEntry::deflated("classes2.dex", &big_dex),
        ZipEntry::deflated("lib/arm64-v8a/libhermes.so", &big_so),
        ZipEntry::stored("res/drawable-xxxhdpi/splash.png", &big_png),
        ZipEntry::stored(
            "assets/fonts/Roboto.ttf",
            &[0x00, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0],
        ),
        ZipEntry::stored("META-INF/MANIFEST.MF", b"Manifest-Version: 1.0\r\n"),
        ZipEntry::stored("META-INF/CERT.RSA", &[0x30u8; 64]),
        ZipEntry::deflated("assets/index.android.bundle", &hbc_v96),
    ])
    .bytes;

    let archive = ZipArchive::open(&apk).expect("open apk");
    assert_eq!(
        ContainerKind::from_archive(&archive),
        ContainerKind::AndroidApk
    );

    let tight_limits = Limits {
        max_entry_bytes: 8 * 1024,
        max_total_bytes: 8 * 1024,
    };
    let modules = pkg_modules_with_limits(&apk, tight_limits)
        .expect("non-bytecode .dex/.so/.png/.arsc must be skipped before Limits check");
    assert_eq!(modules.len(), 1);

    let m = &modules[0];
    assert_eq!(m.kind, BytecodeKind::Hbc);
    assert_eq!(m.container_kind, ContainerKind::AndroidApk);
    assert_eq!(m.entry_name, "assets/index.android.bundle");
    assert_eq!(m.compression, Compression::Deflated);
    assert!(matches!(m.data, EntryData::Owned(_)));
    assert_eq!(m.data.as_slice(), hbc_v96.as_slice());
    assert_eq!(peek_hbc_version(m.data.as_slice()), Some(96));
    assert!(m.module_json.is_none());
    assert!(m.patch_json.is_none());
    assert!(m.container_path.is_empty());
    assert_eq!(m.manifest_summary(), None);
}

#[test]
fn android_apk_with_plain_utf8_js_bundle_returns_no_bytecode_entry() {
    let plain_metro_js = b"var __BUNDLE_START_TIME__=this.nativePerformanceNow?nativePerformanceNow():Date.now(),__DEV__=true,process=this.process||{};";
    let apk = build_zip(&[
        ZipEntry::stored("AndroidManifest.xml", b"\x03\x00\x08\x00axml"),
        ZipEntry::stored("classes.dex", b"dex\n039\x00fake-dex-header"),
        ZipEntry::deflated("assets/index.android.bundle", plain_metro_js),
        ZipEntry::stored("assets/app.json", br#"{"name":"DemoRN"}"#),
    ])
    .bytes;

    assert_eq!(pkg_modules(&apk).unwrap_err(), Error::NoBytecodeEntry);
}

#[test]
fn android_apk_orders_index_android_bundle_first_and_detects_res_raw_and_delta_hbc() {
    let secondary_v84 = hermes_hbc_payload(84, false, 0x10, 256);
    let raw_delta_v96 = hermes_hbc_payload(96, true, 0x20, 256);
    let primary_v96 = hermes_hbc_payload(96, false, 0x30, 256);

    let apk = build_zip(&[
        ZipEntry::stored("classes.dex", b"dex\n035\x00header-bytes"),
        ZipEntry::deflated("assets/secondary.bundle", &secondary_v84),
        ZipEntry::stored(
            "assets/plain_chunk.bundle",
            b"(function(){console.log('plain');})();",
        ),
        ZipEntry::deflated("res/raw/codepush_update", &raw_delta_v96),
        ZipEntry::deflated("assets/index.android.bundle", &primary_v96),
    ])
    .bytes;

    let modules = pkg_modules(&apk).expect("extract multi-bundle apk");
    assert_eq!(modules.len(), 3);
    assert_eq!(modules[0].entry_name, "assets/index.android.bundle");
    assert_eq!(modules[0].kind, BytecodeKind::Hbc);
    assert_eq!(peek_hbc_version(modules[0].data.as_slice()), Some(96));

    assert_eq!(modules[1].entry_name, "assets/secondary.bundle");
    assert_eq!(modules[1].kind, BytecodeKind::Hbc);
    assert_eq!(peek_hbc_version(modules[1].data.as_slice()), Some(84));

    assert_eq!(modules[2].entry_name, "res/raw/codepush_update");
    assert_eq!(modules[2].kind, BytecodeKind::HbcDelta);
    assert_eq!(peek_hbc_version(modules[2].data.as_slice()), Some(96));
}

#[test]
fn android_aab_orders_base_index_bundle_first_across_dynamic_feature_modules() {
    let chat_hbc = hermes_hbc_payload(96, false, 0x51, 512);
    let base_hbc = hermes_hbc_payload(96, false, 0x52, 512);
    let raw_hbc = hermes_hbc_payload(99, false, 0x53, 512);

    // Place `feature_chat` BEFORE `base` in central directory to verify N20 primary sort.
    let aab = build_zip(&[
        ZipEntry::stored("BundleConfig.pb", b"\x08\x01\x12\x08bundletool"),
        ZipEntry::deflated("feature_chat/assets/chat.bundle", &chat_hbc),
        ZipEntry::deflated("base/dex/classes.dex", &[0x64u8; 4096]),
        ZipEntry::deflated("base/lib/arm64-v8a/libhermes.so", &[0x7Fu8; 4096]),
        ZipEntry::deflated("base/assets/index.android.bundle", &base_hbc),
        ZipEntry::deflated("feature_pay/res/raw/pay_bundle", &raw_hbc),
    ])
    .bytes;

    let modules = pkg_modules(&aab).expect("extract aab");
    assert_eq!(modules.len(), 3);
    for m in &modules {
        assert_eq!(m.container_kind, ContainerKind::AndroidAab);
        assert!(m.container_path.is_empty());
        assert!(m.module_json.is_none());
    }
    assert_eq!(modules[0].entry_name, "base/assets/index.android.bundle");
    assert_eq!(modules[0].data.as_slice(), base_hbc.as_slice());
    assert_eq!(modules[1].entry_name, "feature_chat/assets/chat.bundle");
    assert_eq!(modules[1].data.as_slice(), chat_hbc.as_slice());
    assert_eq!(modules[2].entry_name, "feature_pay/res/raw/pay_bundle");
    assert_eq!(modules[2].data.as_slice(), raw_hbc.as_slice());

    // AAB without BundleConfig.pb (identified via base/manifest/AndroidManifest.xml) also works.
    let manifest_only_aab = build_zip(&[
        ZipEntry::stored("base/manifest/AndroidManifest.xml", b"<manifest/>-proto"),
        ZipEntry::stored("base/assets/index.android.bundle", &base_hbc),
    ])
    .bytes;
    let m2 = pkg_modules(&manifest_only_aab).expect("manifest-only aab");
    assert_eq!(m2.len(), 1);
    assert_eq!(m2[0].container_kind, ContainerKind::AndroidAab);
}

#[test]
fn ios_ipa_stored_main_jsbundle_is_zero_copy_borrowed_and_skips_macho_binaries() {
    let main_hbc = hermes_hbc_payload(96, false, 0x77, 1024);
    let widget_hbc = hermes_hbc_payload(96, false, 0x78, 512);
    let expo_hash_hbc = hermes_hbc_payload(96, false, 0x79, 512);
    // Extensionless Mach-O app and framework binaries larger than `max_entry_bytes`
    // below, proving Mach-O binaries are never inflated.
    let big_macho = vec![0xCFu8; 32 * 1024];

    let ipa = build_zip(&[
        ZipEntry::stored("Payload/", b""),
        ZipEntry::stored("Payload/DemoApp.app/", b""),
        ZipEntry::stored(
            "Payload/DemoApp.app/Info.plist",
            b"bplist00-fake-info-plist",
        ),
        ZipEntry::deflated("Payload/DemoApp.app/DemoApp", &big_macho),
        ZipEntry::deflated(
            "Payload/DemoApp.app/Frameworks/hermes.framework/hermes",
            &big_macho,
        ),
        ZipEntry::stored(
            "Payload/DemoApp.app/_CodeSignature/CodeResources",
            b"<plist>codesig</plist>",
        ),
        ZipEntry::stored("Payload/DemoApp.app/Assets.car", &[0xCAu8; 1024]),
        // Secondary framework & Expo extensionless asset placed BEFORE main.jsbundle in CD:
        ZipEntry::deflated(
            "Payload/DemoApp.app/Frameworks/RNWidget.framework/widget.jsbundle",
            &widget_hbc,
        ),
        ZipEntry::deflated(
            "Payload/DemoApp.app/assets/4f3a8b9c1d2e3f4a5b6c7d8e9f001122",
            &expo_hash_hbc,
        ),
        ZipEntry::stored("Payload/DemoApp.app/main.jsbundle", &main_hbc),
    ])
    .bytes;

    let limits = Limits {
        max_entry_bytes: 8 * 1024,
        max_total_bytes: 16 * 1024,
    };
    let modules = pkg_modules_with_limits(&ipa, limits).expect("extract ipa");
    assert_eq!(modules.len(), 3);

    // Primary Payload/DemoApp.app/main.jsbundle ordered first and zero-copy borrowed!
    let primary = &modules[0];
    assert_eq!(primary.container_kind, ContainerKind::IosIpa);
    assert_eq!(primary.kind, BytecodeKind::Hbc);
    assert_eq!(primary.entry_name, "Payload/DemoApp.app/main.jsbundle");
    let EntryData::Borrowed(slice) = primary.data else {
        panic!("top-level STORED IPA main.jsbundle must be EntryData::Borrowed");
    };
    let base_addr = ipa.as_ptr() as usize;
    let slice_addr = slice.as_ptr() as usize;
    assert!(
        slice_addr >= base_addr && slice_addr + slice.len() <= base_addr + ipa.len(),
        "borrowed slice must point directly inside caller IPA buffer"
    );
    match primary.compression {
        Compression::Stored { data_offset } => {
            assert_eq!(
                &ipa[data_offset as usize..data_offset as usize + main_hbc.len()],
                main_hbc.as_slice()
            );
        }
        Compression::Deflated => panic!("expected Stored compression"),
    }

    assert_eq!(
        modules[1].entry_name,
        "Payload/DemoApp.app/Frameworks/RNWidget.framework/widget.jsbundle"
    );
    assert_eq!(modules[1].data.as_slice(), widget_hbc.as_slice());
    assert_eq!(
        modules[2].entry_name,
        "Payload/DemoApp.app/assets/4f3a8b9c1d2e3f4a5b6c7d8e9f001122"
    );
    assert_eq!(modules[2].data.as_slice(), expo_hash_hbc.as_slice());
}

#[test]
fn rnoh_hybrid_hap_and_app_extract_both_abc_and_hbc_while_abc_modules_keeps_only_abc() {
    let ark_abc = panda_abc_payload([12, 0, 6, 0], 0xA1, 1024);
    let rnoh_hbc = hermes_hbc_payload(96, false, 0xB2, 1024);

    // Place `resources/rawfile/bundle.harmony.js` BEFORE `ets/modules.abc` in CD
    // to verify `ets/modules.abc` is still ordered first (`N20`).
    let entry_hap = build_zip(&[
        ZipEntry::deflated("module.json", STAGE_MODULE_JSON),
        ZipEntry::deflated("resources/rawfile/bundle.harmony.js", &rnoh_hbc),
        ZipEntry::stored(
            "resources/rawfile/plain_bridge_init.js",
            b"(function(){global.__RNOH__=true;})();",
        ),
        ZipEntry::stored("libs/arm64-v8a/librnoh_app.so", b"\x7fELF-rnoh-native"),
        ZipEntry::deflated("ets/modules.abc", &ark_abc),
    ])
    .bytes;

    // 1. Flat RNOH `.hap`:
    let hap_pkg = pkg_modules(&entry_hap).expect("pkg_modules on RNOH .hap");
    assert_eq!(hap_pkg.len(), 2);

    assert_eq!(hap_pkg[0].entry_name, "ets/modules.abc");
    assert_eq!(hap_pkg[0].kind, BytecodeKind::Abc);
    assert_eq!(hap_pkg[0].container_kind, ContainerKind::HarmonyModule);
    assert!(hap_pkg[0].container_path.is_empty());
    assert_eq!(
        peek_abc_version(hap_pkg[0].data.as_slice()),
        Some([12, 0, 6, 0])
    );

    assert_eq!(hap_pkg[1].entry_name, "resources/rawfile/bundle.harmony.js");
    assert_eq!(hap_pkg[1].kind, BytecodeKind::Hbc);
    assert_eq!(hap_pkg[1].container_kind, ContainerKind::HarmonyModule);
    assert!(hap_pkg[1].container_path.is_empty());
    assert_eq!(peek_hbc_version(hap_pkg[1].data.as_slice()), Some(96));

    // Shared Arc<[u8]> `module_json` across both Abc and Hbc modules!
    let (Some(EntryData::Owned(m0_json)), Some(EntryData::Owned(m1_json))) =
        (&hap_pkg[0].module_json, &hap_pkg[1].module_json)
    else {
        panic!("deflated module.json must be shared EntryData::Owned(Arc)");
    };
    assert!(Arc::ptr_eq(m0_json, m1_json));
    let expected_summary = Some(ManifestSummary {
        module_name: Some("rnoh_entry".to_string()),
        module_type: Some("entry".to_string()),
        is_stage_model: true,
        arkts_mode: None,
        src_entry: None,
        static_dep_modules: Vec::new(),
    });
    assert_eq!(hap_pkg[0].manifest_summary(), expected_summary);
    assert_eq!(hap_pkg[1].manifest_summary(), expected_summary);

    // Legacy `abc_modules` returns ONLY `ets/modules.abc`.
    let legacy_hap = abc_modules(&entry_hap).expect("abc_modules on RNOH .hap");
    assert_eq!(legacy_hap.len(), 1);
    assert_eq!(legacy_hap[0].entry_name, "ets/modules.abc");

    // 2. Nested RNOH `.app` bundle (with a resource-only sibling `.hsp`):
    let skin_hsp = build_zip(&[
        ZipEntry::stored(
            "module.json",
            br#"{"module":{"name":"skin","type":"shared"}}"#,
        ),
        ZipEntry::stored(
            "resources/base/media/logo.png",
            b"\x89PNG\r\n\x1a\nfake-image",
        ),
    ])
    .bytes;
    let app = build_zip(&[
        ZipEntry::stored("pack.info", PACK_INFO),
        ZipEntry::deflated("skin.hsp", &skin_hsp),
        ZipEntry::deflated("entry.hap", &entry_hap),
    ])
    .bytes;

    // Verify iterative unpacking inside a 256 KiB stack thread (Engineering Invariant #1).
    let app_clone = app.clone();
    let handle = std::thread::Builder::new()
        .name("rnoh-256k-stack".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let app_pkg = pkg_modules(&app_clone).expect("pkg_modules on RNOH .app");
            assert_eq!(app_pkg.len(), 2);
            assert_eq!(app_pkg[0].kind, BytecodeKind::Abc);
            assert_eq!(app_pkg[0].entry_name, "ets/modules.abc");
            assert_eq!(app_pkg[1].kind, BytecodeKind::Hbc);
            assert_eq!(app_pkg[1].entry_name, "resources/rawfile/bundle.harmony.js");

            for m in &app_pkg {
                assert_eq!(m.container_kind, ContainerKind::HarmonyApp);
                assert_eq!(m.container_path, ["entry.hap".to_string()]);
                assert_eq!(m.manifest_summary(), expected_summary);
            }
            let (Some(EntryData::Owned(a0)), Some(EntryData::Owned(a1))) =
                (&app_pkg[0].module_json, &app_pkg[1].module_json)
            else {
                panic!("nested RNOH .app module.json must be Owned(Arc)");
            };
            assert!(Arc::ptr_eq(a0, a1));
        })
        .expect("spawn 256k stack thread");
    handle.join().expect("256k stack thread panicked");

    let legacy_app = abc_modules(&app).expect("abc_modules on RNOH .app");
    assert_eq!(legacy_app.len(), 1);
    assert_eq!(legacy_app[0].entry_name, "ets/modules.abc");
    assert_eq!(legacy_app[0].container_path, ["entry.hap".to_string()]);
}

#[test]
fn fake_abc_text_rejected_by_pkg_modules_and_generic_zip_extracts_magic_verified_entries() {
    let fake_abc_hap = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::stored(
            "docs/notes.abc",
            b"this file has .abc extension but is plain text",
        ),
    ])
    .bytes;
    assert_eq!(
        pkg_modules(&fake_abc_hap).unwrap_err(),
        Error::NoBytecodeEntry
    );
    // Legacy `abc_modules` behavior remains 100% untouched.
    assert_eq!(
        abc_modules(&fake_abc_hap)
            .expect("legacy abc_modules")
            .len(),
        1
    );

    // Generic ZIP with diverse bytecode extensions and extensionless paths.
    let hbc_a = hermes_hbc_payload(96, false, 0x01, 128);
    let abc_b = panda_abc_payload([12, 0, 2, 0], 0x02, 128);
    let hbc_c = hermes_hbc_payload(84, false, 0x03, 128);
    let delta_d = hermes_hbc_payload(99, true, 0x04, 128);

    let generic = build_zip(&[
        ZipEntry::deflated("app.hbc.bundle", &hbc_a),
        ZipEntry::stored("sub/worker.abc", &abc_b),
        ZipEntry::deflated("rawfile/hermes_extless", &hbc_c),
        ZipEntry::stored("Payload/delta_extless", &delta_d),
        ZipEntry::stored("README.md", b"ignored documentation"),
    ])
    .bytes;

    let extracted = pkg_modules(&generic).expect("generic zip");
    assert_eq!(extracted.len(), 4);
    for m in &extracted {
        assert_eq!(m.container_kind, ContainerKind::GenericZip);
    }
    assert_eq!(extracted[0].entry_name, "app.hbc.bundle");
    assert_eq!(extracted[0].kind, BytecodeKind::Hbc);
    assert_eq!(extracted[1].entry_name, "sub/worker.abc");
    assert_eq!(extracted[1].kind, BytecodeKind::Abc);
    assert_eq!(extracted[2].entry_name, "rawfile/hermes_extless");
    assert_eq!(extracted[2].kind, BytecodeKind::Hbc);
    assert_eq!(extracted[3].entry_name, "Payload/delta_extless");
    assert_eq!(extracted[3].kind, BytecodeKind::HbcDelta);
}

#[test]
fn crc32_mismatch_and_limits_enforced_on_apk_and_ipa_entries() {
    let hbc = hermes_hbc_payload(96, false, 0xCC, 4096);

    // 1. Corrupt CRC-32 on DEFLATE APK bundle -> Error::CrcMismatch.
    let bad_crc_apk = build_zip(&[
        ZipEntry::stored("AndroidManifest.xml", b"\x03\x00\x08\x00axml"),
        ZipEntry::deflated("assets/index.android.bundle", &hbc).with_crc(0xDEAD_C0DE),
    ])
    .bytes;
    assert_eq!(
        pkg_modules(&bad_crc_apk).unwrap_err(),
        Error::CrcMismatch {
            name: "assets/index.android.bundle".to_string(),
            expected: 0xDEAD_C0DE,
            actual: crc32(&hbc),
        }
    );

    // 2. Corrupt CRC-32 on STORED IPA main.jsbundle -> Error::CrcMismatch.
    let bad_crc_ipa = build_zip(&[
        ZipEntry::stored("Payload/DemoApp.app/Info.plist", b"bplist00-info"),
        ZipEntry::stored("Payload/DemoApp.app/main.jsbundle", &hbc).with_crc(0x1234_5678),
    ])
    .bytes;
    assert_eq!(
        pkg_modules(&bad_crc_ipa).unwrap_err(),
        Error::CrcMismatch {
            name: "Payload/DemoApp.app/main.jsbundle".to_string(),
            expected: 0x1234_5678,
            actual: crc32(&hbc),
        }
    );

    // 3. Per-entry and cumulative Limits on multi-bundle APK and IPA.
    let multi_apk = build_zip(&[
        ZipEntry::stored("AndroidManifest.xml", b"\x03\x00\x08\x00axml"),
        ZipEntry::deflated("assets/index.android.bundle", &hbc),
        ZipEntry::deflated("assets/feature.bundle", &hbc),
    ])
    .bytes;

    let per_entry_too_small = Limits {
        max_entry_bytes: 2048,
        max_total_bytes: 1024 * 1024,
    };
    assert_eq!(
        pkg_modules_with_limits(&multi_apk, per_entry_too_small).unwrap_err(),
        Error::EntryTooLarge {
            name: "assets/index.android.bundle".to_string(),
        }
    );

    // Fits first ~4.1 KiB bundle, exceeded on second ~4.1 KiB bundle.
    let cumulative_too_small = Limits {
        max_entry_bytes: 16 * 1024,
        max_total_bytes: 6 * 1024,
    };
    assert_eq!(
        pkg_modules_with_limits(&multi_apk, cumulative_too_small).unwrap_err(),
        Error::EntryTooLarge {
            name: "assets/feature.bundle".to_string(),
        }
    );
}

#[test]
fn h3_apk_aab_ipa_ignore_decoy_hsp_entries_without_hiding_top_level_bytecode() {
    let real_hbc = hermes_hbc_payload(96, false, 0x3A, 256);
    let decoy_abc = panda_abc_payload([12, 0, 6, 0], 0x9F, 256);
    let nested_decoy_hsp = build_zip(&[
        ZipEntry::stored(
            "module.json",
            br#"{"module":{"name":"decoy","type":"shared"}}"#,
        ),
        ZipEntry::deflated("ets/modules.abc", &decoy_abc),
    ])
    .bytes;

    // APK containing valid `assets/index.android.bundle` plus both a valid
    // nested `assets/decoy.hsp` (carrying decoy .abc) and a corrupt/garbage
    // `assets/corrupt_decoy.hsp` + root `root_decoy.hsp`.
    let apk = build_zip(&[
        ZipEntry::stored("AndroidManifest.xml", b"\x03\x00\x08\x00axml"),
        ZipEntry::deflated("assets/decoy.hsp", &nested_decoy_hsp),
        ZipEntry::stored(
            "assets/corrupt_decoy.hsp",
            b"not a valid zip archive at all!",
        )
        .with_crc(0xBAD0_C0DE),
        ZipEntry::stored("root_decoy.hsp", b"root decoy non-zip bytes"),
        ZipEntry::deflated("assets/index.android.bundle", &real_hbc),
    ])
    .bytes;

    let apk_archive = ZipArchive::open(&apk).expect("open apk");
    assert_eq!(
        ContainerKind::from_archive(&apk_archive),
        ContainerKind::AndroidApk
    );

    let apk_mods = pkg_modules(&apk).expect("decoy .hsp must not hide APK bytecode or error");
    assert_eq!(apk_mods.len(), 1);
    assert_eq!(apk_mods[0].container_kind, ContainerKind::AndroidApk);
    assert_eq!(apk_mods[0].kind, BytecodeKind::Hbc);
    assert_eq!(apk_mods[0].entry_name, "assets/index.android.bundle");
    assert_eq!(apk_mods[0].data.as_slice(), real_hbc.as_slice());

    // IPA with embedded `Payload/DemoApp.app/decoy.hap` also stays `IosIpa`.
    let ipa = build_zip(&[
        ZipEntry::stored("Payload/DemoApp.app/Info.plist", b"bplist00-info"),
        ZipEntry::deflated("Payload/DemoApp.app/decoy.hap", &nested_decoy_hsp),
        ZipEntry::stored("Payload/DemoApp.app/main.jsbundle", &real_hbc),
    ])
    .bytes;
    let ipa_mods = pkg_modules(&ipa).expect("ipa with decoy.hap");
    assert_eq!(ipa_mods.len(), 1);
    assert_eq!(ipa_mods[0].container_kind, ContainerKind::IosIpa);
    assert_eq!(ipa_mods[0].entry_name, "Payload/DemoApp.app/main.jsbundle");
}

#[test]
fn h3_hap_with_nested_hsp_and_app_with_both_root_bytecode_and_root_hap() {
    let main_abc = panda_abc_payload([12, 0, 6, 0], 0x41, 256);
    let sub_abc = panda_abc_payload([12, 0, 6, 0], 0x42, 256);
    let sub_hsp = build_zip(&[
        ZipEntry::stored(
            "module.json",
            br#"{"module":{"name":"sub_feat","type":"shared"}}"#,
        ),
        ZipEntry::stored("ets/modules.abc", &sub_abc),
    ])
    .bytes;

    // 1. `.hap` with `ets/modules.abc` + `sub/feature.hsp` stays `HarmonyModule`
    //    and extracts `ets/modules.abc`.
    let hap = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::deflated("sub/feature.hsp", &sub_hsp),
        ZipEntry::stored("sub/broken.hsp", b"non-zip embedded asset"),
        ZipEntry::deflated("ets/modules.abc", &main_abc),
    ])
    .bytes;

    let hap_mods = pkg_modules(&hap).expect("hap with sub/feature.hsp");
    assert_eq!(hap_mods.len(), 1);
    assert_eq!(hap_mods[0].container_kind, ContainerKind::HarmonyModule);
    assert_eq!(hap_mods[0].entry_name, "ets/modules.abc");
    assert_eq!(hap_mods[0].data.as_slice(), main_abc.as_slice());

    // 2. `.app` carrying BOTH a root bytecode entry AND root `entry.hap` extracts both.
    let root_hbc = hermes_hbc_payload(96, false, 0x43, 256);
    let inner_hap = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::deflated("ets/modules.abc", &main_abc),
    ])
    .bytes;
    let hybrid_app = build_zip(&[
        ZipEntry::stored("pack.info", PACK_INFO),
        ZipEntry::deflated("root_preload.hbc", &root_hbc),
        ZipEntry::deflated("entry.hap", &inner_hap),
    ])
    .bytes;

    let app_mods = pkg_modules(&hybrid_app).expect("app with root bytecode + root entry.hap");
    assert_eq!(app_mods.len(), 2);
    assert_eq!(app_mods[0].container_kind, ContainerKind::HarmonyApp);
    assert_eq!(app_mods[0].kind, BytecodeKind::Hbc);
    assert_eq!(app_mods[0].entry_name, "root_preload.hbc");
    assert!(app_mods[0].container_path.is_empty());

    assert_eq!(app_mods[1].container_kind, ContainerKind::HarmonyApp);
    assert_eq!(app_mods[1].kind, BytecodeKind::Abc);
    assert_eq!(app_mods[1].entry_name, "ets/modules.abc");
    assert_eq!(app_mods[1].container_path, ["entry.hap".to_string()]);

    // Corrupt root-level `.hap` inside a genuine `HarmonyApp` still errors strictly.
    let corrupt_app = build_zip(&[
        ZipEntry::stored("pack.info", PACK_INFO),
        ZipEntry::deflated("broken.hap", b"not a zip archive"),
    ])
    .bytes;
    assert_eq!(pkg_modules(&corrupt_app).unwrap_err(), Error::NotZip);
}

#[test]
fn m1_streaming_prefix_peek_skips_oversized_assets_and_extracts_disguised_extensions() {
    // 4096-byte non-bytecode assets that exceed BOTH `max_entry_bytes = 1024`
    // and `max_total_bytes = 2048`.
    let big_mp4: Vec<u8> = b"\x00\x00\x00\x18ftypmp42"
        .iter()
        .copied()
        .chain((0..4084).map(|i| (i * 13 % 251) as u8))
        .collect();
    assert_eq!(big_mp4.len(), 4096);
    let big_unity_asset: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) % 253) as u8).collect();

    // Small valid `.hbc` disguised as `assets/logo.png` and small `.abc`
    // disguised at archive root as `bundle.dat` (plus minimal 8-byte HBC header).
    let disguised_png_hbc = hermes_hbc_payload(96, false, 0x5A, 200);
    let disguised_root_abc = panda_abc_payload([12, 0, 6, 0], 0x5B, 200);
    let minimal_8b_hbc = erek_pkg::HBC_MAGIC_U64.to_le_bytes().to_vec();

    let apk = build_zip(&[
        ZipEntry::stored("AndroidManifest.xml", b"\x03\x00\x08\x00axml"),
        ZipEntry::deflated("assets/video.mp4", &big_mp4),
        ZipEntry::stored("assets/unity_data.bin", &big_unity_asset),
        ZipEntry::deflated("assets/logo.png", &disguised_png_hbc),
        ZipEntry::stored("bundle.dat", &disguised_root_abc),
        ZipEntry::deflated("tiny_header.bin", &minimal_8b_hbc),
    ])
    .bytes;

    let tight_limits = Limits {
        max_entry_bytes: 1024,
        max_total_bytes: 2048,
    };
    let modules = pkg_modules_with_limits(&apk, tight_limits)
        .expect("oversized non-bytecode entries must be skipped via 12B prefix peek");
    assert_eq!(modules.len(), 3);

    assert_eq!(modules[0].entry_name, "assets/logo.png");
    assert_eq!(modules[0].kind, BytecodeKind::Hbc);
    assert_eq!(modules[0].container_kind, ContainerKind::AndroidApk);
    assert_eq!(modules[0].data.as_slice(), disguised_png_hbc.as_slice());

    assert_eq!(modules[1].entry_name, "bundle.dat");
    assert_eq!(modules[1].kind, BytecodeKind::Abc);
    assert_eq!(modules[1].data.as_slice(), disguised_root_abc.as_slice());

    assert_eq!(modules[2].entry_name, "tiny_header.bin");
    assert_eq!(modules[2].kind, BytecodeKind::Hbc);
    assert_eq!(modules[2].data.as_slice(), minimal_8b_hbc.as_slice());
}

#[test]
fn extract_bounded_preflights_nested_container_path_amplification_and_releases_transient_inner_state()
 {
    // 1. Nested `.app` containing a nested `.hap` with a 28 KiB filename and
    //    32 tiny 16-byte `.abc` siblings:
    //    raw archive + payloads are < 48 KiB, whereas 32 cloned `container_path`
    //    strings exceed 896 KiB.
    let tiny_abc = panda_abc_payload([12, 0, 6, 0], 0x11, 0);
    assert_eq!(tiny_abc.len(), 16);

    let mut inner_hap_builder = StoredZipBuilder::with_capacity(33);
    inner_hap_builder
        .add_file("module.json", STAGE_MODULE_JSON)
        .expect("add module.json");
    for idx in 0..32 {
        inner_hap_builder
            .add_file(&format!("ets/s{idx:02}.abc"), &tiny_abc)
            .expect("add tiny abc sibling");
    }
    let inner_hap_bytes = inner_hap_builder.into_bytes().expect("finish inner .hap");

    let long_hap_name = format!("{}.hap", "a".repeat(28 * 1024));
    let app = build_zip(&[
        ZipEntry::stored("pack.info", PACK_INFO),
        ZipEntry::deflated(&long_hap_name, &inner_hap_bytes),
    ])
    .bytes;
    assert!(
        inner_hap_bytes.len() < 4 * 1024 && app.len() < 64 * 1024,
        "compact nested .app must stay well below 128 KiB budget, got {} bytes",
        app.len()
    );

    assert_eq!(
        PkgModule::extract_bounded(&app, Limits::DEFAULT, 128 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 128 * 1024 }
    );

    let extracted = PkgModule::extract_bounded(&app, Limits::DEFAULT, 2 * 1024 * 1024)
        .expect("2 MiB working budget fits 32 cloned 28 KiB container_path chains");
    assert_eq!(extracted.len(), 32);
    let EntryData::Owned(first_manifest_arc) =
        extracted[0].module_json.as_ref().expect("module.json")
    else {
        panic!("nested module.json must be Owned(Arc)");
    };
    for (idx, m) in extracted.iter().enumerate() {
        assert_eq!(m.kind, BytecodeKind::Abc);
        assert_eq!(m.container_kind, ContainerKind::HarmonyApp);
        assert_eq!(m.entry_name, format!("ets/s{idx:02}.abc"));
        assert_eq!(m.data.as_slice(), tiny_abc.as_slice());
        assert_eq!(m.container_path, [long_hap_name.as_str()]);
        let EntryData::Owned(sib_arc) = m.module_json.as_ref().expect("sibling module.json") else {
            panic!("expected Owned(Arc)");
        };
        assert!(
            Arc::ptr_eq(first_manifest_arc, sib_arc),
            "shared manifest Arc must be allocated and charged once per container"
        );
    }

    // 2. DEFLATE `InflateState` (~38 KiB) & lossy non-UTF-8 central-directory
    //    names are preflighted before allocating, while top-level STORED
    //    zero-copy extraction succeeds under a tight 4 KiB budget.
    let stored_hap = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::stored("ets/modules.abc", &tiny_abc),
    ])
    .bytes;
    let stored_mods = PkgModule::extract_bounded(&stored_hap, Limits::DEFAULT, 4 * 1024)
        .expect("zero-copy STORED .hap fits 4 KiB working budget");
    assert_eq!(stored_mods.len(), 1);
    assert!(matches!(stored_mods[0].data, EntryData::Borrowed(_)));

    let deflated_hap = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::deflated("ets/modules.abc", &tiny_abc),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&deflated_hap, Limits::DEFAULT, 4 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4 * 1024 }
    );

    let mut invalid_utf8_name_zip = StoredZipBuilder::new();
    let bad_name = vec![0xFFu8; 2048]; // lossy expansion needs exact 6 KiB
    invalid_utf8_name_zip.add_raw_entry(
        &bad_name,
        erek_pkg::zip::METHOD_STORED,
        crc32(&tiny_abc),
        tiny_abc.len() as u32,
        &tiny_abc,
    );
    let bad_name_bytes = invalid_utf8_name_zip
        .into_bytes()
        .expect("raw non-utf8 zip");
    assert_eq!(
        PkgModule::extract_bounded(&bad_name_bytes, Limits::DEFAULT, 2 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 2 * 1024 }
    );

    // 3. Transient `nested_bytes` + `inner_archive` central directories release
    //    their working-memory charge at the end of each nested `.hap` iteration.
    let mut seq_entries = vec![ZipEntry::stored("pack.info", PACK_INFO)];
    let filler_asset = vec![0x5Au8; 24 * 1024];
    for idx in 0..6 {
        let sibling_hap = build_zip(&[
            ZipEntry::stored("module.json", STAGE_MODULE_JSON),
            ZipEntry::stored("resources/rawfile/asset.bin", &filler_asset),
            ZipEntry::stored("ets/modules.abc", &tiny_abc),
        ])
        .bytes;
        seq_entries.push(ZipEntry::deflated(&format!("mod_{idx}.hap"), &sibling_hap));
    }
    let seq_app = build_zip(&seq_entries).bytes;
    // Cumulative uncompressed inner `.hap`s exceed 144 KiB, yet a 96 KiB working
    // ceiling succeeds because each inner `.hap` buffer + CD drops before the next.
    let seq_mods = PkgModule::extract_bounded(&seq_app, Limits::DEFAULT, 96 * 1024)
        .expect("transient inner .hap buffers must release working_bytes per iteration");
    assert_eq!(seq_mods.len(), 6);
}

#[test]
fn estimate_working_bytes_matches_zip_open_errors_and_computes_exact_hap_and_app_estimates() {
    let abc = panda_abc_payload([12, 0, 6, 0], 0x33, 240);
    let entry_meta_sz = std::mem::size_of::<EntryMeta<'_>>() as u64;

    // 1. Flat `.hap` with a directory entry (`ets/`, excluded from `entry_count`)
    //    and a non-UTF-8 asset name (charged exact lossy byte length).
    let non_utf8_name: &[u8] = b"res/\xFF\xF0\x90\x80/icon.bin";
    let expected_lossy = String::from_utf8_lossy(non_utf8_name).len() as u64;
    let mut hap_builder = StoredZipBuilder::new();
    hap_builder
        .add_raw_entry(b"ets/", erek_pkg::zip::METHOD_STORED, 0, 0, b"")
        .add_file("module.json", STAGE_MODULE_JSON)
        .expect("add module.json")
        .add_file("ets/modules.abc", &abc)
        .expect("add abc")
        .add_raw_entry(
            non_utf8_name,
            erek_pkg::zip::METHOD_STORED,
            crc32(b"icon"),
            4,
            b"icon",
        );
    let hap_bytes = hap_builder.into_bytes().expect("finish flat hap");

    let per_mod = 512u64;
    let expected_hap_cd = 4 * entry_meta_sz + expected_lossy;
    let expected_hap_uncomp = (STAGE_MODULE_JSON.len() + abc.len() + 4) as u64;
    // 3 non-directory entries (`module.json`, `ets/modules.abc`, `non_utf8_name`).
    let expected_hap_est = expected_hap_cd + expected_hap_uncomp + 3 * per_mod;
    assert_eq!(
        PkgModule::estimate_working_bytes(&hap_bytes, per_mod),
        Ok(expected_hap_est)
    );

    // 2. Nested `.app` (`HarmonyApp` -> `outer_cd + 3 * uncompressed + 4096 + per_mod`),
    //    including a fake EOCD hidden inside the archive comment.
    let fake_cd_offset = 0u32;
    let fake_cd_size = 16u32;
    let comment_len = 22 + 4;
    let mut comment = Vec::new();
    w32(&mut comment, 0x0605_4B50);
    w16(&mut comment, 0);
    w16(&mut comment, 0);
    w16(&mut comment, 1);
    w16(&mut comment, 1);
    w32(&mut comment, fake_cd_size);
    w32(&mut comment, fake_cd_offset);
    w16(&mut comment, (comment_len - 22) as u16);
    comment.extend_from_slice(b"TAIL");

    let app_built = build_zip_ex(
        &[
            ZipEntry::stored("pack.info", PACK_INFO),
            ZipEntry::deflated("entry.hap", &hap_bytes),
        ],
        &comment,
        &[],
    );
    let expected_app_cd = 2 * entry_meta_sz;
    let expected_app_uncomp = (PACK_INFO.len() + hap_bytes.len()) as u64;
    let expected_app_est = expected_app_cd + 3 * expected_app_uncomp + 4096 + per_mod;
    assert_eq!(
        PkgModule::estimate_working_bytes(&app_built.bytes, per_mod),
        Ok(expected_app_est)
    );

    // Empty archive obeys `.max(256)` floor.
    let empty_zip = StoredZipBuilder::new().into_bytes().expect("empty zip");
    assert_eq!(PkgModule::estimate_working_bytes(&empty_zip, 0), Ok(256));

    // 3. Malformed, multi-disk, ZIP64 (EOCD sentinel, locator, entry sentinel),
    //    truncated, and bad-CD archives fail identically to `ZipArchive::open`.
    let mut multi_disk = hap_bytes.clone();
    let eocd_pos = multi_disk.len() - 22;
    multi_disk[eocd_pos + 4] = 1;

    let mut zip64_eocd_count = hap_bytes.clone();
    zip64_eocd_count[eocd_pos + 8..eocd_pos + 10].copy_from_slice(&0xFFFFu16.to_le_bytes());
    zip64_eocd_count[eocd_pos + 10..eocd_pos + 12].copy_from_slice(&0xFFFFu16.to_le_bytes());

    let two_built = build_zip(&[ZipEntry::stored("a.bin", b"hello")]);
    let mut zip64_locator = two_built.bytes[..two_built.eocd_offset].to_vec();
    zip64_locator.extend_from_slice(&zip64_eocd_and_locator(
        two_built.cd_offset as u64,
        two_built.cd_size as u64,
        1,
        two_built.eocd_offset as u64,
    ));
    push_eocd(
        &mut zip64_locator,
        1,
        two_built.cd_size as u32,
        two_built.cd_offset as u32,
        &[],
    );

    let mut zip64_entry_size = two_built.bytes.clone();
    zip64_entry_size[two_built.cd_offset + 24..two_built.cd_offset + 28]
        .copy_from_slice(&u32::MAX.to_le_bytes());

    let mut bad_cd_sig = two_built.bytes.clone();
    bad_cd_sig[two_built.cd_offset + 3] = 0x09;

    let bad_inputs: &[&[u8]] = &[
        b"",
        b"not a zip",
        &hap_bytes[..hap_bytes.len() - 5],
        &multi_disk,
        &zip64_eocd_count,
        &zip64_locator,
        &zip64_entry_size,
        &bad_cd_sig,
    ];
    for (idx, &raw) in bad_inputs.iter().enumerate() {
        assert_eq!(
            PkgModule::estimate_working_bytes(raw, per_mod).unwrap_err(),
            ZipArchive::open(raw).unwrap_err(),
            "error mismatch on bad archive #{idx}"
        );
    }
}

#[test]
fn streaming_deflate_enforces_2x_arc_peak_concise_errors_and_exact_lossy_utf8_names() {
    // 1. A 64 KiB DEFLATE `.abc` payload has Phase-2 `Arc::from(Vec)` peak
    //    `2 * 64 KiB + 24` (> 128 KiB), exceeding Phase-1 `64 KiB + ~38 KiB`:
    //    120 KiB (> Phase-1 peak, < Phase-2 peak) must reject with
    //    `Error::WorkingMemoryLimit`, while 160 KiB succeeds.
    let abc_64k = panda_abc_payload([12, 0, 6, 0], 0x5C, 64 * 1024 - 16);
    assert_eq!(abc_64k.len(), 64 * 1024);
    let hap_64k = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::deflated("ets/modules.abc", &abc_64k),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&hap_64k, Limits::DEFAULT, 120 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 120 * 1024 }
    );
    let ok_64k = PkgModule::extract_bounded(&hap_64k, Limits::DEFAULT, 160 * 1024)
        .expect("160 KiB covers 2 * 64 KiB + overhead");
    assert_eq!(ok_64k.len(), 1);
    assert_eq!(ok_64k[0].data.as_slice(), abc_64k.as_slice());

    // 2. Corrupt, truncated, under-sized, and over-sized DEFLATE streams with
    //    large declared `uncompressed_size` emit concise `< 64`-byte reasons
    //    (never dumping megabytes of partial decompressed bytes).
    let big_plain: Vec<u8> = (0..(128 * 1024))
        .map(|i| ((i * 31 + 7) % 251) as u8)
        .collect();
    let valid_compressed = miniz_oxide::deflate::compress_to_vec(&big_plain, 6);

    // 2a. Truncated mid-stream after inflating tens of KiB.
    let truncated_stream = &valid_compressed[..valid_compressed.len() / 2];
    // 2b. Corrupted final block header / Huffman bits after a valid prefix.
    let mut corrupted_tail = valid_compressed.clone();
    let mid = corrupted_tail.len() / 2;
    for b in &mut corrupted_tail[mid..mid + 16] {
        *b = 0xFF;
    }

    let mut bad_deflate_zip = StoredZipBuilder::new();
    bad_deflate_zip
        .add_raw_entry(
            b"truncated.abc",
            erek_pkg::zip::METHOD_DEFLATE,
            crc32(&big_plain),
            big_plain.len() as u32,
            truncated_stream,
        )
        .add_raw_entry(
            b"corrupt.abc",
            erek_pkg::zip::METHOD_DEFLATE,
            crc32(&big_plain),
            big_plain.len() as u32,
            &corrupted_tail,
        )
        // 2c. Stream inflates to MORE bytes (`128 KiB`) than declared (`1024` bytes).
        .add_raw_entry(
            b"overlong.abc",
            erek_pkg::zip::METHOD_DEFLATE,
            crc32(&big_plain),
            1024,
            &valid_compressed,
        )
        // 2d. Stream inflates to FEWER bytes (`64 KiB`) than declared (`128 KiB`).
        .add_raw_entry(
            b"undershort.abc",
            erek_pkg::zip::METHOD_DEFLATE,
            crc32(&big_plain[..64 * 1024]),
            big_plain.len() as u32,
            &miniz_oxide::deflate::compress_to_vec(&big_plain[..64 * 1024], 6),
        )
        // 2e. Valid 0-byte empty DEFLATE stream (`uncompressed_size == 0`).
        .add_raw_entry(
            b"empty_deflate.bin",
            erek_pkg::zip::METHOD_DEFLATE,
            crc32(b""),
            0,
            &miniz_oxide::deflate::compress_to_vec(b"", 6),
        )
        // 2f. Non-empty DEFLATE stream claiming `uncompressed_size == 0`.
        .add_raw_entry(
            b"spoofed_zero.bin",
            erek_pkg::zip::METHOD_DEFLATE,
            0,
            0,
            &miniz_oxide::deflate::compress_to_vec(b"non-empty", 6),
        );
    let bad_zip_bytes = bad_deflate_zip
        .into_bytes()
        .expect("serialize raw deflate zip");
    let bad_archive = ZipArchive::open(&bad_zip_bytes).expect("open raw deflate zip");

    for entry_name in [
        "truncated.abc",
        "corrupt.abc",
        "overlong.abc",
        "undershort.abc",
        "spoofed_zero.bin",
    ] {
        let err = bad_archive
            .read(entry_name)
            .expect_err("invalid DEFLATE stream must fail");
        match err {
            Error::Inflate { name, reason } => {
                assert_eq!(name, entry_name);
                assert!(
                    reason.len() < 64,
                    "Inflate reason for {entry_name} must be < 64 bytes, got {} bytes: {reason:?}",
                    reason.len()
                );
            }
            other => panic!("expected Error::Inflate for {entry_name}, got {other:?}"),
        }
    }
    assert_eq!(
        bad_archive
            .read("empty_deflate.bin")
            .expect("valid 0-byte DEFLATE stream")
            .as_slice(),
        b""
    );

    // 3. Non-UTF-8 central-directory entry names match `String::from_utf8_lossy`
    //    byte-for-byte with exact `String` capacity (`capacity() == len()`).
    let raw_names: &[&[u8]] = &[
        b"ets/\xFF/a.abc",
        b"\x80\x81\xFE\xFF",
        b"prefix_\xC0\xAF_overlong_\xE0\x80\xAF_end",
        b"incomplete_2_\xC2",
        b"incomplete_3_\xE0\xA0_mid_\xE4\xB8\xAD\xE6\x96\x87_\xF0\x90\x80",
        b"mixed_\xED\xA0\x80_surrogate_\xF0\x9F\x9A\x80_\xFF",
    ];
    let mut lossy_builder = StoredZipBuilder::new();
    for &raw_name in raw_names {
        lossy_builder.add_raw_entry(raw_name, erek_pkg::zip::METHOD_STORED, 0, 0, b"");
    }
    let lossy_zip = lossy_builder.into_bytes().expect("lossy zip");
    let lossy_archive = ZipArchive::open(&lossy_zip).expect("open lossy zip");
    assert_eq!(lossy_archive.len(), raw_names.len());
    let mut total_exact_lossy = 0u64;
    for (idx, &raw_name) in raw_names.iter().enumerate() {
        let meta = lossy_archive.entry_at(idx).expect("entry");
        let expected = String::from_utf8_lossy(raw_name);
        assert_eq!(meta.name.as_ref(), expected.as_ref());
        let Cow::Owned(ref owned_str) = meta.name else {
            panic!("invalid UTF-8 entry #{idx} must be Cow::Owned");
        };
        assert_eq!(
            owned_str.capacity(),
            owned_str.len(),
            "lossy entry #{idx} must allocate exact capacity without doubling overshoot"
        );
        total_exact_lossy += owned_str.len() as u64;
    }

    let exact_cd_budget = (raw_names.len() as u64) * (std::mem::size_of::<EntryMeta<'_>>() as u64)
        + total_exact_lossy;
    assert_eq!(
        PkgModule::extract_bounded(&lossy_zip, Limits::DEFAULT, exact_cd_budget - 1).unwrap_err(),
        Error::WorkingMemoryLimit {
            limit: exact_cd_budget - 1,
        }
    );
    assert_eq!(
        PkgModule::extract_bounded(&lossy_zip, Limits::DEFAULT, exact_cd_budget).unwrap_err(),
        Error::NoBytecodeEntry
    );
}

#[test]
fn eocd_selection_is_budget_independent_and_long_error_names_respect_working_budget() {
    let tiny_abc = panda_abc_payload([12, 0, 6, 0], 0x2A, 0);
    assert_eq!(tiny_abc.len(), 16);

    // 1a. Malformed position-consistent fake EOCD *after* the real EOCD in the
    //     archive comment must never mask `Error::WorkingMemoryLimit` with
    //     `Error::BadCentralDirectory`.
    let mut sixteen_entries = vec![ZipEntry::stored("module.json", STAGE_MODULE_JSON)];
    for idx in 0..15 {
        sixteen_entries.push(ZipEntry::stored(&format!("ets/m{idx:02}.abc"), &tiny_abc));
    }
    let comment_len = 22 + 4;
    let mut trailing_fake_eocd_comment = Vec::new();
    w32(&mut trailing_fake_eocd_comment, 0x0605_4B50);
    w16(&mut trailing_fake_eocd_comment, 0);
    w16(&mut trailing_fake_eocd_comment, 0);
    w16(&mut trailing_fake_eocd_comment, 1);
    w16(&mut trailing_fake_eocd_comment, 1);
    w32(&mut trailing_fake_eocd_comment, 16); // invalid 16-byte CD size for 1 entry
    w32(&mut trailing_fake_eocd_comment, 0);
    w16(&mut trailing_fake_eocd_comment, (comment_len - 22) as u16);
    trailing_fake_eocd_comment.extend_from_slice(b"PAD!");

    let with_trailing_fake = build_zip_ex(&sixteen_entries, &trailing_fake_eocd_comment, &[]);
    assert_eq!(
        PkgModule::extract_bounded(&with_trailing_fake.bytes, Limits::DEFAULT, 128).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 128 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&with_trailing_fake.bytes, Limits::DEFAULT, 64 * 1024)
            .expect("ample budget extracts all 15 modules")
            .len(),
        15
    );

    // 1b. Structurally valid 0-entry fake EOCD *before* the real central
    //     directory (in the signing-block region, with `comment_len` reaching
    //     EOF) must never take over when the real EOCD exceeds `max_working_bytes`.
    let base_built = build_zip(&sixteen_entries);
    let fake_empty_comment_len = u16::try_from(base_built.cd_size + 22).expect("fits u16");
    let mut earlier_empty_eocd = Vec::with_capacity(22);
    w32(&mut earlier_empty_eocd, 0x0605_4B50);
    w16(&mut earlier_empty_eocd, 0);
    w16(&mut earlier_empty_eocd, 0);
    w16(&mut earlier_empty_eocd, 0);
    w16(&mut earlier_empty_eocd, 0);
    w32(&mut earlier_empty_eocd, 0);
    w32(&mut earlier_empty_eocd, 0);
    w16(&mut earlier_empty_eocd, fake_empty_comment_len);

    let with_earlier_empty_eocd = build_zip_ex(&sixteen_entries, &[], &earlier_empty_eocd);
    assert_eq!(
        PkgModule::extract_bounded(&with_earlier_empty_eocd.bytes, Limits::DEFAULT, 128)
            .unwrap_err(),
        Error::WorkingMemoryLimit { limit: 128 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&with_earlier_empty_eocd.bytes, Limits::DEFAULT, 64 * 1024)
            .expect("ample budget still opens real 16-entry CD")
            .len(),
        15
    );

    // 2. Borrowed 16 KiB UTF-8 entry name failing `Encrypted`, `Inflate`,
    //    `CrcMismatch`, `UnsupportedMethod`, or `EntryTooLarge` under a 4 KiB
    //    budget returns `Error::WorkingMemoryLimit { limit: 4096 }` without
    //    cloning the 16 KiB name, and returns the full typed error under 128 KiB.
    let long_utf8_name = format!("{}.abc", "e".repeat(16 * 1024));

    let encrypted_zip = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::stored(&long_utf8_name, &tiny_abc).with_flags(0x1),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&encrypted_zip, Limits::DEFAULT, 4096).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4096 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&encrypted_zip, Limits::DEFAULT, 128 * 1024).unwrap_err(),
        Error::Encrypted {
            name: long_utf8_name.clone(),
        }
    );

    // Corrupt DEFLATE stream (fails in `peek_entry_prefix_with_working_budget`
    // both before `InflateState` under 4 KiB and *after* `InflateState` runs +
    // `drop(state)` under 48 KiB with a 52 KiB diagnostic name) AND corrupt
    // tail after valid magic prefix (fails in `read_entry_with_working_budget`).
    let make_corrupt_peek = |entry_name: &str| {
        let mut b = StoredZipBuilder::new();
        b.add_file("module.json", STAGE_MODULE_JSON)
            .expect("add module.json")
            .add_raw_entry(
                entry_name.as_bytes(),
                erek_pkg::zip::METHOD_DEFLATE,
                0,
                64,
                b"\xFF\xFF\xFF\xFF",
            );
        b.into_bytes().expect("serialize corrupt peek zip")
    };
    let corrupt_peek_zip = make_corrupt_peek(&long_utf8_name);
    assert_eq!(
        PkgModule::extract_bounded(&corrupt_peek_zip, Limits::DEFAULT, 4096).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4096 }
    );
    assert!(matches!(
        PkgModule::extract_bounded(&corrupt_peek_zip, Limits::DEFAULT, 128 * 1024),
        Err(Error::Inflate { ref name, .. }) if name == &long_utf8_name
    ));

    let name_52k = format!("{}.abc", "p".repeat(52 * 1024));
    let corrupt_peek_52k_zip = make_corrupt_peek(&name_52k);
    assert_eq!(
        PkgModule::extract_bounded(&corrupt_peek_52k_zip, Limits::DEFAULT, 48 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 48 * 1024 }
    );
    assert!(matches!(
        PkgModule::extract_bounded(&corrupt_peek_52k_zip, Limits::DEFAULT, 64 * 1024),
        Err(Error::Inflate { ref name, .. }) if name == &name_52k
    ));

    let valid_deflated_abc = miniz_oxide::deflate::compress_to_vec(&tiny_abc, 6);
    let name_32k = format!("{}.abc", "d".repeat(32 * 1024));
    let name_48k = format!("{}.abc", "f".repeat(48 * 1024));
    let make_undershort = |entry_name: &str| {
        let mut b = StoredZipBuilder::new();
        b.add_file("module.json", STAGE_MODULE_JSON)
            .expect("add module.json")
            .add_raw_entry(
                entry_name.as_bytes(),
                erek_pkg::zip::METHOD_DEFLATE,
                crc32(&tiny_abc),
                64, // inflates to 16 B (`PANDA\0\0\0` passes peek), fails `16 != CD 64` in `read_entry`
                &valid_deflated_abc,
            );
        b.into_bytes().expect("serialize undershort zip")
    };
    let undershort_32k = make_undershort(&name_32k);
    let undershort_48k = make_undershort(&name_48k);
    // Under a 44 KiB budget, `InflateState` (~38 KiB) fits during `peek` and
    // `read_entry`, and dropping `state` + `inflated` before diagnostic
    // construction allows the 32 KiB error name to fit (`<= 44 KiB`) while the
    // 48 KiB error name is rejected by `inflate_err_bounded`!
    assert!(matches!(
        PkgModule::extract_bounded(&undershort_32k, Limits::DEFAULT, 44 * 1024),
        Err(Error::Inflate { ref name, ref reason })
            if name == &name_32k && reason == "inflated size 16 != CD 64"
    ));
    assert_eq!(
        PkgModule::extract_bounded(&undershort_48k, Limits::DEFAULT, 44 * 1024).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 44 * 1024 }
    );

    let bad_crc_zip = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::stored(&long_utf8_name, &tiny_abc).with_crc(0xDEAD_BEEF),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&bad_crc_zip, Limits::DEFAULT, 4096).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4096 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&bad_crc_zip, Limits::DEFAULT, 128 * 1024).unwrap_err(),
        Error::CrcMismatch {
            name: long_utf8_name.clone(),
            expected: 0xDEAD_BEEF,
            actual: crc32(&tiny_abc),
        }
    );

    let bad_method_zip = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::raw(&long_utf8_name, &tiny_abc, 99),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&bad_method_zip, Limits::DEFAULT, 4096).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4096 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&bad_method_zip, Limits::DEFAULT, 128 * 1024).unwrap_err(),
        Error::UnsupportedMethod {
            name: long_utf8_name.clone(),
            method: 99,
        }
    );

    let small_payload_limits = Limits {
        max_entry_bytes: 8,
        max_total_bytes: 8,
    };
    let ok_crc_zip = build_zip(&[
        ZipEntry::stored("module.json", STAGE_MODULE_JSON),
        ZipEntry::stored(&long_utf8_name, &tiny_abc),
    ])
    .bytes;
    assert_eq!(
        PkgModule::extract_bounded(&ok_crc_zip, small_payload_limits, 4096).unwrap_err(),
        Error::WorkingMemoryLimit { limit: 4096 }
    );
    assert_eq!(
        PkgModule::extract_bounded(&ok_crc_zip, small_payload_limits, 128 * 1024).unwrap_err(),
        Error::EntryTooLarge {
            name: long_utf8_name,
        }
    );
}
