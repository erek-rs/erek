//! Hermetic L1 integration tests for ArkTS 1.2 (`static_core`) static and
//! hybrid 1.1 + 1.2 container discovery (`ets/modules_static.abc`, canonical
//! Harmony ordering, `AbcDialectHint`, `UnpackedPackage` / `ModulePartition`
//! queries, and zero-recursion `ManifestSummary` ArkTS 1.2 fields).

use crate::common::{hermes_hbc_payload, panda_abc_payload};
use erek_pkg::{
    AbcDialectHint, BytecodeKind, ContainerKind, ManifestSummary, ModulePartition,
    StoredZipBuilder, UnpackedPackage, abc_modules, parse_manifest_summary, peek_abc_dialect,
    pkg_modules, unpack_and_partition,
};

#[test]
fn pure_static_0_1_0_7_hap_extracts_modules_static_abc_dialect_and_arkts_1_2_manifest() {
    let static_abc_v0107 = panda_abc_payload([0, 1, 0, 7], 0x57, 64);
    let manifest = br#"{
        "app": {
            "bundleName": "com.example.static12",
            "versionCode": 1000000
        },
        "module": {
            "name": "entry_static",
            "type": "entry",
            "arkTSMode": "static",
            "srcEntry": "./ets/entryability/EntryAbility.ets",
            "staticDepModuleInfos": [
                "@ohos/static_utils",
                {"moduleName": "shared_static", "versionCode": 1000000}
            ],
            "abilities": [
                {
                    "name": "EntryAbility",
                    "srcEntry": "./ets/entryability/SubAbility.ets"
                }
            ]
        }
    }"#;

    let mut builder = StoredZipBuilder::new();
    builder
        .add_file("module.json", manifest)
        .expect("add module.json")
        .add_file("ets/modules_static.abc", &static_abc_v0107)
        .expect("add ets/modules_static.abc");
    let hap_bytes = builder.into_bytes().expect("serialize pure static .hap");

    let expected_manifest = Some(ManifestSummary {
        module_name: Some("entry_static".to_string()),
        module_type: Some("entry".to_string()),
        is_stage_model: true,
        arkts_mode: Some("static".to_string()),
        src_entry: Some("./ets/entryability/EntryAbility.ets".to_string()),
        static_dep_modules: vec![
            "@ohos/static_utils".to_string(),
            "shared_static".to_string(),
        ],
    });

    // 1. OpenHarmony `abc_modules` path.
    let abc_mods = abc_modules(&hap_bytes).expect("abc_modules on pure static .hap");
    assert_eq!(abc_mods.len(), 1);
    assert_eq!(abc_mods[0].entry_name, "ets/modules_static.abc");
    assert_eq!(abc_mods[0].abc_dialect_hint(), Some(AbcDialectHint::Static));
    assert_eq!(abc_mods[0].manifest_summary(), expected_manifest);

    // 2. Unified `unpack_and_partition` / `pkg_modules` path.
    let UnpackedPackage {
        modules: pkg_mods,
        partition,
    } = unpack_and_partition(&hap_bytes).expect("unpack_and_partition pure static .hap");
    assert_eq!(pkg_mods.len(), 1);
    assert_eq!(pkg_mods[0].entry_name, "ets/modules_static.abc");
    assert_eq!(pkg_mods[0].kind, BytecodeKind::Abc);
    assert_eq!(pkg_mods[0].container_kind, ContainerKind::HarmonyModule);
    assert_eq!(pkg_mods[0].abc_dialect_hint(), Some(AbcDialectHint::Static));
    assert_eq!(pkg_mods[0].manifest_summary(), expected_manifest);

    assert!(partition.has_static_abc());
    assert!(!partition.has_dynamic_abc());
    assert!(!partition.is_hybrid_arkts_1_1_and_1_2());
    assert!(!partition.is_hybrid_abc_hbc());
    assert_eq!(
        partition,
        ModulePartition {
            abc_indices: vec![0],
            dynamic_abc_indices: Vec::new(),
            static_abc_indices: vec![0],
            hbc_indices: Vec::new(),
            hbc_delta_indices: Vec::new(),
        }
    );

    // Verify 0.0.0.5 and 0.0.0.6 static versions classify identically.
    for ver in [[0, 0, 0, 5], [0, 0, 0, 6]] {
        let payload = panda_abc_payload(ver, 0x56, 64);
        let mut hsp = StoredZipBuilder::new();
        hsp.add_file(
            "module.json",
            br#"{"module":{"name":"static_hsp","type":"shared","arkTSMode":"static"}}"#,
        )
        .expect("add module.json")
        .add_file("ets/modules_static.abc", &payload)
        .expect("add static abc");
        let hsp_bytes = hsp.into_bytes().expect("hsp bytes");
        let UnpackedPackage {
            modules: mods,
            partition: part,
        } = unpack_and_partition(&hsp_bytes).expect("unpack static hsp");
        assert_eq!(mods[0].abc_dialect_hint(), Some(AbcDialectHint::Static));
        assert!(part.has_static_abc());
        assert!(!part.has_dynamic_abc());
        assert!(!part.is_hybrid_arkts_1_1_and_1_2());
    }
}

#[test]
fn hybrid_1_1_and_1_2_hap_reorders_modules_abc_before_modules_static_abc_deterministically() {
    let dynamic_main = panda_abc_payload([12, 0, 6, 0], 0x11, 64);
    let static_main = panda_abc_payload([0, 1, 0, 7], 0x12, 64);
    let secondary_worker = panda_abc_payload([12, 0, 6, 0], 0x13, 64);
    let rnoh_guest = hermes_hbc_payload(96, false, 0x14, 64);

    let manifest = br#"{
        "module": {
            "name": "hybrid_entry",
            "type": "entry",
            "arkTSMode": "hybrid",
            "srcEntry": "./ets/entryability/EntryAbility.ets",
            "staticDepModuleInfos": ["shared_static"]
        }
    }"#;

    // Deliberately place secondary `.abc`, `.hbc`, AND `ets/modules_static.abc`
    // BEFORE `ets/modules.abc` in the ZIP central directory to verify canonical
    // N20 rank ordering:
    //   rank 0: `ets/modules.abc`
    //   rank 1: `ets/modules_static.abc`
    //   rank 2: remaining entries in central-directory order.
    let mut hap = StoredZipBuilder::new();
    hap.add_file("module.json", manifest)
        .expect("add module.json")
        .add_file("ets/workers/SyncWorker.abc", &secondary_worker)
        .expect("add worker.abc")
        .add_file("ets/modules_static.abc", &static_main)
        .expect("add ets/modules_static.abc before ets/modules.abc")
        .add_file("ets/modules.abc", &dynamic_main)
        .expect("add ets/modules.abc last");
    let hap_bytes = hap.into_bytes().expect("hybrid 1.1+1.2 .hap");

    // 1. `abc_modules` ordering & dialect hints.
    let abc_mods = abc_modules(&hap_bytes).expect("abc_modules on hybrid .hap");
    let abc_names: Vec<&str> = abc_mods.iter().map(|m| m.entry_name.as_str()).collect();
    assert_eq!(
        abc_names,
        [
            "ets/modules.abc",
            "ets/modules_static.abc",
            "ets/workers/SyncWorker.abc"
        ]
    );
    assert_eq!(
        abc_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert_eq!(abc_mods[1].abc_dialect_hint(), Some(AbcDialectHint::Static));
    assert_eq!(
        abc_mods[2].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );

    // 2. `pkg_modules` / `unpack_and_partition` ordering & hybrid query.
    let UnpackedPackage {
        modules: pkg_mods,
        partition,
    } = unpack_and_partition(&hap_bytes).expect("unpack_and_partition hybrid .hap");
    let pkg_names: Vec<&str> = pkg_mods.iter().map(|m| m.entry_name.as_str()).collect();
    assert_eq!(
        pkg_names,
        [
            "ets/modules.abc",
            "ets/modules_static.abc",
            "ets/workers/SyncWorker.abc"
        ]
    );
    assert_eq!(
        pkg_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert_eq!(pkg_mods[1].abc_dialect_hint(), Some(AbcDialectHint::Static));
    assert_eq!(
        pkg_mods[2].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert!(partition.has_dynamic_abc());
    assert!(partition.has_static_abc());
    assert!(partition.is_hybrid_arkts_1_1_and_1_2());
    assert!(!partition.is_hybrid_abc_hbc());
    assert_eq!(
        partition,
        ModulePartition {
            abc_indices: vec![0, 1, 2],
            dynamic_abc_indices: vec![0, 2],
            static_abc_indices: vec![1],
            hbc_indices: Vec::new(),
            hbc_delta_indices: Vec::new(),
        }
    );

    // 3. Triple-hybrid RNOH + ArkTS 1.1 + ArkTS 1.2 container (`rawfile` HBC placed first in CD).
    let mut triple_hap = StoredZipBuilder::new();
    triple_hap
        .add_file("module.json", manifest)
        .expect("add")
        .add_file("resources/rawfile/bundle.harmony.js", &rnoh_guest)
        .expect("add hbc first")
        .add_file("ets/modules_static.abc", &static_main)
        .expect("add static second")
        .add_file("ets/workers/SyncWorker.abc", &secondary_worker)
        .expect("add worker third")
        .add_file("ets/modules.abc", &dynamic_main)
        .expect("add dynamic main last");
    let triple_bytes = triple_hap.into_bytes().expect("triple .hap");
    let UnpackedPackage {
        modules: triple_mods,
        partition: triple_part,
    } = unpack_and_partition(&triple_bytes).expect("unpack triple .hap");
    let triple_names: Vec<&str> = triple_mods.iter().map(|m| m.entry_name.as_str()).collect();
    assert_eq!(
        triple_names,
        [
            "ets/modules.abc",
            "ets/modules_static.abc",
            "resources/rawfile/bundle.harmony.js",
            "ets/workers/SyncWorker.abc",
        ]
    );
    assert_eq!(triple_mods[2].abc_dialect_hint(), None);
    assert!(triple_part.is_hybrid_arkts_1_1_and_1_2());
    assert!(triple_part.is_hybrid_abc_hbc());
    assert_eq!(triple_part.dynamic_abc_indices, vec![0, 3]);
    assert_eq!(triple_part.static_abc_indices, vec![1]);
    assert_eq!(triple_part.hbc_indices, vec![2]);
}

#[test]
fn multi_module_app_with_dynamic_entry_hap_and_static_shared_hsp_detects_cross_module_hybrid() {
    let dynamic_entry_abc = panda_abc_payload([12, 0, 6, 0], 0x21, 64);
    let static_shared_abc = panda_abc_payload([0, 1, 0, 7], 0x22, 64);

    let mut entry_hap = StoredZipBuilder::new();
    entry_hap
        .add_file(
            "module.json",
            br#"{
                "module": {
                    "name": "entry",
                    "type": "entry",
                    "arkTSMode": "dynamic",
                    "srcEntry": "./ets/entryability/EntryAbility.ets",
                    "staticDepModuleInfos": [{"moduleName": "shared_static"}]
                }
            }"#,
        )
        .expect("add entry module.json")
        .add_file("ets/modules.abc", &dynamic_entry_abc)
        .expect("add entry ets/modules.abc");
    let entry_hap_bytes = entry_hap.into_bytes().expect("entry.hap bytes");

    let mut shared_static_hsp = StoredZipBuilder::new();
    shared_static_hsp
        .add_file(
            "module.json",
            br#"{
                "module": {
                    "name": "shared_static",
                    "type": "shared",
                    "arkTSMode": "static",
                    "srcEntry": "./ets/Index.ets"
                }
            }"#,
        )
        .expect("add hsp module.json")
        .add_file("ets/modules_static.abc", &static_shared_abc)
        .expect("add hsp ets/modules_static.abc");
    let shared_hsp_bytes = shared_static_hsp
        .into_bytes()
        .expect("shared_static.hsp bytes");

    let mut outer_app = StoredZipBuilder::new();
    outer_app
        .add_file(
            "pack.info",
            br#"{"summary":{"modules":[{"name":"entry"},{"name":"shared_static"}]}}"#,
        )
        .expect("add pack.info")
        .add_file("entry.hap", &entry_hap_bytes)
        .expect("add entry.hap")
        .add_file("shared_static.hsp", &shared_hsp_bytes)
        .expect("add shared_static.hsp");
    let app_bytes = outer_app.into_bytes().expect("multi-module .app bytes");

    let abc_mods = abc_modules(&app_bytes).expect("abc_modules on hybrid .app");
    assert_eq!(abc_mods.len(), 2);
    assert_eq!(abc_mods[0].container_path, ["entry.hap".to_string()]);
    assert_eq!(abc_mods[0].entry_name, "ets/modules.abc");
    assert_eq!(
        abc_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert_eq!(
        abc_mods[1].container_path,
        ["shared_static.hsp".to_string()]
    );
    assert_eq!(abc_mods[1].entry_name, "ets/modules_static.abc");
    assert_eq!(abc_mods[1].abc_dialect_hint(), Some(AbcDialectHint::Static));

    let UnpackedPackage {
        modules: pkg_mods,
        partition,
    } = unpack_and_partition(&app_bytes).expect("unpack_and_partition hybrid .app");
    assert_eq!(pkg_mods.len(), 2);
    assert_eq!(pkg_mods[0].container_kind, ContainerKind::HarmonyApp);
    assert_eq!(pkg_mods[0].container_path, ["entry.hap".to_string()]);
    assert_eq!(
        pkg_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert_eq!(
        pkg_mods[0].manifest_summary(),
        Some(ManifestSummary {
            module_name: Some("entry".to_string()),
            module_type: Some("entry".to_string()),
            is_stage_model: true,
            arkts_mode: Some("dynamic".to_string()),
            src_entry: Some("./ets/entryability/EntryAbility.ets".to_string()),
            static_dep_modules: vec!["shared_static".to_string()],
        })
    );

    assert_eq!(pkg_mods[1].container_kind, ContainerKind::HarmonyApp);
    assert_eq!(
        pkg_mods[1].container_path,
        ["shared_static.hsp".to_string()]
    );
    assert_eq!(pkg_mods[1].abc_dialect_hint(), Some(AbcDialectHint::Static));
    assert_eq!(
        pkg_mods[1].manifest_summary(),
        Some(ManifestSummary {
            module_name: Some("shared_static".to_string()),
            module_type: Some("shared".to_string()),
            is_stage_model: true,
            arkts_mode: Some("static".to_string()),
            src_entry: Some("./ets/Index.ets".to_string()),
            static_dep_modules: Vec::new(),
        })
    );

    assert!(partition.has_dynamic_abc());
    assert!(partition.has_static_abc());
    assert!(partition.is_hybrid_arkts_1_1_and_1_2());
    assert!(!partition.is_hybrid_abc_hbc());
    assert_eq!(partition.dynamic_abc_indices, vec![0]);
    assert_eq!(partition.static_abc_indices, vec![1]);
}

#[test]
fn quickfix_0_0_0_3_hqf_and_legacy_0_0_0_2_hap_classify_as_dynamic_never_static() {
    // 1. `0.0.0.3` quickfix `.hqf` -> `AbcDialectHint::DynamicModern` (never `Static`).
    let quickfix_abc = panda_abc_payload([0, 0, 0, 3], 0x33, 44);
    assert_eq!(
        peek_abc_dialect(&quickfix_abc),
        Some(AbcDialectHint::DynamicModern)
    );

    let mut hqf = StoredZipBuilder::new();
    hqf.add_file(
        "patch.json",
        br#"{"app":{"bundleName":"com.example.demo"},"module":{"name":"entry","type":"patch"}}"#,
    )
    .expect("add patch.json")
    .add_file("ets/modules.abc", &quickfix_abc)
    .expect("add 0.0.0.3 quickfix .abc");
    let hqf_bytes = hqf.into_bytes().expect("serialize .hqf");

    let hqf_abc_mods = abc_modules(&hqf_bytes).expect("abc_modules .hqf");
    assert_eq!(hqf_abc_mods.len(), 1);
    assert_eq!(
        hqf_abc_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert!(hqf_abc_mods[0].patch_json.is_some());

    let UnpackedPackage {
        modules: hqf_pkg_mods,
        partition: hqf_part,
    } = unpack_and_partition(&hqf_bytes).expect("unpack .hqf");
    assert_eq!(hqf_pkg_mods.len(), 1);
    assert_eq!(
        hqf_pkg_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicModern)
    );
    assert!(hqf_part.has_dynamic_abc());
    assert!(!hqf_part.has_static_abc());
    assert!(!hqf_part.is_hybrid_arkts_1_1_and_1_2());
    assert_eq!(hqf_part.dynamic_abc_indices, vec![0]);
    assert!(hqf_part.static_abc_indices.is_empty());

    // 2. `0.0.0.2` legacy `.hap` -> `AbcDialectHint::DynamicLegacy` (`has_dynamic_abc() == true`).
    let legacy_abc = panda_abc_payload([0, 0, 0, 2], 0x22, 44);
    let mut legacy_hap = StoredZipBuilder::new();
    legacy_hap
        .add_file(
            "config.json",
            br#"{"module":{"distro":{"moduleName":"fa_entry","moduleType":"entry"}}}"#,
        )
        .expect("add config.json")
        .add_file("assets/js/default/app.abc", &legacy_abc)
        .expect("add legacy 0.0.0.2 .abc");
    let legacy_bytes = legacy_hap.into_bytes().expect("legacy .hap");

    let UnpackedPackage {
        modules: legacy_mods,
        partition: legacy_part,
    } = unpack_and_partition(&legacy_bytes).expect("unpack legacy .hap");
    assert_eq!(
        legacy_mods[0].abc_dialect_hint(),
        Some(AbcDialectHint::DynamicLegacy)
    );
    assert!(legacy_part.has_dynamic_abc());
    assert!(!legacy_part.has_static_abc());
    assert!(!legacy_part.is_hybrid_arkts_1_1_and_1_2());
}

#[test]
fn deeply_nested_arkts_1_2_module_json_survives_256_kib_thread_stack() {
    let depth = 12_000usize;
    let mut deep_json = String::with_capacity(depth * 10 + 512);
    deep_json.push_str(r#"{"module":{"name":"deep_static","type":"entry","nested_meta":"#);
    for i in 0..depth {
        if i % 2 == 0 {
            deep_json.push('[');
        } else {
            deep_json.push_str(r#"{"m":"#);
        }
    }
    deep_json.push_str(r#""leaf""#);
    for i in (0..depth).rev() {
        if i % 2 == 0 {
            deep_json.push(']');
        } else {
            deep_json.push('}');
        }
    }
    deep_json.push_str(
        r#","arkTSMode":"static","srcEntry":"./ets/Main.ets","staticDepModuleInfos":["dep_str",{"extra":"#,
    );
    for _ in 0..2_000 {
        deep_json.push('[');
    }
    deep_json.push('0');
    for _ in 0..2_000 {
        deep_json.push(']');
    }
    deep_json.push_str(r#","moduleName":"dep_obj"}]}}"#);

    let static_abc = panda_abc_payload([0, 1, 0, 7], 0x7F, 64);
    let mut hap = StoredZipBuilder::new();
    hap.add_file("module.json", deep_json.as_bytes())
        .expect("add deep module.json")
        .add_file("ets/modules_static.abc", &static_abc)
        .expect("add static abc");
    let hap_bytes = hap.into_bytes().expect("deep static .hap");

    let handle = std::thread::Builder::new()
        .name("arkts12-256k-stack".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let expected = Some(ManifestSummary {
                module_name: Some("deep_static".to_string()),
                module_type: Some("entry".to_string()),
                is_stage_model: true,
                arkts_mode: Some("static".to_string()),
                src_entry: Some("./ets/Main.ets".to_string()),
                static_dep_modules: vec!["dep_str".to_string(), "dep_obj".to_string()],
            });

            assert_eq!(parse_manifest_summary(deep_json.as_bytes()), expected);

            let pkg_mods = pkg_modules(&hap_bytes).expect("pkg_modules on 256k stack");
            assert_eq!(pkg_mods.len(), 1);
            assert_eq!(pkg_mods[0].entry_name, "ets/modules_static.abc");
            assert_eq!(pkg_mods[0].abc_dialect_hint(), Some(AbcDialectHint::Static));
            assert_eq!(pkg_mods[0].manifest_summary(), expected);
        })
        .expect("spawn 256 KiB stack thread");

    handle.join().expect("256 KiB stack thread panicked");
}
