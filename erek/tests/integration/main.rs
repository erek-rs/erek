//! End-to-end hermetic L1 integration tests for the unified `erek` SDK facade (`ADR-27`, `#125`).
//!
//! Exercises `.abc` and `.hbc` (`v96`/`v99`) one-shot pipelines, `PoolConfig`
//! custom worker pools, `CollectedDiagnostics` forensic warning capture without
//! terminal writes, and hybrid RNOH `.hap` cross-VM taint pairing.

mod session;

use std::sync::Arc;

use erek::abc::{AccessFlags, Builder as AbcBuilder, SourceLang, Type};
use erek::abc_isa::{Bytecode, EncodedCode, EntityId, Imm, Reg as AbcReg};
use erek::hbc::{FunctionSpec, HbcBuilder};
use erek::hbc_isa::{HbcOp, HbcVersion, Reg as HbcReg};
use erek::model_ohos::NameCache;
use erek::pipeline::analyze::AnalyzeOptions;
use erek::pipeline::decompile::DecompileOptions;
use erek::pipeline::rewrite::RewriteOptions;
use erek::pipeline::taint::TaintOptions;
use erek::{
    CollectedDiagnostics, ErrorKind, ExecOptions, ModuleSelection, PayloadFormat, PoolConfig,
    analyze_bytes, classify_payload, decompile_bytes, decompile_split_bytes, disassemble_bytes,
    info_bytes, preset, rewrite_bytes, taint_bytes,
};

pub(crate) fn build_foldable_abc() -> Vec<u8> {
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    b.class_set_source_lang(cls, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let code = erek::abc_isa::encode(&[
        Bytecode::Ldai(Imm(19)),
        Bytecode::Sta(AbcReg(0)),
        Bytecode::Ldai(Imm(23)),
        Bytecode::Add2(Imm(0), AbcReg(0)),
        Bytecode::Return,
    ])
    .expect("encode abc")
    .code;
    b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 4, 3);
    b.deduplicate();
    b.finalize().expect("finalize abc")
}

pub(crate) fn build_simple_hbc() -> Vec<u8> {
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let global = b.add_string("global");
    let msg = b.add_string("hello-sdk");
    b.add_function(FunctionSpec::new(
        global,
        1,
        2,
        vec![
            HbcOp::LoadConstString {
                dst: HbcReg(0),
                str_id: msg,
            },
            HbcOp::Ret { value: HbcReg(0) },
        ],
    ));
    b.build().expect("build hbc")
}

#[test]
fn sdk_facade_reexports_all_12_crates_and_runs_abc_and_hbc_pipelines() {
    let abc = build_foldable_abc();
    assert!(matches!(classify_payload(&abc), PayloadFormat::Abc { .. }));

    let info_abc = info_bytes(&abc, "fold.abc", true).expect("info abc");
    assert_eq!(info_abc.verify.expect("verify").verdict, "ok");
    assert_eq!(info_abc.counts.methods_with_body, 1);

    let pa = disassemble_bytes(&abc, "fold.abc").expect("dis abc");
    let reassembled =
        erek::pipeline::asm::assemble(&pa, "fold.pa", None, true).expect("asm roundtrip");
    assert!(!reassembled.is_empty());

    let dec_abc = decompile_bytes(&abc, "fold.abc", DecompileOptions::default()).expect("dec abc");
    assert!(dec_abc.text.contains("func_main_0"), "{}", dec_abc.text);

    let an_abc = analyze_bytes(
        &abc,
        "fold.abc",
        AnalyzeOptions {
            callgraph: true,
            dominators: true,
            alias_rung: 2,
            pta_budget: None,
            name_cache: None,
        },
    )
    .expect("analyze abc");
    assert_eq!(an_abc.summary.functions, 1);
    assert!(an_abc.pta.is_some());

    let rw_abc = rewrite_bytes(
        &abc,
        "fold.abc",
        RewriteOptions {
            optimize: true,
            check: true,
        },
    )
    .expect("rewrite abc");
    assert!(rw_abc.stats.optimized_changed);
    assert!(rw_abc.stats.output_instructions > 0);
    let rw_abc_dec =
        decompile_bytes(&rw_abc.abc, "fold.abc", DecompileOptions::default()).expect("dec rw abc");
    assert!(rw_abc_dec.text.contains("42"), "{}", rw_abc_dec.text);

    let hbc = build_simple_hbc();
    assert_eq!(
        classify_payload(&hbc),
        PayloadFormat::Hbc { version: Some(96) }
    );
    let info_hbc = info_bytes(&hbc, "index.android.bundle", true).expect("info hbc");
    assert_eq!(info_hbc.file_type, "hermes");
    assert_eq!(info_hbc.format_version, "hbc-v96");

    let hasm = disassemble_bytes(&hbc, "index.android.bundle").expect("dis hbc");
    assert!(String::from_utf8_lossy(&hasm).contains("hello-sdk"));

    let dec_hbc = decompile_bytes(&hbc, "index.android.bundle", DecompileOptions::default())
        .expect("dec hbc");
    assert!(dec_hbc.text.contains("hello-sdk"), "{}", dec_hbc.text);

    let rw_hbc = rewrite_bytes(
        &hbc,
        "index.android.bundle",
        RewriteOptions {
            optimize: true,
            check: true,
        },
    )
    .expect("rewrite hbc");
    assert_eq!(
        classify_payload(&rw_hbc.abc),
        PayloadFormat::Hbc { version: Some(99) }
    );
}

#[test]
fn pool_config_and_collected_diagnostics_capture_forensic_warnings_cleanly() {
    assert_eq!(
        PoolConfig::new()
            .with_jobs(Some(0))
            .build_pool()
            .unwrap_err()
            .kind(),
        ErrorKind::User
    );

    let mut corrupt_hbc = build_simple_hbc();
    let last = corrupt_hbc.len() - 1;
    corrupt_hbc[last] ^= 0xff; // corrupt SHA-1 footer

    let modules =
        erek::input::load_bytes(&corrupt_hbc, "tampered.hbc", ModuleSelection::Single).unwrap();
    let mut diag = CollectedDiagnostics::with_timings();
    let pool = PoolConfig::new().with_jobs(Some(2));
    let dec = pool
        .install(|| {
            erek::pipeline::decompile::decompile_with_observer(
                &modules[0],
                DecompileOptions::default(),
                ExecOptions { forensic: true },
                &mut diag,
            )
        })
        .expect("forensic decompile must recover");
    assert!(dec.text.contains("hello-sdk"));
    assert!(
        diag.warnings.iter().any(|w| w.kind == "footer_hash"),
        "expected footer_hash warning in {:?}",
        diag.warnings
    );
    assert!(
        diag.warnings[0]
            .format_line()
            .starts_with("warning: tampered (tampered.hbc): forensic decode [footer_hash]:")
    );
    let phases: Vec<&str> = diag.timings.iter().map(|t| t.phase).collect();
    assert_eq!(phases, vec!["decode", "lift", "decompile"]);
    assert!(
        diag.timings[0]
            .format_line()
            .starts_with("timing: tampered: decode ")
            && diag.timings[0].format_line().ends_with("ms")
    );
}

#[test]
fn taint_bytes_supports_custom_toml_and_hybrid_container_linking() {
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    b.class_set_source_lang(cls, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);
    let EncodedCode {
        code,
        inst_offsets: offsets,
    } = erek::abc_isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder),
        Bytecode::Sta(AbcReg(0)),
        Bytecode::Tryldglobalbyname(Imm(1), placeholder),
        Bytecode::Callarg1(Imm(2), AbcReg(0)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let mh = b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 4, 3);
    let src_str = b.add_string("SRC");
    let sink_str = b.add_string("SINK");
    b.relocate_code_id(
        mh,
        offsets[0],
        0,
        erek::abc::builder::CodeEntity::String(src_str),
    )
    .unwrap();
    b.relocate_code_id(
        mh,
        offsets[2],
        0,
        erek::abc::builder::CodeEntity::String(sink_str),
    )
    .unwrap();
    b.deduplicate();
    let abc = b.finalize().unwrap();

    let cfg = preset::parse_taint_toml(
        r#"
        [[sources]]
        kind = "global_load"
        name = "SRC"

        [[sinks]]
        kind = "call"
        name = "SINK"
        "#,
    )
    .expect("parse taint toml");
    let rep =
        taint_bytes(&abc, "flow.abc", &TaintOptions::new(cfg.clone())).expect("taint_bytes abc");
    assert_eq!(rep.hits.len(), 1);
    assert_eq!(rep.hits[0].sink, "SINK");

    // Package `.abc` + `.hbc` into a hybrid RNOH `.hap` and verify `taint_bytes`
    // auto-links both VMs through `CompositePlatform`.
    let hbc = build_simple_hbc();
    let mut zip = erek::pkg::StoredZipBuilder::new();
    zip.add_file(
        "module.json",
        br#"{"app":{"bundleName":"com.example.sdk"},"module":{"name":"entry","type":"entry"}}"#,
    )
    .unwrap();
    zip.add_file("ets/modules.abc", &abc).unwrap();
    zip.add_file("resources/rawfile/bundle.harmony.js", &hbc)
        .unwrap();
    let hap = zip.finish().expect("finish zip");

    let mut hybrid_cfg = preset::rnoh_preset();
    hybrid_cfg.sources.extend(cfg.sources);
    hybrid_cfg.sinks.extend(cfg.sinks);
    let hybrid_rep = taint_bytes(&hap, "hybrid.hap", &TaintOptions::new(hybrid_cfg))
        .expect("taint_bytes hybrid hap");
    assert!(
        hybrid_rep.module.contains('+'),
        "expected linked module name, got {}",
        hybrid_rep.module
    );
    assert!(hybrid_rep.hits.iter().any(|h| h.sink == "SINK"));
}

#[test]
fn pandasm_fixtures_mirroring_erek_py_roundtrip_all_pipelines() {
    const FOLDABLE_PA: &[u8] = b"# source binary: fold.abc\n\n# ====================\n# LITERALS\n\n# ====================\n# RECORDS\n\n# ====================\n# METHODS\n\n.language ECMAScript\n.function any func_main_0(any a0, any a1, any a2) <static> {\n\tldai 0x13\n\tsta v0\n\tldai 0x17\n\tadd2 0x0, v0\n\treturn\n}\n\n# ====================\n# STRING\n\n";
    const TAINT_PA: &[u8] = b"# source binary: flow.abc\n\n# ====================\n# LITERALS\n\n# ====================\n# RECORDS\n\n# ====================\n# METHODS\n\n.language ECMAScript\n.function any func_main_0(any a0, any a1, any a2) <static> {\n\ttryldglobalbyname 0x0, \"SRC\"\n\tsta v0\n\ttryldglobalbyname 0x1, \"SINK\"\n\tcallarg1 0x2, v0\n\treturnundefined\n}\n\n# ====================\n# STRING\n\n[offset:0x40, name_value:SRC]\n[offset:0x50, name_value:SINK]\n";

    let fold_abc = erek::pipeline::asm::assemble(
        FOLDABLE_PA,
        "fold.pa",
        Some(erek::abc::Version::new(12, 0, 6, 0)),
        true,
    )
    .expect("assemble FOLDABLE_PA");
    let an = analyze_bytes(
        &fold_abc,
        "fold.abc",
        AnalyzeOptions {
            callgraph: true,
            dominators: true,
            alias_rung: 2,
            pta_budget: None,
            name_cache: None,
        },
    )
    .expect("analyze fold_abc");
    assert_eq!(an.summary.entry.as_deref(), Some("func_main_0"));

    let rw = rewrite_bytes(
        &fold_abc,
        "fold.abc",
        RewriteOptions {
            optimize: true,
            check: true,
        },
    )
    .expect("rewrite fold_abc");
    assert!(rw.stats.optimized_changed);
    assert!(
        decompile_bytes(&rw.abc, "fold.abc", DecompileOptions::default())
            .expect("decompile rewritten fold_abc")
            .text
            .contains("42")
    );

    let flow_abc =
        erek::pipeline::asm::assemble(TAINT_PA, "flow.pa", None, true).expect("assemble TAINT_PA");
    let cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n[[sinks]]\nkind = \"call\"\nname = \"SINK\"\n",
    )
    .unwrap();
    let rep = taint_bytes(&flow_abc, "flow.abc", &TaintOptions::new(cfg)).expect("taint flow_abc");
    assert_eq!(rep.hits.len(), 1);
    assert_eq!(rep.hits[0].sink, "SINK");
}

#[test]
fn name_cache_sdk_facade_restores_abc_and_rejects_hbc() {
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let rec = b.add_class("L&com.example.app/entry/ets/a/b&;");
    b.class_set_source_lang(rec, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);
    let EncodedCode {
        code: helper_code,
        inst_offsets: helper_off,
    } = erek::abc_isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder),
        Bytecode::Sta(AbcReg(0)),
        Bytecode::Createemptyobject,
        Bytecode::Sta(AbcReg(1)),
        Bytecode::Lda(AbcReg(0)),
        Bytecode::Stobjbyname(Imm(1), placeholder, AbcReg(1)),
        Bytecode::Lda(AbcReg(1)),
        Bytecode::Ldobjbyname(Imm(2), placeholder),
        Bytecode::Sta(AbcReg(2)),
        Bytecode::Tryldglobalbyname(Imm(3), placeholder),
        Bytecode::Callarg1(Imm(4), AbcReg(2)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let helper_mh = b.class_add_method(rec, "g1", proto, AccessFlags::STATIC, &helper_code, 6, 3);
    let src_s = b.add_string("SRC");
    let sink_s = b.add_string("SINK");
    let prop_a = b.add_string("a");
    b.relocate_code_id(
        helper_mh,
        helper_off[0],
        0,
        erek::abc::builder::CodeEntity::String(src_s),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[5],
        0,
        erek::abc::builder::CodeEntity::String(prop_a),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[7],
        0,
        erek::abc::builder::CodeEntity::String(prop_a),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[9],
        0,
        erek::abc::builder::CodeEntity::String(sink_s),
    )
    .unwrap();

    let EncodedCode {
        code: main_code,
        inst_offsets: main_off,
    } = erek::abc_isa::encode(&[
        Bytecode::Definefunc(Imm(0), placeholder, Imm(0)),
        Bytecode::Callarg0(Imm(1)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let main_mh = b.class_add_method(
        rec,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &main_code,
        4,
        3,
    );
    b.relocate_code_id(
        main_mh,
        main_off[0],
        0,
        erek::abc::builder::CodeEntity::Method(helper_mh),
    )
    .unwrap();
    b.deduplicate();
    let abc = b.finalize().unwrap();

    let nc = Arc::new(
        NameCache::from_json_str(
            r##"{
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": {
                "secretToken": "a"
            },
            "entry/src/main/ets/pages/LoginPage.ets": {
                "obfName": "entry/src/main/ets/a/b.ets",
                "IdentifierCache": {
                    "#sendCredentials:10:25": "g1"
                },
                "MemberMethodCache": {}
            }
        }"##,
        )
        .expect("parse NameCache"),
    );

    let dec = decompile_bytes(
        &abc,
        "modules.abc",
        DecompileOptions::default().with_name_cache(Some(Arc::clone(&nc))),
    )
    .expect("decompile with semantic name_cache");
    assert!(dec.text.contains("sendCredentials"), "{}", dec.text);
    assert!(dec.text.contains("secretToken"), "{}", dec.text);

    let dec_disp = decompile_bytes(
        &abc,
        "modules.abc",
        DecompileOptions::default().with_display_name_cache(Some(Arc::clone(&nc))),
    )
    .expect("decompile with display name_cache");
    assert!(
        dec_disp.text.contains("sendCredentials"),
        "{}",
        dec_disp.text
    );
    assert!(dec_disp.text.contains("secretToken"), "{}", dec_disp.text);

    let split = decompile_split_bytes(
        &abc,
        "modules.abc",
        DecompileOptions::default().with_name_cache(Some(Arc::clone(&nc))),
    )
    .expect("split decompile with name_cache");
    assert_eq!(split.files.len(), 1);
    assert!(
        split.files[0].rel_path.ends_with("pages/LoginPage.js"),
        "unexpected rel_path: {:?}",
        split.files[0].rel_path
    );

    let an = analyze_bytes(
        &abc,
        "modules.abc",
        AnalyzeOptions {
            callgraph: true,
            dominators: true,
            alias_rung: 1,
            pta_budget: None,
            name_cache: Some(Arc::clone(&nc)),
        },
    )
    .expect("analyze with name_cache");
    assert!(
        an.callgraph
            .as_ref()
            .unwrap()
            .functions
            .iter()
            .any(|f| f.function.contains("LoginPage.ets:sendCredentials")),
        "expected symbolicated function in callgraph: {:?}",
        an.callgraph
    );

    let cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n[[sinks]]\nkind = \"call\"\nname = \"SINK\"\n",
    )
    .unwrap();
    let taint_opts = TaintOptions::new(cfg).with_name_cache(Some(Arc::clone(&nc)));
    let taint_rep = taint_bytes(&abc, "modules.abc", &taint_opts).expect("taint with nc");
    assert_eq!(taint_rep.hits.len(), 1);
    assert!(
        taint_rep.hits[0]
            .seed
            .function_name
            .contains("LoginPage.ets"),
        "expected symbolicated seed function_name, got {}",
        taint_rep.hits[0].seed.function_name
    );

    // Reject `.hbc` with `ErrorKind::User`.
    let hbc = build_simple_hbc();
    assert_eq!(
        decompile_bytes(
            &hbc,
            "index.android.bundle",
            DecompileOptions::default().with_name_cache(Some(Arc::clone(&nc))),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::User
    );
    assert_eq!(
        decompile_bytes(
            &hbc,
            "index.android.bundle",
            DecompileOptions::default().with_display_name_cache(Some(Arc::clone(&nc))),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::User
    );
    assert_eq!(
        analyze_bytes(
            &hbc,
            "index.android.bundle",
            AnalyzeOptions::default().with_name_cache(Some(Arc::clone(&nc))),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::User
    );
    assert_eq!(
        taint_bytes(&hbc, "index.android.bundle", &taint_opts)
            .unwrap_err()
            .kind(),
        ErrorKind::User
    );
}

pub(crate) fn build_abc_two_sink_prop_a(record_desc: &str) -> Vec<u8> {
    let mut b = AbcBuilder::new();
    b.set_api(12, "");
    let rec = b.add_class(record_desc);
    b.class_set_source_lang(rec, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);
    let EncodedCode {
        code: helper_code,
        inst_offsets: helper_off,
    } = erek::abc_isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder),
        Bytecode::Sta(AbcReg(0)),
        Bytecode::Createemptyobject,
        Bytecode::Sta(AbcReg(1)),
        Bytecode::Lda(AbcReg(0)),
        Bytecode::Stobjbyname(Imm(1), placeholder, AbcReg(1)),
        Bytecode::Tryldglobalbyname(Imm(2), placeholder),
        Bytecode::Callarg1(Imm(3), AbcReg(1)),
        Bytecode::Tryldglobalbyname(Imm(4), placeholder),
        Bytecode::Callarg1(Imm(5), AbcReg(1)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let helper_mh = b.class_add_method(rec, "g1", proto, AccessFlags::STATIC, &helper_code, 6, 3);
    let src_s = b.add_string("SRC");
    let sink_s = b.add_string("SINK_ABC");
    let prop_a = b.add_string("a");
    b.relocate_code_id(
        helper_mh,
        helper_off[0],
        0,
        erek::abc::builder::CodeEntity::String(src_s),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[5],
        0,
        erek::abc::builder::CodeEntity::String(prop_a),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[6],
        0,
        erek::abc::builder::CodeEntity::String(sink_s),
    )
    .unwrap();
    b.relocate_code_id(
        helper_mh,
        helper_off[8],
        0,
        erek::abc::builder::CodeEntity::String(sink_s),
    )
    .unwrap();

    let EncodedCode {
        code: main_code,
        inst_offsets: main_off,
    } = erek::abc_isa::encode(&[
        Bytecode::Definefunc(Imm(0), placeholder, Imm(0)),
        Bytecode::Callarg0(Imm(1)),
        Bytecode::Returnundefined,
    ])
    .unwrap();
    let main_mh = b.class_add_method(
        rec,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &main_code,
        4,
        3,
    );
    b.relocate_code_id(
        main_mh,
        main_off[0],
        0,
        erek::abc::builder::CodeEntity::Method(helper_mh),
    )
    .unwrap();
    b.deduplicate();
    b.finalize().unwrap()
}

pub(crate) fn build_hbc_sink_prop_a() -> Vec<u8> {
    let mut b = HbcBuilder::new(HbcVersion::V96);
    let global = b.add_string("global");
    let src = b.add_string("SRC");
    let sink = b.add_string("SINK_HBC");
    let prop_a = b.add_string("a");
    let mut spec = FunctionSpec::new(
        global,
        1,
        6,
        vec![
            HbcOp::GetGlobalObject { dst: HbcReg(0) },
            HbcOp::TryGetById {
                dst: HbcReg(1),
                obj: HbcReg(0),
                cache_idx: 1,
                name_id: src,
            },
            HbcOp::NewObject { dst: HbcReg(2) },
            HbcOp::PutById {
                obj: HbcReg(2),
                value: HbcReg(1),
                cache_idx: 1,
                name_id: prop_a,
            },
            HbcOp::TryGetById {
                dst: HbcReg(3),
                obj: HbcReg(0),
                cache_idx: 2,
                name_id: sink,
            },
            HbcOp::LoadConstUndefined { dst: HbcReg(4) },
            HbcOp::Call2 {
                dst: HbcReg(5),
                callee: HbcReg(3),
                arg0: HbcReg(4),
                arg1: HbcReg(2),
            },
            HbcOp::Ret { value: HbcReg(4) },
        ],
    );
    spec.highest_read_cache_index = 2;
    spec.highest_write_cache_index = 1;
    b.add_function(spec);
    b.build().expect("build taint hbc")
}

#[test]
fn name_cache_taint_scopes_hybrid_non_composite_preset_and_multi_hit_unmatched_seeds() {
    let abc = build_abc_two_sink_prop_a("L&com.example.app/entry/ets/a/b&;");
    let hbc = build_hbc_sink_prop_a();

    let base_cfg = preset::parse_taint_toml(
        "[[sources]]\nkind = \"global_load\"\nname = \"SRC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK_ABC\"\n\
         [[sinks]]\nkind = \"call\"\nname = \"SINK_HBC\"\n",
    )
    .unwrap();

    // P1-1: multi-hit (`hits.len() == 2`) with PropertyCache-only NameCache
    // (`sym_funcs` entries are `None`) restores `.a` -> `.secretToken` without
    // falling back to per-hit whole-module recomputation.
    let prop_only_nc =
        Arc::new(NameCache::from_json_str(r#"{"PropertyCache":{"secretToken":"a"}}"#).unwrap());
    let multi_rep = taint_bytes(
        &abc,
        "modules.abc",
        &TaintOptions::new(base_cfg.clone()).with_name_cache(Some(Arc::clone(&prop_only_nc))),
    )
    .expect("multi-hit taint with prop-only NameCache");
    assert_eq!(multi_rep.hits.len(), 2);
    for hit in &multi_rep.hits {
        assert_eq!(hit.seed.function_name, "g1");
        assert!(
            hit.fact.ends_with(".secretToken"),
            "expected .secretToken in fact, got {}",
            hit.fact
        );
    }

    let full_nc = Arc::new(
        NameCache::from_json_str(
            r##"{
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": {
                "secretToken": "a"
            },
            "entry/src/main/ets/pages/LoginPage.ets": {
                "obfName": "entry/src/main/ets/a/b.ets",
                "IdentifierCache": {
                    "#sendCredentials:10:25": "g1"
                },
                "MemberMethodCache": {}
            }
        }"##,
        )
        .unwrap(),
    );

    // P1-3: uncovered `.abc` module (`har1`) does not get its `.a` facts renamed
    // by `entry`'s `PropertyCache`.
    let har_abc = build_abc_two_sink_prop_a("L&com.other.pkg/har1/ets/a/b&;");
    let har_rep = taint_bytes(
        &har_abc,
        "har1.abc",
        &TaintOptions::new(base_cfg.clone()).with_name_cache(Some(Arc::clone(&full_nc))),
    )
    .expect("uncovered har1 taint");
    assert_eq!(har_rep.hits.len(), 2);
    for hit in &har_rep.hits {
        assert_eq!(hit.seed.function_name, "g1");
        assert!(
            hit.fact.ends_with(".a"),
            "uncovered record must keep .a, got {}",
            hit.fact
        );
    }

    // P1-2 + module order: hybrid `.zip` with `.hbc` BEFORE `.abc` under non-composite
    // presets (`Ohos`, `Rn`) as well as composite `Rnoh` scopes `NameCache` strictly
    // to `.abc` hits and never rewrites `.hbc` seeds or `.a` property chains.
    let mut zip = erek::pkg::StoredZipBuilder::new();
    zip.add_file("00_bundle.hbc", &hbc).unwrap();
    zip.add_file("01_modules.abc", &abc).unwrap();
    let hybrid_zip = zip.finish().unwrap();

    for p in [
        preset::TaintPreset::Ohos,
        preset::TaintPreset::Rn,
        preset::TaintPreset::Rnoh,
    ] {
        let mut cfg = base_cfg.clone();
        preset::apply_preset(&mut cfg, p);
        let rep = taint_bytes(
            &hybrid_zip,
            "hybrid.zip",
            &TaintOptions::new(cfg).with_name_cache(Some(Arc::clone(&full_nc))),
        )
        .expect("hybrid taint with NameCache");
        let abc_hits: Vec<_> = rep.hits.iter().filter(|h| h.sink == "SINK_ABC").collect();
        let hbc_hits: Vec<_> = rep.hits.iter().filter(|h| h.sink == "SINK_HBC").collect();
        assert_eq!(abc_hits.len(), 2, "preset {p:?}");
        assert_eq!(hbc_hits.len(), 1, "preset {p:?}");
        for ah in abc_hits {
            assert!(
                ah.seed.function_name.contains("LoginPage.ets"),
                "preset {p:?}: {}",
                ah.seed.function_name
            );
            assert!(
                ah.fact.ends_with(".secretToken"),
                "preset {p:?}: {}",
                ah.fact
            );
        }
        assert_eq!(hbc_hits[0].seed.function_name, "global", "preset {p:?}");
        assert!(
            hbc_hits[0].fact.ends_with(".a"),
            "preset {p:?}: .hbc fact must not be rewritten by NameCache, got {}",
            hbc_hits[0].fact
        );
    }
}
