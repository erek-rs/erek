//! `info` golden-output tests over a synthesized .abc.

use crate::common;
use erek_cli::info;
use erek_cli::input::{self, ModuleSelection};

fn report(verify: bool) -> info::InfoReport {
    let modules =
        input::load_bytes(&common::tiny_abc(), "modules.abc", ModuleSelection::Single).unwrap();
    info::report(&modules[0], verify).unwrap()
}

#[test]
fn text_report_is_the_golden_shape() {
    let text = info::render_text(&report(false));
    // tiny_abc: one class (the global class), one static method `f` with a
    // body, no fields.
    let expected_lines = [
        "module:          modules (modules.abc)",
        "classes:         1 (0 external)",
        "methods:         1 (1 with body)",
        "fields:          0",
        "debug infos:     0",
        "lossy strings:   0",
    ];
    for line in expected_lines {
        assert!(text.contains(line), "missing {line:?} in:\n{text}");
    }
    // Version/type values belong to the fixture; the fields must exist.
    assert!(text.contains("format version:  "), "{text}");
    assert!(text.contains("file type:       "), "{text}");
    assert!(text.contains("checksum:        0x"), "{text}");
    // No verify section without the flag.
    assert!(!text.contains("verify:"), "{text}");
}

#[test]
fn verify_appends_the_verdict() {
    let text = info::render_text(&report(true));
    assert!(
        text.contains("verify:          ok (1 methods, 1 instructions decoded)"),
        "{text}"
    );
}

#[test]
fn json_report_is_machine_readable() {
    let out = info::render(&[report(true)], true).unwrap();
    let value: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value["module"], "modules");
    assert_eq!(value["counts"]["methods"], 1);
    assert_eq!(value["counts"]["methods_with_body"], 1);
    assert_eq!(value["counts"]["fields"], 0);
    assert_eq!(value["verify"]["verdict"], "ok");
    assert_eq!(value["verify"]["methods_checked"], 1);
    assert!(value["format_version"].as_str().unwrap().contains('.'));
}

#[test]
fn json_multi_module_renders_an_array() {
    let reports = [report(false), report(false)];
    let out = info::render(&reports, true).unwrap();
    let value: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(value.as_array().unwrap().len(), 2);
}

#[test]
fn info_works_through_a_hap_container() {
    let hap = common::hap("entry", &common::tiny_abc());
    let modules = input::load_bytes(&hap, "entry.hap", ModuleSelection::Single).unwrap();
    let report = info::report(&modules[0], false).unwrap();
    assert_eq!(report.module, "entry");
    assert!(report.provenance.contains("entry.hap::ets/modules.abc"));
    assert_eq!(report.counts.methods, 1);
}

#[test]
fn corrupt_abc_is_a_tool_error() {
    let mut bad = common::tiny_abc();
    bad.truncate(16); // header prefix only: structurally undecodable
    let modules = input::load_bytes(&bad, "bad.abc", ModuleSelection::Single).unwrap();
    let err = info::report(&modules[0], false).unwrap_err();
    assert_eq!(err.exit_code(), 2, "decode failure is a tool error");
}

#[test]
fn static_version_header_reports_static_type() {
    let abc = common::tiny_static_abc();
    let modules = input::load_bytes(&abc, "static.abc", ModuleSelection::Single).unwrap();

    for verify in [false, true] {
        let report = info::report(&modules[0], verify).unwrap();
        assert_eq!(report.file_type, "static");
        assert_eq!(report.format_version, "0.1.0.7");
        let text = info::render_text(&report);
        assert!(text.contains("file type:       static"), "{text}");
        if verify {
            assert!(
                text.contains("verify:          ok (1 methods, 1 instructions decoded)"),
                "{text}"
            );
        }
    }

    // Overwriting a dynamic `.abc` header's version bytes (`12..16`) with
    // `0.1.0.7` must fail cleanly as a tool error rather than silently
    // decoding under the wrong container header / ISA.
    let mut patched = common::tiny_abc();
    patched[12..16].copy_from_slice(&[0, 1, 0, 7]);
    let bad_modules = input::load_bytes(&patched, "patched.abc", ModuleSelection::Single).unwrap();
    for verify in [false, true] {
        let err = info::report(&bad_modules[0], verify).unwrap_err();
        assert_eq!(
            err.exit_code(),
            2,
            "patched dynamic header must fail cleanly as a tool error (verify={verify})"
        );
    }
}

#[test]
fn hybrid_arkts_hap_orders_dynamic_before_static_across_info_and_dis() {
    use erek::abc::{AccessFlags, Builder, Bytecode, SourceLang, Type, isa};
    use erek::pkg::{MODULE_ABC, MODULE_JSON, MODULE_STATIC_ABC, StoredZipBuilder};
    use erek_cli::dis;

    let dyn_abc = {
        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        b.class_set_source_lang(cls, SourceLang::EcmaScript);
        let proto = b.create_proto(Type::Void, &[]);
        let (code, _) = isa::encode(&[Bytecode::Returnundefined]).unwrap();
        let main = b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 0, 3);
        b.method_set_source_lang(main, SourceLang::EcmaScript);
        b.deduplicate();
        b.finalize().unwrap()
    };
    let static_abc = common::tiny_static_abc();
    let manifest = common::module_json("entry");

    // Insert `ets/modules_static.abc` ahead of `ets/modules.abc` in the ZIP
    // central directory to verify canonical `[ets/modules.abc, ets/modules_static.abc]`
    // extraction ordering (`N20`).
    let mut zip = StoredZipBuilder::new();
    zip.add_file(MODULE_JSON, &manifest).unwrap();
    zip.add_file(MODULE_STATIC_ABC, &static_abc).unwrap();
    zip.add_file(MODULE_ABC, &dyn_abc).unwrap();
    let hap = zip.finish().unwrap();

    let modules = input::load_bytes(&hap, "hybrid.hap", ModuleSelection::All).unwrap();
    assert_eq!(modules.len(), 2);
    assert_eq!(
        [
            modules[0].provenance.as_str(),
            modules[1].provenance.as_str()
        ],
        [
            "hybrid.hap::ets/modules.abc",
            "hybrid.hap::ets/modules_static.abc",
        ]
    );
    assert_eq!(
        [modules[0].name.as_str(), modules[1].name.as_str()],
        ["entry", "entry__modules_static"]
    );

    let dyn_report = info::report(&modules[0], true).unwrap();
    assert_eq!(dyn_report.file_type, "dynamic");
    assert_eq!(dyn_report.verify.unwrap().verdict, "ok");

    let static_report = info::report(&modules[1], true).unwrap();
    assert_eq!(static_report.file_type, "static");
    assert_eq!(static_report.format_version, "0.1.0.7");
    assert_eq!(static_report.verify.unwrap().verdict, "ok");

    let dyn_pa = String::from_utf8(dis::disassemble(&modules[0]).unwrap()).unwrap();
    assert!(dyn_pa.contains("# source binary: modules.abc"), "{dyn_pa}");
    assert!(dyn_pa.contains(".language ECMAScript"), "{dyn_pa}");

    let static_pa = String::from_utf8(dis::disassemble(&modules[1]).unwrap()).unwrap();
    assert!(
        static_pa.contains("# source binary: modules_static.abc"),
        "{static_pa}"
    );
    assert!(static_pa.contains(".language eTS"), "{static_pa}");
    assert!(static_pa.contains("return.void"), "{static_pa}");
}

#[test]
fn trailing_bytes_past_the_declared_size_preserve_file_type() {
    // Trailing zero-padding past `header.file_size` (e.g. page-aligned `.abc`
    // container slices) is accepted by both `GetFileType` and `decode` (#91).
    let mut abc = common::tiny_abc();
    let declared = abc.len() as u32;
    abc.push(0);
    let modules = input::load_bytes(&abc, "padded.abc", ModuleSelection::Single).unwrap();
    let report = info::report(&modules[0], false).unwrap();
    assert_eq!(report.file_type, "dynamic");
    assert_eq!(report.header_size, declared);
    assert_eq!(report.input_bytes, declared as usize + 1);
}

#[test]
fn render_in_text_mode_produces_the_text_report() {
    let out = info::render(&[report(false)], false).unwrap();
    assert!(
        out.contains("module:          modules (modules.abc)"),
        "{out}"
    );
    assert!(out.contains("file type:       dynamic"), "{out}");
}

#[test]
fn report_zeropadded_matches_report() {
    let raw = common::tiny_abc();
    let modules = input::load_bytes(&raw, "modules.abc", ModuleSelection::Single).unwrap();
    let mut padded = raw.clone();
    padded.extend_from_slice(&[0u8; 16]);

    for verify in [false, true] {
        let expected = info::report(&modules[0], verify).unwrap();
        let actual = info::report_zeropadded("modules", "modules.abc", &padded, verify).unwrap();
        assert_eq!(actual.input_bytes, raw.len());
        assert_eq!(
            serde_json::to_value(&actual).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
    }

    // Missing zero-padding is rejected as a tool error (exit code 2).
    let err = info::report_zeropadded("modules", "modules.abc", &raw, false).unwrap_err();
    assert_eq!(err.exit_code(), 2);
}

#[test]
fn empty_zip_container_takes_container_path_in_info() {
    let empty_zip = common::zip(&[]);
    assert!(empty_zip.starts_with(b"PK\x05\x06"));
    assert!(input::is_container(&empty_zip));

    let dir = common::tempdir("info-empty-zip");
    let path = dir.join("empty.hap");
    std::fs::write(&path, &empty_zip).unwrap();

    let cli = <erek_cli::cli::Cli as clap::Parser>::try_parse_from([
        "erek",
        "info",
        path.to_str().unwrap(),
    ])
    .unwrap();
    let err = erek_cli::run(cli).unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(
        err.to_string()
            .contains("no .abc or .hbc bytecode entry found"),
        "{err}"
    );
}
