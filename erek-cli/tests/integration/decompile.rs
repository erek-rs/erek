//! `decompile` tests over a synthesized .abc (through the full
//! decode → lift → emit pipeline).

use crate::common;
use erek_cli::decompile::{self, DecompileOptions};
use erek_cli::input::{self, ModuleSelection};

fn module(bytes: &[u8], name: &str) -> erek_cli::input::InputModule {
    input::load_bytes(bytes, name, ModuleSelection::Single)
        .unwrap()
        .into_iter()
        .next()
        .unwrap()
}

#[test]
fn decompiles_a_bare_abc() {
    let m = module(&common::tiny_abc(), "modules.abc");
    let out = decompile::decompile(&m, DecompileOptions::default()).unwrap();
    assert!(
        out.text.contains("function func_main_0("),
        "expected the synthesized entry function in:\n{}",
        out.text
    );
    assert!(out.stats.functions >= 1);
}

#[test]
fn call_entry_flag_appends_the_entry_call() {
    let m = module(&common::tiny_abc(), "modules.abc");
    let plain = decompile::decompile(&m, DecompileOptions::default()).unwrap();
    let with_entry = decompile::decompile(
        &m,
        DecompileOptions {
            call_entry: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!plain.text.contains(".call(this)"));
    assert!(
        with_entry.text.contains(".call(this)"),
        "expected entry call in:\n{}",
        with_entry.text
    );
}

#[test]
fn decompiles_through_a_hap_container() {
    let hap = common::hap("entry", &common::tiny_abc());
    let m = module(&hap, "entry.hap");
    let out = decompile::decompile(&m, DecompileOptions::default()).unwrap();
    assert!(out.text.contains("function func_main_0("), "{}", out.text);
}

#[test]
fn write_all_lays_down_one_js_per_module() {
    let app = common::app(&[
        ("entry.hap", common::hap("entry", &common::tiny_abc())),
        ("phone.hap", common::hap("phone", &common::tiny_abc())),
    ]);
    let modules = input::load_bytes(&app, "bundle.app", ModuleSelection::All).unwrap();
    let dir = common::tempdir("decompile-all");
    let written = decompile::write_all(&modules, &dir, DecompileOptions::default()).unwrap();
    let names: Vec<&str> = written.iter().map(|w| w.module.as_str()).collect();
    assert_eq!(names, ["entry", "phone"]);
    for item in &written {
        let path = dir.join(format!("{}.js", item.module));
        assert_eq!(item.path, path);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(item.bytes, text.len());
        assert!(
            text.contains("function func_main_0("),
            "{}.js:\n{text}",
            item.module
        );
    }
}

#[test]
fn corrupt_abc_is_a_tool_error() {
    let bad = vec![0u8; 32];
    let m = module(&bad, "bad.abc");
    let err = decompile::decompile(&m, DecompileOptions::default()).unwrap_err();
    assert_eq!(err.exit_code(), 2);
}

#[test]
fn lift_failure_is_a_tool_error() {
    let m = module(&common::lift_fail_abc(), "liftfail.abc");
    let err = decompile::decompile(&m, DecompileOptions::default()).unwrap_err();
    assert_eq!(err.exit_code(), 2, "lift failure is a tool error");
    let msg = err.to_string();
    assert!(msg.contains("failed to lift"), "{msg}");
    assert!(msg.contains("jeqnull"), "{msg}");
}

#[test]
fn write_all_out_dir_occupied_by_a_file_is_a_tool_error() {
    let dir = common::tempdir("decompile-io-err");
    let occupied = dir.join("occupied");
    std::fs::write(&occupied, b"x").unwrap();
    let m = module(&common::tiny_abc(), "modules.abc");
    let err = decompile::write_all(&[m], &occupied, DecompileOptions::default()).unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(
        err.to_string().contains("cannot create output directory"),
        "{err}"
    );
}

#[test]
fn write_all_write_failure_is_a_tool_error() {
    // A directory squatting the <name>.js output path fails the write.
    let dir = common::tempdir("decompile-write-err");
    std::fs::create_dir_all(dir.join("modules.js")).unwrap();
    let m = module(&common::tiny_abc(), "modules.abc");
    let err = decompile::write_all(&[m], &dir, DecompileOptions::default()).unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("cannot write"), "{err}");
}

#[test]
fn write_all_aborts_the_batch_on_an_unliftable_module() {
    // [good, decode-ok/lift-fail]: the first module lands, the second
    // fails the decompile and the error aborts the batch.
    let good = module(&common::tiny_abc(), "good.abc");
    let bad = module(&common::lift_fail_abc(), "bad.abc");
    let dir = common::tempdir("decompile-batch-err");
    let err = decompile::write_all(&[good, bad], &dir, DecompileOptions::default()).unwrap_err();
    assert_eq!(err.exit_code(), 2);
    assert!(err.to_string().contains("failed to lift"), "{err}");
    assert!(dir.join("good.js").exists(), "the good module was written");
    assert!(!dir.join("bad.js").exists(), "the bad module was not");
}

#[test]
fn write_split_emits_js_and_ets_trees() {
    let m = module(&common::tiny_abc(), "modules.abc");
    let js_dir = common::tempdir("decompile-split-js");
    let js_stats =
        decompile::write_split(&m, &js_dir, DecompileOptions::default()).expect("write_split js");
    assert_eq!(js_stats.files, 1);
    assert!(js_stats.bytes > 0);
    assert!(js_dir.join("index.js").exists());

    let ets_dir = common::tempdir("decompile-split-ets");
    let ets_stats = decompile::write_split(
        &m,
        &ets_dir,
        DecompileOptions {
            arkui: true,
            ..Default::default()
        },
    )
    .expect("write_split ets");
    assert_eq!(ets_stats.files, 1);
    assert!(ets_dir.join("index.ets").exists());
}

#[test]
fn streaming_decompile_matches_in_memory_and_preserves_target_on_error() {
    let m = module(&common::tiny_abc(), "modules.abc");
    let opts = DecompileOptions {
        call_entry: true,
        ..Default::default()
    };
    let expected = decompile::decompile(&m, opts.clone())
        .expect("decompile")
        .text;

    let mut streamed = Vec::new();
    let n_writer =
        decompile::decompile_to_writer(&m, opts.clone(), &mut streamed).expect("to_writer");
    assert_eq!(n_writer, expected.len());
    assert_eq!(streamed, expected.as_bytes());

    let dir = common::tempdir("decompile-stream");
    let out_path = dir.join("modules.js");
    let n_path = decompile::decompile_to_path(&m, opts.clone(), &out_path).expect("to_path");
    assert_eq!(n_path, expected.len());
    assert_eq!(std::fs::read_to_string(&out_path).unwrap(), expected);

    let bad_decode = module(b"corrupt", "bad.abc");
    let missing = dir.join("never_created.js");
    assert!(decompile::decompile_to_path(&bad_decode, opts.clone(), &missing).is_err());
    assert!(
        !missing.exists(),
        "decode failure must not create an empty output file"
    );

    let bad_lift = module(&common::lift_fail_abc(), "liftfail.abc");
    assert!(decompile::decompile_to_path(&bad_lift, opts.clone(), &missing).is_err());
    assert!(
        !missing.exists(),
        "lift failure must not create an empty output file"
    );
    assert!(decompile::decompile_to_path(&bad_lift, opts, &out_path).is_err());
    assert_eq!(
        std::fs::read_to_string(&out_path).unwrap(),
        expected,
        "lift failure must not truncate an existing output file"
    );
}

#[test]
fn safe_join_enforces_portable_segment_rules_and_windows_device_names() {
    let root = common::tempdir("decompile-safe-join");
    for bad in [
        "",
        ".",
        "..",
        "a/../b.js",
        "/abs/path.js",
        "dir/",
        "a//b.js",
        "a\\b.js",
        "C:/foo.js",
        "pages/CON",
        "pages/con.js",
        "aux.config/index.js",
        "pages/LPT1.ets",
        "pages/COM9.ts",
        "pages/CONIN$.js",
        "pages/CONOUT$.js",
        "pages/trailing./index.js",
        "pages/trailing /index.js",
        "pages/bad*name.js",
        "pages/bad?name.js",
        "pages/ctrl\x7fname.js",
    ] {
        let err = decompile::safe_join(&root, bad).expect_err("unsafe path must be rejected");
        assert_eq!(err.exit_code(), 2, "bad={bad:?} -> {err}");
        assert!(
            err.to_string()
                .contains("refusing unsafe split output path"),
            "bad={bad:?} -> {err}"
        );
    }

    let ok = decompile::safe_join(&root, "com.example.app/pages/Index.ets")
        .expect("valid relative path must pass");
    assert_eq!(
        ok,
        root.join("com.example.app").join("pages").join("Index.ets")
    );
}

#[test]
fn decompile_to_writer_handles_broken_pipe_cleanly_and_reports_other_io_errors() {
    struct ErrWriter(std::io::ErrorKind);
    impl std::io::Write for ErrWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(self.0, "simulated stdout failure"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(self.0, "simulated stdout failure"))
        }
    }

    let m = module(&common::tiny_abc(), "modules.abc");
    let opts = DecompileOptions::default();

    assert_eq!(
        decompile::decompile_to_writer(&m, opts.clone(), ErrWriter(std::io::ErrorKind::BrokenPipe))
            .expect("BrokenPipe must return Ok"),
        0
    );

    let err =
        decompile::decompile_to_writer(&m, opts, ErrWriter(std::io::ErrorKind::PermissionDenied))
            .expect_err("non-BrokenPipe writer failure must return Err");
    assert_eq!(err.exit_code(), 2);
    assert!(
        err.to_string().contains("failed writing to stdout"),
        "{err}"
    );
}

#[test]
fn cli_decompile_name_cache_restores_paths_functions_and_properties() {
    use clap::Parser;
    use erek_cli::cli::Cli;

    let dir = common::tempdir("decompile-name-cache");
    let abc_path = dir.join("modules.abc");
    let nc_path = dir.join("nameCache.json");
    std::fs::write(&abc_path, common::obfuscated_abc()).unwrap();
    std::fs::write(&nc_path, common::OBFUSCATED_NAME_CACHE_JSON).unwrap();

    let nc = erek_cli::input::load_name_cache(&nc_path).expect("load_name_cache");
    let m = module(&common::obfuscated_abc(), "modules.abc");
    let mem = decompile::decompile(
        &m,
        DecompileOptions::default().with_name_cache(Some(std::sync::Arc::new(nc))),
    )
    .expect("decompile with name_cache");
    assert!(
        mem.text.contains("function sendCredentials("),
        "{}",
        mem.text
    );
    assert!(mem.text.contains(".secretToken = TAINT"), "{}", mem.text);

    // 1) Single-file CLI `-o <file> --name-cache <path>`
    let out_js = dir.join("restored.js");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        abc_path.to_str().unwrap(),
        "-o",
        out_js.to_str().unwrap(),
        "--name-cache",
        nc_path.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("single-file decompile --name-cache");
    let single_text = std::fs::read_to_string(&out_js).unwrap();
    assert!(
        single_text.contains("function sendCredentials("),
        "{single_text}"
    );
    assert!(
        single_text.contains(".secretToken = TAINT"),
        "{single_text}"
    );
    assert!(
        !single_text.contains("function g1("),
        "obfuscated identifier g1 must be restored:\n{single_text}"
    );
    let stdout_run = std::process::Command::new(env!("CARGO_BIN_EXE_erek"))
        .args([
            "decompile",
            abc_path.to_str().unwrap(),
            "--name-cache",
            nc_path.to_str().unwrap(),
        ])
        .output()
        .expect("spawn erek decompile stdout --name-cache");
    assert!(stdout_run.status.success());
    assert_eq!(
        String::from_utf8(stdout_run.stdout).unwrap(),
        single_text,
        "stdout streaming --name-cache must match -o file output byte-for-byte"
    );

    // 2) Split-modules CLI `--split-modules -o <dir> --name-cache <path>`
    let split_dir = dir.join("split_out");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        abc_path.to_str().unwrap(),
        "--split-modules",
        "-o",
        split_dir.to_str().unwrap(),
        "--name-cache",
        nc_path.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("split-modules decompile --name-cache");
    let restored_file = split_dir
        .join("com.example.app")
        .join("entry")
        .join("ets")
        .join("pages")
        .join("LoginPage.js");
    assert!(
        restored_file.exists(),
        "expected restored LoginPage.js at {}",
        restored_file.display()
    );
    assert!(
        !split_dir
            .join("com.example.app")
            .join("entry")
            .join("ets")
            .join("a")
            .join("b.js")
            .exists(),
        "obfuscated split path a/b.js must not be emitted"
    );
    let split_text = std::fs::read_to_string(&restored_file).unwrap();
    assert!(
        split_text.contains("function sendCredentials("),
        "{split_text}"
    );
    assert!(split_text.contains(".secretToken = TAINT"), "{split_text}");

    // 3) Hybrid RNOH `.hap` (`--all --name-cache`) symbolicates `.abc` and leaves `.hbc` untouched.
    let hybrid_hap = common::zip(&[
        ("module.json", &common::module_json("entry")),
        ("ets/modules.abc", &common::obfuscated_abc()),
        ("resources/rawfile/bundle.harmony.js", &common::tiny_hbc()),
    ]);
    let hybrid_path = dir.join("hybrid.hap");
    std::fs::write(&hybrid_path, hybrid_hap).unwrap();

    let hybrid_all_dir = dir.join("hybrid_all");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        hybrid_path.to_str().unwrap(),
        "--all",
        "-o",
        hybrid_all_dir.to_str().unwrap(),
        "--name-cache",
        nc_path.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("hybrid --all --name-cache");
    let entry_js = std::fs::read_to_string(hybrid_all_dir.join("entry.js")).unwrap();
    let hbc_js = std::fs::read_to_string(hybrid_all_dir.join("entry__bundle.harmony.js")).unwrap();
    assert!(entry_js.contains("sendCredentials") && entry_js.contains("secretToken"));
    assert!(hbc_js.contains("hbc-ok"));

    let hybrid_split_dir = dir.join("hybrid_split");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        hybrid_path.to_str().unwrap(),
        "--all",
        "--split-modules",
        "-o",
        hybrid_split_dir.to_str().unwrap(),
        "--name-cache",
        nc_path.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("hybrid --all --split-modules --name-cache");
    assert!(
        hybrid_split_dir
            .join("entry")
            .join("com.example.app")
            .join("entry")
            .join("ets")
            .join("pages")
            .join("LoginPage.js")
            .exists()
    );
    assert!(hybrid_split_dir.join("entry__bundle.harmony").exists());
}

#[test]
fn cli_decompile_name_cache_errors_exit_one_without_creating_empty_outputs() {
    use clap::Parser;
    use erek_cli::cli::Cli;

    let dir = common::tempdir("decompile-name-cache-err");
    let abc_path = dir.join("modules.abc");
    let hbc_path = dir.join("bundle.hbc");
    let valid_nc = dir.join("valid.json");
    let bad_nc = dir.join("malformed.json");
    let missing_nc = dir.join("missing.json");
    std::fs::write(&abc_path, common::obfuscated_abc()).unwrap();
    std::fs::write(&hbc_path, common::tiny_hbc()).unwrap();
    std::fs::write(&valid_nc, common::OBFUSCATED_NAME_CACHE_JSON).unwrap();
    std::fs::write(&bad_nc, "{not valid json").unwrap();

    for (tag, input, nc) in [
        ("missing", &abc_path, &missing_nc),
        ("malformed", &abc_path, &bad_nc),
        ("hbc", &hbc_path, &valid_nc),
    ] {
        let single_out = dir.join(format!("never_{tag}.js"));
        let cli = Cli::try_parse_from([
            "erek",
            "decompile",
            input.to_str().unwrap(),
            "-o",
            single_out.to_str().unwrap(),
            "--name-cache",
            nc.to_str().unwrap(),
        ])
        .unwrap();
        let err = erek_cli::run(cli).expect_err("must reject invalid --name-cache invocation");
        assert_eq!(err.exit_code(), 1, "tag={tag}: {err}");
        assert!(
            !single_out.exists(),
            "tag={tag}: error must never create empty output file {}",
            single_out.display()
        );

        let split_out = dir.join(format!("never_split_{tag}"));
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_erek"))
            .args([
                "decompile",
                input.to_str().unwrap(),
                "--split-modules",
                "-o",
                split_out.to_str().unwrap(),
                "--name-cache",
                nc.to_str().unwrap(),
            ])
            .output()
            .expect("spawn erek decompile");
        assert_eq!(
            out.status.code(),
            Some(1),
            "tag={tag} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty(), "tag={tag}: stdout must stay empty");
        assert!(
            !split_out.exists(),
            "tag={tag}: error must never create empty output directory {}",
            split_out.display()
        );
    }
}

#[test]
fn cli_decompile_guard_comments_flag_controls_elided_guard_output() {
    use clap::Parser;
    use erek::abc as erek_abc;
    use erek_abc::builder::CodeEntity;
    use erek_abc::isa::{Bytecode, EncodedCode, EntityId, Imm};
    use erek_abc::{AccessFlags, Builder, Type};
    use erek_cli::cli::Cli;

    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);
    let EncodedCode {
        code,
        inst_offsets: offsets,
    } = erek_abc::isa::encode(&[
        Bytecode::Ldai(Imm(0x2a)),
        Bytecode::ThrowUndefinedifholewithname(placeholder),
        Bytecode::Return,
    ])
    .unwrap();
    let method = b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 2, 3);
    let s_x = b.add_string("x");
    b.relocate_code_id(method, offsets[1], 0, CodeEntity::String(s_x))
        .unwrap();
    b.deduplicate();
    let abc = b.finalize().expect("elided-guard .abc must finalize");

    let dir = common::tempdir("decompile-guard-comments");
    let abc_path = dir.join("modules.abc");
    std::fs::write(&abc_path, &abc).unwrap();

    // 1) `erek decompile --help` documents `--guard-comments`.
    let help = std::process::Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["decompile", "--help"])
        .output()
        .expect("spawn erek decompile --help");
    assert!(help.status.success());
    let help_stdout = String::from_utf8(help.stdout).unwrap();
    assert!(
        help_stdout.contains("--guard-comments"),
        "expected --guard-comments in --help:\n{help_stdout}"
    );
    assert!(
        help_stdout
            .contains("Emit diagnostic /* elided ... */ guard comments in decompiled output"),
        "expected --guard-comments description in --help:\n{help_stdout}"
    );

    let body_without_header = |s: &str| -> String {
        s.lines()
            .filter(|line| !line.starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
    };

    // 2) Default `erek decompile` omits `/* elided ... */` guard comments in emitted code.
    let plain = std::process::Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["decompile", abc_path.to_str().unwrap()])
        .output()
        .expect("spawn erek decompile (default)");
    assert!(
        plain.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&plain.stderr)
    );
    assert!(plain.stderr.is_empty());
    let plain_stdout = String::from_utf8(plain.stdout).unwrap();
    let plain_body = body_without_header(&plain_stdout);
    assert!(
        plain_body.contains("function func_main_0(") && plain_body.contains("42"),
        "expected decompiled body in:\n{plain_stdout}"
    );
    assert!(
        !plain_body.contains("/* elided")
            && !plain_stdout.contains("/* elided ThrowUndefinedIfHoleWithName"),
        "default decompile must omit elided guard comments:\n{plain_stdout}"
    );

    // 3) `erek decompile --guard-comments` emits `/* elided ... */` comments on stdout.
    let with_guards = std::process::Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(["decompile", abc_path.to_str().unwrap(), "--guard-comments"])
        .output()
        .expect("spawn erek decompile --guard-comments");
    assert!(
        with_guards.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&with_guards.stderr)
    );
    assert!(with_guards.stderr.is_empty());
    let guard_stdout = String::from_utf8(with_guards.stdout).unwrap();
    let guard_body = body_without_header(&guard_stdout);
    assert!(
        guard_body.contains("/* elided")
            && guard_stdout.contains("/* elided ThrowUndefinedIfHoleWithName"),
        "--guard-comments must emit elided guard comments:\n{guard_stdout}"
    );

    // 4) `-o <file>` and `--split-modules -o <dir>` forward `guard_comments` identically.
    let out_file = dir.join("with_guards.js");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        abc_path.to_str().unwrap(),
        "--guard-comments",
        "-o",
        out_file.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("decompile --guard-comments -o");
    assert_eq!(std::fs::read_to_string(&out_file).unwrap(), guard_stdout);

    let split_plain_dir = dir.join("split_plain");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        abc_path.to_str().unwrap(),
        "--split-modules",
        "-o",
        split_plain_dir.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("decompile --split-modules (default)");
    let split_plain_index = std::fs::read_to_string(split_plain_dir.join("index.js")).unwrap();
    assert!(
        !body_without_header(&split_plain_index).contains("/* elided"),
        "--split-modules default must omit elided guard comments:\n{split_plain_index}"
    );

    let split_dir = dir.join("split_guards");
    let cli = Cli::try_parse_from([
        "erek",
        "decompile",
        abc_path.to_str().unwrap(),
        "--split-modules",
        "--guard-comments",
        "-o",
        split_dir.to_str().unwrap(),
    ])
    .unwrap();
    erek_cli::run(cli).expect("decompile --split-modules --guard-comments");
    let split_index = std::fs::read_to_string(split_dir.join("index.js")).unwrap();
    assert!(
        body_without_header(&split_index).contains("/* elided")
            && split_index.contains("/* elided ThrowUndefinedIfHoleWithName"),
        "--split-modules --guard-comments must emit elided guard comments:\n{split_index}"
    );
}
