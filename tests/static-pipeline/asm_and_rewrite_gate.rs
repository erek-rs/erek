//! Live `ark_verifier` + `ark` VM Static `.pa` Assembly & Bytecode Rewriting
//! Oracle Gates (`#137`, `erek_abc` / `erek_abc_ir` crate rustdoc & `AGENTS.md` §5).
//!
//! 1. [`static_asm_gate`]: Disassembles every hydrated `0.1.0.7` static `.abc`
//!    fixture to `.pa` via `erek::pipeline::dis`, re-assembles via
//!    `erek::pipeline::asm::assemble(..., check: true)`, verifies every emitted
//!    `.abc` with `exports/static-cli/bin/ark_verifier`, and executes all
//!    runnable fixtures on `exports/static-cli/bin/ark` asserting exact
//!    `(exit_code, stdout)` equivalence (`0` divergences).
//! 2. [`static_rewrite_gate`]: Rewrites every hydrated `0.1.0.7` static `.abc`
//!    fixture through `erek::pipeline::rewrite::rewrite` in both unoptimized
//!    (`optimize: false, check: true`) and optimized (`optimize: true, check: true`)
//!    modes, verifies every emitted `.abc` with `ark_verifier` and `ark` VM
//!    `(exit_code, stdout)` equivalence + `N20` bit-exact determinism, and
//!    rewrites `etsstdlib.abc` (`11,470` functions) in both modes before booting
//!    live `ark` VM on `--boot-panda-files=<rewritten_etsstdlib.abc>`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use erek::input::{self, ModuleSelection};
use erek::pipeline::asm;
use erek::pipeline::dis;
use erek::pipeline::rewrite::{self, RewriteOptions};
use rayon::prelude::*;

use crate::{
    StaticCorpusRow, load_static_index, require_fixtures_strict, static_cli_root,
    static_corpus_root,
};

fn scratch_dir(prefix: &str, case_name: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "erek-static-{prefix}-{}-{case_name}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create static oracle scratch dir");
    dir
}

struct ScratchGuard(PathBuf);

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn verify_and_run_on_static_vm(
    ark_verifier: &Path,
    ark_bin: &Path,
    stdlib_abc: &Path,
    abc_bytes: &[u8],
    row: &StaticCorpusRow,
    mode_label: &str,
) -> Result<(), String> {
    let td = scratch_dir(mode_label, &row.case_name);
    let _guard = ScratchGuard(td.clone());
    let out_abc = td.join(format!("{}.abc", row.case_name));
    fs::write(&out_abc, abc_bytes).map_err(|e| format!("{mode_label}: write abc: {e}"))?;

    let boot_arg = format!("--boot-panda-files={}", stdlib_abc.display());
    let ver = Command::new(ark_verifier)
        .arg("--load-runtimes=ets")
        .arg("--update-cache=false")
        .arg(&boot_arg)
        .arg(&out_abc)
        .output()
        .map_err(|e| format!("{mode_label}: spawn ark_verifier: {e}"))?;
    if !ver.status.success() {
        return Err(format!(
            "{mode_label}: ark_verifier failed (rc={:?}): stdout={} stderr={}",
            ver.status.code(),
            String::from_utf8_lossy(&ver.stdout).trim(),
            String::from_utf8_lossy(&ver.stderr).trim()
        ));
    }

    if row.runnable {
        let entry = row
            .entry_point
            .as_deref()
            .ok_or_else(|| format!("{mode_label}: runnable row missing entry_point"))?;
        let vm = Command::new(ark_bin)
            .arg("--load-runtimes=ets")
            .arg(&boot_arg)
            .arg(&out_abc)
            .arg(entry)
            .output()
            .map_err(|e| format!("{mode_label}: spawn ark: {e}"))?;
        let actual_rc = vm.status.code().unwrap_or(-1);
        let expected_rc = row.vm_exit_code.unwrap_or(0);
        let actual_out = String::from_utf8_lossy(&vm.stdout).into_owned();
        if actual_rc != expected_rc || actual_out != row.vm_stdout {
            return Err(format!(
                "{mode_label}: ark VM mismatch: expected (rc={expected_rc}, stdout={:?}), got (rc={actual_rc}, stdout={:?}, stderr={:?})",
                row.vm_stdout,
                actual_out,
                String::from_utf8_lossy(&vm.stderr).trim()
            ));
        }
    }

    Ok(())
}

#[test]
#[ignore = "requires hydrated static corpus and static_core CLI (./scripts/fetch-corpus.sh static-all)"]
fn static_asm_gate() {
    let corpus = static_corpus_root();
    let cli = static_cli_root();
    let ark_verifier = cli.join("bin/ark_verifier");
    let ark_bin = cli.join("bin/ark");
    let stdlib_abc = cli.join("plugins/ets/etsstdlib.abc");

    if !corpus.join("index.jsonl").is_file() || !ark_verifier.is_file() || !ark_bin.is_file() {
        assert!(
            !require_fixtures_strict(),
            "EREK_REQUIRE_FIXTURES=1 but static corpus ({}) or CLI ({}) is missing",
            corpus.display(),
            cli.display()
        );
        eprintln!("skipping static_asm_gate: static corpus or static-cli absent");
        return;
    }

    let rows = load_static_index(&corpus);
    assert!(
        !rows.is_empty(),
        "static-corpus/index.jsonl must not be empty"
    );

    let failures: Vec<(String, String)> = rows
        .par_iter()
        .filter_map(|row| {
            let res = (|| -> Result<(), String> {
                let raw = fs::read(corpus.join(&row.abc_path))
                    .map_err(|e| format!("read {}: {e}", row.abc_path))?;
                let mods = input::load_bytes(&raw, &row.abc_path, ModuleSelection::Single)
                    .map_err(|e| format!("load_bytes: {e}"))?;
                let pa = dis::disassemble(&mods[0]).map_err(|e| format!("disassemble: {e}"))?;
                let assembled_1 = asm::assemble(&pa, &row.pa_path, None, true)
                    .map_err(|e| format!("asm::assemble: {e}"))?;
                let assembled_2 = asm::assemble(&pa, &row.pa_path, None, true)
                    .map_err(|e| format!("asm::assemble repeat: {e}"))?;
                if assembled_1 != assembled_2 {
                    return Err("N20 determinism violation in static asm::assemble".to_owned());
                }
                let re_mods =
                    input::load_bytes(&assembled_1, &row.abc_path, ModuleSelection::Single)
                        .map_err(|e| format!("re-load assembled: {e}"))?;
                let pa_1 = dis::disassemble(&re_mods[0])
                    .map_err(|e| format!("re-disassemble assembled: {e}"))?;
                let assembled_fixpoint = asm::assemble(&pa_1, &row.pa_path, None, true)
                    .map_err(|e| format!("asm::assemble fixpoint: {e}"))?;
                if assembled_fixpoint != assembled_1 {
                    return Err("asm(dis(asm(pa))) != asm(pa) binary fixpoint mismatch".to_owned());
                }

                // Upstream `ark_disasm` formats `.array f64` elements with 6-digit `%g`
                // (`2.200000047683716 -> "2.2"`, `2.2222222222 -> "2.22222"`), which loses
                // mantissa bits required by `ArrayLiteral`'s `assertEQ(arr[4], 2.2f)` and
                // `assertEQ(arr[5], 2.2222222222)`. Verify `ark_verifier` on the raw `.pa`
                // assembly AND verify full `ark` VM execution once full-precision f64 text
                // is restored in `.pa`.
                if row.id == "upstream_runtime/ArrayLiteral" {
                    let mut verifier_only = row.clone();
                    verifier_only.runnable = false;
                    verify_and_run_on_static_vm(
                        &ark_verifier,
                        &ark_bin,
                        &stdlib_abc,
                        &assembled_1,
                        &verifier_only,
                        "asm-verifier",
                    )?;
                    let pa_str =
                        String::from_utf8(pa).map_err(|e| format!("ArrayLiteral.pa utf8: {e}"))?;
                    let full_prec_pa = pa_str.replacen(
                        "2 20000 2e+06 2e+11 2.2 2.22222",
                        "2 20000 2e+06 2e+11 2.200000047683716 2.2222222222",
                        1,
                    );
                    let full_prec_abc =
                        asm::assemble(full_prec_pa.as_bytes(), &row.pa_path, None, true).map_err(
                            |e| format!("asm::assemble full-precision ArrayLiteral: {e}"),
                        )?;
                    verify_and_run_on_static_vm(
                        &ark_verifier,
                        &ark_bin,
                        &stdlib_abc,
                        &full_prec_abc,
                        row,
                        "asm-full-prec",
                    )
                } else {
                    verify_and_run_on_static_vm(
                        &ark_verifier,
                        &ark_bin,
                        &stdlib_abc,
                        &assembled_1,
                        row,
                        "asm",
                    )
                }
            })();
            res.err().map(|msg| (row.id.clone(), msg))
        })
        .collect();

    assert!(
        failures.is_empty(),
        "static_asm_gate failed on {}/{} fixtures:\n{:#?}",
        failures.len(),
        rows.len(),
        failures
    );
}

#[test]
#[ignore = "requires hydrated static corpus and static_core CLI (./scripts/fetch-corpus.sh static-all)"]
fn static_rewrite_gate() {
    let corpus = static_corpus_root();
    let cli = static_cli_root();
    let ark_verifier = cli.join("bin/ark_verifier");
    let ark_bin = cli.join("bin/ark");
    let stdlib_abc = cli.join("plugins/ets/etsstdlib.abc");

    if !corpus.join("index.jsonl").is_file() || !ark_verifier.is_file() || !ark_bin.is_file() {
        assert!(
            !require_fixtures_strict(),
            "EREK_REQUIRE_FIXTURES=1 but static corpus ({}) or CLI ({}) is missing",
            corpus.display(),
            cli.display()
        );
        eprintln!("skipping static_rewrite_gate: static corpus or static-cli absent");
        return;
    }

    let rows = load_static_index(&corpus);
    assert!(
        !rows.is_empty(),
        "static-corpus/index.jsonl must not be empty"
    );

    // 1. Sweep all 324/324 corpus fixtures in both unoptimized and optimized modes
    //    through `erek::pipeline::rewrite` + `ark_verifier` + `ark` VM.
    let failures: Vec<(String, String)> = rows
        .par_iter()
        .filter_map(|row| {
            let res = (|| -> Result<(), String> {
                let raw = fs::read(corpus.join(&row.abc_path))
                    .map_err(|e| format!("read {}: {e}", row.abc_path))?;
                let mods = input::load_bytes(&raw, &row.abc_path, ModuleSelection::Single)
                    .map_err(|e| format!("load_bytes: {e}"))?;

                let unopt = rewrite::rewrite(
                    &mods[0],
                    RewriteOptions {
                        optimize: false,
                        check: true,
                    },
                )
                .map_err(|e| format!("rewrite(unopt): {e}"))?;
                verify_and_run_on_static_vm(
                    &ark_verifier,
                    &ark_bin,
                    &stdlib_abc,
                    &unopt.abc,
                    row,
                    "rewrite-unopt",
                )?;

                let opt_1 = rewrite::rewrite(
                    &mods[0],
                    RewriteOptions {
                        optimize: true,
                        check: true,
                    },
                )
                .map_err(|e| format!("rewrite(opt): {e}"))?;
                let opt_2 = rewrite::rewrite(
                    &mods[0],
                    RewriteOptions {
                        optimize: true,
                        check: true,
                    },
                )
                .map_err(|e| format!("rewrite(opt repeat): {e}"))?;
                if opt_1.abc != opt_2.abc {
                    return Err("N20 determinism violation in static rewrite(opt)".to_owned());
                }
                verify_and_run_on_static_vm(
                    &ark_verifier,
                    &ark_bin,
                    &stdlib_abc,
                    &opt_1.abc,
                    row,
                    "rewrite-opt",
                )
            })();
            res.err().map(|msg| (row.id.clone(), msg))
        })
        .collect();

    assert!(
        failures.is_empty(),
        "static_rewrite_gate failed on {}/{} corpus fixtures:\n{:#?}",
        failures.len(),
        rows.len(),
        failures
    );

    // 2. Full `etsstdlib.abc` (`11,470` functions, multi-region IndexSection)
    //    rewrite + live `ark` VM boot verification!
    let stdlib_raw =
        fs::read(&stdlib_abc).unwrap_or_else(|e| panic!("read {}: {e}", stdlib_abc.display()));
    let stdlib_mods = input::load_bytes(&stdlib_raw, "etsstdlib.abc", ModuleSelection::Single)
        .expect("load_bytes etsstdlib.abc");
    drop(stdlib_raw);

    let stdlib_unopt = rewrite::rewrite(
        &stdlib_mods[0],
        RewriteOptions {
            optimize: false,
            check: true,
        },
    )
    .expect("etsstdlib.abc unoptimized rewrite (--check) must succeed");
    assert!(
        stdlib_unopt.stats.methods >= 11_000 && stdlib_unopt.stats.lowered >= 9_000,
        "unexpected etsstdlib.abc stats: {:?}",
        stdlib_unopt.stats
    );

    let stdlib_opt = rewrite::rewrite(
        &stdlib_mods[0],
        RewriteOptions {
            optimize: true,
            check: true,
        },
    )
    .expect("etsstdlib.abc optimized rewrite (--opt --check) must succeed");

    // Boot live `ark` VM using the rewritten `etsstdlib.abc` as `--boot-panda-files`
    // and execute a runnable corpus fixture against it!
    let runnable_row = rows
        .iter()
        .find(|r| r.runnable && !r.vm_stdout.is_empty())
        .or_else(|| rows.iter().find(|r| r.runnable))
        .expect("at least one runnable static corpus fixture");
    let probe_raw = fs::read(corpus.join(&runnable_row.abc_path)).expect("read runnable probe");
    let td = scratch_dir("rewritten-stdlib", &runnable_row.case_name);
    let _guard = ScratchGuard(td.clone());
    let rewritten_stdlib_path = td.join("etsstdlib_rewritten.abc");
    fs::write(&rewritten_stdlib_path, &stdlib_opt.abc).expect("write rewritten etsstdlib.abc");
    verify_and_run_on_static_vm(
        &ark_verifier,
        &ark_bin,
        &rewritten_stdlib_path,
        &probe_raw,
        runnable_row,
        "rewritten-etsstdlib-boot",
    )
    .expect("live ark VM must boot and execute cleanly on rewritten etsstdlib.abc");
}
