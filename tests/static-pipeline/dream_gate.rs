//! Live `ets2panda` + `ark_verifier` + `ark` VM Static Dream Gate (`#69` Check 3).
//!
//! Pipeline for every static `.abc` fixture in `exports/static-corpus/index.jsonl`:
//! 1. Load via `erek::input::load_bytes` -> `erek::pipeline::decompile::decompile`
//!    (exercising the full production typed ArkTS 1.2 decompiler).
//! 2. Recompile emitted `<case_name>.ets` with `exports/static-cli/bin/ets2panda`
//!    (`--extension=ets --opt-level=2`) and verify with `ark_verifier`.
//! 3. For runnable cases (`row.runnable == true`), execute on `exports/static-cli/bin/ark`
//!    with `--load-runtimes=ets --boot-panda-files=<etsstdlib.abc>` and assert exact
//!    `(exit_code, stdout)` behavioral equivalence against the recorded VM ground truth.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use erek::input::{self, ModuleSelection};
use erek::pipeline::decompile::{self, DecompileOptions};
use rayon::prelude::*;
use serde::Serialize;

use crate::ledger::{load_static_ledgers, reconcile_ledger};
use crate::{
    StaticCorpusRow, load_static_index, repo_root, require_fixtures_strict, static_cli_root,
    static_corpus_root,
};

#[derive(Serialize)]
struct StaticDreamReport {
    total_cases: usize,
    runnable_cases: usize,
    passed: usize,
    documented_divergences: usize,
    by_suite: BTreeMap<String, usize>,
    divergence_classes: BTreeMap<String, usize>,
}

fn scratch_dir(case_name: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "erek-static-dream-{}-{case_name}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create static dream scratch dir");
    dir
}

struct ScratchGuard(PathBuf);

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

enum DreamVerdict {
    Passed,
    Diverged { class: String, detail: String },
}

/// Build a per-process isolated `arktsconfig.json` + `cacheDir` and run one
/// serial `ets2panda` warm-up before `par_iter()` so concurrent `ets2panda`
/// workers never race while populating `.etscache` stdlib declarations on a
/// cold CI runner (or collide on a shared `/tmp/erek-ets2panda-cache` across
/// OS users on multi-tenant hosts).
fn prepare_isolated_arktsconfig(cli_root: &Path, ets2panda: &Path) -> (ScratchGuard, PathBuf) {
    let dir = scratch_dir("__etscache_warmup");
    let guard = ScratchGuard(dir.clone());
    let base_cfg_path = cli_root.join("bin/arktsconfig.json");
    let raw_cfg = fs::read_to_string(&base_cfg_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", base_cfg_path.display()));
    let mut cfg: serde_json::Value = serde_json::from_str(&raw_cfg)
        .unwrap_or_else(|e| panic!("parse {}: {e}", base_cfg_path.display()));
    let abs_cli = fs::canonicalize(cli_root).unwrap_or_else(|_| cli_root.to_path_buf());
    let cache_dir = dir.join("cache");
    fs::create_dir_all(&cache_dir).expect("create isolated etscache dir");
    let opts = cfg
        .get_mut("compilerOptions")
        .and_then(serde_json::Value::as_object_mut)
        .expect("arktsconfig.json must contain compilerOptions object");
    opts.insert(
        "baseUrl".to_owned(),
        serde_json::Value::String(abs_cli.to_string_lossy().into_owned()),
    );
    opts.insert(
        "cacheDir".to_owned(),
        serde_json::Value::String(cache_dir.to_string_lossy().into_owned()),
    );

    let arktsconfig_path = dir.join("arktsconfig.json");
    fs::write(
        &arktsconfig_path,
        serde_json::to_string_pretty(&cfg).expect("serialize isolated arktsconfig"),
    )
    .expect("write isolated arktsconfig.json");

    let warmup_ets = dir.join("__warmup.ets");
    let warmup_abc = dir.join("__warmup.abc");
    fs::write(&warmup_ets, "function main(): void {}\n").expect("write warmup.ets");
    let warm = Command::new(ets2panda)
        .arg(format!("--arktsconfig={}", arktsconfig_path.display()))
        .arg("--extension=ets")
        .arg("--opt-level=2")
        .arg(format!("--output={}", warmup_abc.display()))
        .arg(&warmup_ets)
        .output()
        .unwrap_or_else(|e| panic!("spawn warmup {}: {e}", ets2panda.display()));
    assert!(
        warm.status.success() && warmup_abc.is_file(),
        "ets2panda stdlib cache warm-up failed: rc={:?} stdout={} stderr={}",
        warm.status.code(),
        String::from_utf8_lossy(&warm.stdout).trim(),
        String::from_utf8_lossy(&warm.stderr).trim()
    );
    (guard, arktsconfig_path)
}

fn evaluate_static_dream_row(
    corpus_root: &Path,
    ets2panda: &Path,
    arktsconfig: &Path,
    ark_verifier: &Path,
    ark_bin: &Path,
    stdlib_abc: &Path,
    row: &StaticCorpusRow,
) -> DreamVerdict {
    let abc_full = corpus_root.join(&row.abc_path);
    let decomp = catch_unwind(AssertUnwindSafe(|| -> Result<String, String> {
        let raw = fs::read(&abc_full).map_err(|e| format!("read: {e}"))?;
        let mods = input::load_bytes(&raw, &row.abc_path, ModuleSelection::Single)
            .map_err(|e| format!("load_bytes: {e}"))?;
        let out = decompile::decompile(&mods[0], DecompileOptions::default())
            .map_err(|e| format!("decompile: {e}"))?;
        Ok(out.text)
    }));

    let ets_text = match decomp {
        Ok(Ok(txt)) => txt,
        Ok(Err(e)) => {
            return DreamVerdict::Diverged {
                class: "pipeline-error".to_owned(),
                detail: e,
            };
        }
        Err(payload) => {
            let msg = payload
                .downcast::<String>()
                .map(|s| *s)
                .or_else(|e| e.downcast::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|_| "non-string panic".to_owned());
            return DreamVerdict::Diverged {
                class: "decompile-panic".to_owned(),
                detail: msg,
            };
        }
    };

    let td = scratch_dir(&row.case_name);
    let _guard = ScratchGuard(td.clone());
    // Use `<case_name>.ets` so `ets2panda` emits `<case_name>.ETSGLOBAL::main` matching `row.entry_point`.
    let ets_path = td.join(format!("{}.ets", row.case_name));
    let out_abc = td.join(format!("{}.abc", row.case_name));
    fs::write(&ets_path, &ets_text).expect("write decompiled .ets");

    let comp = Command::new(ets2panda)
        .arg(format!("--arktsconfig={}", arktsconfig.display()))
        .arg("--extension=ets")
        .arg("--opt-level=2")
        .arg(format!("--output={}", out_abc.display()))
        .arg(&ets_path)
        .output()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", ets2panda.display()));
    if !comp.status.success() || !out_abc.is_file() {
        let diag = format!(
            "rc={:?} stdout={} stderr={}",
            comp.status.code(),
            String::from_utf8_lossy(&comp.stdout).trim(),
            String::from_utf8_lossy(&comp.stderr).trim()
        );
        return DreamVerdict::Diverged {
            class: "compile-error".to_owned(),
            detail: diag,
        };
    }

    let boot_arg = format!("--boot-panda-files={}", stdlib_abc.display());
    let ver = Command::new(ark_verifier)
        .arg("--load-runtimes=ets")
        .arg(&boot_arg)
        .arg(&out_abc)
        .output()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", ark_verifier.display()));
    if !ver.status.success() {
        return DreamVerdict::Diverged {
            class: "verifier-error".to_owned(),
            detail: format!(
                "rc={:?} stderr={}",
                ver.status.code(),
                String::from_utf8_lossy(&ver.stderr).trim()
            ),
        };
    }

    if row.runnable {
        let entry = row
            .entry_point
            .as_deref()
            .expect("runnable row must record entry_point");
        let vm = Command::new(ark_bin)
            .arg("--load-runtimes=ets")
            .arg(&boot_arg)
            .arg(&out_abc)
            .arg(entry)
            .output()
            .unwrap_or_else(|e| panic!("spawn {}: {e}", ark_bin.display()));
        let actual_rc = vm.status.code().unwrap_or(-1);
        let expected_rc = row.vm_exit_code.unwrap_or(0);
        let actual_out = String::from_utf8_lossy(&vm.stdout).into_owned();
        if actual_rc != expected_rc || actual_out != row.vm_stdout {
            return DreamVerdict::Diverged {
                class: "behavior-mismatch".to_owned(),
                detail: format!(
                    "expected (rc={expected_rc}, stdout={:?}), got (rc={actual_rc}, stdout={:?}, stderr={:?})",
                    row.vm_stdout,
                    actual_out,
                    String::from_utf8_lossy(&vm.stderr).trim()
                ),
            };
        }
    }

    DreamVerdict::Passed
}

#[test]
#[ignore = "requires hydrated static corpus and static_core CLI (./scripts/fetch-corpus.sh static-all)"]
fn static_dream_gate() {
    let corpus = static_corpus_root();
    let cli = static_cli_root();
    let ets2panda = cli.join("bin/ets2panda");
    let ark_verifier = cli.join("bin/ark_verifier");
    let ark_bin = cli.join("bin/ark");
    let stdlib_abc = cli.join("plugins/ets/etsstdlib.abc");

    if !corpus.join("index.jsonl").is_file() || !ets2panda.is_file() {
        assert!(
            !require_fixtures_strict(),
            "EREK_REQUIRE_FIXTURES=1 but static corpus ({}) or CLI ({}) is missing",
            corpus.display(),
            cli.display()
        );
        eprintln!("skipping static_dream_gate: static corpus or static-cli absent");
        return;
    }

    let rows = load_static_index(&corpus);
    let (_, dream_ledger) = load_static_ledgers(&repo_root());
    let filter = std::env::var("EREK_STATIC_DREAM_FILTER").ok();
    let scoped: Vec<&StaticCorpusRow> = rows
        .iter()
        .filter(|r| filter.as_ref().is_none_or(|f| r.id.contains(f.as_str())))
        .collect();

    let (_etscache_guard, arktsconfig) = prepare_isolated_arktsconfig(&cli, &ets2panda);

    let verdicts: Vec<DreamVerdict> = scoped
        .par_iter()
        .map(|row| {
            evaluate_static_dream_row(
                &corpus,
                &ets2panda,
                &arktsconfig,
                &ark_verifier,
                &ark_bin,
                &stdlib_abc,
                row,
            )
        })
        .collect();

    let mut passed = 0usize;
    let mut by_suite: BTreeMap<String, usize> = BTreeMap::new();
    let mut divergence_classes: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed_failures: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut in_scope = BTreeSet::new();

    for (row, verdict) in scoped.iter().zip(verdicts) {
        in_scope.insert(row.id.clone());
        *by_suite.entry(row.suite.clone()).or_default() += 1;
        match verdict {
            DreamVerdict::Passed => passed += 1,
            DreamVerdict::Diverged { class, detail } => {
                *divergence_classes.entry(class.clone()).or_default() += 1;
                observed_failures.insert(row.id.clone(), (class, detail));
            }
        }
    }

    let report = StaticDreamReport {
        total_cases: scoped.len(),
        runnable_cases: scoped.iter().filter(|r| r.runnable).count(),
        passed,
        documented_divergences: observed_failures
            .keys()
            .filter(|id| dream_ledger.contains_key(*id))
            .count(),
        by_suite,
        divergence_classes,
    };
    let report_dir = repo_root().join("target/static-dream-gate");
    let _ = fs::create_dir_all(&report_dir);
    let _ = fs::write(
        report_dir.join("report.json"),
        serde_json::to_string_pretty(&report).expect("serialize report") + "\n",
    );

    let violations = reconcile_ledger(&observed_failures, &dream_ledger, &in_scope);
    eprintln!(
        "static_dream_gate: total={} runnable={} passed={} documented={} violations={}",
        report.total_cases,
        report.runnable_cases,
        report.passed,
        report.documented_divergences,
        violations.len()
    );
    assert!(
        violations.is_empty(),
        "static_dream_gate ledger violations ({}):\n{}",
        violations.len(),
        violations.join("\n")
    );
}
