//! End-to-end OpenHarmony ArkTS 1.2 (`static_core` `0.1.0.7` / `ets2panda`) &
//! Hybrid 1.1 ↔ 1.2 (`es2abc` + `ets2panda`) oracle integration suite (`#69`, `#36`).
//!
//! Modules:
//! - `ledger`: self-cleaning divergence ledger (`scripts/static-dream-divergences.json`)
//!   reconciliation + hermetic L1 red-test guards.
//! - `corpus_offline` (`#[ignore]`): sweeps all hydrated `exports/static-corpus/`
//!   `.abc`/`.pa` fixtures + `etsstdlib.abc` through SHA-256 integrity, `ark_disasm`
//!   byte-identical disassembly parity, SSA `lift_file` + `verify_module` (`0` errors),
//!   decompile determinism (`N20`), and `CallGraph` + Rung-2 PTA.
//! - `dream_gate` (`#[ignore]`): sweeps all static `.abc` fixtures through
//!   `decode -> lift -> verify -> typed ArkTS 1.2 decompile -> ets2panda recompile ->
//!   ark_verifier -> ark VM stdout/exit-code equivalence`.
//! - `hybrid_taint_gate` (`#[ignore]`): sweeps real `es2abc` (1.1) + `ets2panda` (1.2)
//!   hybrid `.hap` packages (`ets/modules.abc` + `ets/modules_static.abc`) through
//!   whole-package cross-dialect `ESValue` taint analysis and witness path replay.
//! - `asm_and_rewrite_gate` (`#[ignore]`): sweeps all static `.abc` fixtures through
//!   `dis -> asm (--check) -> ark_verifier -> ark VM` (`static_asm_gate`) and
//!   `rewrite (optimize: false & true, --check) -> ark_verifier -> ark VM` plus full
//!   `etsstdlib.abc` (`11,470`-function) rewrite + live VM boot (`static_rewrite_gate`).

use std::path::{Path, PathBuf};

use serde::Deserialize;

mod asm_and_rewrite_gate;
mod corpus_offline;
mod dream_gate;
mod hybrid_taint_gate;
mod ledger;

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct StaticCorpusRow {
    pub id: String,
    pub suite: String,
    pub case_name: String,
    pub version: String,
    pub src_path: String,
    pub abc_path: String,
    pub abc_sha256: String,
    pub abc_size: usize,
    pub pa_path: String,
    pub pa_sha256: String,
    pub runnable: bool,
    pub entry_point: Option<String>,
    pub vm_exit_code: Option<i32>,
    pub vm_stdout: String,
}

pub(crate) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

pub(crate) fn static_corpus_root() -> PathBuf {
    std::env::var_os("EREK_STATIC_CORPUS_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("exports/static-corpus"))
}

pub(crate) fn static_cli_root() -> PathBuf {
    std::env::var_os("EREK_STATIC_CLI_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("exports/static-cli"))
}

pub(crate) fn require_fixtures_strict() -> bool {
    std::env::var("EREK_REQUIRE_FIXTURES").as_deref() == Ok("1")
}

pub(crate) fn load_static_index(root: &Path) -> Vec<StaticCorpusRow> {
    let idx_path = root.join("index.jsonl");
    let raw = std::fs::read_to_string(&idx_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", idx_path.display()));
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<StaticCorpusRow>(line)
                .unwrap_or_else(|e| panic!("parse index.jsonl row {line:?}: {e}"))
        })
        .collect()
}
