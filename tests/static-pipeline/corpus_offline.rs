//! Offline ArkTS 1.2 (`static_core` `0.1.0.7`) corpus gate (`#69` Checks 1 & 2):
//! 1. `ark_disasm` pandasm disassembly parity across all static `.abc` fixtures
//!    (governed by `disasm_entries` in `scripts/static-dream-divergences.json`).
//! 2. `lift_file` -> `verify_module` (`0` errors) across all static fixtures **plus
//!    `etsstdlib.abc`**, decompile `N20` determinism, and `CallGraph` + Rung-2 PTA.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use erek_abc::{Dialect, decode, decode_lazy};
use erek_abc_ir::lift::{LiftOptions, lift_file, lift_file_with_options};
use erek_analysis::callgraph::CallGraph;
use erek_analysis::dataflow::pta::{self, PtaConfig};
use erek_decompile::{EmitOptions, decompile_module};
use erek_ir::verify_module;
use rayon::prelude::*;

use crate::ledger::{load_static_ledgers, reconcile_ledger};
use crate::{load_static_index, repo_root, require_fixtures_strict, static_corpus_root};

fn first_diff(id: &str, ours: &[u8], reference: &[u8]) -> String {
    let pos = ours
        .iter()
        .zip(reference.iter())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| ours.len().min(reference.len()));
    let line_of = |bytes: &[u8]| {
        let start = bytes[..pos]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |i| i + 1);
        let end = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |i| pos + i);
        String::from_utf8_lossy(&bytes[start..end]).into_owned()
    };
    format!(
        "{id}: byte {pos} differs (ours={}B, ref={}B) | ours={:?} vs ref={:?}",
        ours.len(),
        reference.len(),
        line_of(ours),
        line_of(reference),
    )
}

#[test]
#[ignore = "requires hydrated static corpus (./scripts/fetch-corpus.sh static-all)"]
fn static_corpus_offline_gate() {
    let root = static_corpus_root();
    if !root.join("index.jsonl").is_file() {
        assert!(
            !require_fixtures_strict(),
            "EREK_REQUIRE_FIXTURES=1 but {} is missing",
            root.join("index.jsonl").display()
        );
        eprintln!(
            "skipping static_corpus_offline_gate: {} absent",
            root.display()
        );
        return;
    }

    let rows = load_static_index(&root);
    assert!(
        rows.len() >= 12,
        "expected at least 12 static .abc fixtures in index.jsonl, found {}",
        rows.len()
    );
    let (disasm_ledger, _) = load_static_ledgers(&repo_root());

    // 1. Per-fixture parallel sweep: decode -> pandasm byte parity -> lift -> verify_module -> decompile N20 -> CallGraph + Rung-2 PTA.
    let per_row: Vec<(String, Option<String>)> = rows
        .par_iter()
        .map(|row| {
            let src_path = root.join(&row.src_path);
            let abc_path = root.join(&row.abc_path);
            let pa_path = root.join(&row.pa_path);
            assert_eq!(
                row.version, "0.1.0.7",
                "{}: unexpected static bytecode version",
                row.id
            );
            assert!(
                src_path.is_file(),
                "{}: missing source fixture {}",
                row.id,
                src_path.display()
            );
            assert_eq!(row.abc_sha256.len(), 64, "{}: invalid abc_sha256", row.id);
            assert_eq!(row.pa_sha256.len(), 64, "{}: invalid pa_sha256", row.id);
            let abc_bytes = std::fs::read(&abc_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", abc_path.display()));
            assert_eq!(
                abc_bytes.len(),
                row.abc_size,
                "{}: abc_size mismatch",
                row.id
            );

            let file =
                decode(&abc_bytes).unwrap_or_else(|e| panic!("{}: decode failed: {e}", row.id));
            assert_eq!(
                file.dialect(),
                Some(Dialect::Static),
                "{}: expected Dialect::Static",
                row.id
            );

            let ref_pa = std::fs::read(&pa_path)
                .unwrap_or_else(|e| panic!("read {}: {e}", pa_path.display()));
            let fallback_basename = Path::new(&row.abc_path)
                .file_name()
                .and_then(|s| s.to_str())
                .expect("abc basename");
            let first_line = ref_pa
                .split(|&b| b == b'\n')
                .next()
                .and_then(|line| std::str::from_utf8(line).ok())
                .unwrap_or("");
            let source_name = first_line
                .strip_prefix("# source binary: ")
                .unwrap_or(fallback_basename);
            let ours_pa = erek_abc::pandasm::emit_file(&file, source_name);
            let dis_diff = (ours_pa != ref_pa).then(|| first_diff(&row.id, &ours_pa, &ref_pa));

            let ir =
                lift_file(&file).unwrap_or_else(|e| panic!("{}: lift_file failed: {e}", row.id));
            let vr = verify_module(&ir);
            assert!(
                vr.is_ok(),
                "{}: verify_module errors: {:?}",
                row.id,
                vr.errors
            );

            let d1 = decompile_module(&ir, &EmitOptions::default());
            let d2 = decompile_module(&ir, &EmitOptions::default());
            assert_eq!(
                d1.text, d2.text,
                "{}: non-deterministic decompile output (N20 violation)",
                row.id
            );
            assert!(
                !d1.text.trim().is_empty(),
                "{}: empty decompile output",
                row.id
            );

            let cg1 = CallGraph::build(&ir);
            let cg2 = CallGraph::build(&ir);
            assert_eq!(cg1, cg2, "{}: non-deterministic CallGraph", row.id);
            let _pta = pta::analyze(&ir, &cg1, &PtaConfig::default());

            (row.id.clone(), dis_diff)
        })
        .collect();

    let mut in_scope = BTreeSet::new();
    let mut dis_failures = BTreeMap::new();
    for (id, diff_opt) in per_row {
        in_scope.insert(id.clone());
        if let Some(detail) = diff_opt {
            dis_failures.insert(id, ("pandasm-diff".to_owned(), detail));
        }
    }
    let dis_violations = reconcile_ledger(&dis_failures, &disasm_ledger, &in_scope);
    assert!(
        dis_violations.is_empty(),
        "static pandasm disassembly parity violations ({}):\n{}",
        dis_violations.len(),
        dis_violations.join("\n")
    );

    // 2. Full `etsstdlib.abc` container decode, pandasm emission, parallel SSA lift, and `verify_module` (`0` errors)!
    let stdlib_path = root.join("etsstdlib.abc");
    assert!(
        stdlib_path.is_file(),
        "missing {} in static corpus",
        stdlib_path.display()
    );
    let stdlib_bytes: Arc<[u8]> = Arc::from(
        std::fs::read(&stdlib_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", stdlib_path.display())),
    );
    let stdlib_file = decode_lazy(stdlib_bytes).expect("decode_lazy etsstdlib.abc");
    assert_eq!(stdlib_file.dialect(), Some(Dialect::Static));
    let stdlib_pa = erek_abc::pandasm::emit_file(&stdlib_file, "etsstdlib.abc");
    let stdlib_pa_str = String::from_utf8_lossy(&stdlib_pa);
    assert!(
        stdlib_pa_str.contains(".language eTS"),
        "etsstdlib.abc pandasm missing `.language eTS`"
    );
    let stdlib_ir = lift_file_with_options(
        &stdlib_file,
        &LiftOptions {
            retain_tail_capacity: false,
            parallel: true,
            ..LiftOptions::default()
        },
    )
    .expect("lift etsstdlib.abc");
    assert!(
        stdlib_ir.functions.len() > 1_000,
        "expected >1,000 methods in etsstdlib.abc, got {}",
        stdlib_ir.functions.len()
    );
    let stdlib_vr = verify_module(&stdlib_ir);
    assert!(
        stdlib_vr.is_ok(),
        "etsstdlib.abc verify_module failed with {} errors (first 5: {:?})",
        stdlib_vr.errors.len(),
        &stdlib_vr.errors[..stdlib_vr.errors.len().min(5)]
    );

    eprintln!(
        "static_corpus_offline_gate: {} static fixtures + etsstdlib.abc ({} functions) passed disasm parity, lift, verify_module (0 errors), decompile N20, and CallGraph/PTA",
        rows.len(),
        stdlib_ir.functions.len()
    );
}
