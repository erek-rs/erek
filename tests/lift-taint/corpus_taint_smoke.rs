//! Opt-in corpus print-sink smoke (task §7a; analysis-strategy §5.5
//! smoke tier): over all 1149 runtime-passed fixtures —
//!
//! 1. seed the configurable source (ALL params of `func_main_0`, the abc
//!    module entry point — documented in the README: the entry point's
//!    parameters are the corpus' uniform "environment input" stand-in,
//!    and every fixture has one),
//! 2. run the taint analysis with the top-20 builtin summaries and
//!    `print` as the sink,
//! 3. report the flows-into-print count + the miss-counter summary,
//! 4. run TWICE per fixture and assert identical reports
//!    (determinism).
//!
//! Run:
//!
//! ```text
//! cargo test -p erek-workspace --test lift-taint --release -- --ignored --nocapture corpus_taint_smoke
//! ```
//!
//! Migrated from `erek-taint/tests/corpus_taint_smoke.rs` to the root
//! package's `tests/lift-taint/` target; the shared helpers moved to the
//! root package's `tests/common/`.

use crate::common;

use erek_taint::{SinkSpec, SourceSpec, TaintConfig, TaintReport};
use rayon::prelude::*;

/// The smoke configuration (the documented source choice). A
/// sensitivity mode seeds ALL functions' params
/// (`EREK_TAINT_SMOKE_SOURCE=all-params`) — the positive control that
/// taint physically reaches `print` on real bytecode (the corpus
/// fixtures are self-contained and rarely route entry params into
/// `print`, so the registered config's flow count is legitimately low).
fn smoke_config() -> TaintConfig {
    // all-params sensitivity: `"*"` seeds every function's params (the
    // driver treats the name as a wildcard).
    let source_name = match std::env::var("EREK_TAINT_SMOKE_SOURCE").as_deref() {
        Ok("all-params") => "*",
        _ => "func_main_0",
    };
    TaintConfig {
        sources: vec![SourceSpec::FunctionParams {
            name: source_name.to_owned(),
            params: None, // all params — including params[0] = this
        }],
        sinks: vec![SinkSpec::Call {
            name: "print".to_owned(),
        }],
        builtin_summaries: true,
        // A/B/C switch (the probe runner's knob, mirrored): run the
        // smoke at a selected oracle rung for per-rung corpus numbers.
        alias_rung: match std::env::var("EREK_TAINT_RUNG").as_deref() {
            Ok("0") => 0,
            Ok("1") => 1,
            _ => 2,
        },
        ..TaintConfig::default()
    }
}

/// A name-resolved, comparable stats snapshot.
fn stats_snapshot(r: &TaintReport) -> String {
    format!("{:?}", r.stats)
}

/// One fixture's order-independent contribution to the smoke aggregate.
struct FixtureOut {
    relative: String,
    hits: usize,
    path_edges: usize,
    gap_resolved: usize,
    gap_unresolved: usize,
    lookups: usize,
    negative_cache_hits: usize,
    sites_body_step: usize,
    sites_native_keep: usize,
    sites_unknown: usize,
    misses: std::collections::BTreeMap<String, usize>,
    hits_by_name: std::collections::BTreeMap<String, usize>,
}

#[test]
#[ignore = "requires exported GHCR corpus and python3"]
fn taint_smoke_all_fixtures() {
    let root = common::corpus_root();
    let paths = common::runtime_passed_paths(&root);
    assert_eq!(
        paths.len(),
        1536,
        "expected the 1536 runtime-passed fixtures"
    );

    let config = smoke_config();
    // Parallel per-fixture taint runs (rayon): the per-fixture
    // determinism asserts stay inside the map; only order-independent
    // counts and name-keyed maps come back for the serial fold.
    let per_fixture: Vec<FixtureOut> = paths
        .par_iter()
        .map(|relative| {
            let module = common::lift_fixture(&root, relative);
            let a = erek_taint::run_taint(&module, &config);
            let b = erek_taint::run_taint(&module, &config);
            assert_eq!(
                a.hits.len(),
                b.hits.len(),
                "determinism (hit count): {relative}"
            );
            assert_eq!(a.hits, b.hits, "determinism (hits): {relative}");
            assert_eq!(
                stats_snapshot(&a),
                stats_snapshot(&b),
                "determinism (counters): {relative}"
            );
            assert_eq!(
                a.summaries_applied, b.summaries_applied,
                "determinism (applied summaries): {relative}"
            );
            FixtureOut {
                relative: relative.clone(),
                hits: a.hits.len(),
                path_edges: a.path_edges,
                gap_resolved: a.gap_sites_resolved,
                gap_unresolved: a.gap_sites_unresolved,
                lookups: a.stats.lookups,
                negative_cache_hits: a.stats.negative_cache_hits,
                sites_body_step: a.stats.sites_body_step,
                sites_native_keep: a.stats.sites_native_keep,
                sites_unknown: a.stats.sites_unknown,
                misses: a.summary_misses,
                hits_by_name: a.summary_hits,
            }
        })
        .collect();

    let mut total_hits = 0usize;
    let mut fixtures_with_flows = 0usize;
    let mut total_edges = 0usize;
    let mut gap_resolved = 0usize;
    let mut gap_unresolved = 0usize;
    let mut agg = erek_taint::RegistryStats::default();
    let mut miss_log: std::collections::BTreeMap<String, usize> = Default::default();
    let mut hit_log: std::collections::BTreeMap<String, usize> = Default::default();
    let mut hit_fixtures: Vec<(String, usize)> = Vec::new();

    for f in per_fixture {
        total_hits += f.hits;
        total_edges += f.path_edges;
        gap_resolved += f.gap_resolved;
        gap_unresolved += f.gap_unresolved;
        if f.hits > 0 {
            fixtures_with_flows += 1;
            hit_fixtures.push((f.relative, f.hits));
        }
        agg.lookups += f.lookups;
        agg.negative_cache_hits += f.negative_cache_hits;
        agg.sites_body_step += f.sites_body_step;
        agg.sites_native_keep += f.sites_native_keep;
        agg.sites_unknown += f.sites_unknown;
        for (name, n) in f.misses {
            *miss_log.entry(name).or_insert(0) += n;
        }
        for (name, n) in f.hits_by_name {
            *hit_log.entry(name).or_insert(0) += n;
        }
    }

    eprintln!("SMOKE fixtures=1536 fixtures_with_flows={fixtures_with_flows}");
    eprintln!("TAINT-FLOWS hits={total_hits}");
    eprintln!(
        "TAINT-COUNTERS lookups={} neg_cache_hits={} body_step={} native_keep={} unknown={}",
        agg.lookups,
        agg.negative_cache_hits,
        agg.sites_body_step,
        agg.sites_native_keep,
        agg.sites_unknown,
    );
    eprintln!("TAINT-PATH-EDGES total={total_edges}");
    eprintln!("TAINT-GAPS resolved={gap_resolved} unresolved={gap_unresolved}");
    // Top-N of the miss/hit logs to print (default 10 — the README's
    // quoted table). `EREK_TAINT_SMOKE_TOPN` widens the cut for
    // backlog-hygiene work (the miss log IS the summary backlog; the
    // full tail classifies the non-actionable entries).
    let topn: usize = std::env::var("EREK_TAINT_SMOKE_TOPN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let mut misses: Vec<(String, usize)> = miss_log.into_iter().collect();
    misses.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    eprintln!(
        "TAINT-SUMMARY-MISSES top{}={:?}",
        topn,
        &misses[..misses.len().min(topn)]
    );
    let mut hits: Vec<(String, usize)> = hit_log.into_iter().collect();
    hits.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    eprintln!(
        "TAINT-SUMMARY-HITS top{}={:?}",
        topn,
        &hits[..hits.len().min(topn)]
    );
    eprintln!("SMOKE-DETERMINISM runs=2 identical=true");
    assert!(agg.lookups > 0, "the corpus contains call sites");
    // W5 (q-P2) + #113 (`corpus-abc-v2`): across all 1,536 runtime-passed
    // fixtures, 1,530 have ZERO flows from `func_main_0` params (`[func,
    // new.target, this]`) into `print(...)`, while 2 upstream `moduletest`
    // scripts (`allocatearraybuffer` × 3 profiles: `const v36 = this.Atomics;
    // print(v36.and(v32, this, v36))`; `dataproperty` × 3 profiles:
    // `const o = { ...this }; print(JSON.stringify(o))`) genuinely read
    // top-level `this` (`a2`) and print derived values. Pin the exact
    // `(fixture, hit_count)` list so any false positive on the remaining
    // 1,530 fixtures (or missed true positive on these 6) fails CI.
    if std::env::var("EREK_TAINT_SMOKE_SOURCE").as_deref() != Ok("all-params") {
        let actual: Vec<(&str, usize)> =
            hit_fixtures.iter().map(|(p, n)| (p.as_str(), *n)).collect();
        let expected: &[(&str, usize)] = &[
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/allocatearraybuffer/allocatearraybuffer/baseline/input.abc",
                1,
            ),
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/allocatearraybuffer/allocatearraybuffer/debug-info/input.abc",
                1,
            ),
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/allocatearraybuffer/allocatearraybuffer/optimized/input.abc",
                1,
            ),
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/dataproperty/dataproperty/baseline/input.abc",
                2,
            ),
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/dataproperty/dataproperty/debug-info/input.abc",
                2,
            ),
            (
                "24.0.0.0/upstream/ets_runtime/test/moduletest/dataproperty/dataproperty/optimized/input.abc",
                2,
            ),
        ];
        assert_eq!(
            actual.as_slice(),
            expected,
            "corpus taint smoke: unexpected flow set against pinned true-positive table"
        );
    }
}

fn private_modules_abc_path() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("EREK_PRIVATE_FIXTURES_DIR") {
        return std::path::PathBuf::from(dir).join("modules.abc");
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("modules.abc")
}

fn require_private_fixtures() -> bool {
    std::env::var_os("EREK_REQUIRE_PRIVATE_FIXTURES").is_some_and(|v| v == "1")
}

#[test]
#[ignore = "requires private modules.abc fixture"]
fn modules_abc_ohos_prepared_and_pta_smoke() {
    let path = private_modules_abc_path();
    if !path.is_file() {
        assert!(
            !require_private_fixtures(),
            "EREK_REQUIRE_PRIVATE_FIXTURES=1 but modules.abc is absent at {}",
            path.display()
        );
        eprintln!(
            "skipping modules.abc ohos prepared+pta gate: {} absent",
            path.display()
        );
        return;
    }
    let start = std::time::Instant::now();
    let raw: std::sync::Arc<[u8]> =
        std::sync::Arc::from(std::fs::read(&path).expect("read modules.abc"));
    let file = erek_abc::decode_lazy(raw).expect("pure-Rust decode_lazy modules.abc");
    let config = erek_model_ohos::ohos_preset();
    let ir = erek_abc_ir::lift::lift_file_with_options(
        &file,
        &erek_abc_ir::lift::LiftOptions {
            retain_tail_capacity: config.lifecycle_harness,
            parallel: true,
            ..erek_abc_ir::lift::LiftOptions::default()
        },
    )
    .expect("parallel lift modules.abc");
    drop(file);

    // #71 / #74 / #75 / #76: zero-clone in-place harness append + context symbol
    // interning + explicit `harness_func` tracking.
    let prepared = erek_taint::PreparedModule::owned(ir, &config);
    let module = prepared.module();
    let links = prepared.links();
    let harness_fid = prepared.harness().and_then(|h| h.func);
    assert!(
        harness_fid.is_some(),
        "lifecycle_harness must synthesize an explicit harness_func on modules.abc (#75)"
    );
    assert!(
        (0..module.sym.len())
            .any(|i| module.sym.resolve(erek_ir::Sym::new(i as u32)) == Some("context")),
        "context symbol interned during harness append must persist on PreparedModule::module() (#74)"
    );

    // #78 / #84: CallGraph + root-sliced Rung-2 PTA must converge uncapped with bounded work.
    let bg = erek_analysis::callgraph::CallGraph::build_with_reactive(
        module,
        links,
        prepared.reactive_model(),
    );
    let pta_cfg = erek_analysis::dataflow::pta::PtaConfig {
        harness_func: harness_fid,
        reactive_model: Some(std::sync::Arc::clone(prepared.reactive_model())),
        canary_policy: erek_model_ohos::OhosChannels::CANARY_POLICY,
        ..Default::default()
    };
    let roots: Vec<erek_ir::FuncId> = harness_fid.into_iter().collect();
    let pta_out = erek_analysis::dataflow::pta::analyze_with_links_and_roots(
        module,
        links,
        &bg,
        &pta_cfg,
        Some(&roots),
    );
    assert!(
        !pta_out.stats().capped,
        "harness-rooted Rung-2 PTA on modules.abc must finish uncapped"
    );
    assert!(
        pta_out.stats().activations > 0 && pta_out.stats().activations < 500_000,
        "modules.abc Rung-2 PTA activation budget regressed: {}",
        pta_out.stats().activations
    );
    let elapsed = start.elapsed();
    eprintln!(
        "MODULES-ABC-OHOS-PREPARED-PTA funcs={} pta_activations={} elapsed={elapsed:?}",
        module.functions.len(),
        pta_out.stats().activations,
    );
}

/// Whole-module Rung-2 PTA + sparse `ClosedDispatchIndex` convergence +
/// bounded `10M`-step Two-Phase IFDS scale gate on `modules.abc` (`58,699`
/// functions, `< 8 GiB` RSS under `28 GiB` `erek.slice`, `#166`).
#[test]
#[ignore = "requires private modules.abc fixture"]
fn modules_abc_ohos_taint_closed_dispatch_and_bounded_ifds_gate() {
    let path = private_modules_abc_path();
    if !path.is_file() {
        assert!(
            !require_private_fixtures(),
            "EREK_REQUIRE_PRIVATE_FIXTURES=1 but modules.abc is absent at {}",
            path.display()
        );
        eprintln!(
            "skipping modules.abc bounded IFDS taint gate: {} absent",
            path.display()
        );
        return;
    }
    let start = std::time::Instant::now();
    let raw: std::sync::Arc<[u8]> =
        std::sync::Arc::from(std::fs::read(&path).expect("read modules.abc"));
    let file = erek_abc::decode_lazy(raw).expect("pure-Rust decode_lazy modules.abc");
    let mut config = erek_model_ohos::ohos_preset();
    config.ifds_step_budget = Some(10_000_000);
    let ir = erek_abc_ir::lift::lift_file_with_options(
        &file,
        &erek_abc_ir::lift::LiftOptions {
            retain_tail_capacity: config.lifecycle_harness,
            parallel: true,
            ..erek_abc_ir::lift::LiftOptions::default()
        },
    )
    .expect("parallel lift modules.abc");
    drop(file);

    let prepared = erek_taint::PreparedModule::owned(ir, &config);
    let report = erek_taint::run_taint_prepared(&prepared, &config);
    let elapsed = start.elapsed();

    assert_eq!(
        report.alias_rung_used, 2,
        "whole-module adaptive Rung-2 PTA must converge uncapped on modules.abc (#98)"
    );
    assert!(
        !report.pta_root_sliced,
        "modules.abc Rung-2 PTA must run whole-module rather than 2-hop root-sliced (#98)"
    );
    assert_eq!(
        report.closed_dispatch_status,
        erek_taint::driver::ClosedDispatchStatus::Converged,
        "modules.abc sparse ClosedDispatchIndex must converge without budget fallback (#166)"
    );
    assert!(
        report.hits.len() >= 150,
        "modules.abc 10M-step OHOS preset taint gate must retain true sink hits, got {}",
        report.hits.len()
    );
    for hit in &report.hits {
        if let erek_taint::TaintBase::Global(sym) = hit.fact.base {
            assert!(
                prepared.module().sym.resolve(sym).is_some(),
                "every Global(sym) in SinkHit must resolve in PreparedModule::module() (#74)"
            );
        }
    }
    eprintln!(
        "MODULES-ABC-OHOS-TAINT-10M funcs={} hits={} path_edges={} ifds_steps={} alias_rung={} elapsed={elapsed:?}",
        prepared.module().functions.len(),
        report.hits.len(),
        report.path_edges,
        report.ifds_steps,
        report.alias_rung_used,
    );
}

/// Full unbounded IFDS taint gate on `modules.abc` (`58,699` functions);
/// validates `#97` (ArkUI `@State`/`ObservedProperty*PU` + `ClosedDispatchIndex`),
/// `#98` (whole-module adaptive Rung-2 PTA), `#99` (Root-SCC `Zero` seeding +
/// `S_corridor_safe` Two-Phase IFDS + `IfdsConfig::step_budget`), and `#100`
/// (non-throwing `Exceptional` CFG edge pruning + `CoroutineIndex`).
#[test]
#[ignore = "requires private modules.abc fixture"]
fn modules_abc_ohos_taint_full_ifds_gate() {
    let path = private_modules_abc_path();
    if !path.is_file() {
        assert!(
            !require_private_fixtures(),
            "EREK_REQUIRE_PRIVATE_FIXTURES=1 but modules.abc is absent at {}",
            path.display()
        );
        eprintln!(
            "skipping modules.abc full IFDS taint gate: {} absent",
            path.display()
        );
        return;
    }
    let start = std::time::Instant::now();
    let raw: std::sync::Arc<[u8]> =
        std::sync::Arc::from(std::fs::read(&path).expect("read modules.abc"));
    let file = erek_abc::decode_lazy(raw).expect("pure-Rust decode_lazy modules.abc");
    let config = erek_model_ohos::ohos_preset();
    let ir = erek_abc_ir::lift::lift_file_with_options(
        &file,
        &erek_abc_ir::lift::LiftOptions {
            retain_tail_capacity: config.lifecycle_harness,
            parallel: true,
            ..erek_abc_ir::lift::LiftOptions::default()
        },
    )
    .expect("parallel lift modules.abc");
    drop(file);

    let prepared = erek_taint::PreparedModule::owned(ir, &config);
    let report = erek_taint::run_taint_prepared(&prepared, &config);
    let elapsed = start.elapsed();

    assert_eq!(
        report.alias_rung_used, 2,
        "whole-module adaptive Rung-2 PTA must converge uncapped on modules.abc (#98)"
    );
    assert!(
        !report.pta_root_sliced,
        "modules.abc Rung-2 PTA must run whole-module rather than 2-hop root-sliced (#98)"
    );
    assert_eq!(
        report.closed_dispatch_status,
        erek_taint::driver::ClosedDispatchStatus::Converged,
        "modules.abc sparse ClosedDispatchIndex must converge without budget fallback (#166)"
    );
    assert!(
        !report.ifds_capped,
        "unbounded IFDS on modules.abc must finish uncapped (#99)"
    );
    assert!(
        !report.hits.is_empty(),
        "modules.abc taint gate must retain true OHOS preset sink hits (#97-#100)"
    );
    assert!(
        report.ifds_steps > 0 && report.ifds_steps < 50_000_000,
        "modules.abc deterministic IFDS step budget regressed: {}",
        report.ifds_steps
    );
    for hit in &report.hits {
        if let erek_taint::TaintBase::Global(sym) = hit.fact.base {
            assert!(
                prepared.module().sym.resolve(sym).is_some(),
                "every Global(sym) in SinkHit must resolve in PreparedModule::module() (#74)"
            );
        }
    }
    eprintln!(
        "MODULES-ABC-OHOS-TAINT-FULL funcs={} hits={} path_edges={} ifds_steps={} alias_rung={} elapsed={elapsed:?}",
        prepared.module().functions.len(),
        report.hits.len(),
        report.path_edges,
        report.ifds_steps,
        report.alias_rung_used,
    );
}

/// Public multi-megabyte `--merge-abc` OHOS scale gate over the largest
/// Apache-2.0 system apps in `wild-haps`, ensuring every public PR exercises
/// whole-module adaptive Rung-2 PTA and uncapped Two-Phase IFDS at scale
/// without requiring proprietary `modules.abc`.
#[test]
#[ignore = "requires exported wild corpus (wild-haps)"]
fn wild_haps_public_ohos_taint_scale_gate() {
    let wild_root = std::env::var_os("EREK_CORPUS_WILD_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("exports/corpus/wild/wild-haps")
        });
    if !wild_root.join("manifest.json").is_file() {
        assert!(
            std::env::var_os("EREK_REQUIRE_FIXTURES").is_none_or(|v| v != "1"),
            "EREK_REQUIRE_FIXTURES=1 but wild corpus absent at {}",
            wild_root.display()
        );
        eprintln!(
            "skipping public wild-haps OHOS taint scale gate: {} absent",
            wild_root.display()
        );
        return;
    }

    const PUBLIC_SCALE_HAPS: &[&str] = &[
        "OpenHarmony-4.0-Release/Settings.hap",
        "OpenHarmony-7.0-Beta1/Photos.hap",
        "OpenHarmony-6.1-LTS/Contacts.hap",
        "OpenHarmony-5.1.0-Release/Settings.hap",
    ];

    let config = erek_model_ohos::ohos_preset();
    let mut total_funcs = 0usize;
    let mut total_steps = 0usize;

    for rel in PUBLIC_SCALE_HAPS {
        let hap_bytes = std::fs::read(wild_root.join(rel))
            .unwrap_or_else(|e| panic!("read public scale hap {rel}: {e}"));
        let modules = erek_pkg::abc_modules(&hap_bytes)
            .unwrap_or_else(|e| panic!("extract abc_modules from {rel}: {e}"));
        assert!(!modules.is_empty(), "expected .abc modules inside {rel}");
        for m in modules {
            let raw: std::sync::Arc<[u8]> = std::sync::Arc::from(m.data.as_slice());
            let file = erek_abc::decode_lazy(raw)
                .unwrap_or_else(|e| panic!("decode_lazy {rel}#{}: {e}", m.entry_name));
            let ir = erek_abc_ir::lift::lift_file_with_options(
                &file,
                &erek_abc_ir::lift::LiftOptions {
                    retain_tail_capacity: config.lifecycle_harness,
                    parallel: true,
                    ..erek_abc_ir::lift::LiftOptions::default()
                },
            )
            .unwrap_or_else(|e| panic!("lift {rel}#{}: {e}", m.entry_name));
            drop(file);

            let prepared = erek_taint::PreparedModule::owned(ir, &config);
            let report = erek_taint::run_taint_prepared(&prepared, &config);
            assert!(
                !report.ifds_capped,
                "public scale gate IFDS must finish uncapped on {rel}#{}",
                m.entry_name
            );
            assert!(
                !report.closed_dispatch_status.is_fallback(),
                "public scale gate ClosedDispatchIndex must not hit budget or round-limit fallback on {rel}#{}: {:?}",
                m.entry_name,
                report.closed_dispatch_status,
            );
            if report.alias_rung_used == 2 && !report.pta_root_sliced {
                assert_eq!(
                    report.closed_dispatch_status,
                    erek_taint::driver::ClosedDispatchStatus::Converged,
                    "whole-module Rung-2 ClosedDispatchIndex must report Converged on {rel}#{}",
                    m.entry_name,
                );
            }
            total_funcs += prepared.module().functions.len();
            total_steps += report.ifds_steps;
        }
    }

    assert!(
        total_funcs >= 10_000,
        "expected >= 10,000 lifted IR functions across public scale HAPs, got {total_funcs}"
    );
    eprintln!(
        "PUBLIC-WILD-OHOS-TAINT-SCALE haps={} total_funcs={total_funcs} total_ifds_steps={total_steps}",
        PUBLIC_SCALE_HAPS.len()
    );
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct WildModuleDegradation {
    alias_rung_used: u8,
    pta_status: String,
    pta_root_sliced: bool,
    closed_dispatch: String,
    ifds_capped: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct WildHapsTaintBaseline {
    schema_version: u32,
    package_count: usize,
    module_count: usize,
    total_ir_functions: usize,
    packages_with_hits: usize,
    total_hits: usize,
    /// Two-way self-cleaning ledger of modules where PTA fell below Rung 2,
    /// `ClosedDispatchIndex` hit a budget/round-limit fallback, or IFDS capped.
    degraded_modules: std::collections::BTreeMap<String, WildModuleDegradation>,
    /// Only modules with `>= 1` taint hits are listed (`"<hap_path>#<entry_name>" -> signature -> count`);
    /// unlisted modules in the 156-HAP manifest are pinned to `0` hits.
    hits_by_module: std::collections::BTreeMap<String, std::collections::BTreeMap<String, usize>>,
}

const fn closed_dispatch_status_tag(
    status: erek_taint::driver::ClosedDispatchStatus,
) -> &'static str {
    match status {
        erek_taint::driver::ClosedDispatchStatus::NotBuilt => "NotBuilt",
        erek_taint::driver::ClosedDispatchStatus::Converged => "Converged",
        erek_taint::driver::ClosedDispatchStatus::BudgetFallback { .. } => "BudgetFallback",
        erek_taint::driver::ClosedDispatchStatus::RoundLimitFallback => "RoundLimitFallback",
    }
}

const fn pta_status_tag(status: erek_taint::driver::PtaExecutionStatus) -> &'static str {
    match status {
        erek_taint::driver::PtaExecutionStatus::Skipped { .. } => "Skipped",
        erek_taint::driver::PtaExecutionStatus::Converged1Cfa(_) => "Converged1Cfa",
        erek_taint::driver::PtaExecutionStatus::Converged0CfaInitial(_) => "Converged0CfaInitial",
        erek_taint::driver::PtaExecutionStatus::Converged0CfaRetry { .. } => "Converged0CfaRetry",
        erek_taint::driver::PtaExecutionStatus::FellBackToRung1 { .. } => "FellBackToRung1",
    }
}

fn format_module_hit_signatures(
    module: &erek_ir::Module,
    hits: &[erek_taint::SinkHit],
) -> std::collections::BTreeMap<String, usize> {
    let mut sigs = std::collections::BTreeMap::new();
    if hits.is_empty() {
        return sigs;
    }
    let mut inst_owner = vec![u32::MAX; module.insts.len()];
    for (fidx, fd) in module.functions.iter().enumerate() {
        for &bid in &fd.blocks {
            if let Some(bb) = module.block(bid) {
                for &iid in &bb.insts {
                    if let Some(slot) = inst_owner.get_mut(iid.index()) {
                        *slot = fidx as u32;
                    }
                }
            }
        }
    }
    for hit in hits {
        let owner_label = inst_owner
            .get(hit.call.index())
            .copied()
            .filter(|&idx| idx != u32::MAX)
            .and_then(|idx| module.functions.get(idx as usize))
            .map_or_else(
                || "<unowned>".to_owned(),
                |fd| {
                    let cls_desc = module
                        .class(fd.class_id)
                        .and_then(|c| module.sym.resolve(c.descriptor))
                        .unwrap_or("<cls>");
                    let fn_name = module.sym.resolve(fd.name).unwrap_or("<fn>");
                    format!("{cls_desc}::{fn_name}")
                },
            );
        let loc_label = hit.loc.map_or_else(
            || "n/a".to_owned(),
            |l| match l.column {
                Some(c) => format!("{}:{c}", l.line),
                None => l.line.to_string(),
            },
        );
        let key = format!(
            "{owner_label} | {} | {} @ {loc_label}",
            hit.sink, hit.position
        );
        *sigs.entry(key).or_insert(0) += 1;
    }
    sigs
}

/// Full 156-wild-HAP deterministic OHOS preset taint-hit & convergence baseline
/// gate (`#175`, `S1.0`), ensuring every Stage 1/2 convergence PR proves exact
/// behavioral deltas across all 156 official OpenHarmony `.hap` fixtures with
/// zero uncapped/fallback regressions and zero binary blobs in Git.
#[test]
#[ignore = "requires exported wild corpus (wild-haps)"]
fn wild_haps_156_ohos_taint_baseline_gate() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let wild_root = std::env::var_os("EREK_CORPUS_WILD_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| repo_root.join("exports/corpus/wild/wild-haps"));
    let manifest_path = wild_root.join("manifest.json");
    if !manifest_path.is_file() {
        assert!(
            std::env::var_os("EREK_REQUIRE_FIXTURES").is_none_or(|v| v != "1"),
            "EREK_REQUIRE_FIXTURES=1 but wild corpus manifest absent at {}",
            manifest_path.display()
        );
        eprintln!(
            "skipping 156-wild-haps OHOS taint baseline gate: {} absent",
            manifest_path.display()
        );
        return;
    }

    let manifest_raw =
        std::fs::read_to_string(&manifest_path).expect("read wild-haps/manifest.json");
    let manifest_json: serde_json::Value =
        serde_json::from_str(&manifest_raw).expect("parse wild-haps/manifest.json");
    let packages = manifest_json["packages"]
        .as_array()
        .expect("manifest.packages array");
    assert_eq!(
        packages.len(),
        156,
        "expected exactly 156 wild .hap entries in manifest.json"
    );

    let mut hap_paths: Vec<String> = packages
        .iter()
        .map(|p| {
            p["path"]
                .as_str()
                .expect("manifest package path")
                .to_owned()
        })
        .collect();
    hap_paths.sort();

    struct ModuleTaintOut {
        module_key: String,
        ir_funcs: usize,
        ifds_steps: usize,
        hits_count: usize,
        degradation: Option<WildModuleDegradation>,
        hit_sigs: std::collections::BTreeMap<String, usize>,
    }

    let start = std::time::Instant::now();
    let config = erek_model_ohos::ohos_preset();

    let per_hap: Vec<(String, Vec<ModuleTaintOut>)> = hap_paths
        .par_iter()
        .map(|rel| {
            let hap_bytes = std::fs::read(wild_root.join(rel))
                .unwrap_or_else(|e| panic!("read wild hap {rel}: {e}"));
            let mut modules = erek_pkg::abc_modules(&hap_bytes)
                .unwrap_or_else(|e| panic!("extract abc_modules from {rel}: {e}"));
            assert!(!modules.is_empty(), "expected .abc modules inside {rel}");
            modules.sort_by(|a, b| a.entry_name.cmp(&b.entry_name));

            let mut outs = Vec::with_capacity(modules.len());
            for m in modules {
                let raw: std::sync::Arc<[u8]> = std::sync::Arc::from(m.data.as_slice());
                let file = erek_abc::decode_lazy(raw)
                    .unwrap_or_else(|e| panic!("decode_lazy {rel}#{}: {e}", m.entry_name));
                let ir = erek_abc_ir::lift::lift_file_with_options(
                    &file,
                    &erek_abc_ir::lift::LiftOptions {
                        retain_tail_capacity: config.lifecycle_harness,
                        parallel: false,
                        ..erek_abc_ir::lift::LiftOptions::default()
                    },
                )
                .unwrap_or_else(|e| panic!("lift {rel}#{}: {e}", m.entry_name));
                drop(file);

                let prepared = erek_taint::PreparedModule::owned(ir, &config);
                let report = erek_taint::run_taint_prepared(&prepared, &config);
                assert!(
                    !report.ifds_capped,
                    "156-wild-haps IFDS must finish uncapped on {rel}#{}",
                    m.entry_name
                );
                let pta_tag = pta_status_tag(report.pta_status);
                let cd_tag = closed_dispatch_status_tag(report.closed_dispatch_status);
                let is_degraded = report.alias_rung_used != 2
                    || report.pta_root_sliced
                    || pta_tag != "Converged1Cfa"
                    || cd_tag != "Converged"
                    || report.ifds_capped;
                let degradation = is_degraded.then(|| WildModuleDegradation {
                    alias_rung_used: report.alias_rung_used,
                    pta_status: pta_tag.to_owned(),
                    pta_root_sliced: report.pta_root_sliced,
                    closed_dispatch: cd_tag.to_owned(),
                    ifds_capped: report.ifds_capped,
                });
                let hit_sigs = format_module_hit_signatures(prepared.module(), &report.hits);
                outs.push(ModuleTaintOut {
                    module_key: format!("{rel}#{}", m.entry_name),
                    ir_funcs: prepared.module().functions.len(),
                    ifds_steps: report.ifds_steps,
                    hits_count: report.hits.len(),
                    degradation,
                    hit_sigs,
                });
            }
            (rel.clone(), outs)
        })
        .collect();

    let mut observed = WildHapsTaintBaseline {
        schema_version: 1,
        package_count: per_hap.len(),
        ..WildHapsTaintBaseline::default()
    };
    let mut total_ifds_steps = 0usize;

    for (_rel, mods) in per_hap {
        let mut pkg_had_hit = false;
        for m in mods {
            observed.module_count += 1;
            observed.total_ir_functions += m.ir_funcs;
            observed.total_hits += m.hits_count;
            total_ifds_steps += m.ifds_steps;
            if let Some(deg) = m.degradation {
                observed.degraded_modules.insert(m.module_key.clone(), deg);
            }
            if m.hits_count > 0 {
                pkg_had_hit = true;
                observed.hits_by_module.insert(m.module_key, m.hit_sigs);
            }
        }
        if pkg_had_hit {
            observed.packages_with_hits += 1;
        }
    }

    let elapsed = start.elapsed();
    eprintln!(
        "WILD-156-OHOS-TAINT-BASELINE packages={} modules={} ir_funcs={} packages_with_hits={} total_hits={} degraded_modules={} total_ifds_steps={} elapsed={elapsed:?}",
        observed.package_count,
        observed.module_count,
        observed.total_ir_functions,
        observed.packages_with_hits,
        observed.total_hits,
        observed.degraded_modules.len(),
        total_ifds_steps,
    );

    let baseline_path = repo_root.join("scripts/wild-haps-taint-baseline.json");
    if std::env::var_os("EREK_WRITE_WILD_TAINT_BASELINE").is_some_and(|v| v == "1") {
        let json =
            serde_json::to_string_pretty(&observed).expect("serialize WildHapsTaintBaseline");
        std::fs::write(&baseline_path, format!("{json}\n"))
            .expect("write scripts/wild-haps-taint-baseline.json");
        return;
    }

    let write_observed_copy = || -> std::path::PathBuf {
        let out = repo_root.join("target/wild-haps-taint/observed-baseline.json");
        if let Some(p) = out.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let json =
            serde_json::to_string_pretty(&observed).expect("serialize WildHapsTaintBaseline");
        std::fs::write(&out, format!("{json}\n")).expect("write observed wild-haps baseline");
        out
    };

    let expected_raw = std::fs::read_to_string(&baseline_path).unwrap_or_else(|e| {
        let out = write_observed_copy();
        panic!(
            "missing {} ({e}); observed snapshot written to {}",
            baseline_path.display(),
            out.display()
        )
    });
    let expected: WildHapsTaintBaseline =
        serde_json::from_str(&expected_raw).expect("parse scripts/wild-haps-taint-baseline.json");

    if observed != expected {
        let out = write_observed_copy();
        let mut diffs = Vec::new();
        if (
            observed.package_count,
            observed.module_count,
            observed.total_ir_functions,
        ) != (
            expected.package_count,
            expected.module_count,
            expected.total_ir_functions,
        ) {
            diffs.push(format!(
                "corpus shape changed: expected (pkgs={}, mods={}, ir_funcs={}), observed ({}, {}, {})",
                expected.package_count,
                expected.module_count,
                expected.total_ir_functions,
                observed.package_count,
                observed.module_count,
                observed.total_ir_functions,
            ));
        }
        let all_deg: std::collections::BTreeSet<&String> = observed
            .degraded_modules
            .keys()
            .chain(expected.degraded_modules.keys())
            .collect();
        for mkey in all_deg {
            let od = observed.degraded_modules.get(mkey);
            let ed = expected.degraded_modules.get(mkey);
            if od != ed {
                diffs.push(format!(
                    "[degradation {mkey}] expected {ed:?}, observed {od:?}"
                ));
            }
        }
        let all_mods: std::collections::BTreeSet<&String> = observed
            .hits_by_module
            .keys()
            .chain(expected.hits_by_module.keys())
            .collect();
        for mkey in all_mods {
            let obs_map = observed.hits_by_module.get(mkey);
            let exp_map = expected.hits_by_module.get(mkey);
            if obs_map == exp_map {
                continue;
            }
            let empty = std::collections::BTreeMap::new();
            let om = obs_map.unwrap_or(&empty);
            let em = exp_map.unwrap_or(&empty);
            let all_sigs: std::collections::BTreeSet<&String> =
                om.keys().chain(em.keys()).collect();
            for sig in all_sigs {
                let oc = om.get(sig).copied().unwrap_or(0);
                let ec = em.get(sig).copied().unwrap_or(0);
                if oc != ec {
                    diffs.push(format!("[{mkey}] `{sig}`: expected {ec}, observed {oc}"));
                }
            }
        }
        panic!(
            "156-wild-haps OHOS taint baseline drifted ({} signature deltas; observed written to {}):\n  {}",
            diffs.len(),
            out.display(),
            diffs.join("\n  ")
        );
    }
}
