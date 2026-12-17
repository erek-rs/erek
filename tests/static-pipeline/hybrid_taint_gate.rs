//! Real `es2abc` (1.1) + `ets2panda` (1.2) Hybrid `.hap` Cross-Dialect Taint Gate (`#69` Check 4, `#67`).
//!
//! Exercises whole-package cross-dialect taint analysis (`erek::pipeline::taint::report_linked`)
//! over real toolchain-compiled hybrid OpenHarmony `.hap` packages carrying both
//! `ets/modules.abc` (`Dialect::DynamicEcma`) and `ets/modules_static.abc`
//! (`Dialect::StaticArkTS`), asserting bidirectional `ESValue` source -> sink hits
//! and non-empty witness propagation paths.

use std::fs;

use erek::input::{self, ModuleSelection};
use erek::pipeline::taint;
use erek::taint::{SinkSpec, SourceSpec, TaintConfig};
use serde::Deserialize;

use crate::{require_fixtures_strict, static_corpus_root};

#[derive(Debug, Deserialize)]
struct HybridHapRecord {
    id: String,
    hap_path: String,
    direction: String,
    source: String,
    sink: String,
}

#[test]
#[ignore = "requires hydrated static corpus (./scripts/fetch-corpus.sh static-all)"]
fn static_hybrid_hap_taint_gate() {
    let root = static_corpus_root();
    let idx_path = root.join("hybrid_index.json");
    if !idx_path.is_file() {
        assert!(
            !require_fixtures_strict(),
            "EREK_REQUIRE_FIXTURES=1 but {} is missing",
            idx_path.display()
        );
        eprintln!(
            "skipping static_hybrid_hap_taint_gate: {} absent",
            idx_path.display()
        );
        return;
    }

    let records: Vec<HybridHapRecord> = serde_json::from_str(
        &fs::read_to_string(&idx_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", idx_path.display())),
    )
    .expect("parse hybrid_index.json");
    assert!(
        records.len() >= 2,
        "expected both 1.1->1.2 and 1.2->1.1 hybrid .hap fixtures, got {}",
        records.len()
    );

    for rec in &records {
        let hap_bytes = fs::read(root.join(&rec.hap_path))
            .unwrap_or_else(|e| panic!("read {}: {e}", rec.hap_path));
        let modules = input::load_bytes(&hap_bytes, &rec.hap_path, ModuleSelection::All)
            .unwrap_or_else(|e| panic!("{}: load_bytes(All) failed: {e}", rec.id));
        assert_eq!(
            modules.len(),
            2,
            "{}: expected 2 .abc modules (ets/modules.abc + ets/modules_static.abc), got {}",
            rec.id,
            modules.len()
        );

        let mut cfg = TaintConfig::default();
        erek_model_ohos::attach_ohos_model(&mut cfg);
        cfg.alias_rung = 2;
        if rec.direction == "dynamic_1.1_to_static_1.2" {
            cfg.sources.push(SourceSpec::CallReturn {
                name: rec.source.clone(),
            });
            cfg.sources.push(SourceSpec::GlobalLoad {
                name: rec.source.clone(),
            });
        } else {
            cfg.sources.push(SourceSpec::CallReturn {
                name: rec.source.clone(),
            });
        }
        cfg.sinks.push(SinkSpec::Call {
            name: rec.sink.clone(),
        });

        let taint_opts = taint::TaintOptions::new(cfg);
        let rep1 = taint::report_linked(&modules, &taint_opts)
            .unwrap_or_else(|e| panic!("{}: report_linked failed: {e}", rec.id));
        let rep2 = taint::report_linked(&modules, &taint_opts)
            .unwrap_or_else(|e| panic!("{}: report_linked (repeat) failed: {e}", rec.id));
        assert_eq!(
            rep1, rep2,
            "{}: non-deterministic hybrid taint report (N20)",
            rec.id
        );
        assert!(
            !rep1.hits.is_empty(),
            "{} ({}): expected cross-dialect taint hit from `{}` to `{}`, got 0 hits (summary_hits={:?}, summary_misses={:?})",
            rec.id,
            rec.direction,
            rec.source,
            rec.sink,
            rep1.summary_hits,
            rep1.summary_misses
        );
        let hit = &rep1.hits[0];
        assert_eq!(hit.sink, rec.sink, "{}: unexpected sink", rec.id);
        assert!(
            !hit.path.is_empty(),
            "{}: cross-dialect hit must carry a non-empty witness propagation path",
            rec.id
        );
        eprintln!(
            "static_hybrid_hap_taint_gate: {} ({}) -> {} hit(s), witness steps={}",
            rec.id,
            rec.direction,
            rep1.hits.len(),
            hit.path.len()
        );
    }
}
