//! Self-cleaning divergence ledger (`scripts/static-dream-divergences.json`) and
//! L1 hermetic red-test guards (`#69`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use crate::repo_root;

pub(crate) const STATIC_LEDGER_REL: &str = "scripts/static-dream-divergences.json";

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct StaticDivergenceFile {
    pub schema: String,
    #[serde(default)]
    pub disasm_entries: Vec<StaticLedgerEntry>,
    #[serde(default)]
    pub dream_entries: Vec<StaticLedgerEntry>,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct StaticLedgerEntry {
    pub id: String,
    pub class: String,
    pub reason: String,
}

pub(crate) type LedgerMap = BTreeMap<String, (String, String)>;

pub(crate) fn parse_entries(entries: &[StaticLedgerEntry], section: &str) -> LedgerMap {
    let mut out = BTreeMap::new();
    for entry in entries {
        assert!(
            !entry.id.trim().is_empty(),
            "{section}: empty fixture id in {STATIC_LEDGER_REL}"
        );
        assert!(
            !entry.class.trim().is_empty(),
            "{section}: empty divergence class for {}",
            entry.id
        );
        assert!(
            !entry.reason.trim().is_empty(),
            "{section}: empty reason for {}",
            entry.id
        );
        let prev = out.insert(
            entry.id.clone(),
            (entry.class.clone(), entry.reason.clone()),
        );
        assert!(
            prev.is_none(),
            "{section}: duplicate ledger entry for {}",
            entry.id
        );
    }
    out
}

pub(crate) fn load_static_ledgers(root: &Path) -> (LedgerMap, LedgerMap) {
    let path = root.join(STATIC_LEDGER_REL);
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let parsed: StaticDivergenceFile =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    assert_eq!(
        parsed.schema,
        "erek-static-dream-divergences-v1",
        "unexpected schema in {}",
        path.display()
    );
    (
        parse_entries(&parsed.disasm_entries, "disasm_entries"),
        parse_entries(&parsed.dream_entries, "dream_entries"),
    )
}

/// Reconcile `observed_failures` (`id -> (class, detail)`) against `ledger`
/// (`id -> (class, reason)`) across `in_scope` fixture IDs.
///
/// Returns human-readable violation strings; an empty vector means 100% clean.
pub(crate) fn reconcile_ledger(
    observed_failures: &BTreeMap<String, (String, String)>,
    ledger: &LedgerMap,
    in_scope: &BTreeSet<String>,
) -> Vec<String> {
    let mut violations = Vec::new();

    for (id, (obs_class, detail)) in observed_failures {
        match ledger.get(id) {
            None => {
                violations.push(format!(
                    "undocumented divergence on `{id}` (class `{obs_class}`): {detail}"
                ));
            }
            Some((listed_class, _reason)) if listed_class != obs_class => {
                violations.push(format!(
                    "divergence class drift on `{id}`: observed `{obs_class}`, ledger lists `{listed_class}` ({detail})"
                ));
            }
            Some(_) => {}
        }
    }

    for (id, (listed_class, _)) in ledger {
        if in_scope.contains(id) && !observed_failures.contains_key(id) {
            violations.push(format!(
                "stale ledger entry `{id}` (class `{listed_class}`): fixture now passes — delist from {STATIC_LEDGER_REL}"
            ));
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_static_dream_ledger_parses_cleanly() {
        let (disasm, dream) = load_static_ledgers(&repo_root());
        for (id, (cls, reason)) in disasm.iter().chain(dream.iter()) {
            assert!(!id.is_empty());
            assert!(!cls.is_empty());
            assert!(!reason.is_empty());
        }
    }

    #[test]
    fn ledger_reconciliation_turns_red_on_unlisted_failure() {
        let mut observed = BTreeMap::new();
        observed.insert(
            "curated/01_scalars_and_casts".to_owned(),
            ("compile-error".to_owned(), "ets2panda rc=1".to_owned()),
        );
        let in_scope = BTreeSet::from(["curated/01_scalars_and_casts".to_owned()]);
        let violations = reconcile_ledger(&observed, &LedgerMap::new(), &in_scope);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].contains("undocumented divergence"));
    }

    #[test]
    fn ledger_reconciliation_turns_red_on_stale_passing_entry() {
        let mut ledger = LedgerMap::new();
        ledger.insert(
            "curated/02_float_nan_cmp".to_owned(),
            (
                "vm-mismatch".to_owned(),
                "historical NaN branch order".to_owned(),
            ),
        );
        let in_scope = BTreeSet::from(["curated/02_float_nan_cmp".to_owned()]);
        let violations = reconcile_ledger(&BTreeMap::new(), &ledger, &in_scope);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].contains("stale ledger entry"));
    }

    #[test]
    fn ledger_reconciliation_turns_red_on_class_drift() {
        let mut observed = BTreeMap::new();
        observed.insert(
            "curated/05_typed_try_catch_finally".to_owned(),
            ("vm-mismatch".to_owned(), "stdout differed".to_owned()),
        );
        let mut ledger = LedgerMap::new();
        ledger.insert(
            "curated/05_typed_try_catch_finally".to_owned(),
            ("compile-error".to_owned(), "old compile failure".to_owned()),
        );
        let in_scope = BTreeSet::from(["curated/05_typed_try_catch_finally".to_owned()]);
        let violations = reconcile_ledger(&observed, &ledger, &in_scope);
        assert_eq!(violations.len(), 1, "{violations:?}");
        assert!(violations[0].contains("divergence class drift"));
    }
}
