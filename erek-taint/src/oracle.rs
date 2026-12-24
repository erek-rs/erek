//! The taint problem's alias-oracle switch:
//! rung 0 ([`Rung0AliasOracle`], the trivial baseline), rung 1
//! ([`Rung1AliasOracle`], the demand-driven backward points-to engine),
//! or rung 2 ([`Rung2AliasOracle`], the whole-module context-sensitive
//! PTA), selected by [`crate::driver::TaintConfig::alias_rung`].
//!
//! ## What the refined arms change for the flow functions
//!
//! - [`Oracle::site_info_at`] — the point-aware resolution used by the
//!   store/load rules and summary endpoints. Rung 0: the local def-chain
//!   walk. Rung 1: the engine's memoized interprocedural query WHEN it is
//!   complete and balanced, else the rung-0 answer (the sound floor —
//!   the engine can only ever make keying *more* precise, never less
//!   sound; see `erek_analysis::dataflow::alias` module docs). Rung 2:
//!   the PTA's fixed-point answer under the same completeness rule.
//! - [`Oracle::aliases_of_store`] — client-side store-base alias
//!   resolution: a taint written to the heap at a
//!   store is re-keyed by the REFINED sites of the store's base. This
//!   lives here and not inside the trait impl because re-keying needs
//!   the fact algebra (`TaintFact`), which the `F`-generic
//!   `AliasOracle<F>` seam deliberately cannot express — the trait
//!   method stays for key-level oracles (rung 0: empty) and later
//!   value-level rebasing.
//! - [`Oracle::lex_env_at`] — the rung-2-only environment-identity
//!   channel: `None` on rungs 0/1 (the legacy `(level, slot)` keying
//!   stands); `Some(answer)` on rung 2, consumed by the lexical-slot
//!   rules in `problem.rs` (b2).

use std::cell::RefCell;
use std::sync::Arc;

use erek_analysis::callgraph::{ClosedDispatchIndex, ClosedDispatchOracle};
use erek_analysis::dataflow::alias::Rung1AliasOracle;
use erek_analysis::dataflow::heap::{
    self, AliasOracle, AllocSiteSet, CanonicalEtsNullSite, FieldChain, FieldKey, Rung0AliasOracle,
    SingletonSiteClassifier, SiteInfo,
};
use erek_analysis::dataflow::pta::{EnvAnswer, Rung2AliasOracle};
use erek_ir::{FuncId, InstId, Module, ValueId};

use crate::fact::{HeapKey, TaintBase, TaintFact};
use crate::problem::DetHashMap;

/// Memoized local def-chain resolution cache (`ValueId -> SiteInfo`) shared by
/// refined oracle arms (`Rung1`, `Rung2`) so fallback floor queries run in `O(1)`
/// amortized via deterministic integer hashing without `SipHasher` overhead (`#78`, `#84`, `#99`).
#[derive(Default)]
pub struct ResolveMemo(RefCell<DetHashMap<ValueId, SiteInfo>>);

impl ResolveMemo {
    #[inline]
    fn resolve_with(
        &self,
        module: &Module,
        value: ValueId,
        canonical_ets_null_site: CanonicalEtsNullSite,
    ) -> SiteInfo {
        if let Some(hit) = self.0.borrow().get(&value) {
            return hit.clone();
        }
        let info =
            heap::resolve_alloc_sites_with_canonical_null(module, value, canonical_ets_null_site);
        self.0.borrow_mut().insert(value, info.clone());
        info
    }

    #[inline]
    fn resolve_contains(
        &self,
        module: &Module,
        value: ValueId,
        site: InstId,
        canonical_ets_null_site: CanonicalEtsNullSite,
    ) -> bool {
        if let Some(hit) = self.0.borrow().get(&value) {
            return hit.sites.contains(site);
        }
        let info =
            heap::resolve_alloc_sites_with_canonical_null(module, value, canonical_ets_null_site);
        let matched = info.sites.contains(site);
        self.0.borrow_mut().insert(value, info);
        matched
    }

    #[inline]
    fn resolve_intersects(
        &self,
        module: &Module,
        value: ValueId,
        target: &AllocSiteSet,
        canonical_ets_null_site: CanonicalEtsNullSite,
    ) -> bool {
        if let Some(hit) = self.0.borrow().get(&value) {
            return hit.sites.intersects(target);
        }
        let info =
            heap::resolve_alloc_sites_with_canonical_null(module, value, canonical_ets_null_site);
        let matched = info.sites.intersects(target);
        self.0.borrow_mut().insert(value, info);
        matched
    }
}

/// The oracle the [`crate::problem::TaintProblem`] runs against.
#[expect(
    clippy::large_enum_variant,
    reason = "Oracle is instantiated once per TaintProblem and never stored in collections"
)]
pub enum Oracle<'m> {
    /// Rung 0: local def chains only.
    Rung0(Rung0AliasOracle<'m>),
    /// Rung 1: the demand-driven engine + memoized rung-0 fallback.
    Rung1(Rung1AliasOracle<'m>, ResolveMemo),
    /// Rung 2: the whole-module PTA + memoized rung-0 fallback.
    Rung2(Rung2AliasOracle<'m>, ResolveMemo),
}

impl<'m> Oracle<'m> {
    /// Construct a [`Self::Rung1`] oracle with an empty fallback memo.
    #[must_use]
    pub fn rung1(engine: Rung1AliasOracle<'m>) -> Self {
        Self::Rung1(engine, ResolveMemo::default())
    }

    /// Construct a [`Self::Rung2`] oracle with an empty fallback memo.
    #[must_use]
    pub fn rung2(pta: Rung2AliasOracle<'m>) -> Self {
        Self::Rung2(pta, ResolveMemo::default())
    }

    /// The rung-0 local def-chain resolution (identical on all arms —
    /// the floor every refined answer is checked against), memoized per `ValueId`.
    pub fn resolve(&self, value: ValueId) -> SiteInfo {
        match self {
            Oracle::Rung0(o) => o.resolve(value),
            Oracle::Rung1(o, memo) => {
                memo.resolve_with(o.module(), value, o.canonical_ets_null_site())
            }
            Oracle::Rung2(o, memo) => {
                memo.resolve_with(o.module(), value, o.canonical_ets_null_site())
            }
        }
    }

    /// The point-aware resolution: the refined arms answer through
    /// their engines when the answer is complete; rung 0 (and any
    /// imprecise query) answers with the memoized local def chain, gated by
    /// [`SingletonSiteClassifier`] (`D5`).
    pub fn site_info_at(&self, value: ValueId, at: InstId) -> SiteInfo {
        match self {
            Oracle::Rung0(o) => o.site_info_at(value, at),
            Oracle::Rung1(o, memo) => {
                let ans = o.query(value, at);
                let raw = if ans.precise_for_keying() {
                    SiteInfo {
                        sites: ans.sites,
                        has_phi: ans.has_phi,
                        has_unknown: false,
                    }
                } else {
                    memo.resolve_with(o.module(), value, o.canonical_ets_null_site())
                };
                o.singletons().gate_site_info(raw)
            }
            Oracle::Rung2(o, memo) => {
                let ans = o.query(value, at);
                let raw = if ans.precise_for_keying() {
                    SiteInfo {
                        sites: ans.sites,
                        has_phi: ans.has_phi,
                        has_unknown: false,
                    }
                } else {
                    memo.resolve_with(o.module(), value, o.canonical_ets_null_site())
                };
                o.singletons().gate_site_info(raw)
            }
        }
    }

    /// Borrow the active [`SingletonSiteClassifier`] (`D5`).
    #[must_use]
    pub fn singletons(&self) -> &SingletonSiteClassifier {
        match self {
            Oracle::Rung0(o) => o.singletons(),
            Oracle::Rung1(o, _) => o.singletons(),
            Oracle::Rung2(o, _) => o.singletons(),
        }
    }

    /// Whether `site` executes at most once in a concrete program run (`D5`).
    #[must_use]
    pub fn is_concrete_singleton_site(&self, site: InstId) -> bool {
        match self {
            Oracle::Rung0(o) => o.is_concrete_singleton_site(site),
            Oracle::Rung1(o, _) => o.is_concrete_singleton_site(site),
            Oracle::Rung2(o, _) => o.is_concrete_singleton_site(site),
        }
    }

    /// The MAY-direction site query (`CallGraph::refine_with_points_to`
    /// consumer discipline): the
    /// refined arms return the engine's answer when it is complete
    /// modulo the recorded call graph (`complete_for_resolution` —
    /// may-direction consumers accept what negative decisions must
    /// not); anything incomplete, and rung 0, falls back to the local
    /// def-chain walk (the sound floor, partial sites included).
    pub fn may_sites_at(&self, value: ValueId, at: InstId) -> AllocSiteSet {
        match self {
            Oracle::Rung0(o) => o.resolve(value).sites,
            Oracle::Rung1(o, _) => {
                let ans = o.query(value, at);
                if ans.complete_for_resolution() {
                    ans.sites
                } else {
                    self.resolve(value).sites
                }
            }
            Oracle::Rung2(o, _) => {
                let ans = o.query(value, at);
                if ans.complete_for_resolution() {
                    ans.sites
                } else {
                    self.resolve(value).sites
                }
            }
        }
    }

    /// Union of local def-chain allocation sites and any engine-recorded
    /// allocation sites for `value` (retaining known sites even when
    /// `has_unknown` is `true`).
    pub fn known_sites_at(&self, value: ValueId, at: InstId) -> AllocSiteSet {
        let mut out = self.resolve(value).sites;
        match self {
            Oracle::Rung0(_) => {}
            Oracle::Rung1(o, _) => out.union_with(&o.query(value, at).sites),
            Oracle::Rung2(o, _) => out.union_with(&o.query(value, at).sites),
        }
        out
    }

    /// Whether `site` is contained in `self.known_sites_at(value, at)`, evaluated
    /// without unioning or cloning `AllocSiteSet` on fallback-memo hits (`#99`, `#146`).
    #[must_use]
    pub fn known_sites_contain(&self, value: ValueId, at: InstId, site: InstId) -> bool {
        match self {
            Oracle::Rung0(o) => o.resolve(value).sites.contains(site),
            Oracle::Rung1(o, memo) => {
                memo.resolve_contains(o.module(), value, site, o.canonical_ets_null_site())
                    || o.query(value, at).sites.contains(site)
            }
            Oracle::Rung2(o, memo) => {
                memo.resolve_contains(o.module(), value, site, o.canonical_ets_null_site())
                    || o.query(value, at).sites.contains(site)
            }
        }
    }

    /// Whether `target` intersects `self.known_sites_at(value, at)`, evaluated
    /// without unioning or cloning `AllocSiteSet` on fallback-memo hits (`#99`, `#146`).
    #[must_use]
    pub fn known_sites_intersect(&self, value: ValueId, at: InstId, target: &AllocSiteSet) -> bool {
        if target.is_empty() {
            return false;
        }
        match self {
            Oracle::Rung0(o) => o.resolve(value).sites.intersects(target),
            Oracle::Rung1(o, memo) => {
                memo.resolve_intersects(o.module(), value, target, o.canonical_ets_null_site())
                    || o.query(value, at).sites.intersects(target)
            }
            Oracle::Rung2(o, memo) => {
                memo.resolve_intersects(o.module(), value, target, o.canonical_ets_null_site())
                    || o.query(value, at).sites.intersects(target)
            }
        }
    }

    #[inline]
    fn rung2_store_value_subsumed(
        pta: &Rung2AliasOracle<'_>,
        _memo: &ResolveMemo,
        u: InstId,
        key: FieldKey,
        value: ValueId,
        at: InstId,
    ) -> bool {
        if matches!(key, FieldKey::Named(sym) if !crate::problem::is_synthetic_slot_sym(sym))
            && let Some(pta_val) = pta.scanned_concrete_sites_at(value)
        {
            return pta_val.contains(u);
        }
        let val_ans = pta.query(value, at);
        val_ans.precise_for_keying() && val_ans.sites.contains(u)
    }

    /// Whether `self` is an uncapped whole-module [`Self::Rung2`] oracle whose
    /// [`Rung2AliasOracle::scanned_concrete_sites_at`] for `value` contains `u`
    /// whenever `u ∈ check_sites` (`#98`, `#99`).
    #[must_use]
    pub fn rung2_scanned_contains_site(
        &self,
        value: ValueId,
        check_sites: &AllocSiteSet,
        u: InstId,
    ) -> bool {
        if !check_sites.contains(u) {
            return true;
        }
        let Oracle::Rung2(pta, _) = self else {
            return false;
        };
        pta.scanned_concrete_sites_at(value)
            .is_some_and(|pv| pv.contains(u))
    }

    /// Whether re-rooting atomic `Heap(u).fields` onto `(object, key)` at `at` is
    /// already subsumed by surviving `Heap(u).fields` + Rung-2 PTA's recorded
    /// property edge when `object` resolves exclusively to `{u}` (`#98`, `#99`).
    #[must_use]
    pub fn rung2_store_self_subsumed(
        &self,
        u: InstId,
        object: ValueId,
        key: FieldKey,
        value: ValueId,
        at: InstId,
    ) -> bool {
        let Oracle::Rung2(pta, memo) = self else {
            return false;
        };
        let obj_ans = pta.query(object, at);
        if !obj_ans.precise_for_keying() || obj_ans.sites.len() != 1 || !obj_ans.sites.contains(u) {
            return false;
        }
        Self::rung2_store_value_subsumed(pta, memo, u, key, value, at)
    }

    /// Concrete Rung-2 object sites carried by `Local(value)` at store `object.key = value`
    /// (`at`) when `value`'s concrete provenance is tracked by whole-module Rung-2 PTA (`#98`, `#99`).
    #[must_use]
    pub fn rung2_local_store_sites(
        &self,
        value: ValueId,
        key: FieldKey,
        at: InstId,
        check_closed: Option<&AllocSiteSet>,
    ) -> Option<AllocSiteSet> {
        let Oracle::Rung2(pta, _) = self else {
            return None;
        };
        let sites = if matches!(key, FieldKey::Named(sym) if !crate::problem::is_synthetic_slot_sym(sym))
            && let Some(pta_val) = pta.scanned_concrete_sites_at(value)
        {
            pta_val
        } else {
            let val_ans = pta.query(value, at);
            if !val_ans.precise_for_keying() {
                return None;
            }
            val_ans.sites
        };
        if sites.is_empty() {
            return None;
        }
        if let Some(cs) = check_closed
            && !cs.iter().all(|s| sites.contains(s))
        {
            return None;
        }
        Some(sites)
    }

    /// Whether whole-module Rung-2 PTA recorded the concrete store edge from
    /// incoming site `u` onto target site `w` at `object.key = value` (`at`; `#98`, `#99`).
    #[must_use]
    pub fn rung2_store_site_subsumed(
        &self,
        u: InstId,
        w: InstId,
        object: ValueId,
        key: FieldKey,
        value: ValueId,
        at: InstId,
    ) -> bool {
        let Oracle::Rung2(pta, memo) = self else {
            return false;
        };
        let obj_ok = if let Some(pta_obj) = pta.scanned_concrete_sites_at(object) {
            pta_obj.contains(w)
        } else {
            let obj_ans = pta.query(object, at);
            obj_ans.precise_for_keying() && obj_ans.sites.contains(w)
        };
        obj_ok && Self::rung2_store_value_subsumed(pta, memo, u, key, value, at)
    }

    /// Whether whole-module Rung-2 PTA recorded the concrete constructor property
    /// store `this.key = value` (`at`) from incoming site `u` onto `CallKind::New`
    /// site `w` (`#98`, `#99`).
    #[must_use]
    pub fn rung2_ctor_store_subsumed(
        &self,
        module: &erek_ir::Module,
        u: InstId,
        w: InstId,
        key: FieldKey,
        value: ValueId,
        at: InstId,
    ) -> bool {
        let Oracle::Rung2(pta, memo) = self else {
            return false;
        };
        let Some(res_w) = module.inst(w).and_then(|i| i.result) else {
            return false;
        };
        let w_ok = if let Some(pta_w) = pta.scanned_concrete_sites_at(res_w) {
            pta_w.contains(w)
        } else {
            let w_ans = pta.query(res_w, w);
            w_ans.precise_for_keying() && w_ans.sites.contains(w)
        };
        w_ok && Self::rung2_store_value_subsumed(pta, memo, u, key, value, at)
    }

    /// Whether uncapped whole-module [`Self::Rung2`] PTA recorded concrete site `u`
    /// on `value` at `Op::PutLexVar` (`#98`, `#99`).
    #[must_use]
    pub fn rung2_lex_put_subsumed(
        &self,
        u: InstId,
        value: ValueId,
        check_closed: Option<&AllocSiteSet>,
    ) -> bool {
        let Oracle::Rung2(pta, _) = self else {
            return false;
        };
        if pta.closed_dispatch().is_none() {
            return false;
        }
        let Some(pv) = pta.scanned_concrete_sites_at(value) else {
            return false;
        };
        pv.contains(u) && check_closed.is_none_or(|cs| !cs.contains(u) || pv.contains(u))
    }

    /// The rung-2 environment-identity channel: the lexical environment
    /// a `GetLexVar`/`PutLexVar` at `at` with scope-chain `level`
    /// denotes. `None` on rungs 0/1 — the legacy `(level, slot)` keying
    /// stands there.
    pub fn lex_env_at(&self, at: InstId, level: u16) -> Option<EnvAnswer> {
        match self {
            Oracle::Rung2(o, _) => Some(o.lex_env_at(at, level)),
            _ => None,
        }
    }

    /// Whether `site` (`result`) was analyzed inside Rung-2 PTA (`#78`, `#84`).
    #[must_use]
    pub fn is_analyzed_alloc_site(&self, site: InstId, result: ValueId) -> bool {
        match self {
            Oracle::Rung2(o, _) => !o.query(result, site).sites.is_empty(),
            Oracle::Rung0(_) | Oracle::Rung1(..) => false,
        }
    }

    /// Whether `func` may be invoked from outside the recorded call graph (`#98`).
    /// Returns `true` conservatively on `Rung0` / `Rung1` (and whenever Rung-2 PTA
    /// was capped or root-sliced).
    #[must_use]
    #[inline]
    pub fn is_func_externally_invocable(&self, func: FuncId) -> bool {
        match self {
            Oracle::Rung2(o, _) => o.is_func_externally_invocable(func),
            Oracle::Rung0(_) | Oracle::Rung1(..) => true,
        }
    }

    /// Concrete keyed allocation sites recorded for `value` by uncapped whole-module
    /// [`Self::Rung2`] (`None` on `Rung0`/`Rung1` or sliced/capped PTA; `#98`, `#99`).
    #[must_use]
    #[inline]
    pub fn rung2_scanned_concrete_sites(&self, value: ValueId) -> Option<AllocSiteSet> {
        match self {
            Oracle::Rung2(pta, _) => pta.scanned_concrete_sites_at(value),
            Oracle::Rung0(_) | Oracle::Rung1(..) => None,
        }
    }

    /// Keying-precise allocation sites for `value` at `at` on [`Self::Rung2`]
    /// (`Some(ans.sites)` iff `ans.precise_for_keying()`).
    #[must_use]
    #[inline]
    pub fn rung2_precise_sites(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        let Oracle::Rung2(pta, _) = self else {
            return None;
        };
        let ans = pta.query(value, at);
        ans.precise_for_keying().then_some(ans.sites)
    }

    /// Whether `self` is an uncapped whole-module [`Self::Rung2`] oracle carrying
    /// a precomputed [`ClosedDispatchIndex`] (`#98`).
    #[must_use]
    #[inline]
    pub fn has_rung2_closed_dispatch(&self) -> bool {
        matches!(self, Oracle::Rung2(o, _) if o.closed_dispatch().is_some())
    }

    /// Return the precomputed whole-module [`ClosedDispatchIndex`] cached inside
    /// [`Rung2AliasOracle`], when available (`#98`).
    #[must_use]
    #[inline]
    pub fn closed_dispatch(&self) -> Option<Arc<ClosedDispatchIndex>> {
        match self {
            Oracle::Rung2(o, _) => o.closed_dispatch().cloned(),
            Oracle::Rung0(_) | Oracle::Rung1(..) => None,
        }
    }

    /// Whether `site` is a lexical-environment allocation (the
    /// may-direction env fallback's fact filter; `false` on rungs 0/1).
    pub fn is_env_site(&self, site: InstId) -> bool {
        match self {
            Oracle::Rung2(o, _) => o.is_env_site(site),
            // unreachable: the only caller (problem.rs GetLexVar fallback)
            // is guarded by lex_env_at(...) -> Some, which fires only on
            // Oracle::Rung2, so `self` here always dispatches above.
            _ => false,
        }
    }

    /// Store-base alias re-keying: a taint on the store's VALUE, written
    /// through `object.key` at `store`. The refined arms return the taint
    /// re-keyed by the REFINED site set of `object` when the engine's
    /// answer is precise; the caller skips its baseline (rung-0) re-key
    /// then. Rung 0 injects nothing (aliasing is resolved at the fact key).
    pub fn aliases_of_store(
        &self,
        taint: &TaintFact,
        object: ValueId,
        key: FieldKey,
        store: InstId,
        cap: usize,
    ) -> Vec<TaintFact> {
        let ans = match self {
            Oracle::Rung0(_) => return Vec::new(),
            Oracle::Rung1(o, _) => o.query(object, store),
            Oracle::Rung2(o, _) => o.query(object, store),
        };
        if !ans.precise_for_keying() {
            return Vec::new();
        }
        let mut chain = FieldChain::new().pushed(key, cap);
        for &k in taint.fields.elements() {
            chain = chain.pushed(k, cap);
        }
        if ans.sites.len() == 1
            && let Some(site) = ans.sites.iter().next()
        {
            let weak = !self.is_concrete_singleton_site(site);
            return vec![TaintFact {
                base: TaintBase::Heap(HeapKey::Site { site, weak }),
                fields: chain,
            }];
        }
        ans.sites
            .iter()
            .map(|site| TaintFact {
                base: TaintBase::Heap(HeapKey::weak(site)),
                fields: chain.clone(),
            })
            .collect()
    }
}

/// Implement the [`AliasOracle`] policy marker seam across
/// all precision-ladder arms (`Rung0`, `Rung1`, `Rung2`).
impl<F> AliasOracle<F> for Oracle<'_> {}

impl ClosedDispatchOracle for Oracle<'_> {
    fn precise_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        match self {
            Oracle::Rung0(o) => ClosedDispatchOracle::precise_sites_at(o, value, at),
            Oracle::Rung1(o, _) => ClosedDispatchOracle::precise_sites_at(o, value, at),
            Oracle::Rung2(o, _) => ClosedDispatchOracle::precise_sites_at(o, value, at),
        }
    }

    fn may_sites_at(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        match self {
            Oracle::Rung0(o) => ClosedDispatchOracle::may_sites_at(o, value, at),
            Oracle::Rung1(o, _) => ClosedDispatchOracle::may_sites_at(o, value, at),
            Oracle::Rung2(o, _) => ClosedDispatchOracle::may_sites_at(o, value, at),
        }
    }

    fn site_may_escape_to_host(&self, site: InstId) -> Option<bool> {
        match self {
            Oracle::Rung0(o) => ClosedDispatchOracle::site_may_escape_to_host(o, site),
            Oracle::Rung1(o, _) => ClosedDispatchOracle::site_may_escape_to_host(o, site),
            Oracle::Rung2(o, _) => ClosedDispatchOracle::site_may_escape_to_host(o, site),
        }
    }

    fn known_sites_ignoring_unknown(&self, value: ValueId, at: InstId) -> Option<AllocSiteSet> {
        match self {
            Oracle::Rung0(o) => ClosedDispatchOracle::known_sites_ignoring_unknown(o, value, at),
            Oracle::Rung1(o, _) => ClosedDispatchOracle::known_sites_ignoring_unknown(o, value, at),
            Oracle::Rung2(o, _) => ClosedDispatchOracle::known_sites_ignoring_unknown(o, value, at),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::pta::{PtaConfig, analyze_with_links_and_roots};
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, Edge, EdgeKind, FunctionData, Inst, Value};
    use erek_ir::module::{
        ClassData, ClassRole, FuncRole, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::PhiInput;
    use erek_ir::ty::{StaticTy, Ty};
    use erek_ir::{BlockId, ClassId, Dialect, Op, ValueDef};

    fn push_inst(
        m: &mut Module,
        block: BlockId,
        op: Op,
        result_ty: Option<Ty>,
    ) -> (InstId, Option<ValueId>) {
        let iid = InstId::new(m.insts.len() as u32);
        let res = result_ty.map(|ty| {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            vid
        });
        m.insts.push(Inst {
            op,
            result: res,
            block,
            loc: None,
        });
        m.blocks[block.index()].insts.push(iid);
        (iid, res)
    }

    #[test]
    fn resolve_memo_reuses_canonical_ets_null_site_across_trailing_null_phis() {
        let mut m = Module::new();

        // Class 0 & Function 0: dynamic function with 2,048 leading dynamic instructions.
        let dyn_desc = m.sym.intern("L_GLOBAL;");
        let dyn_name = m.sym.intern("_GLOBAL");
        let mut dyn_cls = ClassData::new(dyn_desc, dyn_name);
        dyn_cls.role = ClassRole::Global;
        let dyn_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(dyn_cls);

        let dyn_fn_name = m.sym.intern("func_main_0");
        let mut dyn_fd = FunctionData::new(dyn_cid, dyn_fn_name, FunctionKind::Function);
        dyn_fd.role = FuncRole::ModuleInit;
        let b_dyn = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        dyn_fd.blocks.push(b_dyn);
        let dyn_fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(dyn_fd);
        m.classes[dyn_cid.index()].methods.push(dyn_fid);

        for _ in 0..2_048 {
            let _ = push_inst(&mut m, b_dyn, Op::LoadGlobalObject, Some(Ty::Any));
        }
        let _ = push_inst(&mut m, b_dyn, Op::Return { value: None }, None);

        // Static classes & Function 1: trailing `Op::EtsNullValue` + 256 `Op::Phi` merges (#146).
        let ets_desc = m.sym.intern("Lpkg/ETSGLOBAL;");
        let ets_name = m.sym.intern("pkg.ETSGLOBAL");
        let mut ets_cls = ClassData::new(ets_desc, ets_name);
        ets_cls.modifiers = Modifiers::PUBLIC;
        ets_cls.source_lang = SourceLang::ArkTS;
        ets_cls.role = ClassRole::Global;
        let ets_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ets_cls);

        let null_desc = m.sym.intern("Lstd/core/Null;");
        let null_name = m.sym.intern("std.core.Null");
        let mut null_cls = ClassData::new(null_desc, null_name);
        null_cls.modifiers = Modifiers::PUBLIC.union(Modifiers::EXTERNAL);
        null_cls.source_lang = SourceLang::ArkTS;
        null_cls.role = ClassRole::Normal;
        let null_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(null_cls);

        let bool_ty = Ty::Static(StaticTy::U1);
        let null_ty = Ty::Static(StaticTy::Reference(null_cid));

        let cond_param = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: bool_ty.clone(),
        });
        let ref_param = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(1),
            ty: null_ty.clone(),
        });

        let b_entry = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let b_left = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_entry,
                kind: EdgeKind::Normal,
            }],
        });
        let b_right = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![Edge {
                from: b_entry,
                kind: EdgeKind::Normal,
            }],
        });
        let b_merge = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block {
            insts: Vec::new(),
            preds: vec![
                Edge {
                    from: b_left,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: b_right,
                    kind: EdgeKind::Normal,
                },
            ],
        });

        let fn_sym = m.sym.intern("mergeNullPhis");
        let mut static_fd = FunctionData::with_dialect_and_modifiers(
            ets_cid,
            fn_sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC.union(Modifiers::STATIC),
        );
        static_fd.frame_abi = FrameAbi::for_static_arkts(true);
        static_fd.params = vec![cond_param, ref_param];
        static_fd.sig = Some(Signature {
            return_ty: Some(Ty::Static(StaticTy::Void)),
            param_tys: vec![bool_ty, null_ty.clone()],
        });
        static_fd.blocks = vec![b_entry, b_left, b_right, b_merge];
        let static_fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(static_fd);
        m.classes[ets_cid.index()].methods.push(static_fid);

        let (null_iid, null_opt) =
            push_inst(&mut m, b_entry, Op::EtsNullValue, Some(null_ty.clone()));
        let null_val = null_opt.expect("EtsNullValue result");
        assert!(
            null_iid.index() >= 2_048,
            "trailing EtsNullValue must follow the 2,048 leading dynamic instructions"
        );
        let _ = push_inst(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: cond_param,
                true_dest: b_left,
                false_dest: b_right,
            },
            None,
        );
        let _ = push_inst(&mut m, b_left, Op::Branch { dest: b_merge }, None);
        let _ = push_inst(&mut m, b_right, Op::Branch { dest: b_merge }, None);

        let mut phi_vals = Vec::with_capacity(256);
        for _ in 0..256 {
            let (_, phi_opt) = push_inst(
                &mut m,
                b_merge,
                Op::Phi {
                    entries: vec![
                        PhiInput::normal(b_left, ref_param),
                        PhiInput::normal(b_right, null_val),
                    ],
                },
                Some(null_ty.clone()),
            );
            phi_vals.push(phi_opt.expect("Phi result"));
        }
        let (ret_iid, _) = push_inst(&mut m, b_merge, Op::Return { value: None }, None);

        let verify = erek_ir::verify_module(&m);
        assert!(
            verify.is_ok(),
            "hybrid fixture must verify cleanly: {verify:?}"
        );

        let links = ModuleLinkTable::build(&m);
        let cg = CallGraph::build_with_links(&m, &links);
        assert_eq!(
            cg.static_dispatch_for(&m)
                .canonical_ets_null_site()
                .inst_id(),
            Some(null_iid)
        );

        let pta_parts =
            analyze_with_links_and_roots(&m, &links, &cg, &PtaConfig::default(), None).into_parts();
        let target_null_set = AllocSiteSet::one(null_iid);
        let unrelated_set = AllocSiteSet::one(InstId::new(0));

        // Sample up to 4 fresh-memo passes (stopping immediately on `0`) so parallel
        // sibling unit tests building unrelated `CallGraph`s cannot cause false
        // positives while any per-`Phi` fallback scan (`>= 64..768` scans) fails (`#146`).
        let mut min_scan_delta = usize::MAX;
        for _ in 0..4 {
            let r1_oracle = Oracle::rung1(Rung1AliasOracle::with_links(&m, &cg, &links, None));
            let r1_direct = Oracle::Rung1(
                Rung1AliasOracle::with_links(&m, &cg, &links, None),
                ResolveMemo::default(),
            );
            let r2_oracle = Oracle::rung2(Rung2AliasOracle::new(
                &m,
                pta_parts.tables.clone(),
                pta_parts.stats,
            ));

            let scans_before = heap::canonical_ets_null_scan_count();
            for (label, oracle) in [
                ("Oracle::rung1", &r1_oracle),
                ("Oracle::Rung1(..., ResolveMemo::default())", &r1_direct),
                ("Oracle::rung2", &r2_oracle),
            ] {
                // Exercise cold ResolveMemo misses across each entrypoint first on disjoint quarters.
                for &phi_v in &phi_vals[0..64] {
                    assert!(
                        oracle.resolve(phi_v).sites.contains(null_iid),
                        "{label}: cold resolve must include trailing {null_iid:?}"
                    );
                }
                for &phi_v in &phi_vals[64..128] {
                    assert!(
                        oracle.site_info_at(phi_v, ret_iid).sites.contains(null_iid),
                        "{label}: cold site_info_at must include trailing {null_iid:?}"
                    );
                }
                for &phi_v in &phi_vals[128..192] {
                    assert!(
                        oracle.known_sites_contain(phi_v, ret_iid, null_iid),
                        "{label}: cold known_sites_contain must find trailing {null_iid:?}"
                    );
                }
                for &phi_v in &phi_vals[192..256] {
                    assert!(
                        oracle.known_sites_intersect(phi_v, ret_iid, &target_null_set),
                        "{label}: cold known_sites_intersect must intersect trailing {null_iid:?}"
                    );
                }

                // Verify all four queries across all 256 Phi values (warm + cross-method).
                for &phi_v in &phi_vals {
                    let resolved = oracle.resolve(phi_v);
                    assert!(
                        resolved.sites.contains(null_iid)
                            && resolved.has_phi
                            && resolved.has_unknown,
                        "{label}: resolve({phi_v:?}) unexpected {resolved:?}"
                    );
                    let at_ret = oracle.site_info_at(phi_v, ret_iid);
                    assert!(
                        at_ret.sites.contains(null_iid) && at_ret.has_phi,
                        "{label}: site_info_at({phi_v:?}) unexpected {at_ret:?}"
                    );
                    assert!(
                        oracle.known_sites_contain(phi_v, ret_iid, null_iid),
                        "{label}: known_sites_contain({phi_v:?}) must contain {null_iid:?}"
                    );
                    assert!(
                        !oracle.known_sites_contain(phi_v, ret_iid, InstId::new(0)),
                        "{label}: known_sites_contain({phi_v:?}) must reject unrelated dynamic inst"
                    );
                    assert!(
                        oracle.known_sites_intersect(phi_v, ret_iid, &target_null_set),
                        "{label}: known_sites_intersect({phi_v:?}) must intersect {null_iid:?}"
                    );
                    assert!(
                        !oracle.known_sites_intersect(phi_v, ret_iid, &unrelated_set),
                        "{label}: known_sites_intersect({phi_v:?}) must not intersect unrelated dynamic inst"
                    );
                }
            }
            let delta = heap::canonical_ets_null_scan_count().saturating_sub(scans_before);
            min_scan_delta = min_scan_delta.min(delta);
            if min_scan_delta == 0 {
                break;
            }
        }
        assert!(
            min_scan_delta <= 4,
            "ResolveMemo queries across 256 trailing-null Phis must reuse CanonicalEtsNullSite without rescanning module.insts (observed min delta {min_scan_delta})"
        );
    }
}
