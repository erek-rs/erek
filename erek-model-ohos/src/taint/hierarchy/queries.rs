//! `super` constructor/method, receiver `this`, and method-override queries on [`LocalViewHierarchy`].

use std::collections::HashSet;

use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::collections::DetHashMap;
use erek_ir::{CallKind, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintViewCtx;

use crate::reactive::PeeledVals;
use crate::reactive::hierarchy::{
    EulerSpan, OhosMethodIntervals, OhosOverrideIntervals, OhosViewForest, OrderedClassSite,
    coalesce_intervals, intervals_overlap,
};
use crate::taint::ohos_sdk::is_plausible_view_this_recv;

use super::{HierarchyEulerIndex, LocalViewHierarchy, MAX_CARRIER_CLASS_SITES};

/// Receiver classification result for a View SDK method call (`this.<m>(...)` or `r.<m>(...)`).
pub(in crate::taint) struct MayViewThisInfo {
    /// `true` iff `recv_obj` definitely evaluates to an instance of a View class at `call_iid`.
    pub(in crate::taint) definite_view_this: bool,
    /// `true` iff `definite_view_this` holds with a bounded, non-escaped, non-mixed View owner set.
    pub(in crate::taint) owners_sealed: bool,
    /// Candidate View `DefineClass` sites that `recv_obj` may refer to at `call_iid`.
    pub(in crate::taint) candidate_view_sites: Vec<InstId>,
    /// `true` iff `recv_obj` may refer to `> MAX_CARRIER_CLASS_SITES` (or all escaped) View classes.
    pub(in crate::taint) is_saturated: bool,
}

impl LocalViewHierarchy {
    #[inline]
    fn is_escaped_cls(&self, cls_site: InstId) -> bool {
        self.escaped_cls.all_escaped || self.escaped_cls.sites.contains(&cls_site)
    }

    #[inline]
    fn is_proto_mutated(&self, cls_site: InstId) -> bool {
        self.global_proto_mutated
            || self.proto_mutated_classes.contains(&cls_site)
            || (self.escaped_proto_mutated && self.is_escaped_cls(cls_site))
    }

    #[inline]
    fn is_dyn_overridden(&self, cls_site: InstId) -> bool {
        self.dyn_overridden_classes.contains(&cls_site)
            || (self.escaped_dyn_overridden && self.is_escaped_cls(cls_site))
    }

    pub(super) fn rebuild_euler_index(&mut self, class_sites_ordered: &[OrderedClassSite]) {
        let all_sites: Vec<InstId> = class_sites_ordered
            .iter()
            .map(|s| s.cls_site)
            .chain(self.class_super_site.keys().copied())
            .chain(self.class_super_site.values().copied())
            .chain(self.sdk_base_class_sites.iter().copied())
            .chain(self.direct_sdk_base_classes.iter().copied())
            .chain(self.escaped_cls.sites.iter().copied())
            .chain(self.proto_mutated_classes.iter().copied())
            .chain(self.dyn_overridden_classes.iter().copied())
            .chain(self.definite_own_inst_overrides.iter().map(|&(cs, _)| cs))
            .chain(self.own_inst_overrides.iter().map(|&(cs, _)| cs))
            .chain(self.bridged_prop_set.iter().map(|&(cs, _)| cs))
            .chain(self.inst_methods_by_class.keys().map(|&(cs, _)| cs))
            .chain(self.overflow_direct_groups.keys().map(|t| t.class_site))
            .collect();

        let forest = OhosViewForest::build(
            all_sites,
            &self.class_super_site,
            &self.view_class_sites,
            Some(&self.direct_sdk_base_classes),
            |cs| self.is_escaped_cls(cs),
            |cs| self.is_proto_mutated(cs),
            |cs| self.is_dyn_overridden(cs),
        );

        let mut raw_definite_overrides: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        let mut raw_inclusive_overrides: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        let mut raw_strict_desc_overrides: DetHashMap<Sym, Vec<EulerSpan>> = DetHashMap::default();
        for &(cs, prop) in &self.definite_own_inst_overrides {
            if let Some(span) = forest.span_of(cs) {
                raw_definite_overrides.entry(prop).or_default().push(span);
            }
        }
        for &(cs, prop) in &self.own_inst_overrides {
            if let Some(span) = forest.span_of(cs) {
                raw_inclusive_overrides.entry(prop).or_default().push(span);
                let lo = span.lo.saturating_add(1);
                if lo < span.hi {
                    raw_strict_desc_overrides
                        .entry(prop)
                        .or_default()
                        .push(EulerSpan { lo, hi: span.hi });
                }
            }
        }
        for &(cs, prop) in &self.bridged_prop_set {
            if let Some(span) = forest.span_of(cs) {
                let lo = span.lo.saturating_add(1);
                if lo < span.hi {
                    raw_strict_desc_overrides
                        .entry(prop)
                        .or_default()
                        .push(EulerSpan { lo, hi: span.hi });
                }
            }
        }
        let overrides = OhosOverrideIntervals {
            definite_override_intervals: raw_definite_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            inclusive_override_intervals: raw_inclusive_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            strict_desc_override_intervals: raw_strict_desc_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect(),
            escaped_proto_syms: self.escaped_proto_overrides.clone(),
            escaped_proto_dirty: self.escaped_proto_mutated || self.escaped_dyn_overridden,
            all_classes_escaped: self.escaped_cls.all_escaped,
            global_overridden_syms: self.shadowed_sdk_view_methods.clone(),
            global_dirty: self.all_sdk_view_methods_shadowed || self.global_proto_mutated,
        };

        let methods = OhosMethodIntervals::build(
            &forest,
            &self.view_class_sites,
            !self.saturated_view_funcs.is_empty(),
            &self.definite_method_sites,
            &self.inst_methods_by_class,
            &self.overflow_direct_groups,
            &self.saturated_proto_methods_by_sym,
            &self.saturated_view_prop_closures,
            &self.escaped_proto_methods_by_sym,
            &self.escaped_view_prop_closures,
        );

        self.euler = HierarchyEulerIndex {
            forest,
            overrides,
            methods,
        };
    }

    /// Whether `iid` inside `fid` is a `super(...)` call in a **direct** subclass
    /// constructor of an unshadowed SDK base class (`ViewPU` or OHOS lifecycle).
    /// Returns `Some(ctor_fid)` when matched.
    pub(in crate::taint) fn is_direct_sdk_super_ctor_call(
        &self,
        peeled: &PeeledVals,
        module: &Module,
        fid: FuncId,
        kind: CallKind,
        callee: ValueId,
    ) -> Option<FuncId> {
        if self.global_proto_mutated || self.ambiguous_sdk_funcs.contains(&fid) {
            return None;
        }
        let &ctor_fid = self.ctor_of_sdk_func.get(&fid)?;
        match kind {
            CallKind::Super | CallKind::SuperSpread | CallKind::SuperForwardAllArgs => {
                if fid != ctor_fid {
                    return None;
                }
            }
            CallKind::SuperArrow => {
                let pcal = peeled.mov(callee);
                if matches!(
                    module.value(pcal).and_then(|v| match v.def {
                        ValueDef::Inst(li) => module.inst(li).map(|i| &i.op),
                        _ => None,
                    }),
                    Some(Op::LoadSuper { .. })
                ) {
                    return None;
                }
            }
            _ => return None,
        }
        let &cls_site = self.ctor_to_class_site.get(&ctor_fid)?;
        if !self.direct_sdk_base_classes.contains(&cls_site) || self.is_proto_mutated(cls_site) {
            return None;
        }
        Some(ctor_fid)
    }

    /// Returns `false` iff `cls_site`'s static inheritance chain ends at an unshadowed
    /// external SDK base class and **no** internal user superclass strictly above
    /// `cls_site` defines `method_sym` (nor is `method_sym` shadowed on `SDKBase.prototype`).
    pub(in crate::taint) fn is_method_defined_in_strict_superclasses(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> bool {
        if !self.sdk_base_class_sites.contains(&cls_site)
            || self.euler.overrides.global_dirty
            || self
                .euler
                .overrides
                .global_overridden_syms
                .contains(&method_sym)
            || self.is_proto_mutated(cls_site)
        {
            return true;
        }
        let Some(&u) = self.euler.forest.cls_to_idx.get(&cls_site) else {
            return true;
        };
        let ui = u as usize;
        if !self.euler.forest.strict_super_chain_clean[ui]
            || (self.euler.forest.strict_anc_escaped[ui]
                && self
                    .euler
                    .overrides
                    .escaped_proto_syms
                    .contains(&method_sym))
        {
            return true;
        }
        let tin_u = self.euler.forest.tin[ui];
        self.euler
            .overrides
            .strict_desc_override_intervals
            .get(&method_sym)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }

    /// Whether `cls_site` or any internal superclass (`Ancestors ∪ {self}`)
    /// definitely defines an own override of `method_sym`.
    pub(in crate::taint) fn is_method_overridden_on_or_above(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> bool {
        let Some(&u) = self.euler.forest.cls_to_idx.get(&cls_site) else {
            return self
                .definite_own_inst_overrides
                .contains(&(cls_site, method_sym));
        };
        let tin_u = self.euler.forest.tin[u as usize];
        self.euler
            .overrides
            .definite_override_intervals
            .get(&method_sym)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }

    pub(in crate::taint) fn is_method_overridden_in_hierarchy(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> bool {
        if self.euler.overrides.global_dirty
            || self
                .euler
                .overrides
                .global_overridden_syms
                .contains(&method_sym)
            || self.is_proto_mutated(cls_site)
            || (self.escaped_cls.all_escaped
                && (self.euler.overrides.escaped_proto_dirty
                    || self
                        .euler
                        .overrides
                        .escaped_proto_syms
                        .contains(&method_sym)))
        {
            return true;
        }
        let Some(&u) = self.euler.forest.cls_to_idx.get(&cls_site) else {
            return self.is_dyn_overridden(cls_site)
                || self.own_inst_overrides.contains(&(cls_site, method_sym))
                || (self.is_escaped_cls(cls_site)
                    && self
                        .euler
                        .overrides
                        .escaped_proto_syms
                        .contains(&method_sym));
        };
        let ui = u as usize;
        if self.euler.forest.family_dirty[ui]
            || (self.euler.forest.family_escaped[ui]
                && self
                    .euler
                    .overrides
                    .escaped_proto_syms
                    .contains(&method_sym))
        {
            return true;
        }
        self.euler
            .overrides
            .inclusive_override_intervals
            .get(&method_sym)
            .is_some_and(|iv| {
                intervals_overlap(iv, self.euler.forest.tin[ui], self.euler.forest.tout[ui])
            })
    }

    fn is_hierarchy_this_at(
        &self,
        peeled: &PeeledVals,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        fid: FuncId,
        call_iid: InstId,
        recv_obj: ValueId,
        allowed_class_sites: &HashSet<InstId>,
    ) -> bool {
        let pv = peeled.mov(recv_obj);
        if self
            .valid_sdk_this
            .get(&fid)
            .is_some_and(|s| s.contains(&recv_obj) || s.contains(&pv))
        {
            return true;
        }
        if let Some(ValueDef::Inst(giid)) = ctx.module().value(pv).map(|v| v.def)
            && let Some(Op::GetLexVar { slot, kind, .. }) = ctx.module().inst(giid).map(|i| &i.op)
            && *kind != LexEnvKind::Patch
        {
            let eids = ctx.static_lex_env().env_ids_at(giid);
            let f_cid = ctx
                .links()
                .func_class(fid)
                .or_else(|| ctx.module().func(fid).map(|f| f.class_id))
                .unwrap_or(erek_ir::ClassId::new(0));
            let slot_key = (f_cid, *kind, *slot);
            if !eids.is_empty()
                && !self.unmapped_non_this_slots.contains(&slot_key)
                && eids.iter().all(|&eid| {
                    self.this_lex_slots.contains(&(eid, *slot))
                        && !self.non_this_lex_slots.contains(&(eid, *slot))
                })
            {
                return true;
            }
        }
        if !self.direct_sdk_member_funcs.contains(&fid)
            && matches!(
                ctx.module().value(pv).map(|v| v.def),
                Some(ValueDef::Inst(_))
            )
            && is_plausible_view_this_recv(ctx.module(), pv)
        {
            let oracle = ctx.oracle();
            let info = oracle.site_info_at(pv, call_iid);
            if !info.sites.is_empty() && !info.has_unknown {
                return info.sites.iter().all(|s| {
                    let cals = ctx.callgraph().callees_of_call_at(s);
                    if cals.is_empty() {
                        return false;
                    }
                    if let Some(Op::Call { callee, .. }) = ctx.module().inst(s).map(|i| &i.op) {
                        let pcal = peeled.mov(*callee);
                        if self.may_unknown_cls.contains(callee)
                            || self.may_unknown_cls.contains(&pcal)
                            || self.saturated_val_cls.contains(callee)
                            || self.saturated_val_cls.contains(&pcal)
                            || oracle.site_info_at(*callee, s).has_unknown
                        {
                            return false;
                        }
                    }
                    cals.iter().all(|cf| {
                        self.ctor_to_class_site.get(cf).is_some_and(|cs| {
                            allowed_class_sites.contains(cs)
                                && !self.non_self_return_class_sites.contains(cs)
                        })
                    })
                });
            }
        }
        false
    }

    #[inline]
    pub(in crate::taint) fn is_view_class_site(&self, cls_site: InstId) -> bool {
        self.view_class_sites.contains(&cls_site)
    }

    #[inline]
    pub(in crate::taint) fn view_func_owners(&self, fid: FuncId) -> &[InstId] {
        self.view_func_class_sites
            .get(&fid)
            .map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(in crate::taint) fn is_saturated_view_func(&self, fid: FuncId) -> bool {
        self.saturated_view_funcs.contains(&fid)
    }

    #[inline]
    pub(in crate::taint) fn has_non_view_owner(&self, fid: FuncId) -> bool {
        self.non_view_owned_funcs.contains(&fid)
    }

    #[inline]
    pub(in crate::taint) fn is_view_this_at(
        &self,
        peeled: &PeeledVals,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        fid: FuncId,
        call_iid: InstId,
        recv_obj: ValueId,
    ) -> bool {
        !self.non_view_owned_funcs.contains(&fid)
            && (self.view_func_class_sites.contains_key(&fid)
                || self.saturated_view_funcs.contains(&fid))
            && self.is_hierarchy_this_at(
                peeled,
                ctx,
                fid,
                call_iid,
                recv_obj,
                &self.view_class_sites,
            )
    }

    pub(in crate::taint) fn may_view_this_info_at(
        &self,
        peeled: &PeeledVals,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        fid: FuncId,
        call_iid: InstId,
        recv_obj: ValueId,
    ) -> MayViewThisInfo {
        let pv = peeled.mov(recv_obj);
        let module = ctx.module();
        let fid_owners = self.view_func_owners(fid);
        let fid_sat = self.is_saturated_view_func(fid);
        let fid_esc = self.escaped_proto_bound_funcs.contains(&fid);
        let fid_has_view_ctx = !fid_owners.is_empty() || fid_sat || fid_esc;
        let fid_non_view = self.non_view_owned_funcs.contains(&fid);

        let mut cands: Vec<InstId> = Vec::new();
        let mut is_sat = false;
        let push_cand = |cands: &mut Vec<InstId>, is_sat: &mut bool, cs: InstId| {
            if !cands.contains(&cs) {
                if cands.len() < MAX_CARRIER_CLASS_SITES {
                    cands.push(cs);
                } else {
                    *is_sat = true;
                }
            }
        };
        let add_fid_view_owners = |cands: &mut Vec<InstId>, is_sat: &mut bool| {
            *is_sat |= fid_sat;
            for &cs in fid_owners {
                push_cand(cands, is_sat, cs);
            }
            if fid_esc {
                *is_sat |= self.escaped_view_sites_saturated;
                for &cs in &self.escaped_view_sites {
                    push_cand(cands, is_sat, cs);
                }
            }
        };

        // 1. Check definite lexical / parameter `this` of `fid`.
        if fid_has_view_ctx && !fid_non_view {
            let mut is_def_lex_this = self
                .valid_sdk_this
                .get(&fid)
                .is_some_and(|s| s.contains(&recv_obj) || s.contains(&pv));
            if !is_def_lex_this
                && let Some(ValueDef::Inst(giid)) = module.value(pv).map(|v| v.def)
                && let Some(Op::GetLexVar { slot, kind, .. }) = module.inst(giid).map(|i| &i.op)
                && *kind != LexEnvKind::Patch
            {
                let eids = ctx.static_lex_env().env_ids_at(giid);
                let f_cid = ctx
                    .links()
                    .func_class(fid)
                    .or_else(|| module.func(fid).map(|f| f.class_id))
                    .unwrap_or(erek_ir::ClassId::new(0));
                let slot_key = (f_cid, *kind, *slot);
                if !eids.is_empty()
                    && !self.unmapped_non_this_slots.contains(&slot_key)
                    && eids.iter().all(|&eid| {
                        self.this_lex_slots.contains(&(eid, *slot))
                            && !self.non_this_lex_slots.contains(&(eid, *slot))
                    })
                {
                    is_def_lex_this = true;
                }
            }
            if is_def_lex_this {
                add_fid_view_owners(&mut cands, &mut is_sat);
                let owners_sealed = !cands.is_empty() && !is_sat && !fid_esc;
                return MayViewThisInfo {
                    definite_view_this: true,
                    owners_sealed,
                    candidate_view_sites: cands,
                    is_saturated: is_sat,
                };
            }
        }

        // 2. Check `may_this` (`Phi(this, otherParam)` or mixed View + non-View `this`).
        let mut is_lex_may_this = false;
        if fid_has_view_ctx {
            is_lex_may_this = self.any_may_view_this.contains(&(fid, recv_obj))
                || self.any_may_view_this.contains(&(fid, pv));
            if is_lex_may_this {
                add_fid_view_owners(&mut cands, &mut is_sat);
            }
        }

        // 3. Check PTA `oracle.site_info_at` for `new View()` allocation sites
        //    (excluding `GetLexVar` reads of lexical slots poisoned by conflicting non-`this` stores).
        let is_conflicted_lex_get = if let Some(ValueDef::Inst(giid)) =
            module.value(pv).map(|v| v.def)
            && let Some(Op::GetLexVar { slot, kind, .. }) = module.inst(giid).map(|i| &i.op)
            && *kind != LexEnvKind::Patch
        {
            let eids = ctx.static_lex_env().env_ids_at(giid);
            let f_cid = ctx
                .links()
                .func_class(fid)
                .or_else(|| module.func(fid).map(|f| f.class_id))
                .unwrap_or(erek_ir::ClassId::new(0));
            let slot_key = (f_cid, *kind, *slot);
            self.unmapped_conflicting_non_this_slots.contains(&slot_key)
                || (!eids.is_empty()
                    && eids
                        .iter()
                        .all(|&eid| self.conflicting_non_this_lex_slots.contains(&(eid, *slot))))
        } else {
            false
        };
        if !is_conflicted_lex_get && is_plausible_view_this_recv(module, pv) {
            let oracle = ctx.oracle();
            let info = oracle.site_info_at(pv, call_iid);
            if !info.sites.is_empty() {
                let mut all_sites_view = !info.has_unknown
                    && !is_lex_may_this
                    && matches!(module.value(pv).map(|v| v.def), Some(ValueDef::Inst(_)));
                let mut all_callees_sealed = all_sites_view;
                for s in info.sites.iter() {
                    let Some(Op::Call {
                        callee: new_cal,
                        kind: CallKind::New | CallKind::NewSpread,
                        ..
                    }) = module.inst(s).map(|i| &i.op)
                    else {
                        all_sites_view = false;
                        all_callees_sealed = false;
                        continue;
                    };
                    let pnew_cal = peeled.mov(*new_cal);
                    let cal_sat = self.saturated_val_cls.contains(new_cal)
                        || self.saturated_val_cls.contains(&pnew_cal);
                    if cal_sat {
                        is_sat = true;
                        all_callees_sealed = false;
                    }
                    if self.may_unknown_cls.contains(new_cal)
                        || self.may_unknown_cls.contains(&pnew_cal)
                        || oracle.site_info_at(*new_cal, s).has_unknown
                    {
                        all_callees_sealed = false;
                    }
                    let cals = ctx.callgraph().callees_of_call_at(s);
                    if cals.is_empty() {
                        if !cal_sat {
                            all_sites_view = false;
                        }
                        all_callees_sealed = false;
                        continue;
                    }
                    for cf in cals {
                        if let Some(&cs) = self.ctor_to_class_site.get(cf)
                            && self.view_class_sites.contains(&cs)
                        {
                            push_cand(&mut cands, &mut is_sat, cs);
                            if self.non_self_return_class_sites.contains(&cs) {
                                all_sites_view = false;
                                all_callees_sealed = false;
                            }
                        } else {
                            all_sites_view = false;
                            all_callees_sealed = false;
                        }
                    }
                }
                if all_sites_view && (!cands.is_empty() || is_sat) {
                    let owners_sealed = all_callees_sealed && !cands.is_empty() && !is_sat;
                    return MayViewThisInfo {
                        definite_view_this: true,
                        owners_sealed,
                        candidate_view_sites: cands,
                        is_saturated: is_sat,
                    };
                }
            }
        }

        MayViewThisInfo {
            definite_view_this: false,
            owners_sealed: false,
            candidate_view_sites: cands,
            is_saturated: is_sat,
        }
    }

    #[inline]
    pub(in crate::taint) fn is_sdk_this_at(
        &self,
        peeled: &PeeledVals,
        ctx: &ReactiveTaintViewCtx<'_, '_>,
        fid: FuncId,
        call_iid: InstId,
        recv_obj: ValueId,
    ) -> bool {
        self.sdk_func_class_site.contains_key(&fid)
            && self.is_hierarchy_this_at(
                peeled,
                ctx,
                fid,
                call_iid,
                recv_obj,
                &self.sdk_base_class_sites,
            )
    }

    #[inline]
    pub(in crate::taint) fn extend_saturated_view_method_targets(
        &self,
        method_sym: Sym,
        on_func: impl FnMut(FuncId),
    ) {
        self.euler.methods.extend_saturated_view_targets(
            &self.overflow_method_groups,
            method_sym,
            on_func,
        );
    }

    pub(in crate::taint) fn resolve_view_method_targets(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> Vec<FuncId> {
        self.euler.methods.resolve_targets(
            &self.euler.forest,
            &self.class_super_site,
            &self.view_class_sites,
            self.is_escaped_cls(cls_site),
            &self.inst_methods_by_class,
            &self.overflow_method_groups,
            &self.overflow_direct_groups,
            &self.saturated_proto_methods_by_sym,
            &self.saturated_view_prop_closures,
            &self.escaped_proto_methods_by_sym,
            &self.escaped_view_prop_closures,
            cls_site,
            method_sym,
        )
    }
}
