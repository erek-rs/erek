//! `super` constructor/method, receiver `this`, and method-override queries on [`LocalViewHierarchy`].

use std::collections::{BTreeSet, HashSet};

use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::collections::DetHashMap;
use erek_ir::{CallKind, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintViewCtx;

use crate::reactive::{PeeledVals, coalesce_intervals};
use crate::taint::ohos_sdk::is_plausible_view_this_recv;

use super::{
    HierarchyEulerIndex, LocalViewHierarchy, MAX_CARRIER_CLASS_SITES, MethodDefinerNode,
    NearestMethodInterval, OverflowMethodTin,
};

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

#[inline]
fn intervals_overlap(intervals: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    if lo >= hi {
        return false;
    }
    let idx = intervals.partition_point(|&(_, b)| b <= lo);
    intervals.get(idx).is_some_and(|&(a, _)| a < hi)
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

    pub(super) fn rebuild_euler_index(
        &mut self,
        class_sites_ordered: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    ) {
        let mut all_sites: Vec<InstId> = class_sites_ordered
            .iter()
            .map(|&(cs, ..)| cs)
            .chain(self.class_super_site.keys().copied())
            .chain(self.class_super_site.values().copied())
            .chain(self.class_sub_sites.keys().copied())
            .chain(
                self.class_sub_sites
                    .values()
                    .flat_map(|v| v.iter().copied()),
            )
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
        all_sites.sort_unstable_by_key(|id| id.raw());
        all_sites.dedup();

        let n = all_sites.len();
        let mut cls_to_idx: DetHashMap<InstId, u32> = DetHashMap::default();
        for (i, &cs) in all_sites.iter().enumerate() {
            if let Ok(u) = u32::try_from(i) {
                cls_to_idx.insert(cs, u);
            }
        }

        let mut forest_parent: Vec<Option<u32>> = vec![None; n];
        let mut is_cycle_node: Vec<bool> = vec![false; n];
        let mut visit_state: Vec<u8> = vec![0; n];
        let mut path: Vec<u32> = Vec::new();
        for start in 0..n {
            if visit_state[start] != 0 {
                continue;
            }
            path.clear();
            let mut cur = start;
            loop {
                visit_state[cur] = 1;
                path.push(cur as u32);
                let Some(sup_u) = self
                    .class_super_site
                    .get(&all_sites[cur])
                    .and_then(|s| cls_to_idx.get(s).copied())
                else {
                    break;
                };
                let sup_i = sup_u as usize;
                match visit_state[sup_i] {
                    0 => {
                        forest_parent[cur] = Some(sup_u);
                        cur = sup_i;
                    }
                    1 => {
                        if let Some(cyc_pos) = path.iter().position(|&p| p == sup_u) {
                            for &cyc_u in &path[cyc_pos..] {
                                is_cycle_node[cyc_u as usize] = true;
                            }
                        }
                        break;
                    }
                    _ => {
                        forest_parent[cur] = Some(sup_u);
                        break;
                    }
                }
            }
            for &u in &path {
                visit_state[u as usize] = 2;
            }
        }

        let is_escaped_node: Vec<bool> =
            (0..n).map(|i| self.is_escaped_cls(all_sites[i])).collect();
        let is_dirty_node: Vec<bool> = (0..n)
            .map(|i| {
                let cs = all_sites[i];
                is_cycle_node[i] || self.is_proto_mutated(cs) || self.is_dyn_overridden(cs)
            })
            .collect();

        let mut children: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (u, &p_opt) in forest_parent.iter().enumerate() {
            if let Some(p) = p_opt
                && let Ok(uu) = u32::try_from(u)
            {
                children[p as usize].push(uu);
            }
        }

        let mut tin: Vec<u32> = vec![0; n];
        let mut tout: Vec<u32> = vec![0; n];
        let mut anc_dirty: Vec<bool> = vec![false; n];
        let mut sub_dirty: Vec<bool> = is_dirty_node.clone();
        let mut anc_escaped: Vec<bool> = vec![false; n];
        let mut sub_escaped: Vec<bool> = is_escaped_node.clone();
        let mut sub_has_view: Vec<bool> = (0..n)
            .map(|i| self.view_class_sites.contains(&all_sites[i]))
            .collect();
        let mut strict_super_chain_clean: Vec<bool> = vec![false; n];
        let mut strict_anc_escaped: Vec<bool> = vec![false; n];
        let mut timer = 0u32;
        let mut dfs: Vec<(u32, u32)> = Vec::new();
        for (root, &p_opt) in forest_parent.iter().enumerate() {
            if p_opt.is_some() {
                continue;
            }
            let Ok(root_u) = u32::try_from(root) else {
                continue;
            };
            dfs.push((root_u, 0));
            while let Some(&mut (u, ref mut ci)) = dfs.last_mut() {
                let ui = u as usize;
                if *ci == 0 {
                    tin[ui] = timer;
                    timer += 1;
                    let cur_cs = all_sites[ui];
                    anc_dirty[ui] = is_dirty_node[ui]
                        || forest_parent[ui].is_some_and(|p| anc_dirty[p as usize]);
                    anc_escaped[ui] = is_escaped_node[ui]
                        || forest_parent[ui].is_some_and(|p| anc_escaped[p as usize]);
                    strict_super_chain_clean[ui] =
                        if is_cycle_node[ui] || self.is_proto_mutated(cur_cs) {
                            false
                        } else if let Some(p) = forest_parent[ui] {
                            let pi = p as usize;
                            strict_super_chain_clean[pi] && !self.is_dyn_overridden(all_sites[pi])
                        } else {
                            self.direct_sdk_base_classes.contains(&cur_cs)
                        };
                    strict_anc_escaped[ui] = forest_parent[ui].is_some_and(|p| {
                        let pi = p as usize;
                        strict_anc_escaped[pi] || is_escaped_node[pi]
                    });
                }
                if (*ci as usize) < children[ui].len() {
                    let child = children[ui][*ci as usize];
                    *ci += 1;
                    dfs.push((child, 0));
                } else {
                    tout[ui] = timer;
                    if let Some(p) = forest_parent[ui] {
                        let pi = p as usize;
                        sub_dirty[pi] |= sub_dirty[ui];
                        sub_escaped[pi] |= sub_escaped[ui];
                        sub_has_view[pi] |= sub_has_view[ui];
                    }
                    dfs.pop();
                }
            }
        }

        let family_dirty: Vec<bool> = (0..n).map(|i| anc_dirty[i] || sub_dirty[i]).collect();
        let family_escaped: Vec<bool> = (0..n).map(|i| anc_escaped[i] || sub_escaped[i]).collect();

        let mut raw_definite_overrides: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        let mut raw_inclusive_overrides: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        let mut raw_strict_desc_overrides: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        for &(cs, prop) in &self.definite_own_inst_overrides {
            if let Some(&u) = cls_to_idx.get(&cs) {
                let ui = u as usize;
                raw_definite_overrides
                    .entry(prop)
                    .or_default()
                    .push((tin[ui], tout[ui]));
            }
        }
        for &(cs, prop) in &self.own_inst_overrides {
            if let Some(&u) = cls_to_idx.get(&cs) {
                let ui = u as usize;
                raw_inclusive_overrides
                    .entry(prop)
                    .or_default()
                    .push((tin[ui], tout[ui]));
                let lo = tin[ui].saturating_add(1);
                if lo < tout[ui] {
                    raw_strict_desc_overrides
                        .entry(prop)
                        .or_default()
                        .push((lo, tout[ui]));
                }
            }
        }
        for &(cs, prop) in &self.bridged_prop_set {
            if let Some(&u) = cls_to_idx.get(&cs) {
                let ui = u as usize;
                let lo = tin[ui].saturating_add(1);
                if lo < tout[ui] {
                    raw_strict_desc_overrides
                        .entry(prop)
                        .or_default()
                        .push((lo, tout[ui]));
                }
            }
        }
        let definite_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>> =
            raw_definite_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect();
        let inclusive_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>> =
            raw_inclusive_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect();
        let strict_desc_override_intervals: DetHashMap<Sym, Box<[(u32, u32)]>> =
            raw_strict_desc_overrides
                .into_iter()
                .map(|(p, raw)| (p, coalesce_intervals(raw)))
                .collect();

        let mut method_tins: DetHashMap<Sym, Vec<(u32, InstId)>> = DetHashMap::default();
        let mut raw_method_definers: DetHashMap<Sym, Vec<(u32, u32, InstId)>> =
            DetHashMap::default();
        let mut raw_method_intervals: DetHashMap<Sym, Vec<(u32, u32)>> = DetHashMap::default();
        for &(cs, prop) in self.inst_methods_by_class.keys() {
            if let Some(&u) = cls_to_idx.get(&cs) {
                let ui = u as usize;
                let lo = tin[ui];
                let hi = tout[ui];
                method_tins.entry(prop).or_default().push((lo, cs));
                raw_method_definers
                    .entry(prop)
                    .or_default()
                    .push((lo, hi, cs));
                raw_method_intervals.entry(prop).or_default().push((lo, hi));
            }
        }
        for list in method_tins.values_mut() {
            list.sort_unstable_by_key(|&(t, _)| t);
            list.dedup_by_key(|&mut (t, _)| t);
        }
        let mut nearest_method_intervals: DetHashMap<Sym, Box<[NearestMethodInterval]>> =
            DetHashMap::default();
        let mut method_definer_chains: DetHashMap<Sym, Box<[MethodDefinerNode]>> =
            DetHashMap::default();
        let mut active_stack: Vec<NearestMethodInterval> = Vec::new();
        for (prop, mut definers) in raw_method_definers {
            definers.sort_unstable_by_key(|&(lo, hi, _)| (lo, std::cmp::Reverse(hi)));
            definers.dedup_by_key(|&mut (lo, _, _)| lo);
            active_stack.clear();
            let mut chain_nodes: Vec<MethodDefinerNode> = Vec::with_capacity(definers.len());
            let mut segments: Vec<NearestMethodInterval> = Vec::with_capacity(definers.len() * 2);
            for (def_lo, def_hi, def_cs) in definers {
                if def_lo >= def_hi {
                    continue;
                }
                while let Some(&top) = active_stack.last() {
                    if top.hi <= def_lo {
                        if top.lo < top.hi {
                            segments.push(top);
                        }
                        active_stack.pop();
                    } else {
                        break;
                    }
                }
                let parent_chain_idx = if self.definite_method_sites.contains(&(def_cs, prop)) {
                    None
                } else {
                    active_stack.last().map(|top| top.chain_idx)
                };
                let Ok(cur_chain_idx) = u32::try_from(chain_nodes.len()) else {
                    continue;
                };
                chain_nodes.push(MethodDefinerNode {
                    cls_site: def_cs,
                    prev_idx: parent_chain_idx,
                });
                if let Some(top) = active_stack.last_mut() {
                    if top.lo < def_lo {
                        segments.push(NearestMethodInterval {
                            lo: top.lo,
                            hi: def_lo,
                            chain_idx: top.chain_idx,
                        });
                    }
                    top.lo = def_hi;
                }
                active_stack.push(NearestMethodInterval {
                    lo: def_lo,
                    hi: def_hi,
                    chain_idx: cur_chain_idx,
                });
            }
            while let Some(top) = active_stack.pop() {
                if top.lo < top.hi {
                    segments.push(top);
                }
            }
            nearest_method_intervals.insert(prop, segments.into_boxed_slice());
            method_definer_chains.insert(prop, chain_nodes.into_boxed_slice());
        }
        let inclusive_method_intervals: DetHashMap<Sym, Box<[(u32, u32)]>> = raw_method_intervals
            .into_iter()
            .map(|(p, raw)| (p, coalesce_intervals(raw)))
            .collect();

        let mut raw_overflow_sub_tins: std::collections::BTreeMap<Sym, Vec<OverflowMethodTin>> =
            std::collections::BTreeMap::new();
        for (target, gids) in &self.overflow_direct_groups {
            if let Some(&u) = cls_to_idx.get(&target.class_site) {
                let t_in = tin[u as usize];
                let list = raw_overflow_sub_tins.entry(target.prop).or_default();
                for &gid in gids {
                    list.push(OverflowMethodTin {
                        tin: t_in,
                        group_id: gid,
                    });
                }
            }
        }
        let mut overflow_sub_tins: DetHashMap<Sym, Box<[OverflowMethodTin]>> =
            DetHashMap::default();
        for (prop, mut list) in raw_overflow_sub_tins {
            list.sort_unstable();
            list.dedup();
            overflow_sub_tins.insert(prop, list.into_boxed_slice());
        }

        let mut saturated_all_view_methods: DetHashMap<Sym, Box<[FuncId]>> = DetHashMap::default();
        let mut saturated_all_view_overflow_groups: DetHashMap<Sym, Box<[u32]>> =
            DetHashMap::default();
        if !self.saturated_view_funcs.is_empty() {
            let mut acc: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
            for (&(cs, prop), fids) in &self.inst_methods_by_class {
                let in_view_family = self.view_class_sites.contains(&cs)
                    || cls_to_idx
                        .get(&cs)
                        .is_some_and(|&u| sub_has_view[u as usize]);
                if in_view_family {
                    acc.entry(prop).or_default().extend(fids.iter().copied());
                }
            }
            if !self.overflow_direct_groups.is_empty() {
                let mut ov_gids_by_prop: std::collections::BTreeMap<Sym, Vec<u32>> =
                    std::collections::BTreeMap::new();
                for (target, gids) in &self.overflow_direct_groups {
                    let in_view_family = self.view_class_sites.contains(&target.class_site)
                        || cls_to_idx
                            .get(&target.class_site)
                            .is_some_and(|&u| sub_has_view[u as usize]);
                    if in_view_family {
                        ov_gids_by_prop
                            .entry(target.prop)
                            .or_default()
                            .extend(gids.iter().copied());
                    }
                }
                for (prop, mut gids) in ov_gids_by_prop {
                    gids.sort_unstable();
                    gids.dedup();
                    saturated_all_view_overflow_groups.insert(prop, gids.into_boxed_slice());
                }
            }
            for map in [
                &self.saturated_proto_methods_by_sym,
                &self.saturated_view_prop_closures,
                &self.escaped_proto_methods_by_sym,
                &self.escaped_view_prop_closures,
            ] {
                for (&prop, fids) in map {
                    acc.entry(prop).or_default().extend(fids.iter().copied());
                }
            }
            for (prop, mut fids) in acc {
                fids.sort_unstable_by_key(|f| f.raw());
                fids.dedup();
                saturated_all_view_methods.insert(prop, fids.into_boxed_slice());
            }
        }

        self.euler = HierarchyEulerIndex {
            cls_to_idx,
            tin,
            tout,
            family_dirty,
            family_escaped,
            strict_super_chain_clean,
            strict_anc_escaped,
            definite_override_intervals,
            inclusive_override_intervals,
            strict_desc_override_intervals,
            inclusive_method_intervals,
            nearest_method_intervals,
            method_definer_chains,
            method_tins,
            overflow_sub_tins,
            saturated_all_view_methods,
            saturated_all_view_overflow_groups,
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
            || self.all_sdk_view_methods_shadowed
            || self.global_proto_mutated
            || self.shadowed_sdk_view_methods.contains(&method_sym)
            || self.is_proto_mutated(cls_site)
        {
            return true;
        }
        let Some(&u) = self.euler.cls_to_idx.get(&cls_site) else {
            return true;
        };
        let ui = u as usize;
        if !self.euler.strict_super_chain_clean[ui]
            || (self.euler.strict_anc_escaped[ui]
                && self.escaped_proto_overrides.contains(&method_sym))
        {
            return true;
        }
        let tin_u = self.euler.tin[ui];
        self.euler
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
        let Some(&u) = self.euler.cls_to_idx.get(&cls_site) else {
            return self
                .definite_own_inst_overrides
                .contains(&(cls_site, method_sym));
        };
        let tin_u = self.euler.tin[u as usize];
        self.euler
            .definite_override_intervals
            .get(&method_sym)
            .is_some_and(|iv| intervals_overlap(iv, tin_u, tin_u.saturating_add(1)))
    }

    pub(in crate::taint) fn is_method_overridden_in_hierarchy(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> bool {
        if self.all_sdk_view_methods_shadowed
            || self.global_proto_mutated
            || self.shadowed_sdk_view_methods.contains(&method_sym)
            || self.is_proto_mutated(cls_site)
            || (self.escaped_cls.all_escaped
                && (self.escaped_proto_mutated
                    || self.escaped_dyn_overridden
                    || self.escaped_proto_overrides.contains(&method_sym)))
        {
            return true;
        }
        let Some(&u) = self.euler.cls_to_idx.get(&cls_site) else {
            return self.is_dyn_overridden(cls_site)
                || self.own_inst_overrides.contains(&(cls_site, method_sym))
                || (self.is_escaped_cls(cls_site)
                    && self.escaped_proto_overrides.contains(&method_sym));
        };
        let ui = u as usize;
        if self.euler.family_dirty[ui]
            || (self.euler.family_escaped[ui] && self.escaped_proto_overrides.contains(&method_sym))
        {
            return true;
        }
        self.euler
            .inclusive_override_intervals
            .get(&method_sym)
            .is_some_and(|iv| intervals_overlap(iv, self.euler.tin[ui], self.euler.tout[ui]))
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
            let slot_key = (f_cid, crate::reactive::lex_kind_tag(*kind), *slot);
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
                let slot_key = (f_cid, crate::reactive::lex_kind_tag(*kind), *slot);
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
            let slot_key = (f_cid, crate::reactive::lex_kind_tag(*kind), *slot);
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
        mut on_func: impl FnMut(FuncId),
    ) {
        if let Some(fids) = self.euler.saturated_all_view_methods.get(&method_sym) {
            for &fid in fids.iter() {
                on_func(fid);
            }
        }
        if let Some(gids) = self
            .euler
            .saturated_all_view_overflow_groups
            .get(&method_sym)
        {
            for &gid in gids.iter() {
                if let Some(grp_fids) = self.overflow_method_groups.get(gid as usize) {
                    for &fid in grp_fids.iter() {
                        on_func(fid);
                    }
                }
            }
        }
    }

    pub(in crate::taint) fn resolve_view_method_targets(
        &self,
        cls_site: InstId,
        method_sym: Sym,
    ) -> Vec<FuncId> {
        let mut out: BTreeSet<FuncId> = BTreeSet::new();
        let u_opt = self.euler.cls_to_idx.get(&cls_site).copied();
        if let Some(u) = u_opt {
            let lo = self.euler.tin[u as usize];
            let hi = self.euler.tout[u as usize];
            if self
                .euler
                .inclusive_method_intervals
                .get(&method_sym)
                .is_some_and(|iv| intervals_overlap(iv, lo, hi))
            {
                if let Some(segments) = self.euler.nearest_method_intervals.get(&method_sym)
                    && let Some(chain) = self.euler.method_definer_chains.get(&method_sym)
                {
                    let idx = segments.partition_point(|seg| seg.hi <= lo);
                    if let Some(seg) = segments.get(idx)
                        && seg.lo <= lo
                        && lo < seg.hi
                    {
                        let mut cur_chain = Some(seg.chain_idx);
                        while let Some(cidx) = cur_chain {
                            let Some(&node) = chain.get(cidx as usize) else {
                                break;
                            };
                            if let Some(ms) =
                                self.inst_methods_by_class.get(&(node.cls_site, method_sym))
                            {
                                out.extend(ms.iter().copied());
                            }
                            cur_chain = node.prev_idx;
                        }
                    }
                }
                if let Some(list) = self.euler.method_tins.get(&method_sym) {
                    let start = list.partition_point(|&(t, _)| t <= lo);
                    for &(sub_tin, sub_cs) in &list[start..] {
                        if sub_tin >= hi {
                            break;
                        }
                        if let Some(ms) = self.inst_methods_by_class.get(&(sub_cs, method_sym)) {
                            out.extend(ms.iter().copied());
                        }
                    }
                }
            }
        }
        if !self.overflow_method_groups.is_empty() {
            let mut matched_gids: Vec<u32> = Vec::new();
            let mut visited_anc: BTreeSet<InstId> = BTreeSet::new();
            let mut cur_anc = Some(cls_site);
            while let Some(anc_cs) = cur_anc {
                if !visited_anc.insert(anc_cs) {
                    break;
                }
                let key = crate::reactive::arkui_v2::ClassPropTarget {
                    class_site: anc_cs,
                    prop: method_sym,
                };
                if let Some(gids) = self.overflow_direct_groups.get(&key) {
                    matched_gids.extend(gids.iter().copied());
                }
                cur_anc = self.class_super_site.get(&anc_cs).copied();
            }
            if let Some(u) = u_opt
                && let Some(sub_list) = self.euler.overflow_sub_tins.get(&method_sym)
            {
                let lo = self.euler.tin[u as usize];
                let hi = self.euler.tout[u as usize];
                let start = sub_list.partition_point(|e| e.tin <= lo);
                for entry in &sub_list[start..] {
                    if entry.tin >= hi {
                        break;
                    }
                    matched_gids.push(entry.group_id);
                }
            }
            if !matched_gids.is_empty() {
                matched_gids.sort_unstable();
                matched_gids.dedup();
                for gid in matched_gids {
                    if let Some(grp_methods) = self.overflow_method_groups.get(gid as usize) {
                        out.extend(grp_methods.iter().copied());
                    }
                }
            }
        }
        if let Some(ms) = self.saturated_proto_methods_by_sym.get(&method_sym) {
            out.extend(ms.iter().copied());
        }
        if self.view_class_sites.contains(&cls_site)
            && let Some(ms) = self.saturated_view_prop_closures.get(&method_sym)
        {
            out.extend(ms.iter().copied());
        }
        let fam_escaped = self.is_escaped_cls(cls_site)
            || u_opt.is_some_and(|u| self.euler.family_escaped[u as usize]);
        if fam_escaped {
            if let Some(ms) = self.escaped_proto_methods_by_sym.get(&method_sym) {
                out.extend(ms.iter().copied());
            }
            if let Some(ms) = self.escaped_view_prop_closures.get(&method_sym) {
                out.extend(ms.iter().copied());
            }
        }
        out.into_iter().collect()
    }
}
