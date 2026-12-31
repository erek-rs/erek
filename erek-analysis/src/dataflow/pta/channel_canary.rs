//! Thresholded canary engine for mega-scale storage channel
//! buckets (`All(0..16)`, `Dyn(0..16)` — `32` groups, `64` `(group, is_recorded)`
//! views packed in an 8-byte `u64` membership mask).
//!
//! Avoids bipartite `M × K` points-to blowups on both `ObjLoc::ChannelCatchAll`
//! (`> 64` write sites) and `ObjLoc::WildcardChannel` (`> 8` dynamic-key write
//! pressure) while preserving 100% soundness via exact `Read::Named` /
//! `Read::Index` field projection, `O(1)` `JSON.stringify` hook activation, and
//! group-scoped escape/mutation propagation (`Dyn(ch)` escapes never taint
//! unrelated constant-key `All(ch)` entries).

use std::collections::BTreeSet;

use erek_ir::{InstId, Sym};

use crate::callgraph::reactive::ChannelDomain;

use super::graph::DetHashSet;
use super::scan::is_numeric_prop_sym;
use super::solver::{FireStep, Pta};
use super::{Handler, Obj, ObjLoc, Ptr, Read, Slot};

/// Canary group identity for thresholded storage buckets (`32` groups total).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct StorageCanaryGroup {
    pub(super) ch: ChannelDomain,
    /// `false` = `All(ch)` (all writes on `ch`), `true` = `Dyn(ch)` (`key: None` writes only).
    pub(super) is_dyn_only: bool,
}

impl StorageCanaryGroup {
    /// Total number of `(ChannelDomain, is_dyn_only)` canary groups (`32`).
    pub(super) const COUNT: usize = ChannelDomain::COUNT * 2;

    /// Total number of `(StorageCanaryGroup, is_recorded)` canary views (`64`).
    pub(super) const VIEW_COUNT: usize = Self::COUNT * 2;

    pub(super) const ALL: [Self; Self::COUNT] = {
        let mut arr = [Self {
            ch: ChannelDomain::DOMAIN_0,
            is_dyn_only: false,
        }; Self::COUNT];
        let mut i = 0;
        while i < ChannelDomain::COUNT {
            arr[i] = Self {
                ch: ChannelDomain::ALL[i],
                is_dyn_only: false,
            };
            arr[ChannelDomain::COUNT + i] = Self {
                ch: ChannelDomain::ALL[i],
                is_dyn_only: true,
            };
            i += 1;
        }
        arr
    };

    #[inline]
    pub(super) const fn all_group(ch: ChannelDomain) -> Self {
        Self {
            ch,
            is_dyn_only: false,
        }
    }

    #[inline]
    pub(super) const fn dyn_group(ch: ChannelDomain) -> Self {
        Self {
            ch,
            is_dyn_only: true,
        }
    }

    #[inline]
    pub(super) const fn idx(self) -> usize {
        (self.is_dyn_only as usize) * ChannelDomain::COUNT + self.ch.idx()
    }

    #[inline]
    pub(super) const fn view_idx(self, is_recorded: bool) -> usize {
        self.idx() * 2 + (is_recorded as usize)
    }

    #[inline]
    pub(super) const fn top_loc(self, is_recorded: bool) -> ObjLoc {
        if self.is_dyn_only {
            ObjLoc::WildcardChannel(self.ch, is_recorded)
        } else {
            ObjLoc::ChannelCatchAll(self.ch, is_recorded)
        }
    }

    #[inline]
    pub(super) const fn deep_loc(self) -> ObjLoc {
        if self.is_dyn_only {
            ObjLoc::WildcardChannelDeep(self.ch)
        } else {
            ObjLoc::ChannelCatchAllDeep(self.ch)
        }
    }
}

impl<'m> Pta<'m> {
    #[inline]
    pub(super) fn is_mega_storage_channel(&self, ch: ChannelDomain) -> bool {
        self.reactive.channel_write_site_count(ch)
            > self.config.canary_policy.max_exact_catchall_writes
    }

    #[inline]
    pub(super) fn is_mega_dyn_storage_channel(&self, ch: ChannelDomain) -> bool {
        self.mega_dyn_storage_channel[ch.idx()]
    }

    #[inline]
    pub(super) fn mega_canary_view(
        &self,
        loc: ObjLoc,
    ) -> Option<Result<(StorageCanaryGroup, bool), StorageCanaryGroup>> {
        match loc {
            ObjLoc::ChannelCatchAll(ch, is_rec) if self.is_mega_storage_channel(ch) => {
                Some(Ok((StorageCanaryGroup::all_group(ch), is_rec)))
            }
            ObjLoc::WildcardChannel(ch, is_rec) if self.is_mega_dyn_storage_channel(ch) => {
                Some(Ok((StorageCanaryGroup::dyn_group(ch), is_rec)))
            }
            ObjLoc::ChannelCatchAllDeep(ch) => Some(Err(StorageCanaryGroup::all_group(ch))),
            ObjLoc::WildcardChannelDeep(ch) => Some(Err(StorageCanaryGroup::dyn_group(ch))),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn mega_canary_group(&self, loc: ObjLoc) -> Option<StorageCanaryGroup> {
        self.mega_canary_view(loc).map(|res| match res {
            Ok((grp, _)) | Err(grp) => grp,
        })
    }

    #[inline]
    pub(super) fn is_mega_storage_canary_loc(&self, loc: ObjLoc) -> bool {
        self.mega_canary_view(loc).is_some()
    }

    /// Lazily seed `{ Obj::Unknown, Obj::Proto(ObjLoc::WildcardChannel(ch, _)) }`
    /// into `Ptr::Field(ObjLoc::WildcardChannel(ch, _), Slot::ReactiveCellVal)`
    /// ONLY when at least one `key: None` write actually executes on `ch`.
    pub(super) fn seed_mega_dyn_canary(&mut self, ch: ChannelDomain, is_recorded: bool) {
        let ci = ch.idx();
        if !self.mega_dyn_canary_seeded[ci][0] {
            self.mega_dyn_canary_seeded[ci][0] = true;
            let dst = Ptr::Field(ObjLoc::WildcardChannel(ch, false), Slot::ReactiveCellVal);
            self.add_fact(dst, Obj::Unknown);
            self.add_fact(dst, Obj::Proto(ObjLoc::WildcardChannel(ch, false)));
        }
        if is_recorded && !self.mega_dyn_canary_seeded[ci][1] {
            self.mega_dyn_canary_seeded[ci][1] = true;
            let dst = Ptr::Field(ObjLoc::WildcardChannel(ch, true), Slot::ReactiveCellVal);
            self.add_fact(dst, Obj::Unknown);
            self.add_fact(dst, Obj::Proto(ObjLoc::WildcardChannel(ch, true)));
        }
    }

    /// Record a pointer-backed write into mega canary `group` (`scan` entry point).
    pub(super) fn record_mega_canary_write_ptr(
        &mut self,
        val_ptr: Ptr,
        group: StorageCanaryGroup,
        is_recorded: bool,
    ) {
        self.record_mega_canary_write_ptr_deferred(val_ptr, group, is_recorded);
        self.drain_fires();
    }

    /// Record a pointer-backed write into mega canary `group` inside `drain_fires`.
    pub(super) fn record_mega_canary_write_ptr_deferred(
        &mut self,
        val_ptr: Ptr,
        group: StorageCanaryGroup,
        is_recorded: bool,
    ) {
        let gi = group.idx();
        if self.mega_storage_write_ptrs_seen[gi].insert(val_ptr) {
            self.mega_storage_write_ptrs[gi].push(val_ptr);
            if self.mega_storage_tainted[gi] {
                self.register_deferred(val_ptr, Handler::TaintEscape);
            } else if self.demand_base_ctx && self.mega_storage_activated[gi] {
                self.register_deferred(val_ptr, Handler::ActivateEscaped);
            }
        }
        if self.mega_storage_write_handlers_seen[gi].insert((val_ptr, is_recorded)) {
            self.register_deferred(
                val_ptr,
                Handler::RecordMegaStorageObj { group, is_recorded },
            );
        }
    }

    /// Record a direct `Obj` write into mega canary `group` inside `drain_fires`.
    pub(super) fn record_mega_canary_direct_obj_deferred(
        &mut self,
        o: Obj,
        group: StorageCanaryGroup,
        is_recorded: bool,
    ) {
        let gi = group.idx();
        if self.mega_storage_direct_objs_seen[gi].insert(o) {
            self.mega_storage_direct_objs[gi].push(o);
            if self.mega_storage_tainted[gi] {
                self.taint_escaped_obj_deferred(o);
            } else if self.demand_base_ctx && self.mega_storage_activated[gi] {
                self.activate_escaped_obj_deferred(o);
            }
        }
        self.fire_record_mega_canary_obj(group, is_recorded, o);
    }

    /// Handle `Handler::RecordMegaStorageObj { group, is_recorded }` inside `drain_fires`.
    pub(super) fn fire_record_mega_canary_obj(
        &mut self,
        group: StorageCanaryGroup,
        is_recorded: bool,
        o: Obj,
    ) {
        let mut target_mask: u64 = (1u64 << group.view_idx(false))
            | if is_recorded {
                1u64 << group.view_idx(true)
            } else {
                0
            };
        for _ in 0..StorageCanaryGroup::VIEW_COUNT {
            let mut next = target_mask;
            for (vi, &views) in self.mega_storage_downstream_views.iter().enumerate() {
                if (target_mask & (1u64 << vi)) != 0 {
                    next |= views;
                }
            }
            if next == target_mask {
                break;
            }
            target_mask = next;
        }

        match o {
            Obj::Unknown => {}
            Obj::GlobalThis => {
                for vi in 0..StorageCanaryGroup::VIEW_COUNT {
                    if (target_mask & (1u64 << vi)) == 0 || self.mega_storage_has_global_this[vi] {
                        continue;
                    }
                    self.mega_storage_has_global_this[vi] = true;
                    let named_snapshot: Vec<(Sym, Vec<Ptr>)> = self.mega_storage_named_loads[vi]
                        .iter()
                        .map(|(&prop, set)| (prop, set.iter().map(|&(_, r)| r).collect()))
                        .collect();
                    for (prop, results) in named_snapshot {
                        for res in results {
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::Global(prop), res));
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::GlobalDynamic, res));
                        }
                    }
                    let idx_results: Vec<Ptr> =
                        self.mega_storage_index_loads[vi].iter().copied().collect();
                    for res in idx_results {
                        self.fire_stack
                            .push(FireStep::AddEdge(Ptr::GlobalDynamic, res));
                    }
                }
            }
            Obj::Proto(src_loc) if self.is_mega_storage_canary_loc(src_loc) => {
                match self.mega_canary_view(src_loc) {
                    Some(Ok((src_grp, src_rec))) => {
                        if src_grp != group {
                            self.mega_storage_upstream_groups[group.idx()] |= 1u32 << src_grp.idx();
                        }
                        let src_vi = src_grp.view_idx(src_rec);
                        let added_down = target_mask
                            & !self.mega_storage_downstream_views[src_vi]
                            & !(1u64 << src_vi);
                        if added_down != 0 {
                            self.mega_storage_downstream_views[src_vi] |= added_down;
                            if self.mega_storage_has_global_this[src_vi] {
                                for vi in 0..StorageCanaryGroup::VIEW_COUNT {
                                    if (added_down & (1u64 << vi)) != 0
                                        && !self.mega_storage_has_global_this[vi]
                                    {
                                        self.mega_storage_has_global_this[vi] = true;
                                        let named_snap: Vec<(Sym, Vec<Ptr>)> = self
                                            .mega_storage_named_loads[vi]
                                            .iter()
                                            .map(|(&p, s)| (p, s.iter().map(|&(_, r)| r).collect()))
                                            .collect();
                                        for (prop, results) in named_snap {
                                            for res in results {
                                                self.fire_stack.push(FireStep::AddEdge(
                                                    Ptr::Global(prop),
                                                    res,
                                                ));
                                                self.fire_stack.push(FireStep::AddEdge(
                                                    Ptr::GlobalDynamic,
                                                    res,
                                                ));
                                            }
                                        }
                                        let idx_res: Vec<Ptr> = self.mega_storage_index_loads[vi]
                                            .iter()
                                            .copied()
                                            .collect();
                                        for res in idx_res {
                                            self.fire_stack
                                                .push(FireStep::AddEdge(Ptr::GlobalDynamic, res));
                                        }
                                    }
                                }
                            }
                            let existing: Vec<(ObjLoc, Obj)> = self.mega_storage_locs[src_vi]
                                .iter()
                                .map(|(&l, &ob)| (l, ob))
                                .collect();
                            for (m_loc, m_obj) in existing {
                                self.insert_mega_loc_into_views_deferred(m_loc, m_obj, added_down);
                            }
                        }
                        if self.mega_storage_tainted[group.idx()] {
                            self.taint_mega_canary_deferred(src_grp);
                        } else if self.demand_base_ctx && self.mega_storage_activated[group.idx()] {
                            self.activate_mega_canary_deferred(src_grp);
                        }
                    }
                    Some(Err(src_grp)) => {
                        if src_grp != group {
                            self.mega_storage_upstream_groups[group.idx()] |= 1u32 << src_grp.idx();
                        }
                        self.taint_mega_canary_deferred(src_grp);
                        self.taint_mega_canary_deferred(group);
                    }
                    None => {}
                }
            }
            other => {
                if let Some(m_loc) = other.loc() {
                    self.insert_mega_loc_into_views_deferred(m_loc, other, target_mask);
                }
            }
        }
    }

    /// Enumerate every `Sym` on `inst_loc`'s `inst_classes` (`DefineClass` +
    /// cycle-safe superclass chain) for which
    /// `resolve_class_inst_prop` resolves a reactive bridge or prototype getter.
    fn collect_inst_classes_active_props(&self, inst_loc: ObjLoc) -> BTreeSet<Sym> {
        let mut props = BTreeSet::new();
        let sites = self.locs.inst_classes(inst_loc);
        if sites.is_empty() {
            return props;
        }
        let mut seen_on_cls = DetHashSet::default();
        for &cls_site in sites {
            seen_on_cls.clear();
            let mut cur = cls_site;
            let mut guard = super::reactive::SuperChainGuard::for_map(&self.class_super_sites);
            while guard.visit(cur) {
                for b in self.reactive.bridges_of_class(cur) {
                    if seen_on_cls.insert(b.prop) {
                        props.insert(b.prop);
                    }
                }
                for acc in self.reactive.accessors_of_class(cur) {
                    if !acc.is_static
                        && !seen_on_cls.contains(&acc.prop)
                        && !self
                            .reactive
                            .bridges_by_class_prop
                            .contains_key(&(cur, acc.prop))
                        && acc.getter.is_some()
                    {
                        props.insert(acc.prop);
                    }
                }
                for &prop in self.reactive.shared_inst_accessor_props_of_class(cur) {
                    if !seen_on_cls.contains(&prop)
                        && !self
                            .reactive
                            .bridges_by_class_prop
                            .contains_key(&(cur, prop))
                        && self
                            .reactive
                            .non_bridge_accessor_on(cur, false, prop)
                            .is_some_and(|p| p.getter.is_some())
                    {
                        props.insert(prop);
                    }
                }
                for &own_sym in self.own_non_bridge_inst_props_of_class(cur) {
                    seen_on_cls.insert(own_sym);
                }
                match self.class_super_sites.get(&cur).copied() {
                    Some(sup) => cur = sup,
                    None => break,
                }
            }
        }
        props
    }

    /// Collect all `Sym`s in `O(deg(m_loc))` for which `m_loc` currently owns a
    /// `Slot::Named(prop)` bucket, an attached `loc_accessors` getter, a class
    /// instance reactive bridge or prototype getter (`inst_classes`), or a class
    /// static getter (`static_accessor_for_class_loc`), matching every named branch
    /// of [`Self::project_mega_loc_named_load_deferred`].
    fn collect_mega_loc_active_named_props(&self, m_loc: ObjLoc) -> BTreeSet<Sym> {
        let mut props = BTreeSet::new();

        // (a) Direct per-location getters in `self.loc_accessors`:
        for &prop in self.locs.accessor_props(m_loc) {
            if matches!(self.loc_accessors.get(&(m_loc, prop)), Some(&(Some(_), _))) {
                props.insert(prop);
            }
        }

        // (b) Constructed instance class reactive bridges & prototype getters
        //     (`else if !self.locs.inst_classes(m_loc).is_empty()` — also
        //     reached when `loc_accessors.get(&(m_loc, prop))` is `Some(&(None, Some(setter)))`):
        if !self.locs.inst_classes(m_loc).is_empty() {
            props.extend(self.collect_inst_classes_active_props(m_loc));
        } else if let ObjLoc::Site(cls_site, _) = m_loc
            && self.class_sites.contains(&cls_site)
        {
            // (c) Static class getters (only when `m_loc` is NOT in `self.inst_classes`,
            //     matching the `if / else if / else if` precedence chain):
            let mut seen_static = DetHashSet::default();
            let mut cur = cls_site;
            let mut guard = super::reactive::SuperChainGuard::for_map(&self.class_super_sites);
            while guard.visit(cur) {
                for acc in self.reactive.accessors_of_class(cur) {
                    if acc.is_static
                        && !seen_static.contains(&acc.prop)
                        && let Some(pair) =
                            self.reactive.non_bridge_accessor_on(cur, true, acc.prop)
                    {
                        let has_g = pair.getter.is_some();
                        let has_s = pair.setter.is_some();
                        if has_g || has_s {
                            seen_static.insert(acc.prop);
                            if has_g && self.accessor_props.contains(&acc.prop) {
                                props.insert(acc.prop);
                            }
                        }
                    }
                }
                for &prop in self.reactive.shared_static_accessor_props_of_class(cur) {
                    if !seen_static.contains(&prop)
                        && let Some(pair) = self.reactive.non_bridge_accessor_on(cur, true, prop)
                    {
                        let has_g = pair.getter.is_some();
                        let has_s = pair.setter.is_some();
                        if has_g || has_s {
                            seen_static.insert(prop);
                            if has_g && self.accessor_props.contains(&prop) {
                                props.insert(prop);
                            }
                        }
                    }
                }
                match self.class_super_sites.get(&cur).copied() {
                    Some(sup) => cur = sup,
                    None => break,
                }
            }
        }

        // (d) Own/inherited `Slot::Named(prop)` field buckets on `m_loc`:
        if let Some(b) = self.locs.buckets(m_loc) {
            for prop in b.iter_named() {
                props.insert(prop);
            }
        }

        props
    }

    fn insert_mega_loc_into_views_deferred(&mut self, m_loc: ObjLoc, m_obj: Obj, target_mask: u64) {
        let existing_mask = self.locs.mega_membership(m_loc).unwrap_or(0);
        let new_mask = target_mask & !existing_mask;
        if new_mask == 0 {
            return;
        }
        if existing_mask == 0 {
            let sites = self.locs.inst_classes(m_loc);
            if !sites.is_empty() {
                for &cs in sites {
                    self.mega_class_dep_locs
                        .entry(cs)
                        .or_default()
                        .insert(m_loc);
                }
            } else if let ObjLoc::Site(cs, _) = m_loc
                && self.class_sites.contains(&cs)
            {
                self.mega_class_dep_locs
                    .entry(cs)
                    .or_default()
                    .insert(m_loc);
            }
        }
        let is_wrapper = self.locs.is_wrapper(m_loc);
        let active_named_props = self.collect_mega_loc_active_named_props(m_loc);
        let (has_idx, has_dyn) = self
            .locs
            .buckets(m_loc)
            .map_or((false, false), |b| (b.has_index(), b.has_dynamic()));

        for vi in 0..StorageCanaryGroup::VIEW_COUNT {
            if (new_mask & (1u64 << vi)) == 0 || self.mega_storage_locs[vi].contains_key(&m_loc) {
                continue;
            }
            self.mega_storage_locs[vi].insert(m_loc, m_obj);
            self.locs.or_mega_membership(m_loc, 1u64 << vi);
            for &prop in &active_named_props {
                self.mega_view_by_named_prop[vi]
                    .entry(prop)
                    .or_default()
                    .insert(m_loc);
            }
            if has_idx {
                self.mega_view_index_locs[vi].insert(m_loc);
            }
            if has_dyn {
                self.mega_view_dynamic_locs[vi].insert(m_loc);
            }
            if is_wrapper {
                self.mega_storage_wrappers[vi].insert(m_loc);
                let wget_dsts: Vec<Ptr> =
                    self.mega_storage_wrapper_gets[vi].iter().copied().collect();
                for dst in wget_dsts {
                    self.fire_stack.push(FireStep::AddEdge(
                        Ptr::Field(m_loc, Slot::ReactiveCellVal),
                        dst,
                    ));
                }
            }
            let named_loads: Vec<(Sym, u32, Ptr)> = if has_dyn {
                self.mega_storage_named_loads[vi]
                    .iter()
                    .flat_map(|(&prop, set)| set.iter().map(move |&(lid, res)| (prop, lid, res)))
                    .collect()
            } else if has_idx && !self.mega_storage_numeric_load_props[vi].is_empty() {
                let mut query_props = active_named_props.clone();
                query_props.extend(self.mega_storage_numeric_load_props[vi].iter().copied());
                let mut out = Vec::new();
                for prop in query_props {
                    if let Some(set) = self.mega_storage_named_loads[vi].get(&prop) {
                        out.extend(set.iter().map(|&(lid, res)| (prop, lid, res)));
                    }
                }
                out
            } else {
                let mut out = Vec::new();
                for &prop in &active_named_props {
                    if let Some(set) = self.mega_storage_named_loads[vi].get(&prop) {
                        out.extend(set.iter().map(|&(lid, res)| (prop, lid, res)));
                    }
                }
                out
            };
            for (prop, lid, res) in named_loads {
                self.project_mega_loc_named_load_deferred(lid, m_loc, m_obj, prop, res);
            }
            if (has_idx || has_dyn) && !self.mega_storage_index_loads[vi].is_empty() {
                let idx_dsts: Vec<Ptr> =
                    self.mega_storage_index_loads[vi].iter().copied().collect();
                for res in idx_dsts {
                    if has_idx {
                        self.fire_stack
                            .push(FireStep::AddEdge(Ptr::Field(m_loc, Slot::Index), res));
                    }
                    if has_dyn {
                        self.fire_stack
                            .push(FireStep::AddEdge(Ptr::Field(m_loc, Slot::Dynamic), res));
                    }
                }
            }
        }
    }

    /// Project a single `Read::Named(prop)` load off `m_loc` (`m_obj`) onto `result`
    /// without allocating empty `Ptr::Field` edges for absent buckets.
    pub(super) fn project_mega_loc_named_load_deferred(
        &mut self,
        load_id: u32,
        m_loc: ObjLoc,
        m_obj: Obj,
        prop: Sym,
        result: Ptr,
    ) {
        if let Some(&(Some(gfid), _)) = self.loc_accessors.get(&(m_loc, prop)) {
            self.wire_implicit_getter_deferred(load_id, gfid, m_obj, result);
            if self.accessor_props.contains(&prop)
                && let Some(targets) = self.static_accessors_for_class_loc(m_loc, prop)
            {
                for extra_g in targets.getters {
                    if extra_g != gfid {
                        self.wire_implicit_getter_deferred(load_id, extra_g, m_obj, result);
                    }
                }
            } else if let ObjLoc::ClassProto(cls_site, _) = m_loc {
                let mut extra_gs = Vec::new();
                self.reactive.for_each_non_bridge_accessor_on(
                    cls_site,
                    false,
                    prop,
                    |g| {
                        if g != gfid {
                            extra_gs.push(g);
                        }
                    },
                    |_| {},
                );
                for extra_g in extra_gs {
                    self.wire_implicit_getter_deferred(load_id, extra_g, m_obj, result);
                }
            }
        } else if !self.locs.inst_classes(m_loc).is_empty() {
            let mut backing_props = Vec::new();
            let mut getters = BTreeSet::new();
            for &cls_site in self.locs.inst_classes(m_loc) {
                let lookup = self.resolve_class_inst_prop(cls_site, prop);
                if let Some(bridge) = lookup.bridge
                    && !backing_props.contains(&bridge.backing_prop)
                {
                    backing_props.push(bridge.backing_prop);
                }
                for gfid in lookup.getters {
                    getters.insert(gfid);
                }
            }
            for bp in backing_props {
                self.register_deferred(
                    Ptr::Field(m_loc, Slot::Named(bp)),
                    Handler::ReactiveUnwrapVal { dst: result },
                );
            }
            for gfid in getters {
                self.wire_implicit_getter_deferred(load_id, gfid, m_obj, result);
            }
        } else if self.accessor_props.contains(&prop)
            && let Some(targets) = self.static_accessors_for_class_loc(m_loc, prop)
        {
            for gfid in targets.getters {
                self.wire_implicit_getter_deferred(load_id, gfid, m_obj, result);
            }
        }

        if let Some(b) = self.locs.buckets(m_loc) {
            if b.has_named(prop) {
                self.fire_stack.push(FireStep::AddEdge(
                    Ptr::Field(m_loc, Slot::Named(prop)),
                    result,
                ));
            }
            if is_numeric_prop_sym(self.module, prop) && b.has_index() {
                self.fire_stack
                    .push(FireStep::AddEdge(Ptr::Field(m_loc, Slot::Index), result));
            }
            if b.has_dynamic() {
                self.fire_stack
                    .push(FireStep::AddEdge(Ptr::Field(m_loc, Slot::Dynamic), result));
            }
        }
    }

    /// Execute `Handler::Load { result, read }` on a mega-canary `loc`.
    pub(super) fn fire_mega_storage_load_deferred(
        &mut self,
        load_id: u32,
        loc: ObjLoc,
        result: Ptr,
        read: Read,
    ) {
        self.add_fact(result, Obj::Unknown);
        match self.mega_canary_view(loc) {
            Some(Ok((group, is_rec))) => {
                let vi = group.view_idx(is_rec);
                match read {
                    Read::Named(prop) => {
                        let is_numeric = is_numeric_prop_sym(self.module, prop);
                        let load_set = self.mega_storage_named_loads[vi].entry(prop).or_default();
                        let was_empty = load_set.is_empty();
                        if !load_set.insert((load_id, result)) {
                            return;
                        }
                        if was_empty && is_numeric {
                            self.mega_storage_numeric_load_props[vi].insert(prop);
                        }
                        if self.mega_storage_has_global_this[vi] {
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::Global(prop), result));
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::GlobalDynamic, result));
                        }
                        let mut matching_locs = BTreeSet::new();
                        if let Some(named_set) = self.mega_view_by_named_prop[vi].get(&prop) {
                            matching_locs.extend(named_set.iter().copied());
                        }
                        matching_locs.extend(self.mega_view_dynamic_locs[vi].iter().copied());
                        if is_numeric {
                            matching_locs.extend(self.mega_view_index_locs[vi].iter().copied());
                        }
                        if !matching_locs.is_empty() {
                            let locs: Vec<(ObjLoc, Obj)> = matching_locs
                                .into_iter()
                                .filter_map(|m_loc| {
                                    self.mega_storage_locs[vi]
                                        .get(&m_loc)
                                        .map(|&m_obj| (m_loc, m_obj))
                                })
                                .collect();
                            for (m_loc, m_obj) in locs {
                                self.project_mega_loc_named_load_deferred(
                                    load_id, m_loc, m_obj, prop, result,
                                );
                            }
                        }
                    }
                    Read::Index => {
                        if !self.mega_storage_index_loads[vi].insert(result) {
                            return;
                        }
                        if self.mega_storage_has_global_this[vi] {
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::GlobalDynamic, result));
                        }
                        if !self.mega_view_index_locs[vi].is_empty()
                            || !self.mega_view_dynamic_locs[vi].is_empty()
                        {
                            let mut matching_locs = self.mega_view_index_locs[vi].clone();
                            matching_locs.extend(self.mega_view_dynamic_locs[vi].iter().copied());
                            for m_loc in matching_locs {
                                if self.mega_view_index_locs[vi].contains(&m_loc) {
                                    self.fire_stack.push(FireStep::AddEdge(
                                        Ptr::Field(m_loc, Slot::Index),
                                        result,
                                    ));
                                }
                                if self.mega_view_dynamic_locs[vi].contains(&m_loc) {
                                    self.fire_stack.push(FireStep::AddEdge(
                                        Ptr::Field(m_loc, Slot::Dynamic),
                                        result,
                                    ));
                                }
                            }
                        }
                    }
                    Read::All => {
                        self.add_fact(result, Obj::Proto(group.deep_loc()));
                    }
                    Read::Private(_) => {}
                }
            }
            Some(Err(group)) => {
                self.taint_mega_canary_deferred(group);
            }
            None => {}
        }
    }

    /// Re-arm any registered mega-canary `Read::Named` / `Read::Index` projections
    /// when `loc` newly gains `slot` in `self.buckets`.
    pub(super) fn rearm_mega_storage_bucket_deferred(&mut self, loc: ObjLoc, slot: Slot) {
        let Some(mask) = self.locs.mega_membership(loc) else {
            return;
        };
        for vi in 0..StorageCanaryGroup::VIEW_COUNT {
            if (mask & (1u64 << vi)) == 0 {
                continue;
            }
            match slot {
                Slot::Named(prop) => {
                    self.mega_view_by_named_prop[vi]
                        .entry(prop)
                        .or_default()
                        .insert(loc);
                    if let Some(loads) = self.mega_storage_named_loads[vi].get(&prop) {
                        for &(_, res) in loads {
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::Field(loc, Slot::Named(prop)), res));
                        }
                    }
                }
                Slot::Index => {
                    self.mega_view_index_locs[vi].insert(loc);
                    for &res in &self.mega_storage_index_loads[vi] {
                        self.fire_stack
                            .push(FireStep::AddEdge(Ptr::Field(loc, Slot::Index), res));
                    }
                    for &prop in &self.mega_storage_numeric_load_props[vi] {
                        if let Some(loads) = self.mega_storage_named_loads[vi].get(&prop) {
                            for &(_, res) in loads {
                                self.fire_stack
                                    .push(FireStep::AddEdge(Ptr::Field(loc, Slot::Index), res));
                            }
                        }
                    }
                }
                Slot::Dynamic => {
                    self.mega_view_dynamic_locs[vi].insert(loc);
                    for loads in self.mega_storage_named_loads[vi].values() {
                        for &(_, res) in loads {
                            self.fire_stack
                                .push(FireStep::AddEdge(Ptr::Field(loc, Slot::Dynamic), res));
                        }
                    }
                    for &res in &self.mega_storage_index_loads[vi] {
                        self.fire_stack
                            .push(FireStep::AddEdge(Ptr::Field(loc, Slot::Dynamic), res));
                    }
                }
                Slot::Private(_) | Slot::ReactiveCellVal => {}
            }
        }
    }

    /// Re-arm any registered mega-canary `Read::Named(prop)` loads when `loc`
    /// dynamically gains a getter for `prop`.
    pub(super) fn rearm_mega_storage_accessor_deferred(&mut self, loc: ObjLoc, prop: Sym) {
        let Some(mask) = self.locs.mega_membership(loc) else {
            return;
        };
        for vi in 0..StorageCanaryGroup::VIEW_COUNT {
            if (mask & (1u64 << vi)) == 0 {
                continue;
            }
            let Some(&m_obj) = self.mega_storage_locs[vi].get(&loc) else {
                continue;
            };
            self.mega_view_by_named_prop[vi]
                .entry(prop)
                .or_default()
                .insert(loc);
            let loads: Vec<(u32, Ptr)> = self.mega_storage_named_loads[vi]
                .get(&prop)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            for (lid, res) in loads {
                self.project_mega_loc_named_load_deferred(lid, loc, m_obj, prop, res);
            }
        }
    }

    /// Re-arm any registered mega-canary `Read::Named` loads when `inst_loc`
    /// gains a newly resolved class in `self.inst_classes`.
    pub(super) fn rearm_mega_storage_inst_classes_deferred(&mut self, inst_loc: ObjLoc) {
        let Some(mask) = self.locs.mega_membership(inst_loc) else {
            return;
        };
        for &cs in self.locs.inst_classes(inst_loc) {
            self.mega_class_dep_locs
                .entry(cs)
                .or_default()
                .insert(inst_loc);
        }
        let inst_props = self.collect_inst_classes_active_props(inst_loc);
        if inst_props.is_empty() {
            return;
        }
        for vi in 0..StorageCanaryGroup::VIEW_COUNT {
            if (mask & (1u64 << vi)) == 0 {
                continue;
            }
            let Some(&m_obj) = self.mega_storage_locs[vi].get(&inst_loc) else {
                continue;
            };
            let mut named_loads = Vec::new();
            for &prop in &inst_props {
                self.mega_view_by_named_prop[vi]
                    .entry(prop)
                    .or_default()
                    .insert(inst_loc);
                if let Some(set) = self.mega_storage_named_loads[vi].get(&prop) {
                    named_loads.extend(set.iter().map(|&(lid, res)| (prop, lid, res)));
                }
            }
            for (prop, lid, res) in named_loads {
                self.project_mega_loc_named_load_deferred(lid, inst_loc, m_obj, prop, res);
            }
        }
    }

    /// Re-arm postings & projections for any mega-canary `ObjLoc`s depending on
    /// `sub_site` (or its subclasses) when `Handler::InheritClass` dynamically
    /// links `sub_site -> base_site` in `self.class_super_sites`.
    pub(super) fn rearm_mega_storage_class_super_deferred(&mut self, sub_site: InstId) {
        let mut affected_locs = BTreeSet::new();
        let mut visited = DetHashSet::default();
        let mut stack = vec![sub_site];
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(locs) = self.mega_class_dep_locs.get(&cur) {
                affected_locs.extend(locs.iter().copied());
            }
            if let Some(children) = self.class_sub_sites.get(&cur) {
                for &child in children {
                    if !visited.contains(&child) {
                        stack.push(child);
                    }
                }
            }
        }
        for m_loc in affected_locs {
            let Some(mask) = self.locs.mega_membership(m_loc) else {
                continue;
            };
            let active_props = self.collect_mega_loc_active_named_props(m_loc);
            if active_props.is_empty() {
                continue;
            }
            for vi in 0..StorageCanaryGroup::VIEW_COUNT {
                if (mask & (1u64 << vi)) == 0 {
                    continue;
                }
                let Some(&m_obj) = self.mega_storage_locs[vi].get(&m_loc) else {
                    continue;
                };
                let mut named_loads = Vec::new();
                for &prop in &active_props {
                    if self.mega_view_by_named_prop[vi]
                        .entry(prop)
                        .or_default()
                        .insert(m_loc)
                        && let Some(set) = self.mega_storage_named_loads[vi].get(&prop)
                    {
                        named_loads.extend(set.iter().map(|&(lid, res)| (prop, lid, res)));
                    }
                }
                for (prop, lid, res) in named_loads {
                    self.project_mega_loc_named_load_deferred(lid, m_loc, m_obj, prop, res);
                }
            }
        }
    }

    /// Project `ReactiveWrapperGet` / `ReactiveUnwrapVal` when a mega-canary arrives on a wrapper read.
    pub(super) fn fire_mega_storage_wrapper_read_deferred(&mut self, loc: ObjLoc, dst: Ptr) {
        self.add_fact(dst, Obj::Unknown);
        match self.mega_canary_view(loc) {
            Some(Ok((group, is_rec))) => {
                let vi = group.view_idx(is_rec);
                if self.mega_storage_wrapper_gets[vi].insert(dst) {
                    for &w_loc in &self.mega_storage_wrappers[vi] {
                        self.fire_stack.push(FireStep::AddEdge(
                            Ptr::Field(w_loc, Slot::ReactiveCellVal),
                            dst,
                        ));
                    }
                }
            }
            Some(Err(group)) => {
                self.taint_mega_canary_deferred(group);
            }
            None => {}
        }
    }

    /// Non-recursively enqueue tainting of all writes in mega canary `group` (and
    /// any upstream canary groups) onto `taint_escaped_obj_deferred`'s `stack`.
    pub(super) fn enqueue_taint_mega_canary_into_stack(
        &mut self,
        group: StorageCanaryGroup,
        stack: &mut Vec<Obj>,
    ) {
        let mut grp_mask = 1u32 << group.idx();
        for _ in 0..StorageCanaryGroup::COUNT {
            let mut next = grp_mask;
            for (gi, &grp) in self.mega_storage_upstream_groups.iter().enumerate() {
                if (grp_mask & (1u32 << gi)) != 0 {
                    next |= grp;
                }
            }
            if next == grp_mask {
                break;
            }
            grp_mask = next;
        }
        for gi in 0..StorageCanaryGroup::COUNT {
            if (grp_mask & (1u32 << gi)) == 0 || self.mega_storage_tainted[gi] {
                continue;
            }
            self.mega_storage_tainted[gi] = true;
            let ptrs = self.mega_storage_write_ptrs[gi].clone();
            for vp in ptrs {
                self.register_deferred(vp, Handler::TaintEscape);
            }
            for &dobj in self.mega_storage_direct_objs[gi].iter().rev() {
                stack.push(dobj);
            }
        }
    }

    /// Non-recursively enqueue `PackedCtx::NONE` activation of all writes in mega
    /// canary `group` onto `activate_escaped_obj_deferred`'s `stack`.
    pub(super) fn enqueue_activate_mega_canary_into_stack(
        &mut self,
        group: StorageCanaryGroup,
        stack: &mut Vec<Obj>,
    ) {
        let mut grp_mask = 1u32 << group.idx();
        for _ in 0..StorageCanaryGroup::COUNT {
            let mut next = grp_mask;
            for (gi, &grp) in self.mega_storage_upstream_groups.iter().enumerate() {
                if (grp_mask & (1u32 << gi)) != 0 {
                    next |= grp;
                }
            }
            if next == grp_mask {
                break;
            }
            grp_mask = next;
        }
        for gi in 0..StorageCanaryGroup::COUNT {
            if (grp_mask & (1u32 << gi)) == 0 || self.mega_storage_activated[gi] {
                continue;
            }
            self.mega_storage_activated[gi] = true;
            let ptrs = self.mega_storage_write_ptrs[gi].clone();
            for vp in ptrs {
                self.register_deferred(vp, Handler::ActivateEscaped);
            }
            for &dobj in self.mega_storage_direct_objs[gi].iter().rev() {
                stack.push(dobj);
            }
        }
    }

    /// Idempotently taint all objects written into mega canary `group`.
    pub(super) fn taint_mega_canary_deferred(&mut self, group: StorageCanaryGroup) {
        let active = if group.is_dyn_only {
            self.is_mega_dyn_storage_channel(group.ch)
        } else {
            self.is_mega_storage_channel(group.ch)
        };
        if !active || self.mega_storage_tainted[group.idx()] {
            return;
        }
        self.taint_escaped_obj_deferred(Obj::Proto(group.top_loc(false)));
    }

    /// Idempotently activate all callables/classes written into mega canary `group`
    /// at `PackedCtx::NONE` without polluting `tainted_locs`.
    pub(super) fn activate_mega_canary_deferred(&mut self, group: StorageCanaryGroup) {
        let active = if group.is_dyn_only {
            self.is_mega_dyn_storage_channel(group.ch)
        } else {
            self.is_mega_storage_channel(group.ch)
        };
        if !self.demand_base_ctx || !active || self.mega_storage_activated[group.idx()] {
            return;
        }
        self.activate_escaped_obj_deferred(Obj::Proto(group.top_loc(false)));
    }
}
