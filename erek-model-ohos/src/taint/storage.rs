//! Imperative `AppStorage` / `LocalStorage` / `AppStorageV2` instance &
//! global-shadowing pre-scan for OpenHarmony reactive taint propagation.

use std::collections::{HashMap, HashSet};

use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, Worklist};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueId};

use erek_taint::oracle::Oracle;

use crate::reactive::{PeeledVals, lex_kind_tag};

use super::ohos_sdk::{
    is_plausible_view_this_recv, is_sdk_storage_ident, is_storage_api_prop_name,
    is_v2_storage_api_prop_name, member_call_recv_and_name,
};

pub(super) struct LocalStoragePreScan {
    pub(super) local_storage_vals: HashSet<ValueId>,
    pub(super) may_local_storage_vals: HashSet<ValueId>,
    pub(super) local_storage_alloc_sites: HashSet<InstId>,
    pub(super) local_storage_new_calls: HashSet<InstId>,
    pub(super) local_storage_new_inits: HashMap<InstId, ValueId>,
    pub(super) app_storage_shadowed: bool,
    pub(super) local_storage_shadowed: bool,
    pub(super) app_storage_v2_shadowed: bool,
}

impl LocalStoragePreScan {
    /// Whether `recv_obj` at `call_iid` is a **confirmed** unshadowed `LocalStorage`
    /// instance (proven either by definite carrier tracking or by Rung-2 `oracle`).
    #[inline]
    pub(super) fn is_local_storage_instance_at(
        &self,
        oracle: &Oracle<'_>,
        recv_obj: ValueId,
        call_iid: InstId,
    ) -> bool {
        if self.local_storage_shadowed {
            return false;
        }
        if self.local_storage_vals.contains(&recv_obj) {
            return true;
        }
        if matches!(oracle, Oracle::Rung2(..)) && !self.local_storage_alloc_sites.is_empty() {
            let info = oracle.site_info_at(recv_obj, call_iid);
            if !info.has_unknown
                && !info.sites.is_empty()
                && info
                    .sites
                    .iter()
                    .all(|s| self.local_storage_alloc_sites.contains(&s))
            {
                return true;
            }
        }
        false
    }

    /// Whether `recv_obj` at `call_iid` is a positive clean-writer `LocalStorage`
    /// carrier (including `eids.is_empty()` `GetLexVar` reads of unpoisoned `LocalStorage`
    /// slots, while rejecting slots with conflicting non-`LocalStorage` writers).
    #[inline]
    pub(super) fn may_be_local_storage_instance_at(
        &self,
        oracle: &Oracle<'_>,
        recv_obj: ValueId,
        call_iid: InstId,
    ) -> bool {
        if self.local_storage_shadowed {
            return false;
        }
        self.may_local_storage_vals.contains(&recv_obj)
            || self.is_local_storage_instance_at(oracle, recv_obj, call_iid)
    }
}

/// Pre-scan `LocalStorage` instances (`new LocalStorage(...)`, `LocalStorage.GetShared()` /
/// `.getShared()`, and un-overridden `this.__localStorage_` / `this.storage` on `ViewPU` and
/// OHOS Ability / manager classes) across `Mov`, `Phi`, `LexVar`, `ModuleVar`, and class
/// properties, while checking for `AppStorage` / `LocalStorage` API monkey-patching.
pub(super) fn collect_local_storage_and_shadowing(
    module: &Module,
    links: &ModuleLinkTable,
    static_lex_env: &StaticLexEnvIndex,
    prop_idx: &ReactiveModelIndex,
    func_class_sites: &[Option<InstId>],
    global_stores: &HashMap<Sym, Vec<ValueId>>,
) -> LocalStoragePreScan {
    let peeled = PeeledVals::build(module);
    let mut bridged_view_props: HashSet<(InstId, Sym)> = HashSet::new();
    for (raw_idx, inst) in module.insts.iter().enumerate() {
        if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
            let def_iid = InstId::new(raw_idx as u32);
            if let Some(csite) = prop_idx.class_site_of_ctor(cls.ctor) {
                for br in prop_idx.bridges_of_class(csite) {
                    bridged_view_props.insert((def_iid, br.prop));
                    bridged_view_props.insert((def_iid, br.backing_prop));
                }
            }
        }
    }

    let mut local_storage_vals: HashSet<ValueId> = HashSet::new();
    let mut local_storage_alloc_sites: HashSet<InstId> = HashSet::new();
    let mut local_storage_new_calls: HashSet<InstId> = HashSet::new();
    let mut local_storage_new_inits: HashMap<InstId, ValueId> = HashMap::new();
    let mut app_storage_protos: HashSet<ValueId> = HashSet::new();
    let mut local_storage_protos: HashSet<ValueId> = HashSet::new();
    let mut app_storage_v2_protos: HashSet<ValueId> = HashSet::new();
    let mut carriers: Vec<(FuncId, ClassId, Option<InstId>, InstId)> = Vec::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        let cls_site = func_class_sites.get(fi).copied().flatten();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::New,
                        ..
                    } if prop_idx.wrapper_kind(iid).is_none() => {
                        if is_sdk_storage_ident(
                            module,
                            links,
                            global_stores,
                            f_cid,
                            peeled.get(*callee),
                        ) == Some("LocalStorage")
                        {
                            local_storage_alloc_sites.insert(iid);
                            local_storage_new_calls.insert(iid);
                            if let Some(&init_v) = args.first() {
                                local_storage_new_inits.insert(iid, init_v);
                            }
                            if let Some(r) = inst.result {
                                local_storage_vals.insert(r);
                            }
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } if prop_idx.wrapper_kind(iid).is_none() => {
                        if let Some((recv_obj, "getShared" | "GetShared")) =
                            member_call_recv_and_name(
                                module,
                                peeled.mov(*callee),
                                this.map(|t| peeled.mov(t)),
                            )
                            && is_sdk_storage_ident(
                                module,
                                links,
                                global_stores,
                                f_cid,
                                peeled.get(recv_obj),
                            ) == Some("LocalStorage")
                        {
                            local_storage_alloc_sites.insert(iid);
                            if let Some(r) = inst.result {
                                local_storage_vals.insert(r);
                            }
                        }
                    }
                    Op::LoadProp { object, name } => {
                        let pobj = peeled.get(*object);
                        if module.sym.resolve(*name) == Some("prototype")
                            && let Some(r) = inst.result
                        {
                            match is_sdk_storage_ident(module, links, global_stores, f_cid, pobj) {
                                Some("AppStorage") => {
                                    app_storage_protos.insert(r);
                                }
                                Some("LocalStorage") => {
                                    local_storage_protos.insert(r);
                                }
                                Some("AppStorageV2" | "PersistenceV2") => {
                                    app_storage_v2_protos.insert(r);
                                }
                                _ => {}
                            }
                        }
                        if inst.result.is_some() && is_plausible_view_this_recv(module, pobj) {
                            carriers.push((fid, f_cid, cls_site, iid));
                        }
                    }
                    Op::Mov { .. }
                    | Op::ThrowUndefinedIfHole { .. }
                    | Op::ThrowUndefinedIfHoleWithName { .. }
                    | Op::Phi { .. }
                    | Op::PutLexVar { .. }
                    | Op::GetLexVar { .. }
                    | Op::StoreModuleVar { .. }
                    | Op::LoadModuleVar { .. }
                    | Op::StoreProp { .. }
                    | Op::StoreOwnPropName { .. } => {
                        carriers.push((fid, f_cid, cls_site, iid));
                    }
                    _ => {}
                }
            }
        }
    }

    // Exact sparse worklist solver over the finite monotone `(may_ls, may_non_ls)` lattice
    // (`Unvisited (false, false) < OnlyLs (true, false) < NonLs (_, true)`) and prototype
    // alias may-sets (`#166`):
    // - Pre-indexes `carriers` (`0..carriers.len()`) by SSA `ValueId` (including peeled
    //   `peel_movs_and_hole_checks` roots), `(eid, slot)`, `(ClassId, slot)`, and
    //   `(ClassId, Option<InstId>, Sym)` into deterministic reader lists.
    // - Runs an `erek_ir::collections::Worklist<u32>` to exact mathematical fixed point in
    //   `O(|carriers| + |active_edges|)` with zero step-cap truncation, so deep unrelated
    //   module-slot chains can never wipe out derived `LocalStorage` handles.
    let seed_ls_vals = local_storage_vals.clone();
    let mut may_ls_vals: HashSet<ValueId> = seed_ls_vals.clone();
    let mut may_non_ls_vals: HashSet<ValueId> = HashSet::new();
    let mut uncertain_ls_vals: HashSet<ValueId> = HashSet::new();
    let mut derived_carrier_vals: HashSet<ValueId> = HashSet::new();
    let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut has_non_null_mod_store: HashSet<(ClassId, u32)> = HashSet::new();
    let mut has_non_null_prop_store: HashSet<(ClassId, Option<InstId>, Sym)> = HashSet::new();

    // Pass A: Complete the full store pre-index over ALL functions/carriers BEFORE
    // computing unstored-read `may_non_ls` seeds so child-before-parent `FuncId` order
    // never spuriously seeds `may_non_ls = true`.
    for &(_fid, f_cid, cls_site, iid) in &carriers {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                if !peeled.is_nullish(module, *value) {
                    let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                    stored_rec_slots.insert(slot_key);
                    let eids = static_lex_env.env_ids_at(iid);
                    if eids.is_empty() {
                        unknown_put_rec_slots.insert(slot_key);
                    } else {
                        for &eid in eids {
                            stored_lex_slots.insert((eid, *slot));
                        }
                    }
                }
            }
            Op::StoreModuleVar { index, value } if !peeled.is_nullish(module, *value) => {
                has_non_null_mod_store.insert((f_cid, *index));
            }
            Op::StoreProp {
                object,
                name,
                value,
            }
            | Op::StoreOwnPropName {
                object,
                name,
                value,
                ..
            } if is_plausible_view_this_recv(module, peeled.get(*object))
                && !peeled.is_nullish(module, *value) =>
            {
                has_non_null_prop_store.insert((f_cid, cls_site, *name));
            }
            _ => {}
        }
    }

    let mut val_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    let mut lex_readers: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
    let mut empty_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
        DetHashMap::default();
    let mut known_eids_get_readers: DetHashMap<(ClassId, u8, u16), Vec<u32>> =
        DetHashMap::default();
    let mut mod_readers: DetHashMap<(ClassId, u32), Vec<u32>> = DetHashMap::default();
    let mut prop_readers: DetHashMap<(ClassId, Option<InstId>, Sym), Vec<u32>> =
        DetHashMap::default();

    let push_reader = |list: &mut Vec<u32>, ci: u32| {
        if list.last() != Some(&ci) {
            list.push(ci);
        }
    };
    let mut add_val_reader = |v: ValueId, ci: u32| {
        push_reader(val_readers.entry(v).or_default(), ci);
        let pv = peeled.get(v);
        if pv != v {
            push_reader(val_readers.entry(pv).or_default(), ci);
        }
    };

    for (idx_u, &(fid, f_cid, cls_site, iid)) in carriers.iter().enumerate() {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        let Ok(ci) = u32::try_from(idx_u) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if let Some(r) = inst.result {
                    add_val_reader(*src, ci);
                    if !seed_ls_vals.contains(&r) {
                        derived_carrier_vals.insert(r);
                    }
                }
            }
            Op::Phi { entries } => {
                if let Some(r) = inst.result {
                    for e in entries {
                        if e.value != r {
                            add_val_reader(e.value, ci);
                        }
                    }
                    if !seed_ls_vals.contains(&r) {
                        if entries.is_empty() {
                            may_non_ls_vals.insert(r);
                        } else {
                            derived_carrier_vals.insert(r);
                        }
                    }
                }
            }
            Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                add_val_reader(*value, ci);
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                if let Some(r) = inst.result {
                    let eids = static_lex_env.env_ids_at(iid);
                    let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                    if eids.is_empty() {
                        push_reader(empty_eids_get_readers.entry(slot_key).or_default(), ci);
                        if !seed_ls_vals.contains(&r) {
                            uncertain_ls_vals.insert(r);
                        }
                    } else {
                        for &eid in eids {
                            push_reader(lex_readers.entry((eid, *slot)).or_default(), ci);
                        }
                        push_reader(known_eids_get_readers.entry(slot_key).or_default(), ci);
                    }
                    if !seed_ls_vals.contains(&r) {
                        derived_carrier_vals.insert(r);
                    }
                }
            }
            Op::StoreModuleVar { value, .. } => {
                add_val_reader(*value, ci);
            }
            Op::LoadModuleVar { index, kind } => {
                if let Some(r) = inst.result {
                    let eligible = if kind.is_local() {
                        push_reader(mod_readers.entry((f_cid, *index)).or_default(), ci);
                        true
                    } else if let Some(ext) = links.external_load(f_cid, *index)
                        && ext.external_imports.is_empty()
                        && !ext.slots.is_empty()
                    {
                        for sr in &ext.slots {
                            push_reader(mod_readers.entry((sr.class_id, sr.slot)).or_default(), ci);
                        }
                        true
                    } else {
                        false
                    };
                    if !seed_ls_vals.contains(&r) {
                        if eligible {
                            derived_carrier_vals.insert(r);
                        } else {
                            may_non_ls_vals.insert(r);
                        }
                    }
                }
            }
            Op::StoreProp { object, value, .. } | Op::StoreOwnPropName { object, value, .. }
                if is_plausible_view_this_recv(module, peeled.get(*object)) =>
            {
                add_val_reader(*value, ci);
            }
            Op::LoadProp { object, name } => {
                if let Some(r) = inst.result {
                    if is_plausible_view_this_recv(module, peeled.get(*object)) {
                        push_reader(
                            prop_readers.entry((f_cid, cls_site, *name)).or_default(),
                            ci,
                        );
                        if !seed_ls_vals.contains(&r) {
                            derived_carrier_vals.insert(r);
                            let is_builtin_cand = prop_idx.is_view_related_func(fid)
                                && matches!(
                                    module.sym.resolve(*name),
                                    Some(
                                        "__localStorage_"
                                            | "_localStorage_"
                                            | "localStorage_"
                                            | "storage_"
                                            | "storage"
                                    )
                                )
                                && cls_site
                                    .is_none_or(|cs| !bridged_view_props.contains(&(cs, *name)));
                            if is_builtin_cand {
                                may_ls_vals.insert(r);
                            }
                        }
                    } else if !seed_ls_vals.contains(&r) {
                        may_non_ls_vals.insert(r);
                    }
                }
            }
            _ => {}
        }
    }

    let val_is_may_ls = |may_ls: &HashSet<ValueId>, v: ValueId| -> bool {
        let pv = peeled.get(v);
        may_ls.contains(&v) || may_ls.contains(&pv)
    };
    let val_is_may_non_ls = |may_non_ls: &HashSet<ValueId>, v: ValueId| -> bool {
        let pv = peeled.get(v);
        if seed_ls_vals.contains(&v)
            || seed_ls_vals.contains(&pv)
            || peeled.is_nullish(module, v)
            || peeled.is_nullish(module, pv)
        {
            return false;
        }
        if may_non_ls.contains(&v) || may_non_ls.contains(&pv) {
            return true;
        }
        !derived_carrier_vals.contains(&v) && !derived_carrier_vals.contains(&pv)
    };

    let val_is_uncertain_ls = |unc: &HashSet<ValueId>, v: ValueId| -> bool {
        let pv = peeled.get(v);
        unc.contains(&v) || unc.contains(&pv)
    };

    let mut ls_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut non_ls_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut unc_lex_slots: HashSet<(u32, u16)> = HashSet::new();
    let mut rec_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut rec_non_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unknown_put_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unknown_put_non_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut unknown_put_unc_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
    let mut ls_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();
    let mut non_ls_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();
    let mut unc_mod_slots: HashSet<(ClassId, u32)> = HashSet::new();
    let mut ls_cls_props: HashSet<(ClassId, Option<InstId>, Sym)> = HashSet::new();
    let mut non_ls_cls_props: HashSet<(ClassId, Option<InstId>, Sym)> = HashSet::new();
    let mut unc_cls_props: HashSet<(ClassId, Option<InstId>, Sym)> = HashSet::new();

    let mut worklist = Worklist::<u32>::with_domain(carriers.len());
    for idx_u in 0..carriers.len() {
        if let Ok(ci) = u32::try_from(idx_u) {
            worklist.push(ci);
        }
    }

    let wake_val =
        |v: ValueId, val_readers: &DetHashMap<ValueId, Vec<u32>>, wl: &mut Worklist<u32>| {
            if let Some(readers) = val_readers.get(&v) {
                wl.extend(readers.iter().copied());
            }
        };

    for pass in 0..2u8 {
        if pass == 1 {
            let mut ungrounded: Vec<ValueId> = derived_carrier_vals
                .iter()
                .copied()
                .filter(|v| !may_ls_vals.contains(v) && !may_non_ls_vals.contains(v))
                .collect();
            if ungrounded.is_empty() {
                break;
            }
            ungrounded.sort_unstable_by_key(|v| v.raw());
            for v in ungrounded {
                may_non_ls_vals.insert(v);
                wake_val(v, &val_readers, &mut worklist);
            }
        }
        while let Some(ci) = worklist.pop() {
            let Some(&(fid, f_cid, cls_site, iid)) = carriers.get(ci as usize) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                    if let Some(r) = inst.result {
                        let mut val_changed = false;
                        if !seed_ls_vals.contains(&r) {
                            if val_is_may_ls(&may_ls_vals, *src) {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if val_is_may_non_ls(&may_non_ls_vals, *src) {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            if val_is_uncertain_ls(&uncertain_ls_vals, *src) {
                                val_changed |= uncertain_ls_vals.insert(r);
                            }
                        }
                        if app_storage_protos.contains(src) {
                            val_changed |= app_storage_protos.insert(r);
                        }
                        if local_storage_protos.contains(src) {
                            val_changed |= local_storage_protos.insert(r);
                        }
                        if app_storage_v2_protos.contains(src) {
                            val_changed |= app_storage_v2_protos.insert(r);
                        }
                        if val_changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result
                        && !seed_ls_vals.contains(&r)
                        && !entries.is_empty()
                    {
                        let mut val_changed = false;
                        for e in entries {
                            if e.value == r {
                                continue;
                            }
                            if val_is_may_ls(&may_ls_vals, e.value) {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if val_is_may_non_ls(&may_non_ls_vals, e.value) {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            if val_is_uncertain_ls(&uncertain_ls_vals, e.value) {
                                val_changed |= uncertain_ls_vals.insert(r);
                            }
                        }
                        if val_changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    if peeled.is_nullish(module, *value) {
                        continue;
                    }
                    let is_ls = val_is_may_ls(&may_ls_vals, *value);
                    let is_non_ls = val_is_may_non_ls(&may_non_ls_vals, *value);
                    let is_unc = val_is_uncertain_ls(&uncertain_ls_vals, *value);
                    if is_ls || is_non_ls || is_unc {
                        let eids = static_lex_env.env_ids_at(iid);
                        let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                        let mut rec_changed = false;
                        if is_ls {
                            rec_changed |= rec_ls_slots.insert(slot_key);
                        }
                        if is_non_ls {
                            rec_changed |= rec_non_ls_slots.insert(slot_key);
                        }
                        if rec_changed && let Some(readers) = empty_eids_get_readers.get(&slot_key)
                        {
                            worklist.extend(readers.iter().copied());
                        }
                        if eids.is_empty() {
                            let mut unk_changed = false;
                            if is_ls {
                                unk_changed |= unknown_put_ls_slots.insert(slot_key);
                            }
                            if is_non_ls {
                                unk_changed |= unknown_put_non_ls_slots.insert(slot_key);
                            }
                            if is_unc {
                                unk_changed |= unknown_put_unc_slots.insert(slot_key);
                            }
                            if unk_changed
                                && let Some(readers) = known_eids_get_readers.get(&slot_key)
                            {
                                worklist.extend(readers.iter().copied());
                            }
                        } else {
                            for &eid in eids {
                                let key = (eid, *slot);
                                let mut slot_changed = false;
                                if is_ls {
                                    slot_changed |= ls_lex_slots.insert(key);
                                }
                                if is_non_ls {
                                    slot_changed |= non_ls_lex_slots.insert(key);
                                }
                                if is_unc {
                                    slot_changed |= unc_lex_slots.insert(key);
                                }
                                if slot_changed && let Some(readers) = lex_readers.get(&key) {
                                    worklist.extend(readers.iter().copied());
                                }
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(r) = inst.result
                        && !seed_ls_vals.contains(&r)
                    {
                        let eids = static_lex_env.env_ids_at(iid);
                        let slot_key = (f_cid, lex_kind_tag(*kind), *slot);
                        let mut val_changed = false;
                        if eids.is_empty() {
                            if rec_ls_slots.contains(&slot_key) {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if rec_non_ls_slots.contains(&slot_key)
                                || !stored_rec_slots.contains(&slot_key)
                            {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            val_changed |= uncertain_ls_vals.insert(r);
                        } else {
                            let unk_stored = unknown_put_rec_slots.contains(&slot_key);
                            let unk_ls = unknown_put_ls_slots.contains(&slot_key);
                            let unk_non_ls = unknown_put_non_ls_slots.contains(&slot_key);
                            let unk_unc = unknown_put_unc_slots.contains(&slot_key);
                            if eids.iter().all(|&eid| {
                                ls_lex_slots.contains(&(eid, *slot))
                                    || (!stored_lex_slots.contains(&(eid, *slot)) && unk_ls)
                            }) {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if unk_non_ls
                                || eids.iter().any(|&eid| {
                                    non_ls_lex_slots.contains(&(eid, *slot))
                                        || (!stored_lex_slots.contains(&(eid, *slot))
                                            && !unk_stored)
                                })
                            {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            if unk_unc
                                || eids
                                    .iter()
                                    .any(|&eid| unc_lex_slots.contains(&(eid, *slot)))
                            {
                                val_changed |= uncertain_ls_vals.insert(r);
                            }
                        }
                        if val_changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::StoreModuleVar { index, value } => {
                    if peeled.is_nullish(module, *value) {
                        continue;
                    }
                    let key = (f_cid, *index);
                    let mut slot_changed = false;
                    if val_is_may_ls(&may_ls_vals, *value) {
                        slot_changed |= ls_mod_slots.insert(key);
                    }
                    if val_is_may_non_ls(&may_non_ls_vals, *value) {
                        slot_changed |= non_ls_mod_slots.insert(key);
                    }
                    if val_is_uncertain_ls(&uncertain_ls_vals, *value) {
                        slot_changed |= unc_mod_slots.insert(key);
                    }
                    if slot_changed && let Some(readers) = mod_readers.get(&key) {
                        worklist.extend(readers.iter().copied());
                    }
                }
                Op::LoadModuleVar { index, kind } => {
                    if let Some(r) = inst.result
                        && !seed_ls_vals.contains(&r)
                    {
                        let mut val_changed = false;
                        if kind.is_local() {
                            let key = (f_cid, *index);
                            if ls_mod_slots.contains(&key) {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if non_ls_mod_slots.contains(&key)
                                || !has_non_null_mod_store.contains(&key)
                            {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            if unc_mod_slots.contains(&key) {
                                val_changed |= uncertain_ls_vals.insert(r);
                            }
                        } else if let Some(ext) = links.external_load(f_cid, *index)
                            && ext.external_imports.is_empty()
                            && !ext.slots.is_empty()
                        {
                            if ext
                                .slots
                                .iter()
                                .all(|sr| ls_mod_slots.contains(&(sr.class_id, sr.slot)))
                            {
                                val_changed |= may_ls_vals.insert(r);
                            }
                            if ext.slots.iter().any(|sr| {
                                non_ls_mod_slots.contains(&(sr.class_id, sr.slot))
                                    || !has_non_null_mod_store.contains(&(sr.class_id, sr.slot))
                            }) {
                                val_changed |= may_non_ls_vals.insert(r);
                            }
                            if ext
                                .slots
                                .iter()
                                .any(|sr| unc_mod_slots.contains(&(sr.class_id, sr.slot)))
                            {
                                val_changed |= uncertain_ls_vals.insert(r);
                            }
                        }
                        if val_changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                Op::StoreProp {
                    object,
                    name,
                    value,
                }
                | Op::StoreOwnPropName {
                    object,
                    name,
                    value,
                    ..
                } => {
                    if is_plausible_view_this_recv(module, peeled.get(*object))
                        && !peeled.is_nullish(module, *value)
                    {
                        let key = (f_cid, cls_site, *name);
                        let mut prop_changed = false;
                        if val_is_may_ls(&may_ls_vals, *value) {
                            prop_changed |= ls_cls_props.insert(key);
                        }
                        if val_is_may_non_ls(&may_non_ls_vals, *value) {
                            prop_changed |= non_ls_cls_props.insert(key);
                        }
                        if val_is_uncertain_ls(&uncertain_ls_vals, *value) {
                            prop_changed |= unc_cls_props.insert(key);
                        }
                        if prop_changed && let Some(readers) = prop_readers.get(&key) {
                            worklist.extend(readers.iter().copied());
                        }
                    }
                }
                Op::LoadProp { object, name } => {
                    if let Some(r) = inst.result
                        && !seed_ls_vals.contains(&r)
                        && is_plausible_view_this_recv(module, peeled.get(*object))
                    {
                        let key = (f_cid, cls_site, *name);
                        let is_builtin_cand = prop_idx.is_view_related_func(fid)
                            && matches!(
                                module.sym.resolve(*name),
                                Some(
                                    "__localStorage_"
                                        | "_localStorage_"
                                        | "localStorage_"
                                        | "storage_"
                                        | "storage"
                                )
                            )
                            && cls_site.is_none_or(|cs| !bridged_view_props.contains(&(cs, *name)));
                        let mut val_changed = false;
                        if ls_cls_props.contains(&key) {
                            val_changed |= may_ls_vals.insert(r);
                        }
                        if non_ls_cls_props.contains(&key)
                            || (!is_builtin_cand && !has_non_null_prop_store.contains(&key))
                        {
                            val_changed |= may_non_ls_vals.insert(r);
                        }
                        if unc_cls_props.contains(&key) {
                            val_changed |= uncertain_ls_vals.insert(r);
                        }
                        if val_changed {
                            wake_val(r, &val_readers, &mut worklist);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let may_local_storage_vals: HashSet<ValueId> = may_ls_vals
        .into_iter()
        .filter(|v| !may_non_ls_vals.contains(v))
        .collect();
    local_storage_vals = may_local_storage_vals
        .iter()
        .copied()
        .filter(|v| !uncertain_ls_vals.contains(v))
        .collect();

    let mut app_storage_shadowed = false;
    let mut local_storage_shadowed = false;
    let mut app_storage_v2_shadowed = false;
    for fd in &module.functions {
        if fd.blocks.is_empty() {
            continue;
        }
        let f_cid = fd.class_id;
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let (mutated_obj, touches_api_prop, touches_v2_api_prop): (
                    Option<ValueId>,
                    bool,
                    bool,
                ) = match &inst.op {
                    Op::StoreProp { object, name, .. }
                    | Op::StoreOwnPropName { object, name, .. }
                    | Op::DefineMethod { object, name, .. } => {
                        let resolved = module.sym.resolve(*name);
                        (
                            Some(*object),
                            resolved.is_none_or(is_storage_api_prop_name),
                            resolved.is_none_or(is_v2_storage_api_prop_name),
                        )
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. }
                    | Op::DeleteProp { object, key } => {
                        let resolved = prop_idx
                            .resolve_const_string_sym(module, *key)
                            .and_then(|s| module.sym.resolve(s));
                        (
                            Some(*object),
                            resolved.is_none_or(is_storage_api_prop_name),
                            resolved.is_none_or(is_v2_storage_api_prop_name),
                        )
                    }
                    Op::DefineGetterSetterByValue { obj, key, .. } => {
                        let resolved = prop_idx
                            .resolve_const_string_sym(module, *key)
                            .and_then(|s| module.sym.resolve(s));
                        (
                            Some(*obj),
                            resolved.is_none_or(is_storage_api_prop_name),
                            resolved.is_none_or(is_v2_storage_api_prop_name),
                        )
                    }
                    Op::StorePropIdx { object, .. } | Op::StoreOwnPropIdx { object, .. } => {
                        (Some(*object), false, false)
                    }
                    Op::SetObjectWithProto { obj, .. } => (Some(*obj), true, true),
                    Op::CopyDataProps { dst, .. } => (Some(*dst), true, true),
                    _ => (None, false, false),
                };
                if let Some(obj) = mutated_obj {
                    let po = peeled.get(obj);
                    let sdk_id = is_sdk_storage_ident(module, links, global_stores, f_cid, po);
                    if touches_api_prop {
                        if sdk_id == Some("AppStorage")
                            || app_storage_protos.contains(&obj)
                            || app_storage_protos.contains(&po)
                        {
                            app_storage_shadowed = true;
                        }
                        if sdk_id == Some("LocalStorage")
                            || may_local_storage_vals.contains(&obj)
                            || may_local_storage_vals.contains(&po)
                            || local_storage_protos.contains(&obj)
                            || local_storage_protos.contains(&po)
                        {
                            local_storage_shadowed = true;
                        }
                    }
                    if touches_v2_api_prop
                        && (matches!(sdk_id, Some("AppStorageV2" | "PersistenceV2"))
                            || app_storage_v2_protos.contains(&obj)
                            || app_storage_v2_protos.contains(&po))
                    {
                        app_storage_v2_shadowed = true;
                    }
                }
            }
        }
    }

    LocalStoragePreScan {
        local_storage_vals,
        may_local_storage_vals,
        local_storage_alloc_sites,
        local_storage_new_calls,
        local_storage_new_inits,
        app_storage_shadowed,
        local_storage_shadowed,
        app_storage_v2_shadowed,
    }
}
