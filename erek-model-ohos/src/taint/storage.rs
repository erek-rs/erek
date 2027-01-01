//! Imperative `AppStorage` / `LocalStorage` / `AppStorageV2` instance &
//! global-shadowing pre-scan for OpenHarmony reactive taint propagation.

use std::collections::{HashMap, HashSet};

use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::dataflow::{
    May, MayDomain, OpenFlags, SlotFlowBuilder, SlotKey, StaticLexEnvIndex,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueId};

use erek_taint::oracle::Oracle;

use crate::reactive::PeeledVals;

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

    let seed_ls_vals = local_storage_vals.clone();
    let mut prop_intern: DetHashMap<(ClassId, Option<InstId>, Sym), u32> = DetHashMap::default();
    let mut next_prop_id: u32 = 0;
    let mut intern_prop = |f_cid: ClassId, cls_site: Option<InstId>, name: Sym| -> Option<u32> {
        if let Some(&id) = prop_intern.get(&(f_cid, cls_site, name)) {
            return Some(id);
        }
        let id = next_prop_id;
        next_prop_id = next_prop_id.checked_add(1)?;
        prop_intern.insert((f_cid, cls_site, name), id);
        Some(id)
    };

    let mut has_non_null_prop_store: DetHashSet<u32> = DetHashSet::default();
    for &(_fid, f_cid, cls_site, iid) in &carriers {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        if let Op::StoreProp {
            object,
            name,
            value,
        }
        | Op::StoreOwnPropName {
            object,
            name,
            value,
            ..
        } = &inst.op
            && is_plausible_view_this_recv(module, peeled.get(*object))
            && !peeled.is_nullish(module, *value)
            && let Some(pid) = intern_prop(f_cid, cls_site, *name)
        {
            has_non_null_prop_store.insert(pid);
        }
    }

    let roots = peeled.guard_roots();
    let mut builder: SlotFlowBuilder<May<u8>> = SlotFlowBuilder::new();
    let mut has_any_ls_seed = !seed_ls_vals.is_empty();
    let mut sorted_seeds: Vec<ValueId> = seed_ls_vals.iter().copied().collect();
    sorted_seeds.sort_unstable_by_key(|v| v.raw());
    for v in sorted_seeds {
        builder.seed_base_value(v, May::singleton(1u8));
    }

    for &(fid, f_cid, cls_site, iid) in &carriers {
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if let Some(r) = inst.result {
                    builder.add_copy(*src, r);
                }
            }
            Op::Phi { entries } => {
                if let Some(r) = inst.result {
                    builder.add_phi(entries, r);
                }
            }
            Op::PutLexVar {
                slot, value, kind, ..
            } if *kind != LexEnvKind::Patch => {
                builder.add_lex_put_eids(
                    module,
                    roots,
                    f_cid,
                    *kind,
                    *slot,
                    *value,
                    static_lex_env.env_ids_at(iid),
                );
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                if let Some(r) = inst.result {
                    let eids = static_lex_env.env_ids_at(iid);
                    // Pass `env_is_value = false` even for `EnvBase::Value(_)` and tag
                    // unmapped reads with `EXTERNAL` instead of `ESCAPED`: this keeps `r`
                    // out of confirmed `local_storage_vals` while preserving positive
                    // `may_local_storage_vals` channel flow on clean-writer record slots.
                    builder.add_lex_get_eids(f_cid, *kind, *slot, false, r, eids);
                    if eids.is_empty() && !seed_ls_vals.contains(&r) {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::EXTERNAL));
                    }
                }
            }
            Op::StoreModuleVar { index, value } => {
                builder.add_module_store(module, roots, f_cid, *index, *value);
            }
            Op::LoadModuleVar { index, kind } => {
                if let Some(r) = inst.result {
                    builder.add_module_load(links, f_cid, *index, kind.is_local(), r);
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
                    && let Some(pid) = intern_prop(f_cid, cls_site, *name)
                {
                    builder.add_value_flow(*value, SlotKey::Custom(pid));
                }
            }
            Op::LoadProp { object, name } => {
                if let Some(r) = inst.result
                    && !seed_ls_vals.contains(&r)
                {
                    builder.mark_derived_value(r);
                    if is_plausible_view_this_recv(module, peeled.get(*object))
                        && let Some(pid) = intern_prop(f_cid, cls_site, *name)
                    {
                        builder.add_edge(SlotKey::Custom(pid), SlotKey::Value(r));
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
                        if is_builtin_cand {
                            has_any_ls_seed = true;
                            builder.seed(SlotKey::Value(r), May::singleton(1u8));
                        } else if !has_non_null_prop_store.contains(&pid) {
                            builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                        }
                    } else {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                    }
                }
            }
            _ => {}
        }
    }

    let mut may_local_storage_vals: HashSet<ValueId> = HashSet::new();
    local_storage_vals.clear();
    if has_any_ls_seed {
        let domain: MayDomain<u8> = MayDomain::closed_world(1)
            .with_unstored_flags(OpenFlags::NULLISH)
            .with_external_flags(OpenFlags::EXTERNAL)
            .with_ungrounded_flags(OpenFlags::ESCAPED);
        let flow = builder.solve(module, roots, &domain);
        for (v, fact) in flow.iter_values() {
            if fact.known.singleton() == Some(&1u8) && !fact.has_escaped() && !fact.has_overflow() {
                may_local_storage_vals.insert(v);
                if !fact.has_external() {
                    local_storage_vals.insert(v);
                }
            }
        }
    }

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
