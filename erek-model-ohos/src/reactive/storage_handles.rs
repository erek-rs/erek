//! `AppStorage` / `LocalStorage` monkey-patch detection, `ViewPU` / `UIAbility`
//! `this` carrier tracking, and confirmed `LocalStorage` handle propagation.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use erek_analysis::callgraph::reactive::{ChannelApiCall, peel_callable_func};
use erek_analysis::dataflow::{const_string_sym, is_definitely_pure_primitive_val};
use erek_analysis::module_link::ModuleSlotRef;
use erek_ir::collections::{DetHashMap, Worklist};
use erek_ir::{
    CallKind, ClassId, FuncId, FunctionKind, InstId, LexEnvKind, Op, Sym, ValueDef, ValueId,
};

use super::lex_kind_tag;
use super::sdk::{SdkStorageCtx, SdkSuperResult};
use super::view_methods::{
    ViewFamilyMemberIndex, ViewThisCarriers, build_class_sub_sites, compute_view_this_vals,
    compute_view_this_vals_with_may, resolve_clean_sdk_ident_peeled,
};

pub(super) struct PropagatedStorageHandles {
    pub(super) app_storage_shadowed: bool,
    pub(super) local_storage_shadowed: bool,
    pub(super) confirmed_ls_vals: HashSet<ValueId>,
    pub(super) view_this_vals: HashMap<ValueId, Vec<InstId>>,
    pub(super) family_idx: ViewFamilyMemberIndex,
}

pub(super) fn resolve_storage_global_with_carriers(
    ctx: &SdkStorageCtx<'_>,
    app_storage_explicitly_shadowed: bool,
    local_storage_explicitly_shadowed: bool,
    in_func: FuncId,
    v: ValueId,
) -> Option<&'static str> {
    let peeled = ctx.peeled;
    let module = ctx.module;
    let links = ctx.links;
    let pv = peeled.get(v);
    if let Some(s) = ctx
        .sdk_ident_carriers
        .get(&v)
        .or_else(|| ctx.sdk_ident_carriers.get(&pv))
    {
        return match s.as_str() {
            "AppStorage" if !app_storage_explicitly_shadowed => Some("AppStorage"),
            "LocalStorage" if !local_storage_explicitly_shadowed => Some("LocalStorage"),
            _ => None,
        };
    }
    match resolve_clean_sdk_ident_peeled(
        peeled,
        module,
        links,
        ctx.explicit_global_written_syms,
        ctx.explicit_global_written_syms,
        in_func,
        v,
    )
    .as_deref()
    {
        Some("AppStorage") if !app_storage_explicitly_shadowed => Some("AppStorage"),
        Some("LocalStorage") if !local_storage_explicitly_shadowed => Some("LocalStorage"),
        _ => None,
    }
}

pub(super) fn propagate_storage_handles(
    ctx: &SdkStorageCtx<'_>,
    sup: &mut SdkSuperResult,
) -> PropagatedStorageHandles {
    let peeled = ctx.peeled;
    let out = &mut sup.out;
    let app_storage_explicitly_shadowed = sup.app_storage_explicitly_shadowed;
    let local_storage_explicitly_shadowed = sup.local_storage_explicitly_shadowed;
    let open_proto_classes = &sup.open_proto_classes;
    let sdk_inst_func_owners = &sup.sdk_inst_func_owners;
    let non_sdk_func_owners = &sup.non_sdk_func_owners;
    let accessor_lookup = ctx.accessor_lookup;
    let module = ctx.module;
    let links = ctx.links;
    let lex_env = ctx.lex_env;
    let view_class_sites = ctx.view_class_sites;
    let view_related_funcs = ctx.view_related_funcs;
    let view_inst_func_owners = ctx.view_inst_func_owners;
    let saturated_view_inst_funcs = ctx.saturated_view_inst_funcs;
    let class_super_site = ctx.class_super_site;
    let val_cls = ctx.val_cls;
    let saturated_val_cls = ctx.saturated_val_cls;
    let may_unknown_cls = ctx.may_unknown_cls;
    let own_non_bridge_inst_members = ctx.own_non_bridge_inst_members;
    let opaque_inst_member_classes = ctx.opaque_inst_member_classes;
    let bridges_by_class_prop = ctx.bridges_by_class_prop;
    let carrier_insts = ctx.carrier_insts;
    let resolve_storage_global = |in_func: FuncId, v: ValueId| -> Option<&'static str> {
        resolve_storage_global_with_carriers(
            ctx,
            app_storage_explicitly_shadowed,
            local_storage_explicitly_shadowed,
            in_func,
            v,
        )
    };
    let mut app_storage_shadowed = app_storage_explicitly_shadowed;
    let mut local_storage_shadowed = local_storage_explicitly_shadowed;
    let mut local_storage_proto_vals: HashSet<ValueId> = HashSet::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(r) = inst.result {
                    match &inst.op {
                        Op::LoadProp { object, name }
                            if module.sym.resolve(*name) == Some("prototype")
                                && resolve_storage_global(fid, *object) == Some("LocalStorage") =>
                        {
                            local_storage_proto_vals.insert(r);
                        }
                        Op::Mov { src } if local_storage_proto_vals.contains(src) => {
                            local_storage_proto_vals.insert(r);
                        }
                        _ => {}
                    }
                }
                let mut check_escape = |ov: ValueId| {
                    let which = if local_storage_proto_vals.contains(&ov) {
                        Some("LocalStorageProto")
                    } else {
                        resolve_storage_global(fid, ov)
                    };
                    let Some(tag) = which else { return };
                    let safe = match &inst.op {
                        Op::Mov { .. }
                        | Op::Phi { .. }
                        | Op::ThrowUndefinedIfHole { .. }
                        | Op::ThrowUndefinedIfHoleWithName { .. }
                        | Op::Compare { .. }
                        | Op::UnaryOp { .. }
                        | Op::CondBranch { .. }
                        | Op::Branch { .. }
                        | Op::Switch(_)
                        | Op::PutLexVar { .. }
                        | Op::StoreModuleVar { .. } => true,
                        Op::LoadProp { object, name }
                            if *object == ov && tag != "LocalStorageProto" =>
                        {
                            module.sym.resolve(*name) != Some("__proto__")
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::New,
                        } if tag == "LocalStorage" => {
                            *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov)
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } if tag != "LocalStorageProto" => {
                            *callee != ov && !args.contains(&ov) && this.is_none_or(|t| t == ov)
                        }
                        _ => false,
                    };
                    if !safe {
                        if tag == "AppStorage" {
                            app_storage_shadowed = true;
                        } else {
                            local_storage_shadowed = true;
                        }
                    }
                };
                inst.op.for_each_operand(&mut check_escape);
            }
        }
    }

    // 4. Track `this` carriers across both `ViewPU` (`view_class_sites`) and OHOS
    //    lifecycle SDK classes (`sdk_lifecycle_class_sites`: `UIAbility`, `*ExtensionAbility`, …)
    //    so `this.storage = undefined` + `this.storage = new LocalStorage()` is cleanly recognized.
    let class_sub_sites = build_class_sub_sites(class_super_site);
    let view_this_vals = if !view_class_sites.is_empty() && !view_related_funcs.is_empty() {
        compute_view_this_vals(
            peeled,
            module,
            links,
            lex_env,
            view_related_funcs,
            view_inst_func_owners,
            saturated_view_inst_funcs,
            ctx.non_view_owned_funcs,
            ctx.non_self_return_class_sites,
        )
    } else {
        HashMap::new()
    };

    let mut clean_sdk_inst_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    for (&f, owners) in sdk_inst_func_owners {
        if !non_sdk_func_owners.contains(&f) {
            clean_sdk_inst_owners.insert(f, owners.clone());
        }
    }
    let mut sdk_related_funcs: HashSet<FuncId> = clean_sdk_inst_owners.keys().copied().collect();
    let mut sdk_fn_work: Vec<FuncId> = sdk_related_funcs.iter().copied().collect();
    sdk_fn_work.sort_unstable_by_key(|f| f.raw());
    while let Some(sf) = sdk_fn_work.pop() {
        let Some(sfd) = module.func(sf) else { continue };
        for &b in &sfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        peel_callable_func(module, peeled.mov(*func))
                    }
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && sdk_related_funcs.insert(cfid)
                {
                    sdk_fn_work.push(cfid);
                }
            }
        }
    }
    let empty_sat_sdk_funcs: HashSet<FuncId> = HashSet::new();
    let empty_non_sdk_funcs: HashSet<FuncId> = HashSet::new();
    let sdk_this_vals = if !clean_sdk_inst_owners.is_empty() {
        compute_view_this_vals(
            peeled,
            module,
            links,
            lex_env,
            &sdk_related_funcs,
            &clean_sdk_inst_owners,
            &empty_sat_sdk_funcs,
            &empty_non_sdk_funcs,
            ctx.non_self_return_class_sites,
        )
    } else {
        HashMap::new()
    };

    let mut may_sdk_related_funcs: HashSet<FuncId> = sup
        .may_sdk_inst_func_owners
        .keys()
        .copied()
        .chain(sup.saturated_sdk_inst_funcs.iter().copied())
        .collect();
    let mut may_sdk_fn_work: Vec<FuncId> = may_sdk_related_funcs.iter().copied().collect();
    may_sdk_fn_work.sort_unstable_by_key(|f| f.raw());
    while let Some(sf) = may_sdk_fn_work.pop() {
        let Some(sfd) = module.func(sf) else { continue };
        for &b in &sfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => {
                        peel_callable_func(module, peeled.mov(*func))
                    }
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && may_sdk_related_funcs.insert(cfid)
                {
                    may_sdk_fn_work.push(cfid);
                }
            }
        }
    }
    let ViewThisCarriers {
        may: may_sdk_this_vals,
        saturated: sat_sdk_this_vals,
        ..
    } = if !sup.may_sdk_inst_func_owners.is_empty() || !sup.saturated_sdk_inst_funcs.is_empty() {
        compute_view_this_vals_with_may(
            peeled,
            module,
            links,
            lex_env,
            &may_sdk_related_funcs,
            &sup.may_sdk_inst_func_owners,
            &sup.saturated_sdk_inst_funcs,
            non_sdk_func_owners,
            ctx.non_self_return_class_sites,
        )
    } else {
        ViewThisCarriers::default()
    };

    // Track `New(SdkClass)` instance values and identify SDK classes whose instances
    // escape to arbitrary external mutators.
    let mut sdk_inst_vals = sdk_this_vals.clone();
    let mut escaped_sdk_inst_classes: HashSet<InstId> = open_proto_classes.clone();
    let mut all_sdk_inst_escaped =
        sup.global_open_proto || !sup.saturated_sdk_inst_funcs.is_empty();
    let mut sdk_mov_edges: Vec<(ValueId, ValueId)> = Vec::new();
    let mut sdk_mov_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Call {
                        callee,
                        kind: CallKind::New | CallKind::NewSpread,
                        ..
                    } => {
                        if let Some(r) = inst.result {
                            let pcal = peeled.mov(*callee);
                            let cal_sat = saturated_val_cls.contains(callee)
                                || saturated_val_cls.contains(&pcal);
                            let cal_unk =
                                may_unknown_cls.contains(callee) || may_unknown_cls.contains(&pcal);
                            if let Some(cs_list) =
                                val_cls.get(callee).or_else(|| val_cls.get(&pcal))
                            {
                                let sdk_cs: Vec<InstId> = cs_list
                                    .iter()
                                    .copied()
                                    .filter(|cs| {
                                        view_class_sites.contains(cs)
                                            || out.sdk_lifecycle_class_sites.contains(cs)
                                    })
                                    .collect();
                                if cal_sat || (!sdk_cs.is_empty() && cal_unk) {
                                    all_sdk_inst_escaped = true;
                                    for cs in sdk_cs {
                                        escaped_sdk_inst_classes.insert(cs);
                                    }
                                } else if !sdk_cs.is_empty() {
                                    sdk_inst_vals.insert(r, sdk_cs);
                                }
                            } else if cal_sat {
                                all_sdk_inst_escaped = true;
                            }
                        }
                    }
                    Op::Mov { src } => {
                        if let Some(r) = inst.result
                            && let Ok(mi) = u32::try_from(sdk_mov_edges.len())
                        {
                            sdk_mov_edges.push((*src, r));
                            sdk_mov_readers.entry(*src).or_default().push(mi);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !sdk_inst_vals.is_empty() && !sdk_mov_edges.is_empty() {
        let mut sdk_mov_wl = Worklist::<u32>::with_domain(sdk_mov_edges.len());
        let mut seed_keys: Vec<ValueId> = sdk_inst_vals.keys().copied().collect();
        seed_keys.sort_unstable_by_key(|v| v.raw());
        for sv in seed_keys {
            if let Some(readers) = sdk_mov_readers.get(&sv) {
                sdk_mov_wl.extend(readers.iter().copied());
            }
        }
        while let Some(mi) = sdk_mov_wl.pop() {
            let Some(&(src, r)) = sdk_mov_edges.get(mi as usize) else {
                continue;
            };
            if !sdk_inst_vals.contains_key(&r)
                && let Some(cs_list) = sdk_inst_vals.get(&src).cloned()
            {
                sdk_inst_vals.insert(r, cs_list);
                if let Some(readers) = sdk_mov_readers.get(&r) {
                    sdk_mov_wl.extend(readers.iter().copied());
                }
            }
        }
    }

    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|ov| {
                    if let Some(cs_list) = sdk_inst_vals.get(&ov) {
                        let safe = match &inst.op {
                            Op::Mov { .. }
                            | Op::Phi { .. }
                            | Op::ThrowUndefinedIfHole { .. }
                            | Op::ThrowUndefinedIfHoleWithName { .. }
                            | Op::ThrowIfNotObject { .. }
                            | Op::Compare { .. }
                            | Op::UnaryOp { .. }
                            | Op::BinaryOp { .. }
                            | Op::TestProp { .. }
                            | Op::CondBranch { .. }
                            | Op::Branch { .. }
                            | Op::Switch(_)
                            | Op::PutLexVar { .. } => true,
                            Op::Return { value: Some(rv) } if *rv == ov => {
                                fd.kind == FunctionKind::Constructor
                            }
                            Op::LoadProp { object, name } if *object == ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                            }
                            Op::LoadSuper { this_value, .. } => *this_value == ov,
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
                            } if *object == ov && *value != ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                            }
                            Op::DefineMethod {
                                object,
                                name,
                                func: mval,
                                ..
                            } if *object == ov && *mval != ov => {
                                module.sym.resolve(*name) != Some("__proto__")
                            }
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind,
                            } => {
                                if matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs
                                ) {
                                    *callee != ov
                                        && (*kind == CallKind::SuperForwardAllArgs
                                            || !args.contains(&ov))
                                } else {
                                    *callee != ov && *this == Some(ov) && !args.contains(&ov)
                                }
                            }
                            _ => false,
                        };
                        if !safe {
                            for &cs in cs_list {
                                escaped_sdk_inst_classes.insert(cs);
                            }
                        }
                    }
                });
            }
        }
    }

    // Share View / SDK class families once via iterative path-halving Union-Find (`O(N + K)`).
    let mut all_cls_sites: Vec<InstId> = ctx
        .class_sites_ordered
        .iter()
        .map(|&(cs, ..)| cs)
        .chain(class_super_site.keys().copied())
        .chain(class_super_site.values().copied())
        .chain(view_class_sites.iter().copied())
        .chain(out.sdk_lifecycle_class_sites.iter().copied())
        .collect();
    all_cls_sites.sort_unstable_by_key(|id| id.raw());
    all_cls_sites.dedup();
    let mut cls_to_uf_idx: DetHashMap<InstId, u32> = DetHashMap::default();
    for (idx, &cs) in all_cls_sites.iter().enumerate() {
        if let Ok(u) = u32::try_from(idx) {
            cls_to_uf_idx.insert(cs, u);
        }
    }
    let mut uf_parent: Vec<u32> = (0..all_cls_sites.len() as u32).collect();
    let uf_find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };
    for (&sub, &sup) in class_super_site {
        if let (Some(&u), Some(&v)) = (cls_to_uf_idx.get(&sub), cls_to_uf_idx.get(&sup)) {
            let ru = uf_find(&mut uf_parent, u);
            let rv = uf_find(&mut uf_parent, v);
            if ru != rv {
                if ru < rv {
                    uf_parent[rv as usize] = ru;
                } else {
                    uf_parent[ru as usize] = rv;
                }
            }
        }
    }
    let mut root_to_fam_id: DetHashMap<u32, u32> = DetHashMap::default();
    let mut cls_family: DetHashMap<InstId, u32> = DetHashMap::default();
    let mut family_vecs: Vec<Vec<InstId>> = Vec::new();
    for (idx, &cs) in all_cls_sites.iter().enumerate() {
        let root = uf_find(&mut uf_parent, idx as u32);
        let fam_id = match root_to_fam_id.get(&root).copied() {
            Some(fid) => fid,
            None => {
                let fid = family_vecs.len() as u32;
                root_to_fam_id.insert(root, fid);
                family_vecs.push(Vec::new());
                fid
            }
        };
        cls_family.insert(cs, fam_id);
        family_vecs[fam_id as usize].push(cs);
    }
    let family_members: Vec<Rc<[InstId]>> =
        family_vecs.into_iter().map(Rc::<[InstId]>::from).collect();
    let family_has_escaped: Vec<bool> = family_members
        .iter()
        .map(|fam| {
            all_sdk_inst_escaped || fam.iter().any(|fcs| escaped_sdk_inst_classes.contains(fcs))
        })
        .collect();

    // 5. Seed confirmed `LocalStorage` instance values (`LocalStorage.GetShared()`,
    //    `new LocalStorage(...)`, unshadowed `ViewPU` `this.__localStorage_` / `this.storage`)
    //    and propagate across clean SSA, lexical, module, and SDK class instance fields
    //    (skipping `is_nullish_val` initializers such as `this.storage = undefined`).
    let mut family_written_sdk_props: HashSet<(u32, Sym)> = HashSet::new();
    let mut all_families_written_sdk_props: HashSet<Sym> = HashSet::new();
    let record_may_sdk_prop_write =
        |object: ValueId,
         prop: Sym,
         fid_sat: bool,
         fam_written: &mut HashSet<(u32, Sym)>,
         all_written: &mut HashSet<Sym>| {
            let pobj = peeled.mov(object);
            let mut recorded_any = false;
            for owners in [
                sdk_inst_vals
                    .get(&object)
                    .or_else(|| sdk_inst_vals.get(&pobj)),
                may_sdk_this_vals
                    .get(&object)
                    .or_else(|| may_sdk_this_vals.get(&pobj)),
            ]
            .into_iter()
            .flatten()
            {
                recorded_any = true;
                for &cs in owners {
                    if let Some(&fam_id) = cls_family.get(&cs) {
                        fam_written.insert((fam_id, prop));
                    }
                }
            }
            if sat_sdk_this_vals.contains(&object)
                || sat_sdk_this_vals.contains(&pobj)
                || (fid_sat && recorded_any)
            {
                all_written.insert(prop);
            }
        };
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid_sat = sup
            .saturated_sdk_inst_funcs
            .contains(&FuncId::new(fi as u32));
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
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
                    } if !peeled.is_nullish(module, *value) => {
                        record_may_sdk_prop_write(
                            *object,
                            *name,
                            fid_sat,
                            &mut family_written_sdk_props,
                            &mut all_families_written_sdk_props,
                        );
                    }
                    Op::DefineMethod { object, name, .. } => {
                        record_may_sdk_prop_write(
                            *object,
                            *name,
                            fid_sat,
                            &mut family_written_sdk_props,
                            &mut all_families_written_sdk_props,
                        );
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } if !peeled.is_nullish(module, *value) => {
                        if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                            record_may_sdk_prop_write(
                                *object,
                                ksym,
                                fid_sat,
                                &mut family_written_sdk_props,
                                &mut all_families_written_sdk_props,
                            );
                        }
                    }
                    Op::DefineGetterSetterByValue {
                        obj: object, key, ..
                    } => {
                        if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                            record_may_sdk_prop_write(
                                *object,
                                ksym,
                                fid_sat,
                                &mut family_written_sdk_props,
                                &mut all_families_written_sdk_props,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut confirmed_ls_vals: HashSet<ValueId> = HashSet::new();
    let mut ls_base_seeds: HashSet<ValueId> = HashSet::new();
    let mut cand_sdk_prop_loads: Vec<(InstId, ValueId, Sym, Vec<InstId>)> = Vec::new();
    let mut sdk_prop_stores: Vec<(Vec<InstId>, Sym, ValueId, bool)> = Vec::new();
    let family_idx = ViewFamilyMemberIndex::build(
        class_super_site,
        &class_sub_sites,
        ctx.escaped_cls,
        ctx.escaped_proto,
        own_non_bridge_inst_members,
        ctx.may_own_non_bridge_inst_members,
        ctx.global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        ctx.global_opaque_inst_members,
        bridges_by_class_prop,
        accessor_lookup,
    );

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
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
                    } if !peeled.is_nullish(module, *value) => {
                        let pobj = peeled.mov(*object);
                        if let Some(owners) = sdk_inst_vals
                            .get(object)
                            .or_else(|| sdk_inst_vals.get(&pobj))
                        {
                            sdk_prop_stores.push((owners.clone(), *name, *value, false));
                        } else if let Some(owners) = may_sdk_this_vals
                            .get(object)
                            .or_else(|| may_sdk_this_vals.get(&pobj))
                        {
                            sdk_prop_stores.push((owners.clone(), *name, *value, true));
                        }
                    }
                    Op::DefineMethod {
                        object,
                        name,
                        func: mval,
                        ..
                    } => {
                        let pobj = peeled.mov(*object);
                        if let Some(owners) = sdk_inst_vals
                            .get(object)
                            .or_else(|| sdk_inst_vals.get(&pobj))
                            .or_else(|| may_sdk_this_vals.get(object))
                            .or_else(|| may_sdk_this_vals.get(&pobj))
                        {
                            sdk_prop_stores.push((owners.clone(), *name, *mval, true));
                        }
                    }
                    Op::LoadProp { object, name } if !local_storage_shadowed => {
                        let recv = peeled.mov(*object);
                        let is_builtin_view_ls = matches!(
                            module.sym.resolve(*name),
                            Some("__localStorage_" | "storage")
                        ) && !all_families_written_sdk_props
                            .contains(name)
                            && view_this_vals
                                .get(object)
                                .or_else(|| view_this_vals.get(&recv))
                                .is_some_and(|owners| {
                                    !owners.is_empty()
                                        && owners.iter().all(|&cs| {
                                            cls_family.get(&cs).is_some_and(|&fam_id| {
                                                !family_has_escaped[fam_id as usize]
                                                    && !family_written_sdk_props
                                                        .contains(&(fam_id, *name))
                                                    && !family_idx.family_defines_member(cs, *name)
                                            })
                                        })
                                });
                        if is_builtin_view_ls {
                            out.view_local_storage_loads.insert(iid);
                            if let Some(r) = inst.result {
                                ls_base_seeds.insert(r);
                                confirmed_ls_vals.insert(r);
                            }
                        } else if let Some(r) = inst.result
                            && let Some(owners) = sdk_this_vals
                                .get(object)
                                .or_else(|| sdk_this_vals.get(&recv))
                            && !owners.is_empty()
                        {
                            cand_sdk_prop_loads.push((iid, r, *name, owners.clone()));
                        }
                    }
                    Op::Call {
                        callee,
                        args,
                        kind: CallKind::New,
                        ..
                    } if !local_storage_shadowed
                        && resolve_storage_global(fid, *callee) == Some("LocalStorage") =>
                    {
                        out.storage_api_calls.insert(
                            iid,
                            ChannelApiCall::NewHandle {
                                domain: ctx.channels.local_storage,
                                init_obj: args.first().copied(),
                            },
                        );
                        if args.first().is_some_and(|&v| {
                            !peeled.is_nullish(module, v)
                                && !is_definitely_pure_primitive_val(module, peeled.mov(v))
                        }) {
                            super::sdk::record_writer(out, ctx.channels.local_storage, fid, None);
                        }
                        if let Some(r) = inst.result {
                            ls_base_seeds.insert(r);
                            confirmed_ls_vals.insert(r);
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        kind: CallKind::Direct | CallKind::Dynamic,
                        ..
                    } if !local_storage_shadowed => {
                        let pcal = peeled.mov(*callee);
                        if let Some(ValueDef::Inst(liid)) = module.value(pcal).map(|v| v.def)
                            && let Some(Op::LoadProp { object, name }) =
                                module.inst(liid).map(|i| &i.op)
                            && matches!(module.sym.resolve(*name), Some("GetShared" | "getShared"))
                            && this.is_none_or(|t| peeled.mov(t) == peeled.mov(*object))
                            && resolve_storage_global(fid, *object) == Some("LocalStorage")
                        {
                            out.storage_api_calls.insert(
                                iid,
                                ChannelApiCall::SharedHandle {
                                    domain: ctx.channels.local_storage,
                                },
                            );
                            if let Some(r) = inst.result {
                                ls_base_seeds.insert(r);
                                confirmed_ls_vals.insert(r);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if !confirmed_ls_vals.is_empty() {
        // Exact sparse worklist solver over the finite monotone `(may_ls, may_non_ls)` lattice
        // with unified `O(|Module|)` complete-writer-poisoned `(ClassId, kind_tag, slot)`
        // record-slot summaries (`#166`).
        let mut may_ls_vals: HashSet<ValueId> = ls_base_seeds.clone();
        let mut may_non_ls_vals: HashSet<ValueId> = HashSet::new();
        let mut derived_vals: HashSet<ValueId> = HashSet::new();
        let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut stored_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_rec_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut has_non_null_mod_store: HashSet<ModuleSlotRef> = HashSet::new();
        let mut has_sdk_fam_prop_store: HashSet<(u32, Sym)> = HashSet::new();

        // Pass A: Complete the full store pre-index over ALL functions/carriers BEFORE
        // computing unstored-read `may_non_ls` seeds so child-before-parent `FuncId` order
        // never spuriously seeds `may_non_ls = true`.
        for &(class_id, iid) in carrier_insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    if !peeled.is_nullish(module, *value) {
                        let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                        stored_rec_slots.insert(slot_key);
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            unknown_put_rec_slots.insert(slot_key);
                        } else {
                            for &eid in eids {
                                stored_lex_slots.insert((eid, *slot));
                            }
                        }
                    }
                }
                Op::StoreModuleVar { index, value }
                    if links.has_multi_record_esm() && !peeled.is_nullish(module, *value) =>
                {
                    has_non_null_mod_store.insert(ModuleSlotRef {
                        class_id,
                        slot: *index,
                    });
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
        let mut mod_readers: DetHashMap<ModuleSlotRef, Vec<u32>> = DetHashMap::default();
        let mut sdk_fam_prop_readers: DetHashMap<(u32, Sym), Vec<u32>> = DetHashMap::default();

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

        let n_carriers = carrier_insts.len();
        let n_prop_stores = sdk_prop_stores.len();
        let n_prop_loads = cand_sdk_prop_loads.len();

        for (idx_u, &(class_id, iid)) in carrier_insts.iter().enumerate() {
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
                        if !ls_base_seeds.contains(&r) {
                            derived_vals.insert(r);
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
                        if !ls_base_seeds.contains(&r) {
                            if entries.is_empty() {
                                may_non_ls_vals.insert(r);
                            } else {
                                derived_vals.insert(r);
                            }
                        }
                    }
                }
                Op::PutLexVar { value, kind, .. } if *kind != LexEnvKind::Patch => {
                    add_val_reader(*value, ci);
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(r) = inst.result {
                        let eids = lex_env.env_ids_at(iid);
                        let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                        if eids.is_empty() {
                            push_reader(empty_eids_get_readers.entry(slot_key).or_default(), ci);
                            if !ls_base_seeds.contains(&r) {
                                may_non_ls_vals.insert(r);
                            }
                        } else {
                            for &eid in eids {
                                push_reader(lex_readers.entry((eid, *slot)).or_default(), ci);
                            }
                            push_reader(known_eids_get_readers.entry(slot_key).or_default(), ci);
                        }
                        if !ls_base_seeds.contains(&r) {
                            derived_vals.insert(r);
                        }
                    }
                }
                Op::StoreModuleVar { value, .. } if links.has_multi_record_esm() => {
                    add_val_reader(*value, ci);
                }
                Op::LoadModuleVar { index, kind } if links.has_multi_record_esm() => {
                    if let Some(r) = inst.result {
                        let eligible = if kind.is_local() {
                            push_reader(
                                mod_readers
                                    .entry(ModuleSlotRef {
                                        class_id,
                                        slot: *index,
                                    })
                                    .or_default(),
                                ci,
                            );
                            true
                        } else if let Some(t) = links.external_load(class_id, *index)
                            && !t.unresolved_external
                            && t.namespace_classes.is_empty()
                            && !t.slots.is_empty()
                        {
                            for &sr in &t.slots {
                                push_reader(mod_readers.entry(sr).or_default(), ci);
                            }
                            true
                        } else {
                            false
                        };
                        if !ls_base_seeds.contains(&r) {
                            if eligible {
                                derived_vals.insert(r);
                            } else {
                                may_non_ls_vals.insert(r);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        for (si, &(ref owners, prop, val, _force_bad)) in sdk_prop_stores.iter().enumerate() {
            if let Ok(ci) = u32::try_from(n_carriers + si) {
                add_val_reader(val, ci);
                for &cs in owners {
                    if let Some(&fam_id) = cls_family.get(&cs) {
                        has_sdk_fam_prop_store.insert((fam_id, prop));
                    }
                }
            }
        }

        let mut prop_load_family_ids: Vec<(bool, Vec<u32>)> = Vec::with_capacity(n_prop_loads);
        for (li, &(_load_iid, r, prop, ref owners)) in cand_sdk_prop_loads.iter().enumerate() {
            let Ok(ci) = u32::try_from(n_carriers + n_prop_stores + li) else {
                prop_load_family_ids.push((false, Vec::new()));
                continue;
            };
            let mut static_ok = !owners.is_empty();
            let mut fam_ids: Vec<u32> = Vec::with_capacity(owners.len());
            for &cs in owners {
                let Some(&fam_id) = cls_family.get(&cs) else {
                    static_ok = false;
                    break;
                };
                if family_has_escaped[fam_id as usize] || family_idx.family_defines_member(cs, prop)
                {
                    static_ok = false;
                    break;
                }
                if !fam_ids.contains(&fam_id) {
                    debug_assert!(!family_members[fam_id as usize].is_empty());
                    push_reader(sdk_fam_prop_readers.entry((fam_id, prop)).or_default(), ci);
                    fam_ids.push(fam_id);
                }
            }
            if !ls_base_seeds.contains(&r) {
                if static_ok {
                    derived_vals.insert(r);
                } else {
                    may_non_ls_vals.insert(r);
                }
            }
            prop_load_family_ids.push((static_ok, fam_ids));
        }

        let val_is_may_ls = |may_ls: &HashSet<ValueId>, v: ValueId| -> bool {
            let pv = peeled.get(v);
            may_ls.contains(&v) || may_ls.contains(&pv)
        };
        let val_is_may_non_ls = |may_non_ls: &HashSet<ValueId>, v: ValueId| -> bool {
            let pv = peeled.get(v);
            if ls_base_seeds.contains(&v)
                || ls_base_seeds.contains(&pv)
                || peeled.is_nullish(module, v)
                || peeled.is_nullish(module, pv)
            {
                return false;
            }
            if may_non_ls.contains(&v) || may_non_ls.contains(&pv) {
                return true;
            }
            !derived_vals.contains(&v) && !derived_vals.contains(&pv)
        };

        let mut ls_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut non_ls_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut rec_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut rec_non_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut unknown_put_non_ls_slots: HashSet<(ClassId, u8, u16)> = HashSet::new();
        let mut ls_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
        let mut non_ls_mod_slots: HashSet<ModuleSlotRef> = HashSet::new();
        let mut ls_sdk_fam_prop: HashSet<(u32, Sym)> = HashSet::new();
        let mut non_ls_sdk_fam_prop: HashSet<(u32, Sym)> = HashSet::new();

        let total_nodes = n_carriers + n_prop_stores + n_prop_loads;
        let mut worklist = Worklist::<u32>::with_domain(total_nodes);
        for idx_u in 0..total_nodes {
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
                let mut ungrounded: Vec<ValueId> = derived_vals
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
                let idx_u = ci as usize;
                if idx_u < n_carriers {
                    let Some(&(class_id, iid)) = carrier_insts.get(idx_u) else {
                        continue;
                    };
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result
                                && !ls_base_seeds.contains(&r)
                            {
                                let mut val_changed = false;
                                if val_is_may_ls(&may_ls_vals, *src) {
                                    val_changed |= may_ls_vals.insert(r);
                                }
                                if val_is_may_non_ls(&may_non_ls_vals, *src) {
                                    val_changed |= may_non_ls_vals.insert(r);
                                }
                                if val_changed {
                                    wake_val(r, &val_readers, &mut worklist);
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result
                                && !ls_base_seeds.contains(&r)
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
                            if is_ls || is_non_ls {
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                                let mut rec_changed = false;
                                if is_ls {
                                    rec_changed |= rec_ls_slots.insert(slot_key);
                                }
                                if is_non_ls {
                                    rec_changed |= rec_non_ls_slots.insert(slot_key);
                                }
                                if rec_changed
                                    && let Some(readers) = empty_eids_get_readers.get(&slot_key)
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
                                        if slot_changed && let Some(readers) = lex_readers.get(&key)
                                        {
                                            worklist.extend(readers.iter().copied());
                                        }
                                    }
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result
                                && !ls_base_seeds.contains(&r)
                            {
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (class_id, lex_kind_tag(*kind), *slot);
                                let mut val_changed = false;
                                if eids.is_empty() {
                                    if rec_ls_slots.contains(&slot_key) {
                                        val_changed |= may_ls_vals.insert(r);
                                    }
                                    val_changed |= may_non_ls_vals.insert(r);
                                } else {
                                    let unk_stored = unknown_put_rec_slots.contains(&slot_key);
                                    let unk_ls = unknown_put_ls_slots.contains(&slot_key);
                                    let unk_non_ls = unknown_put_non_ls_slots.contains(&slot_key);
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
                                }
                                if val_changed {
                                    wake_val(r, &val_readers, &mut worklist);
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } if links.has_multi_record_esm() => {
                            if peeled.is_nullish(module, *value) {
                                continue;
                            }
                            let sr = ModuleSlotRef {
                                class_id,
                                slot: *index,
                            };
                            let mut slot_changed = false;
                            if val_is_may_ls(&may_ls_vals, *value) {
                                slot_changed |= ls_mod_slots.insert(sr);
                            }
                            if val_is_may_non_ls(&may_non_ls_vals, *value) {
                                slot_changed |= non_ls_mod_slots.insert(sr);
                            }
                            if slot_changed && let Some(readers) = mod_readers.get(&sr) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                        Op::LoadModuleVar { index, kind } if links.has_multi_record_esm() => {
                            if let Some(r) = inst.result
                                && !ls_base_seeds.contains(&r)
                            {
                                let mut val_changed = false;
                                if kind.is_local() {
                                    let sr = ModuleSlotRef {
                                        class_id,
                                        slot: *index,
                                    };
                                    if ls_mod_slots.contains(&sr) {
                                        val_changed |= may_ls_vals.insert(r);
                                    }
                                    if non_ls_mod_slots.contains(&sr)
                                        || !has_non_null_mod_store.contains(&sr)
                                    {
                                        val_changed |= may_non_ls_vals.insert(r);
                                    }
                                } else if let Some(t) = links.external_load(class_id, *index)
                                    && !t.unresolved_external
                                    && t.namespace_classes.is_empty()
                                    && !t.slots.is_empty()
                                {
                                    if t.slots.iter().all(|sr| ls_mod_slots.contains(sr)) {
                                        val_changed |= may_ls_vals.insert(r);
                                    }
                                    if t.slots.iter().any(|sr| {
                                        non_ls_mod_slots.contains(sr)
                                            || !has_non_null_mod_store.contains(sr)
                                    }) {
                                        val_changed |= may_non_ls_vals.insert(r);
                                    }
                                }
                                if val_changed {
                                    wake_val(r, &val_readers, &mut worklist);
                                }
                            }
                        }
                        _ => {}
                    }
                } else if idx_u < n_carriers + n_prop_stores {
                    let si = idx_u - n_carriers;
                    let Some(&(ref owners, prop, val, force_bad)) = sdk_prop_stores.get(si) else {
                        continue;
                    };
                    let is_ls = !force_bad && val_is_may_ls(&may_ls_vals, val);
                    let is_non_ls = force_bad || val_is_may_non_ls(&may_non_ls_vals, val);
                    if is_ls || is_non_ls {
                        for &cs in owners {
                            let Some(&fam_id) = cls_family.get(&cs) else {
                                continue;
                            };
                            let key = (fam_id, prop);
                            let mut p_changed = false;
                            if is_ls {
                                p_changed |= ls_sdk_fam_prop.insert(key);
                            }
                            if is_non_ls {
                                p_changed |= non_ls_sdk_fam_prop.insert(key);
                            }
                            if p_changed && let Some(readers) = sdk_fam_prop_readers.get(&key) {
                                worklist.extend(readers.iter().copied());
                            }
                        }
                    }
                } else {
                    let li = idx_u - n_carriers - n_prop_stores;
                    let Some(&(_load_iid, r, prop, _)) = cand_sdk_prop_loads.get(li) else {
                        continue;
                    };
                    if ls_base_seeds.contains(&r) {
                        continue;
                    }
                    let Some(&(static_ok, ref fam_ids)) = prop_load_family_ids.get(li) else {
                        continue;
                    };
                    if !static_ok {
                        continue;
                    }
                    let mut val_changed = false;
                    if fam_ids
                        .iter()
                        .all(|&fam_id| ls_sdk_fam_prop.contains(&(fam_id, prop)))
                    {
                        val_changed |= may_ls_vals.insert(r);
                    }
                    if fam_ids.iter().any(|&fam_id| {
                        non_ls_sdk_fam_prop.contains(&(fam_id, prop))
                            || !has_sdk_fam_prop_store.contains(&(fam_id, prop))
                    }) {
                        val_changed |= may_non_ls_vals.insert(r);
                    }
                    if val_changed {
                        wake_val(r, &val_readers, &mut worklist);
                    }
                }
            }
        }

        confirmed_ls_vals = may_ls_vals
            .into_iter()
            .filter(|v| !may_non_ls_vals.contains(v))
            .collect();
    }

    PropagatedStorageHandles {
        app_storage_shadowed,
        local_storage_shadowed,
        confirmed_ls_vals,
        view_this_vals,
        family_idx,
    }
}
