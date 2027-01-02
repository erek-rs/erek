//! `AppStorage` / `LocalStorage` monkey-patch detection, `ViewPU` / `UIAbility`
//! `this` carrier tracking, and confirmed `LocalStorage` handle propagation.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use erek_analysis::callgraph::reactive::{ChannelApiCall, peel_callable_func};
use erek_analysis::dataflow::{
    May, MayDomain, OpenFlags, SlotFlowBuilder, SlotKey, const_string_sym,
    is_definitely_pure_primitive_val,
};
use erek_ir::collections::{DetHashMap, DetHashSet, Worklist};
use erek_ir::{
    CallKind, EnvBase, FuncId, FunctionKind, InstId, LexEnvKind, Op, Sym, ValueDef, ValueId,
};

use super::sdk::{SdkStorageCtx, SdkSuperResult};
use super::view_methods::{
    ViewThisCarriers, compute_view_this_vals, compute_view_this_vals_with_may,
    resolve_clean_sdk_ident_peeled,
};

pub(super) struct PropagatedStorageHandles {
    pub(super) app_storage_shadowed: bool,
    pub(super) local_storage_shadowed: bool,
    pub(super) confirmed_ls_vals: HashSet<ValueId>,
    pub(super) view_this_vals: HashMap<ValueId, Vec<InstId>>,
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
    let hier = &ctx.v2_scan.view_hierarchy;
    let pv = peeled.get(v);
    if let Some(s) = hier
        .sdk_ident_carriers
        .get(&v)
        .or_else(|| hier.sdk_ident_carriers.get(&pv))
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
        &hier.explicit_global_written_syms,
        &hier.explicit_global_written_syms,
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
    let module = ctx.module;
    let links = ctx.links;
    let lex_env = ctx.lex_env;
    let hier = &ctx.v2_scan.view_hierarchy;
    let view_class_sites = &hier.view_class_sites;
    let view_related_funcs = ctx.view_related_funcs;
    let view_inst_func_owners = ctx.view_inst_func_owners;
    let saturated_view_inst_funcs = ctx.saturated_view_inst_funcs;
    let class_super_site = &hier.class_super_site;
    let val_cls = &ctx.v2_scan.val_cls;
    let saturated_val_cls = &ctx.v2_scan.saturated_val_cls;
    let may_unknown_cls = &ctx.v2_scan.may_unknown_cls;
    let family_idx = ctx.member_idx;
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
    let view_this_vals = if !view_class_sites.is_empty() && !view_related_funcs.is_empty() {
        compute_view_this_vals(
            peeled,
            module,
            links,
            lex_env,
            view_related_funcs,
            view_inst_func_owners,
            saturated_view_inst_funcs,
            &hier.non_view_owned_funcs,
            &hier.non_self_return_class_sites,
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
            &hier.non_self_return_class_sites,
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
            &hier.non_self_return_class_sites,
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
    let mut all_cls_sites: Vec<InstId> = hier
        .class_sites_ordered
        .iter()
        .map(|s| s.cls_site)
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
        let roots = peeled.guard_roots();
        let mut builder: SlotFlowBuilder<May<u8>> = SlotFlowBuilder::new();
        let mut sorted_seeds: Vec<ValueId> = ls_base_seeds.iter().copied().collect();
        sorted_seeds.sort_unstable_by_key(|v| v.raw());
        for v in sorted_seeds {
            builder.seed_base_value(v, May::singleton(1u8));
        }

        let multi_esm = links.has_multi_record_esm();
        for (fi, fd) in module.functions.iter().enumerate() {
            if fd.blocks.is_empty() {
                continue;
            }
            let fid = FuncId::new(fi as u32);
            let class_id = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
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
                                class_id,
                                *kind,
                                *slot,
                                *value,
                                lex_env.env_ids_at(iid),
                            );
                        }
                        Op::GetLexVar {
                            env, slot, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result {
                                let eids = lex_env.env_ids_at(iid);
                                builder.add_lex_get_eids(
                                    class_id,
                                    *kind,
                                    *slot,
                                    matches!(env, EnvBase::Value(_)),
                                    r,
                                    eids,
                                );
                                if eids.is_empty() && !ls_base_seeds.contains(&r) {
                                    builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } if multi_esm => {
                            builder.add_module_store(module, roots, class_id, *index, *value);
                        }
                        Op::LoadModuleVar { index, kind } if multi_esm => {
                            if let Some(r) = inst.result {
                                builder.add_module_load(
                                    links,
                                    class_id,
                                    *index,
                                    kind.is_local(),
                                    r,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut fam_prop_intern: DetHashMap<(u32, Sym), u32> = DetHashMap::default();
        let mut next_fam_prop_id: u32 = 0;
        let mut intern_fam_prop = |fam_id: u32, prop: Sym| -> Option<u32> {
            if let Some(&id) = fam_prop_intern.get(&(fam_id, prop)) {
                return Some(id);
            }
            let id = next_fam_prop_id;
            next_fam_prop_id = next_fam_prop_id.checked_add(1)?;
            fam_prop_intern.insert((fam_id, prop), id);
            Some(id)
        };

        let mut stored_fam_props: DetHashSet<u32> = DetHashSet::default();
        for &(ref owners, prop, val, force_bad) in &sdk_prop_stores {
            for &cs in owners {
                let Some(&fam_id) = cls_family.get(&cs) else {
                    continue;
                };
                let Some(cid) = intern_fam_prop(fam_id, prop) else {
                    continue;
                };
                let slot = SlotKey::Custom(cid);
                stored_fam_props.insert(cid);
                if force_bad {
                    builder.seed(slot, May::open(OpenFlags::ESCAPED));
                } else {
                    builder.mark_derived_slot(slot);
                    builder.add_value_flow(val, slot);
                }
            }
        }

        for &(_load_iid, r, prop, ref owners) in &cand_sdk_prop_loads {
            if ls_base_seeds.contains(&r) {
                continue;
            }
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
                    fam_ids.push(fam_id);
                }
            }
            builder.mark_derived_value(r);
            if !static_ok {
                builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                continue;
            }
            for fam_id in fam_ids {
                if let Some(cid) = intern_fam_prop(fam_id, prop) {
                    builder.add_edge(SlotKey::Custom(cid), SlotKey::Value(r));
                    if !stored_fam_props.contains(&cid) {
                        builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                    }
                } else {
                    builder.seed(SlotKey::Value(r), May::open(OpenFlags::ESCAPED));
                }
            }
        }

        let domain: MayDomain<u8> = MayDomain::closed_world(1)
            .with_unstored_flags(OpenFlags::NULLISH)
            .with_external_flags(OpenFlags::ESCAPED)
            .with_ungrounded_flags(OpenFlags::ESCAPED);
        let flow = builder.solve(module, roots, &domain);
        confirmed_ls_vals = flow
            .iter_values()
            .filter_map(|(v, fact)| {
                (fact.known.singleton() == Some(&1u8)
                    && !fact.has_escaped()
                    && !fact.has_external()
                    && !fact.has_overflow())
                .then_some(v)
            })
            .collect();
    }

    PropagatedStorageHandles {
        app_storage_shadowed,
        local_storage_shadowed,
        confirmed_ls_vals,
        view_this_vals,
    }
}
