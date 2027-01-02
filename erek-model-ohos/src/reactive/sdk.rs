//! OpenHarmony lifecycle SDK base classes (`UIAbility`, `*ExtensionAbility`,
//! `AbilityStage`) identifier carriers and `super.<method>(...)` indexing.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    CandChannelHandleCall, ChannelApiCall, ChannelDomain, peel_callable_func,
};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::dataflow::const_strings::{
    AccessorKey, AccessorPair, ConstStringAnalysis, Placement,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::{DetHashMap, Worklist};
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy};
use erek_ir::{CallKind, FuncId, FunctionKind, InstId, Module, Op, SuperKey, Sym, ValueId};

use super::OhosChannelDomains;
use super::accessors::{EscapedProtoMutations, PeeledVals};
use super::hierarchy::OhosMemberHierarchyIndex;

type AccessorLookup = HashMap<AccessorKey, AccessorPair>;

pub(super) struct SdkStorageCtx<'a> {
    pub(super) peeled: &'a PeeledVals,
    pub(super) module: &'a Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) lex_env: &'a StaticLexEnvIndex,
    pub(super) channels: OhosChannelDomains,
    pub(super) v2_scan: &'a super::arkui_v2::ArkUiV2Scan,
    pub(super) member_idx: &'a OhosMemberHierarchyIndex,
    pub(super) escaped_proto: &'a EscapedProtoMutations,
    pub(super) opaque_inst_member_classes: &'a HashSet<InstId>,
    pub(super) global_opaque_inst_members: bool,
    pub(super) view_related_funcs: &'a HashSet<FuncId>,
    pub(super) view_inst_func_owners: &'a HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_view_inst_funcs: &'a HashSet<FuncId>,
    pub(super) accessor_lookup: &'a AccessorLookup,
}

/// calls, and `AppStorage` / `LocalStorage` operations.
#[derive(Default)]
pub(super) struct IndexedSdkAndStorage {
    pub(super) sdk_lifecycle_class_sites: HashSet<InstId>,
    pub(super) sdk_super_method_loads: HashSet<InstId>,
    pub(super) sdk_super_method_calls: HashMap<InstId, bool>,
    pub(super) storage_api_calls: BTreeMap<InstId, ChannelApiCall>,
    pub(super) cand_local_storage_calls: BTreeMap<InstId, CandChannelHandleCall>,
    pub(super) cand_local_storage_loads: HashMap<InstId, ValueId>,
    pub(super) local_storage_method_syms: HashSet<Sym>,
    pub(super) view_local_storage_loads: HashSet<InstId>,
    pub(super) all_storage_writer_funcs: [Vec<FuncId>; ChannelDomain::COUNT],
    pub(super) dyn_storage_writer_funcs: [Vec<FuncId>; ChannelDomain::COUNT],
    pub(super) storage_writer_funcs_by_key: [HashMap<Sym, Vec<FuncId>>; ChannelDomain::COUNT],
    pub(super) has_any_dyn_storage_read: [bool; ChannelDomain::COUNT],
    pub(super) storage_write_site_count: [usize; ChannelDomain::COUNT],
    pub(super) dyn_storage_write_site_count: [usize; ChannelDomain::COUNT],
    pub(super) const_strings: ConstStringAnalysis,
}

pub(super) fn is_local_storage_method_name(name: &str) -> bool {
    matches!(
        name,
        "setOrCreate"
            | "SetOrCreate"
            | "set"
            | "Set"
            | "get"
            | "Get"
            | "prop"
            | "Prop"
            | "link"
            | "Link"
            | "setAndProp"
            | "SetAndProp"
            | "setAndLink"
            | "SetAndLink"
            | "has"
            | "Has"
            | "delete"
            | "Delete"
            | "clear"
            | "Clear"
            | "keys"
            | "Keys"
            | "size"
            | "Size"
            | "aboutToBeDeleted"
    )
}

pub(super) fn is_object_proto_meta_sym(module: &Module, sym: Sym) -> bool {
    matches!(
        module.sym.resolve(sym),
        Some(
            "constructor"
                | "__proto__"
                | "prototype"
                | "__defineGetter__"
                | "__defineSetter__"
                | "__lookupGetter__"
                | "__lookupSetter__"
        )
    )
}

pub(super) struct SdkSuperResult {
    pub(super) out: IndexedSdkAndStorage,
    pub(super) app_storage_explicitly_shadowed: bool,
    pub(super) local_storage_explicitly_shadowed: bool,
    pub(super) open_proto_classes: HashSet<InstId>,
    pub(super) global_open_proto: bool,
    pub(super) sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) non_sdk_func_owners: HashSet<FuncId>,
    pub(super) may_sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) saturated_sdk_inst_funcs: HashSet<FuncId>,
}

pub(super) fn record_writer(
    out: &mut IndexedSdkAndStorage,
    ch: ChannelDomain,
    f: FuncId,
    key: Option<Sym>,
) {
    let ci = ch.idx();
    out.storage_write_site_count[ci] += 1;
    if key.is_none() {
        out.dyn_storage_write_site_count[ci] += 1;
    }
    if !out.all_storage_writer_funcs[ci].contains(&f) {
        out.all_storage_writer_funcs[ci].push(f);
    }
    match key {
        Some(ksym) => {
            let list = out.storage_writer_funcs_by_key[ci].entry(ksym).or_default();
            if !list.contains(&f) {
                list.push(f);
            }
        }
        None => {
            if !out.dyn_storage_writer_funcs[ci].contains(&f) {
                out.dyn_storage_writer_funcs[ci].push(f);
            }
        }
    }
}

pub(super) fn init_and_index_sdk_super(ctx: &SdkStorageCtx<'_>) -> SdkSuperResult {
    let peeled = ctx.peeled;
    let module = ctx.module;
    let hier = &ctx.v2_scan.view_hierarchy;
    let explicit_global_written_syms = &hier.explicit_global_written_syms;
    let class_sites_ordered = &hier.class_sites_ordered;
    let view_class_sites = &hier.view_class_sites;
    let proto_to_cls = &ctx.v2_scan.proto_to_cls;
    let proto_may_cls = &hier.proto_may_cls;
    let val_cls = &ctx.v2_scan.val_cls;
    let saturated_val_cls = &ctx.v2_scan.saturated_val_cls;
    let may_unknown_cls = &ctx.v2_scan.may_unknown_cls;
    let accessor_lookup = ctx.accessor_lookup;
    let mut out = IndexedSdkAndStorage {
        sdk_lifecycle_class_sites: hier.sdk_lifecycle_class_sites.clone(),
        ..IndexedSdkAndStorage::default()
    };

    let mut app_storage_explicitly_shadowed = false;
    let mut local_storage_explicitly_shadowed = false;
    for si in 0..module.sym.len() {
        let sym = Sym::new(si as u32);
        if let Some(s) = module.sym.resolve(sym) {
            if is_local_storage_method_name(s) {
                out.local_storage_method_syms.insert(sym);
            }
            if s == "AppStorage" && explicit_global_written_syms.contains(&sym) {
                app_storage_explicitly_shadowed = true;
            }
            if s == "LocalStorage" && explicit_global_written_syms.contains(&sym) {
                local_storage_explicitly_shadowed = true;
            }
        }
    }

    let _ = (val_cls, saturated_val_cls, may_unknown_cls);
    let mut open_proto_classes: HashSet<InstId> = ctx.opaque_inst_member_classes.clone();
    let mut global_open_proto = ctx.global_opaque_inst_members;
    if ctx.escaped_proto.opaque {
        if hier.escaped_cls.all_escaped {
            global_open_proto = true;
        } else {
            open_proto_classes.extend(hier.escaped_cls.sites.iter().copied());
        }
    }

    // Index `super.<m>(...)` inside methods/constructors/arrows of classes whose
    // static inheritance chain ends at an SDK base class (`ViewPU` / `UIAbility` / …)
    // and defines no intermediate user `<m>`.
    const MAX_SDK_FUNC_OWNERS: usize = 32;
    let mut sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut non_sdk_func_owners: HashSet<FuncId> = HashSet::new();
    let mut may_sdk_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut saturated_sdk_inst_funcs: HashSet<FuncId> = HashSet::new();
    let is_sdk_cls = |cs: InstId, sdk_life: &HashSet<InstId>| -> bool {
        view_class_sites.contains(&cs) || sdk_life.contains(&cs)
    };
    let push_owner = |map: &mut HashMap<FuncId, Vec<InstId>>,
                      non_sdk: &mut HashSet<FuncId>,
                      f: FuncId,
                      cs: InstId| {
        if non_sdk.contains(&f) {
            return;
        }
        let list = map.entry(f).or_default();
        if list.contains(&cs) {
            return;
        }
        if list.len() < MAX_SDK_FUNC_OWNERS {
            list.push(cs);
        } else {
            non_sdk.insert(f);
        }
    };
    let push_may_sdk_owner = |may_map: &mut HashMap<FuncId, Vec<InstId>>,
                              sat_set: &mut HashSet<FuncId>,
                              f: FuncId,
                              cs: InstId| {
        let list = may_map.entry(f).or_default();
        if list.contains(&cs) {
            return;
        }
        if list.len() < MAX_SDK_FUNC_OWNERS {
            list.push(cs);
        } else {
            sat_set.insert(f);
        }
    };

    for site in class_sites_ordered {
        let cls_site = site.cls_site;
        let ctor = site.ctor;
        let is_sdk_sub = is_sdk_cls(cls_site, &out.sdk_lifecycle_class_sites);
        if is_sdk_sub {
            push_owner(
                &mut sdk_inst_func_owners,
                &mut non_sdk_func_owners,
                ctor,
                cls_site,
            );
            push_may_sdk_owner(
                &mut may_sdk_inst_func_owners,
                &mut saturated_sdk_inst_funcs,
                ctor,
                cls_site,
            );
        } else {
            non_sdk_func_owners.insert(ctor);
        }
        if let Some(inst) = module.inst(cls_site) {
            inst.op.for_each_class_method(module, |m| {
                if !m.is_static && is_sdk_sub {
                    push_may_sdk_owner(
                        &mut may_sdk_inst_func_owners,
                        &mut saturated_sdk_inst_funcs,
                        m.func,
                        cls_site,
                    );
                }
                if m.key_sym.is_some() {
                    if !m.is_static && is_sdk_sub {
                        push_owner(
                            &mut sdk_inst_func_owners,
                            &mut non_sdk_func_owners,
                            m.func,
                            cls_site,
                        );
                    } else {
                        non_sdk_func_owners.insert(m.func);
                    }
                }
            });
        }
    }
    let mut sorted_sdk_accessors: Vec<(InstId, Sym, Option<FuncId>, Option<FuncId>)> =
        accessor_lookup
            .iter()
            .filter(|(ak, _)| {
                ak.placement == Placement::Instance
                    && is_sdk_cls(ak.class_site, &out.sdk_lifecycle_class_sites)
            })
            .map(|(ak, pair)| (ak.class_site, ak.prop, pair.getter, pair.setter))
            .collect();
    sorted_sdk_accessors.sort_unstable_by_key(|&(cs, prop, _, _)| (cs.raw(), prop.raw()));
    for (cs, _prop, getter, setter) in sorted_sdk_accessors {
        for fn_id in [getter, setter].into_iter().flatten() {
            push_may_sdk_owner(
                &mut may_sdk_inst_func_owners,
                &mut saturated_sdk_inst_funcs,
                fn_id,
                cs,
            );
        }
    }
    let mut escaped_proto_sdk_funcs: BTreeSet<FuncId> = BTreeSet::new();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Op::DefineMethod {
                    object, func: mval, ..
                }
                | Op::StoreProp {
                    object,
                    value: mval,
                    ..
                }
                | Op::StoreOwnPropName {
                    object,
                    value: mval,
                    ..
                } = &inst.op
                    && let Some(mfid) = peel_closure_func_with_policy(
                        module,
                        peeled.get(*mval),
                        CarrierPolicy::METHOD_OR_CLOSURE,
                    )
                {
                    let pobj = peeled.get(*object);
                    if let Some(&cls_site) =
                        proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                    {
                        if is_sdk_cls(cls_site, &out.sdk_lifecycle_class_sites) {
                            push_owner(
                                &mut sdk_inst_func_owners,
                                &mut non_sdk_func_owners,
                                mfid,
                                cls_site,
                            );
                            push_may_sdk_owner(
                                &mut may_sdk_inst_func_owners,
                                &mut saturated_sdk_inst_funcs,
                                mfid,
                                cls_site,
                            );
                        } else {
                            non_sdk_func_owners.insert(mfid);
                        }
                    } else {
                        non_sdk_func_owners.insert(mfid);
                        if let Some(pf) = proto_may_cls
                            .get(object)
                            .or_else(|| proto_may_cls.get(&pobj))
                        {
                            for &cs in &pf.sites {
                                if is_sdk_cls(cs, &out.sdk_lifecycle_class_sites) {
                                    push_may_sdk_owner(
                                        &mut may_sdk_inst_func_owners,
                                        &mut saturated_sdk_inst_funcs,
                                        mfid,
                                        cs,
                                    );
                                }
                            }
                            if pf.may_escaped_or_unknown {
                                escaped_proto_sdk_funcs.insert(mfid);
                            }
                            if pf.saturated_classes {
                                saturated_sdk_inst_funcs.insert(mfid);
                            }
                        }
                    }
                }
            }
        }
    }
    if !escaped_proto_sdk_funcs.is_empty() {
        if hier.escaped_cls.all_escaped {
            if !view_class_sites.is_empty() || !out.sdk_lifecycle_class_sites.is_empty() {
                saturated_sdk_inst_funcs.extend(escaped_proto_sdk_funcs);
            }
        } else {
            let mut escaped_sdk_sorted: Vec<InstId> = hier
                .escaped_cls
                .sites
                .iter()
                .copied()
                .filter(|&cs| is_sdk_cls(cs, &out.sdk_lifecycle_class_sites))
                .collect();
            escaped_sdk_sorted.sort_unstable_by_key(|cs| cs.raw());
            let prefix =
                &escaped_sdk_sorted[..escaped_sdk_sorted.len().min(MAX_SDK_FUNC_OWNERS + 1)];
            for mfid in escaped_proto_sdk_funcs {
                for &cs in prefix {
                    push_may_sdk_owner(
                        &mut may_sdk_inst_func_owners,
                        &mut saturated_sdk_inst_funcs,
                        mfid,
                        cs,
                    );
                }
            }
        }
    }

    // Propagate lexical `super` ownership into nested arrow functions.
    let mut arrow_wl: Worklist<u32> = Worklist::with_domain(module.functions.len());
    let mut arrow_seeds: Vec<FuncId> = sdk_inst_func_owners
        .keys()
        .copied()
        .chain(non_sdk_func_owners.iter().copied())
        .collect();
    arrow_seeds.sort_unstable_by_key(|f| f.raw());
    arrow_seeds.dedup();
    for f in arrow_seeds {
        arrow_wl.push(f.raw());
    }
    while let Some(raw_pf) = arrow_wl.pop() {
        let pfid = FuncId::new(raw_pf);
        let p_non_sdk = non_sdk_func_owners.contains(&pfid);
        let owners = if p_non_sdk {
            Vec::new()
        } else {
            sdk_inst_func_owners.get(&pfid).cloned().unwrap_or_default()
        };
        if !p_non_sdk && owners.is_empty() {
            continue;
        }
        let Some(pfd) = module.func(pfid) else {
            continue;
        };
        for &b in &pfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let child_opt = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func } => peel_callable_func(module, peeled.mov(*func)),
                    _ => None,
                };
                if let Some(cfid) = child_opt
                    && matches!(
                        module.func(cfid).map(|f| f.kind),
                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    )
                {
                    let mut changed = false;
                    if p_non_sdk {
                        changed |= non_sdk_func_owners.insert(cfid);
                    } else {
                        let prev_len = sdk_inst_func_owners.get(&cfid).map_or(0, Vec::len);
                        let prev_non = non_sdk_func_owners.contains(&cfid);
                        for &cs in &owners {
                            push_owner(
                                &mut sdk_inst_func_owners,
                                &mut non_sdk_func_owners,
                                cfid,
                                cs,
                            );
                        }
                        let cur_len = sdk_inst_func_owners.get(&cfid).map_or(0, Vec::len);
                        let cur_non = non_sdk_func_owners.contains(&cfid);
                        changed |= cur_len != prev_len || cur_non != prev_non;
                    }
                    if changed {
                        arrow_wl.push(cfid.raw());
                    }
                }
            }
        }
    }

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        if non_sdk_func_owners.contains(&fid) {
            continue;
        }
        let Some(owners) = sdk_inst_func_owners.get(&fid) else {
            continue;
        };
        if owners.is_empty() {
            continue;
        }

        // Collect all `LoadSuper { key: SuperKey::Name(m), this_value }` in `fid`.
        let mut super_loads: HashMap<InstId, (ValueId, Sym, ValueId)> = HashMap::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(res) = inst.result
                    && let Op::LoadSuper {
                        key: SuperKey::Name(msym),
                        this_value,
                    } = &inst.op
                    && !is_object_proto_meta_sym(module, *msym)
                    && !global_open_proto
                    && owners.iter().all(|&cs| {
                        !ctx.member_idx
                            .is_method_defined_in_strict_superclasses(cs, *msym)
                    })
                {
                    super_loads.insert(iid, (res, *msym, *this_value));
                }
            }
        }
        if super_loads.is_empty() {
            continue;
        }

        // Track `Mov` aliases of `super_loads` and verify every non-`Mov` use is
        // exclusively `callee` of a `Direct | Dynamic` call with matching `this`.
        let mut val_to_load: HashMap<ValueId, InstId> = HashMap::new();
        for (&liid, &(lres, _, _)) in &super_loads {
            val_to_load.insert(lres, liid);
        }
        let mut mov_edges: Vec<(ValueId, ValueId)> = Vec::new();
        let mut mov_readers: DetHashMap<ValueId, Vec<u32>> = DetHashMap::default();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if let Some(inst) = module.inst(iid)
                    && let Some(r) = inst.result
                    && let Op::Mov { src } = &inst.op
                    && let Ok(mi) = u32::try_from(mov_edges.len())
                {
                    mov_edges.push((*src, r));
                    mov_readers.entry(*src).or_default().push(mi);
                }
            }
        }
        let mut mov_wl = Worklist::<u32>::with_domain(mov_edges.len());
        let mut lres_seeds: Vec<ValueId> = val_to_load.keys().copied().collect();
        lres_seeds.sort_unstable_by_key(|v| v.raw());
        for lres in lres_seeds {
            if let Some(readers) = mov_readers.get(&lres) {
                mov_wl.extend(readers.iter().copied());
            }
        }
        while let Some(mi) = mov_wl.pop() {
            let Some(&(src, r)) = mov_edges.get(mi as usize) else {
                continue;
            };
            if !val_to_load.contains_key(&r)
                && let Some(&liid) = val_to_load.get(&src)
            {
                val_to_load.insert(r, liid);
                if let Some(readers) = mov_readers.get(&r) {
                    mov_wl.extend(readers.iter().copied());
                }
            }
        }

        let mut used_vals_in_fn: HashSet<ValueId> = HashSet::new();
        let mut disqualified_loads: HashSet<InstId> = HashSet::new();
        let mut matched_calls: Vec<(InstId, InstId, Option<ValueId>)> = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                inst.op.for_each_operand(|ov| {
                    used_vals_in_fn.insert(ov);
                });
                match &inst.op {
                    Op::Mov { .. } => {}
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } if val_to_load.contains_key(callee) => {
                        let liid = val_to_load[callee];
                        let &(_, _, sup_this) = &super_loads[&liid];
                        let this_ok = this.is_none_or(|t| {
                            !val_to_load.contains_key(&t) && peeled.mov(t) == peeled.mov(sup_this)
                        });
                        let args_ok = args.iter().all(|a| !val_to_load.contains_key(a));
                        if this_ok && args_ok {
                            matched_calls.push((liid, iid, inst.result));
                        } else {
                            disqualified_loads.insert(liid);
                        }
                    }
                    _ => {
                        inst.op.for_each_operand(|ov| {
                            if let Some(&liid) = val_to_load.get(&ov) {
                                disqualified_loads.insert(liid);
                            }
                        });
                    }
                }
            }
        }

        for &liid in super_loads.keys() {
            if !disqualified_loads.contains(&liid) {
                out.sdk_super_method_loads.insert(liid);
            }
        }
        for (liid, call_iid, res_opt) in matched_calls {
            if !disqualified_loads.contains(&liid) {
                let result_used = res_opt.is_some_and(|rv| used_vals_in_fn.contains(&rv));
                out.sdk_super_method_calls.insert(call_iid, result_used);
            }
        }
    }

    SdkSuperResult {
        out,
        app_storage_explicitly_shadowed,
        local_storage_explicitly_shadowed,
        open_proto_classes,
        global_open_proto,
        sdk_inst_func_owners,
        non_sdk_func_owners,
        may_sdk_inst_func_owners,
        saturated_sdk_inst_funcs,
    }
}
