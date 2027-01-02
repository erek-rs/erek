//! Class member method binding, prototype-mutation tracking, and `this` carrier propagation.

use std::collections::{HashMap, HashSet};

use super::{
    HierarchyBuildInputs, LocalViewHierarchy, MAX_CARRIER_CLASS_SITES,
    is_modeled_sdk_view_method_name,
};
use erek_analysis::dataflow::const_strings::{AccessorKey, Placement};
use erek_analysis::dataflow::{
    ParamBinding, const_string_sym, definitely_not_callable, param_binding,
};
use erek_ir::collections::{BitSet, DetHashMap, DetHashSet, Worklist};
use erek_ir::op::ClassMemberValue;
use erek_ir::query::{
    CarrierPolicy, ConstPropKey, peel_closure_func, peel_closure_func_with_policy,
};
use erek_ir::{
    CallKind, ClassId, ConstId, ConstView, FuncId, FunctionKind, InstId, LexEnvKind, Op, Sym,
    ValueDef, ValueId,
};

use crate::reactive::{PeeledVals, is_confirmed_non_class_ctor, resolve_class_member_key};

const MAX_VIEW_FUNC_OWNERS: usize = 32;

impl LocalViewHierarchy {
    pub(super) fn populate_methods_and_this(
        &mut self,
        peeled: &PeeledVals,
        inputs: &HierarchyBuildInputs<'_, '_>,
    ) {
        let module = inputs.module;
        let links = inputs.links;
        let lex_env = inputs.static_lex_env;
        let harness_func = inputs.harness_func;
        let v2_scan = inputs.v2_scan;
        let prepared = &v2_scan.view_hierarchy;
        let class_sites_ordered = &prepared.class_sites_ordered;
        let val_cls = &v2_scan.val_cls;
        let saturated_val_cls = &v2_scan.saturated_val_cls;
        let may_unknown_cls = &v2_scan.may_unknown_cls;
        let proto_to_cls = &v2_scan.proto_to_cls;
        let proto_may_cls = &prepared.proto_may_cls;
        let sdk_view_protos = &prepared.sdk_view_protos;
        let view_class_sites = &self.view_class_sites;
        let sdk_base_class_sites = &self.sdk_base_class_sites;
        let bridged_prop_set = &self.bridged_prop_set;
        let (escaped_view_sites, escaped_view_sites_saturated): (Box<[InstId]>, bool) =
            if self.escaped_cls.all_escaped {
                (Box::new([]), true)
            } else {
                let mut ev: Vec<InstId> = self
                    .escaped_cls
                    .sites
                    .iter()
                    .copied()
                    .filter(|cs| view_class_sites.contains(cs))
                    .collect();
                ev.sort_unstable_by_key(|cs| cs.raw());
                let sat = ev.len() > MAX_CARRIER_CLASS_SITES;
                if sat {
                    ev.truncate(MAX_CARRIER_CLASS_SITES);
                }
                (ev.into_boxed_slice(), sat)
            };
        let has_any_escaped_view = !view_class_sites.is_empty()
            && (escaped_view_sites_saturated || !escaped_view_sites.is_empty());
        let mut view_func_class_sites: HashMap<FuncId, Vec<InstId>> = HashMap::new();
        let mut saturated_view_funcs: HashSet<FuncId> = HashSet::new();
        let mut sdk_func_class_site: HashMap<FuncId, InstId> = HashMap::new();
        let mut ambiguous_sdk_funcs: HashSet<FuncId> = HashSet::new();
        let mut ctor_of_sdk_func: HashMap<FuncId, FuncId> = HashMap::new();
        let mut direct_sdk_member_funcs: HashSet<FuncId> = HashSet::new();
        let mut proto_mutated_classes: HashSet<InstId> = HashSet::new();
        let mut global_proto_mutated = false;
        let mut definite_own_inst_overrides: HashSet<(InstId, Sym)> = HashSet::new();
        let mut own_inst_overrides: HashSet<(InstId, Sym)> = HashSet::new();
        let mut definite_method_sites: HashSet<(InstId, Sym)> = HashSet::new();
        let mut dyn_overridden_classes: HashSet<InstId> = self.dyn_overridden_classes.clone();
        let mut inst_methods_by_class: HashMap<(InstId, Sym), Vec<FuncId>> = HashMap::new();
        let mut overflow_method_groups: Vec<std::sync::Arc<[FuncId]>> = Vec::new();
        let mut overflow_direct_groups: std::collections::BTreeMap<
            crate::reactive::arkui_v2::ClassPropTarget,
            Vec<u32>,
        > = std::collections::BTreeMap::new();
        let mut shadowed_sdk_view_methods: HashSet<Sym> = HashSet::new();
        let mut all_sdk_view_methods_shadowed = false;
        let mut escaped_proto_overrides: DetHashSet<Sym> = DetHashSet::default();
        let mut escaped_proto_mutated = false;
        let mut escaped_dyn_overridden = false;
        let mut escaped_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
        let mut saturated_proto_methods_by_sym: DetHashMap<Sym, Vec<FuncId>> =
            DetHashMap::default();
        let mut escaped_proto_bound_funcs: DetHashSet<FuncId> = DetHashSet::default();
        let mut escaped_view_prop_closures: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
        let mut saturated_view_prop_closures: DetHashMap<Sym, Vec<FuncId>> = DetHashMap::default();
        let mut direct_view_member_funcs: HashSet<FuncId> = HashSet::new();
        let mut class_accessor_funcs: HashSet<(InstId, FuncId)> = HashSet::new();
        let mut non_view_owned_funcs = prepared.non_view_owned_funcs.clone();
        let mut raw_non_view_funcs = prepared.raw_non_view_funcs.clone();

        let bind_view_func = |view_map: &mut HashMap<FuncId, Vec<InstId>>,
                              sat_set: &mut HashSet<FuncId>,
                              fid: FuncId,
                              cs: InstId| {
            if sat_set.contains(&fid) {
                return;
            }
            let list = view_map.entry(fid).or_default();
            if list.contains(&cs) {
                return;
            }
            if list.len() < MAX_VIEW_FUNC_OWNERS {
                list.push(cs);
            } else {
                sat_set.insert(fid);
            }
        };

        let bind_sdk_func = |sdk_map: &mut HashMap<FuncId, InstId>,
                             ambig: &mut HashSet<FuncId>,
                             fid: FuncId,
                             cs: InstId| {
            if let Some(&prev) = sdk_map.get(&fid) {
                if prev != cs {
                    ambig.insert(fid);
                }
            } else {
                sdk_map.insert(fid, cs);
            }
        };

        let push_method =
            |map: &mut HashMap<(InstId, Sym), Vec<FuncId>>, cs: InstId, sym: Sym, fid: FuncId| {
                if module
                    .func(fid)
                    .is_some_and(|f| !f.is_external && !f.blocks.is_empty())
                {
                    map.entry((cs, sym)).or_default().push(fid);
                }
            };

        let push_sym_func = |map: &mut DetHashMap<Sym, Vec<FuncId>>, sym: Sym, fid: FuncId| {
            if module
                .func(fid)
                .is_some_and(|f| !f.is_external && !f.blocks.is_empty())
            {
                map.entry(sym).or_default().push(fid);
            }
        };

        let mut v2_def_prop_acc_by_inst: DetHashMap<InstId, Vec<(InstId, Sym)>> =
            DetHashMap::default();
        for acc in &inputs.v2_scan.define_property_accessors {
            if !acc.is_static && !bridged_prop_set.contains(&(acc.class_site, acc.prop)) {
                own_inst_overrides.insert((acc.class_site, acc.prop));
                match acc.attach_inst {
                    None => {
                        definite_own_inst_overrides.insert((acc.class_site, acc.prop));
                    }
                    Some(att_iid) => {
                        v2_def_prop_acc_by_inst
                            .entry(att_iid)
                            .or_default()
                            .push((acc.class_site, acc.prop));
                    }
                }
            }
            for fn_id in [acc.getter, acc.setter].into_iter().flatten() {
                class_accessor_funcs.insert((acc.class_site, fn_id));
                if !acc.is_static && view_class_sites.contains(&acc.class_site) {
                    bind_view_func(
                        &mut view_func_class_sites,
                        &mut saturated_view_funcs,
                        fn_id,
                        acc.class_site,
                    );
                    direct_view_member_funcs.insert(fn_id);
                }
                if sdk_base_class_sites.contains(&acc.class_site) {
                    bind_sdk_func(
                        &mut sdk_func_class_site,
                        &mut ambiguous_sdk_funcs,
                        fn_id,
                        acc.class_site,
                    );
                    direct_sdk_member_funcs.insert(fn_id);
                }
            }
        }
        let mut v2_def_prop_data_insts: DetHashSet<InstId> = DetHashSet::default();
        for ov in &inputs.v2_scan.define_property_inst_data_props {
            own_inst_overrides.insert((ov.class_site, ov.prop));
            v2_def_prop_data_insts.insert(ov.call_iid);
        }

        for site in class_sites_ordered {
            let cls_site = site.cls_site;
            let ctor = site.ctor;
            let is_view_cls = view_class_sites.contains(&cls_site);
            let is_sdk_cls = sdk_base_class_sites.contains(&cls_site);
            if is_view_cls {
                bind_view_func(
                    &mut view_func_class_sites,
                    &mut saturated_view_funcs,
                    ctor,
                    cls_site,
                );
                direct_view_member_funcs.insert(ctor);
            }
            if is_sdk_cls {
                bind_sdk_func(
                    &mut sdk_func_class_site,
                    &mut ambiguous_sdk_funcs,
                    ctor,
                    cls_site,
                );
                ctor_of_sdk_func.insert(ctor, ctor);
                direct_sdk_member_funcs.insert(ctor);
            }
            let Some(cls_inst) = module.inst(cls_site) else {
                continue;
            };
            cls_inst.op.for_each_class_member(module, |m| {
                if let ClassMemberValue::Method { func, kind, .. } = m.value {
                    if matches!(kind, FunctionKind::Getter | FunctionKind::Setter) {
                        class_accessor_funcs.insert((cls_site, func));
                    }
                    if is_view_cls && !m.is_static {
                        bind_view_func(
                            &mut view_func_class_sites,
                            &mut saturated_view_funcs,
                            func,
                            cls_site,
                        );
                        direct_view_member_funcs.insert(func);
                    }
                    if is_sdk_cls {
                        bind_sdk_func(
                            &mut sdk_func_class_site,
                            &mut ambiguous_sdk_funcs,
                            func,
                            cls_site,
                        );
                        direct_sdk_member_funcs.insert(func);
                    }
                }
                let name_sym = match resolve_class_member_key(module, m.key, m.key_sym) {
                    ConstPropKey::UninternedScalar => return,
                    ConstPropKey::Opaque => {
                        if !m.is_static {
                            dyn_overridden_classes.insert(cls_site);
                            proto_mutated_classes.insert(cls_site);
                        }
                        return;
                    }
                    ConstPropKey::Sym(name_sym) => name_sym,
                };
                match m.value {
                    ClassMemberValue::Method { func, kind, .. } => {
                        if !m.is_static {
                            if !matches!(kind, FunctionKind::Getter | FunctionKind::Setter) {
                                definite_own_inst_overrides.insert((cls_site, name_sym));
                                own_inst_overrides.insert((cls_site, name_sym));
                                inst_methods_by_class.remove(&(cls_site, name_sym));
                                definite_method_sites.insert((cls_site, name_sym));
                                push_method(&mut inst_methods_by_class, cls_site, name_sym, func);
                            } else {
                                inst_methods_by_class.remove(&(cls_site, name_sym));
                                definite_method_sites.remove(&(cls_site, name_sym));
                                if !bridged_prop_set.contains(&(cls_site, name_sym)) {
                                    definite_own_inst_overrides.insert((cls_site, name_sym));
                                    own_inst_overrides.insert((cls_site, name_sym));
                                }
                            }
                        }
                    }
                    ClassMemberValue::Value(val_cid) => {
                        if !m.is_static {
                            if !matches!(
                                module.consts.get(val_cid),
                                Some(ConstView::AccessorPlaceholder)
                            ) {
                                inst_methods_by_class.remove(&(cls_site, name_sym));
                                definite_method_sites.remove(&(cls_site, name_sym));
                            }
                            if !bridged_prop_set.contains(&(cls_site, name_sym)) {
                                definite_own_inst_overrides.insert((cls_site, name_sym));
                                own_inst_overrides.insert((cls_site, name_sym));
                            }
                        }
                    }
                }
            });
        }

        for (&(cls_site, prop_sym), fids) in &inputs.v2_scan.define_property_methods {
            own_inst_overrides.insert((cls_site, prop_sym));
            for &fn_id in fids {
                push_method(&mut inst_methods_by_class, cls_site, prop_sym, fn_id);
                if view_class_sites.contains(&cls_site) {
                    bind_view_func(
                        &mut view_func_class_sites,
                        &mut saturated_view_funcs,
                        fn_id,
                        cls_site,
                    );
                    direct_view_member_funcs.insert(fn_id);
                } else if !matches!(
                    module.func(fn_id).map(|f| f.kind),
                    Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                ) {
                    raw_non_view_funcs.insert(fn_id);
                }
                if sdk_base_class_sites.contains(&cls_site) {
                    bind_sdk_func(
                        &mut sdk_func_class_site,
                        &mut ambiguous_sdk_funcs,
                        fn_id,
                        cls_site,
                    );
                    direct_sdk_member_funcs.insert(fn_id);
                }
            }
        }
        for grp in &inputs.v2_scan.overflow_define_property_groups {
            let mut unique_inst_view_sites: Vec<InstId> = Vec::new();
            let mut has_inst_view_target = false;
            let mut inst_view_saturated = false;
            let mut has_non_view_inst = false;
            let mut unique_inst_sdk_cs: Option<InstId> = None;
            let mut multiple_inst_sdk_cs = false;
            for t in &grp.inst_targets {
                own_inst_overrides.insert((t.class_site, t.prop));
                if view_class_sites.contains(&t.class_site) {
                    has_inst_view_target = true;
                    if grp.is_saturated_carrier_group {
                        inst_view_saturated = true;
                    } else if !inst_view_saturated
                        && unique_inst_view_sites.last() != Some(&t.class_site)
                        && !unique_inst_view_sites.contains(&t.class_site)
                    {
                        if unique_inst_view_sites.len() < MAX_VIEW_FUNC_OWNERS {
                            unique_inst_view_sites.push(t.class_site);
                        } else {
                            inst_view_saturated = true;
                        }
                    }
                } else {
                    has_non_view_inst = true;
                }
                if sdk_base_class_sites.contains(&t.class_site) {
                    match unique_inst_sdk_cs {
                        None => unique_inst_sdk_cs = Some(t.class_site),
                        Some(prev) if prev == t.class_site => {}
                        Some(_) => multiple_inst_sdk_cs = true,
                    }
                }
            }
            let mut unique_all_sdk_cs = unique_inst_sdk_cs;
            let mut multiple_all_sdk_cs = multiple_inst_sdk_cs;
            for st in &grp.static_targets {
                if sdk_base_class_sites.contains(&st.class_site) {
                    match unique_all_sdk_cs {
                        None => unique_all_sdk_cs = Some(st.class_site),
                        Some(prev) if prev == st.class_site => {}
                        Some(_) => multiple_all_sdk_cs = true,
                    }
                }
            }

            if has_inst_view_target {
                for &fn_id in grp
                    .getters
                    .iter()
                    .chain(grp.setters.iter())
                    .chain(grp.methods.iter())
                {
                    if inst_view_saturated {
                        saturated_view_funcs.insert(fn_id);
                    } else {
                        for &vcs in &unique_inst_view_sites {
                            bind_view_func(
                                &mut view_func_class_sites,
                                &mut saturated_view_funcs,
                                fn_id,
                                vcs,
                            );
                        }
                    }
                    direct_view_member_funcs.insert(fn_id);
                }
            }
            if has_non_view_inst || !grp.static_targets.is_empty() {
                for &fn_id in grp.methods.iter() {
                    if !matches!(
                        module.func(fn_id).map(|f| f.kind),
                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                    ) {
                        raw_non_view_funcs.insert(fn_id);
                    }
                }
            }
            if let Some(sdk_cs) = unique_all_sdk_cs {
                for &fn_id in grp.getters.iter().chain(grp.setters.iter()) {
                    bind_sdk_func(
                        &mut sdk_func_class_site,
                        &mut ambiguous_sdk_funcs,
                        fn_id,
                        sdk_cs,
                    );
                    if multiple_all_sdk_cs || grp.is_saturated_carrier_group {
                        ambiguous_sdk_funcs.insert(fn_id);
                    }
                    direct_sdk_member_funcs.insert(fn_id);
                }
            }
            if let Some(sdk_cs) = unique_inst_sdk_cs {
                for &fn_id in grp.methods.iter() {
                    bind_sdk_func(
                        &mut sdk_func_class_site,
                        &mut ambiguous_sdk_funcs,
                        fn_id,
                        sdk_cs,
                    );
                    if multiple_inst_sdk_cs || grp.is_saturated_carrier_group {
                        ambiguous_sdk_funcs.insert(fn_id);
                    }
                    direct_sdk_member_funcs.insert(fn_id);
                }
            }
            if !grp.methods.is_empty() && !grp.inst_targets.is_empty() {
                let is_valid_body = |fid: FuncId| -> bool {
                    module
                        .func(fid)
                        .is_some_and(|f| !f.is_external && !f.blocks.is_empty())
                };
                let valid_arc: std::sync::Arc<[FuncId]> =
                    if grp.methods.iter().all(|&f| is_valid_body(f)) {
                        std::sync::Arc::clone(&grp.methods)
                    } else {
                        let filtered: Vec<FuncId> = grp
                            .methods
                            .iter()
                            .copied()
                            .filter(|&f| is_valid_body(f))
                            .collect();
                        std::sync::Arc::from(filtered)
                    };
                if !valid_arc.is_empty()
                    && let Ok(gid) = u32::try_from(overflow_method_groups.len())
                {
                    overflow_method_groups.push(valid_arc);
                    for &t in &grp.inst_targets {
                        let list = overflow_direct_groups.entry(t).or_default();
                        if list.last() != Some(&gid) {
                            list.push(gid);
                        }
                    }
                }
            }
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == inputs.harness_func || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(Op::DefineGetterSetterByValue {
                        obj,
                        key,
                        getter,
                        setter,
                        ..
                    }) = module.inst(iid).map(|i| &i.op)
                    {
                        let pobj = peeled.get(*obj);
                        if let Some(&cls_site) =
                            proto_to_cls.get(obj).or_else(|| proto_to_cls.get(&pobj))
                            && const_string_sym(module, peeled.mov(*key)).is_some_and(|ks| {
                                !matches!(module.sym.resolve(ks), Some("__proto__" | "constructor"))
                            })
                        {
                            for &v in [getter, setter] {
                                if let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    peeled.get(v),
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                ) {
                                    class_accessor_funcs.insert((cls_site, mfid));
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut uninterrupted_same_block_classes: HashSet<InstId> = HashSet::new();
        let mut locked_non_cfg_props: HashSet<AccessorKey> = HashSet::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == inputs.harness_func || fd.blocks.is_empty() {
                continue;
            }
            for &b in &fd.blocks {
                uninterrupted_same_block_classes.clear();
                locked_non_cfg_props.clear();
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if v2_scan.decorator_bookkeeping_calls.contains(&iid)
                        && let Some(entries) = v2_def_prop_acc_by_inst.get(&iid)
                        && !v2_def_prop_data_insts.contains(&iid)
                    {
                        for &(cs, prop) in entries {
                            if uninterrupted_same_block_classes.contains(&cs) {
                                definite_own_inst_overrides.insert((cs, prop));
                            }
                        }
                    }
                    if let Some(&locked_key) = v2_scan.closed_non_configurable_calls.get(&iid)
                        && uninterrupted_same_block_classes.contains(&locked_key.class_site)
                    {
                        locked_non_cfg_props.insert(locked_key);
                    }
                    if !v2_scan.decorator_bookkeeping_calls.contains(&iid)
                        && v2_scan
                            .closed_init
                            .inst_interrupts_class_init_dominance(module, inst)
                    {
                        uninterrupted_same_block_classes.clear();
                    }
                    if let Op::DefineClass(cls) | Op::DefineSendableClass(cls) = &inst.op {
                        if cls.heritage.is_some_and(|hv| {
                            !peeled.is_nullish(module, hv)
                                && !v2_scan.closed_init.is_definite_class_val(hv)
                        }) {
                            uninterrupted_same_block_classes.clear();
                        }
                        uninterrupted_same_block_classes.insert(iid);
                        continue;
                    }
                    match &inst.op {
                        Op::SetObjectWithProto { obj, .. }
                        | Op::CopyDataProps { dst: obj, .. }
                        | Op::StorePropIdx { object: obj, .. }
                        | Op::StoreOwnPropIdx { object: obj, .. }
                        | Op::StoreElem { arr: obj, .. } => {
                            let pobj = peeled.get(*obj);
                            if let Some(pf) =
                                proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                            {
                                for &cls_site in &pf.sites {
                                    proto_mutated_classes.insert(cls_site);
                                    dyn_overridden_classes.insert(cls_site);
                                }
                                if pf.may_escaped_or_unknown {
                                    escaped_proto_mutated = true;
                                    escaped_dyn_overridden = true;
                                    if !pf.sites.is_empty() {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                    }
                                }
                                if pf.saturated_classes {
                                    global_proto_mutated = true;
                                    all_sdk_view_methods_shadowed = true;
                                }
                            }
                            let sat = saturated_val_cls.contains(obj)
                                || saturated_val_cls.contains(&pobj);
                            let unk =
                                may_unknown_cls.contains(obj) || may_unknown_cls.contains(&pobj);
                            if let Some(cs) = val_cls
                                .get(obj)
                                .or_else(|| val_cls.get(&pobj))
                                .filter(|v| !v.is_empty())
                            {
                                for &cls_site in cs {
                                    proto_mutated_classes.insert(cls_site);
                                }
                                if sat {
                                    global_proto_mutated = true;
                                } else if unk {
                                    global_proto_mutated = true;
                                    escaped_proto_mutated = true;
                                }
                            } else if sat {
                                global_proto_mutated = true;
                            }
                            if sdk_view_protos.contains(obj) || sdk_view_protos.contains(&pobj) {
                                all_sdk_view_methods_shadowed = true;
                            }
                        }
                        Op::DefineMethod {
                            object,
                            name,
                            func: mval,
                            ..
                        }
                        | Op::StoreProp {
                            object,
                            name,
                            value: mval,
                        }
                        | Op::StoreOwnPropName {
                            object,
                            name,
                            value: mval,
                            ..
                        } => {
                            let pobj = peeled.get(*object);
                            let pmval = peeled.get(*mval);
                            let prop_s = module.sym.resolve(*name);
                            let is_sdk_proto =
                                sdk_view_protos.contains(object) || sdk_view_protos.contains(&pobj);
                            if is_sdk_proto {
                                if !locked_non_cfg_props.is_empty() {
                                    uninterrupted_same_block_classes.clear();
                                }
                                if !definitely_not_callable(module, peeled.mov(*mval)) {
                                    shadowed_sdk_view_methods.insert(*name);
                                }
                            } else if let Some(&cls_site) =
                                proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                            {
                                let peeled_mfid = peel_closure_func_with_policy(
                                    module,
                                    pmval,
                                    CarrierPolicy::CALLABLE_NO_GENERATORS,
                                );
                                let is_accessor_closure_def =
                                    matches!(inst.op, Op::DefineMethod { .. })
                                        && peeled_mfid.is_some_and(|mfid| {
                                            class_accessor_funcs.contains(&(cls_site, mfid))
                                        });
                                if is_accessor_closure_def {
                                    if let Some(mfid) = peeled_mfid {
                                        if view_class_sites.contains(&cls_site) {
                                            bind_view_func(
                                                &mut view_func_class_sites,
                                                &mut saturated_view_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_view_member_funcs.insert(mfid);
                                        }
                                        if sdk_base_class_sites.contains(&cls_site) {
                                            bind_sdk_func(
                                                &mut sdk_func_class_site,
                                                &mut ambiguous_sdk_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_sdk_member_funcs.insert(mfid);
                                        }
                                    }
                                    continue;
                                }
                                let hits_locked = locked_non_cfg_props.contains(&AccessorKey {
                                    class_site: cls_site,
                                    placement: Placement::Instance,
                                    prop: *name,
                                });
                                if hits_locked {
                                    uninterrupted_same_block_classes.clear();
                                }
                                let is_own_def = matches!(
                                    inst.op,
                                    Op::DefineMethod { .. } | Op::StoreOwnPropName { .. }
                                );
                                let is_dom_own_def = !hits_locked
                                    && is_own_def
                                    && uninterrupted_same_block_classes.contains(&cls_site);
                                if is_dom_own_def {
                                    definite_own_inst_overrides.insert((cls_site, *name));
                                }
                                own_inst_overrides.insert((cls_site, *name));
                                let mut resolved_mfids: Vec<FuncId> = Vec::new();
                                if let Some(mfid) = peeled_mfid {
                                    resolved_mfids.push(mfid);
                                    if is_dom_own_def {
                                        definite_method_sites.insert((cls_site, *name));
                                    }
                                } else {
                                    resolved_mfids.extend(erek_taint::gap::resolve_callback_funcs(
                                        module,
                                        inputs.oracle,
                                        *mval,
                                        iid,
                                    ));
                                    resolved_mfids.sort_unstable_by_key(|f| f.raw());
                                    resolved_mfids.dedup();
                                }
                                let is_view_target = view_class_sites.contains(&cls_site);
                                for mfid in resolved_mfids {
                                    push_method(&mut inst_methods_by_class, cls_site, *name, mfid);
                                    if is_view_target {
                                        bind_view_func(
                                            &mut view_func_class_sites,
                                            &mut saturated_view_funcs,
                                            mfid,
                                            cls_site,
                                        );
                                        direct_view_member_funcs.insert(mfid);
                                    } else if !matches!(
                                        module.func(mfid).map(|f| f.kind),
                                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                    ) {
                                        raw_non_view_funcs.insert(mfid);
                                    }
                                    if sdk_base_class_sites.contains(&cls_site) {
                                        bind_sdk_func(
                                            &mut sdk_func_class_site,
                                            &mut ambiguous_sdk_funcs,
                                            mfid,
                                            cls_site,
                                        );
                                        direct_sdk_member_funcs.insert(mfid);
                                    }
                                }
                            } else {
                                let exact_static_cls = (!saturated_val_cls.contains(object)
                                    && !saturated_val_cls.contains(&pobj)
                                    && !may_unknown_cls.contains(object)
                                    && !may_unknown_cls.contains(&pobj))
                                .then(|| val_cls.get(object).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [cls_site] => Some(*cls_site),
                                    _ => None,
                                });
                                match exact_static_cls {
                                    Some(cls_site) => {
                                        let is_own_st = matches!(
                                            inst.op,
                                            Op::DefineMethod { .. } | Op::StoreOwnPropName { .. }
                                        );
                                        if (is_own_st && prop_s == Some("prototype"))
                                            || locked_non_cfg_props.contains(&AccessorKey {
                                                class_site: cls_site,
                                                placement: Placement::Static,
                                                prop: *name,
                                            })
                                        {
                                            uninterrupted_same_block_classes.clear();
                                        }
                                        if let Some(mfid) = peel_closure_func_with_policy(
                                            module,
                                            pmval,
                                            CarrierPolicy::METHOD_OR_CLOSURE,
                                        ) && sdk_base_class_sites.contains(&cls_site)
                                        {
                                            bind_sdk_func(
                                                &mut sdk_func_class_site,
                                                &mut ambiguous_sdk_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_sdk_member_funcs.insert(mfid);
                                        }
                                    }
                                    None => {
                                        if !locked_non_cfg_props.is_empty() {
                                            uninterrupted_same_block_classes.clear();
                                        }
                                        if !direct_view_member_funcs.is_empty()
                                            && !definitely_not_callable(module, peeled.mov(*mval))
                                            && peel_closure_func_with_policy(
                                                module,
                                                pmval,
                                                CarrierPolicy::METHOD_OR_CLOSURE,
                                            )
                                            .is_none()
                                        {
                                            for mfid in erek_taint::gap::resolve_callback_funcs(
                                                module,
                                                inputs.oracle,
                                                *mval,
                                                iid,
                                            ) {
                                                if !matches!(
                                                    module.func(mfid).map(|f| f.kind),
                                                    Some(
                                                        FunctionKind::Arrow
                                                            | FunctionKind::AsyncArrow
                                                    )
                                                ) {
                                                    raw_non_view_funcs.insert(mfid);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !is_sdk_proto
                                && let Some(pf) = proto_may_cls
                                    .get(object)
                                    .or_else(|| proto_may_cls.get(&pobj))
                            {
                                let is_dunder_proto = prop_s == Some("__proto__");
                                let mut may_mfids: Vec<FuncId> = Vec::new();
                                if !is_dunder_proto {
                                    if let Some(mfid) = peel_closure_func_with_policy(
                                        module,
                                        pmval,
                                        CarrierPolicy::METHOD_OR_CLOSURE,
                                    ) {
                                        may_mfids.push(mfid);
                                    } else {
                                        may_mfids.extend(erek_taint::gap::resolve_callback_funcs(
                                            module,
                                            inputs.oracle,
                                            *mval,
                                            iid,
                                        ));
                                        may_mfids.sort_unstable_by_key(|f| f.raw());
                                        may_mfids.dedup();
                                    }
                                }
                                let pf_has_non_view = pf.may_escaped_or_unknown
                                    || pf.saturated_classes
                                    || pf.sites.iter().any(|s| !view_class_sites.contains(s));
                                if pf_has_non_view {
                                    for &mfid in &may_mfids {
                                        if !matches!(
                                            module.func(mfid).map(|f| f.kind),
                                            Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                        ) {
                                            raw_non_view_funcs.insert(mfid);
                                        }
                                    }
                                }
                                for &cls_site in &pf.sites {
                                    own_inst_overrides.insert((cls_site, *name));
                                    for &mfid in &may_mfids {
                                        push_method(
                                            &mut inst_methods_by_class,
                                            cls_site,
                                            *name,
                                            mfid,
                                        );
                                        if view_class_sites.contains(&cls_site) {
                                            bind_view_func(
                                                &mut view_func_class_sites,
                                                &mut saturated_view_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_view_member_funcs.insert(mfid);
                                        }
                                    }
                                    if is_dunder_proto {
                                        proto_mutated_classes.insert(cls_site);
                                        dyn_overridden_classes.insert(cls_site);
                                    }
                                }
                                if pf.may_escaped_or_unknown {
                                    escaped_proto_overrides.insert(*name);
                                    for &mfid in &may_mfids {
                                        push_sym_func(
                                            &mut escaped_proto_methods_by_sym,
                                            *name,
                                            mfid,
                                        );
                                        if has_any_escaped_view {
                                            escaped_proto_bound_funcs.insert(mfid);
                                            direct_view_member_funcs.insert(mfid);
                                        }
                                    }
                                    if is_dunder_proto {
                                        escaped_proto_mutated = true;
                                        escaped_dyn_overridden = true;
                                    }
                                    if !pf.sites.is_empty() {
                                        shadowed_sdk_view_methods.insert(*name);
                                        if is_dunder_proto {
                                            global_proto_mutated = true;
                                            all_sdk_view_methods_shadowed = true;
                                        }
                                    }
                                }
                                if pf.saturated_classes {
                                    shadowed_sdk_view_methods.insert(*name);
                                    for &mfid in &may_mfids {
                                        push_sym_func(
                                            &mut saturated_proto_methods_by_sym,
                                            *name,
                                            mfid,
                                        );
                                        if !view_class_sites.is_empty() {
                                            saturated_view_funcs.insert(mfid);
                                            direct_view_member_funcs.insert(mfid);
                                        }
                                    }
                                    if is_dunder_proto {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                    }
                                }
                            }
                            if matches!(prop_s, Some("prototype" | "__proto__")) {
                                let sat = saturated_val_cls.contains(object)
                                    || saturated_val_cls.contains(&pobj);
                                let unk = may_unknown_cls.contains(object)
                                    || may_unknown_cls.contains(&pobj);
                                if let Some(cs) = val_cls
                                    .get(object)
                                    .or_else(|| val_cls.get(&pobj))
                                    .filter(|v| !v.is_empty())
                                {
                                    for &cls_site in cs {
                                        proto_mutated_classes.insert(cls_site);
                                        if prop_s == Some("prototype") {
                                            dyn_overridden_classes.insert(cls_site);
                                        }
                                    }
                                    if sat {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                    } else if unk {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                        escaped_proto_mutated = true;
                                        if prop_s == Some("prototype") {
                                            escaped_dyn_overridden = true;
                                        }
                                    }
                                } else if sat {
                                    global_proto_mutated = true;
                                    all_sdk_view_methods_shadowed = true;
                                } else if prop_s == Some("prototype")
                                    && !is_confirmed_non_class_ctor(peeled, module, *object)
                                {
                                    escaped_proto_mutated = true;
                                    escaped_dyn_overridden = true;
                                }
                            }
                        }
                        Op::DefineGetterSetterByValue {
                            obj,
                            key,
                            getter,
                            setter,
                            ..
                        } => {
                            let pobj = peeled.get(*obj);
                            let ksym_opt = const_string_sym(module, peeled.mov(*key));
                            let exact_cls = proto_to_cls
                                .get(obj)
                                .or_else(|| proto_to_cls.get(&pobj))
                                .copied();
                            if sdk_view_protos.contains(obj) || sdk_view_protos.contains(&pobj) {
                                if !locked_non_cfg_props.is_empty() {
                                    uninterrupted_same_block_classes.clear();
                                }
                                if let Some(ksym) = ksym_opt {
                                    shadowed_sdk_view_methods.insert(ksym);
                                } else {
                                    all_sdk_view_methods_shadowed = true;
                                }
                            } else if let Some(cls_site) = exact_cls {
                                let clean_halves = [getter, setter].into_iter().all(|v| {
                                    peeled.is_nullish(module, *v)
                                        || peel_closure_func_with_policy(
                                            module,
                                            peeled.get(*v),
                                            CarrierPolicy::CALLABLE_NO_GENERATORS,
                                        )
                                        .is_some()
                                });
                                if let Some(ksym) = ksym_opt {
                                    let hits_locked = locked_non_cfg_props.contains(&AccessorKey {
                                        class_site: cls_site,
                                        placement: Placement::Instance,
                                        prop: ksym,
                                    });
                                    if hits_locked {
                                        uninterrupted_same_block_classes.clear();
                                    }
                                    if !bridged_prop_set.contains(&(cls_site, ksym)) {
                                        if !hits_locked
                                            && clean_halves
                                            && uninterrupted_same_block_classes.contains(&cls_site)
                                        {
                                            definite_own_inst_overrides.insert((cls_site, ksym));
                                        }
                                        own_inst_overrides.insert((cls_site, ksym));
                                    }
                                } else {
                                    if !locked_non_cfg_props.is_empty() {
                                        uninterrupted_same_block_classes.clear();
                                    }
                                    dyn_overridden_classes.insert(cls_site);
                                }
                                for &v in [getter, setter] {
                                    if let Some(mfid) = peel_closure_func_with_policy(
                                        module,
                                        peeled.get(v),
                                        CarrierPolicy::METHOD_OR_CLOSURE,
                                    ) {
                                        if view_class_sites.contains(&cls_site) {
                                            bind_view_func(
                                                &mut view_func_class_sites,
                                                &mut saturated_view_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_view_member_funcs.insert(mfid);
                                        }
                                        if sdk_base_class_sites.contains(&cls_site) {
                                            bind_sdk_func(
                                                &mut sdk_func_class_site,
                                                &mut ambiguous_sdk_funcs,
                                                mfid,
                                                cls_site,
                                            );
                                            direct_sdk_member_funcs.insert(mfid);
                                        }
                                    }
                                }
                            } else {
                                let exact_static_cls = (!saturated_val_cls.contains(obj)
                                    && !saturated_val_cls.contains(&pobj)
                                    && !may_unknown_cls.contains(obj)
                                    && !may_unknown_cls.contains(&pobj))
                                .then(|| val_cls.get(obj).or_else(|| val_cls.get(&pobj)))
                                .flatten()
                                .and_then(|cs| match cs.as_slice() {
                                    [cls_site] => Some(*cls_site),
                                    _ => None,
                                });
                                match (exact_static_cls, ksym_opt) {
                                    (Some(cls_site), Some(ksym)) => {
                                        if module.sym.resolve(ksym) == Some("prototype")
                                            || locked_non_cfg_props.contains(&AccessorKey {
                                                class_site: cls_site,
                                                placement: Placement::Static,
                                                prop: ksym,
                                            })
                                        {
                                            uninterrupted_same_block_classes.clear();
                                        }
                                    }
                                    _ if !locked_non_cfg_props.is_empty() => {
                                        uninterrupted_same_block_classes.clear();
                                    }
                                    _ => {}
                                }
                                if let Some(pf) =
                                    proto_may_cls.get(obj).or_else(|| proto_may_cls.get(&pobj))
                                {
                                    let pf_has_non_view = pf.may_escaped_or_unknown
                                        || pf.saturated_classes
                                        || pf.sites.iter().any(|s| !view_class_sites.contains(s));
                                    for &v in [getter, setter] {
                                        if let Some(mfid) = peel_closure_func_with_policy(
                                            module,
                                            peeled.get(v),
                                            CarrierPolicy::METHOD_OR_CLOSURE,
                                        ) {
                                            if pf_has_non_view
                                                && !matches!(
                                                    module.func(mfid).map(|f| f.kind),
                                                    Some(
                                                        FunctionKind::Arrow
                                                            | FunctionKind::AsyncArrow
                                                    )
                                                )
                                            {
                                                raw_non_view_funcs.insert(mfid);
                                            }
                                            for &cls_site in &pf.sites {
                                                if view_class_sites.contains(&cls_site) {
                                                    bind_view_func(
                                                        &mut view_func_class_sites,
                                                        &mut saturated_view_funcs,
                                                        mfid,
                                                        cls_site,
                                                    );
                                                    direct_view_member_funcs.insert(mfid);
                                                }
                                            }
                                            if pf.may_escaped_or_unknown && has_any_escaped_view {
                                                escaped_proto_bound_funcs.insert(mfid);
                                                direct_view_member_funcs.insert(mfid);
                                            }
                                            if pf.saturated_classes && !view_class_sites.is_empty()
                                            {
                                                saturated_view_funcs.insert(mfid);
                                                direct_view_member_funcs.insert(mfid);
                                            }
                                        }
                                    }
                                    if let Some(ksym) = ksym_opt {
                                        for &cls_site in &pf.sites {
                                            own_inst_overrides.insert((cls_site, ksym));
                                        }
                                        if pf.may_escaped_or_unknown {
                                            escaped_proto_overrides.insert(ksym);
                                            if !pf.sites.is_empty() {
                                                shadowed_sdk_view_methods.insert(ksym);
                                            }
                                        }
                                        if pf.saturated_classes {
                                            shadowed_sdk_view_methods.insert(ksym);
                                        }
                                    } else {
                                        for &cls_site in &pf.sites {
                                            dyn_overridden_classes.insert(cls_site);
                                            proto_mutated_classes.insert(cls_site);
                                        }
                                        if pf.may_escaped_or_unknown {
                                            escaped_dyn_overridden = true;
                                            escaped_proto_mutated = true;
                                            if !pf.sites.is_empty() {
                                                all_sdk_view_methods_shadowed = true;
                                                global_proto_mutated = true;
                                            }
                                        }
                                        if pf.saturated_classes {
                                            all_sdk_view_methods_shadowed = true;
                                            global_proto_mutated = true;
                                        }
                                    }
                                }
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let pobj = peeled.get(*object);
                            let pmval = peeled.get(*value);
                            let ksym_opt = const_string_sym(module, peeled.mov(*key));
                            let is_sdk_proto =
                                sdk_view_protos.contains(object) || sdk_view_protos.contains(&pobj);
                            let exact_inst_cls = (!is_sdk_proto)
                                .then(|| {
                                    proto_to_cls
                                        .get(object)
                                        .or_else(|| proto_to_cls.get(&pobj))
                                        .copied()
                                })
                                .flatten();
                            let exact_static_cls = if !is_sdk_proto
                                && exact_inst_cls.is_none()
                                && !saturated_val_cls.contains(object)
                                && !saturated_val_cls.contains(&pobj)
                                && !may_unknown_cls.contains(object)
                                && !may_unknown_cls.contains(&pobj)
                            {
                                val_cls
                                    .get(object)
                                    .or_else(|| val_cls.get(&pobj))
                                    .and_then(|cs| match cs.as_slice() {
                                        [cls_site] => Some(*cls_site),
                                        _ => None,
                                    })
                            } else {
                                None
                            };
                            if !locked_non_cfg_props.is_empty() {
                                let may_hit_locked =
                                    match (exact_inst_cls, exact_static_cls, ksym_opt) {
                                        (Some(cs), _, Some(ksym)) => {
                                            locked_non_cfg_props.contains(&AccessorKey {
                                                class_site: cs,
                                                placement: Placement::Instance,
                                                prop: ksym,
                                            })
                                        }
                                        (None, Some(cs), Some(ksym)) => {
                                            module.sym.resolve(ksym) == Some("prototype")
                                                || locked_non_cfg_props.contains(&AccessorKey {
                                                    class_site: cs,
                                                    placement: Placement::Static,
                                                    prop: ksym,
                                                })
                                        }
                                        _ => true,
                                    };
                                if may_hit_locked {
                                    uninterrupted_same_block_classes.clear();
                                }
                            }
                            if is_sdk_proto {
                                if let Some(ksym) = ksym_opt {
                                    if !definitely_not_callable(module, peeled.mov(*value)) {
                                        shadowed_sdk_view_methods.insert(ksym);
                                    }
                                } else {
                                    all_sdk_view_methods_shadowed = true;
                                }
                            } else if let Some(ksym) = ksym_opt
                                && let Some(&cls_site) =
                                    proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                            {
                                own_inst_overrides.insert((cls_site, ksym));
                                let mut exact_mfids: Vec<FuncId> = Vec::new();
                                if let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    pmval,
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                ) {
                                    exact_mfids.push(mfid);
                                }
                                exact_mfids.extend(erek_taint::gap::resolve_callback_funcs(
                                    module,
                                    inputs.oracle,
                                    *value,
                                    iid,
                                ));
                                exact_mfids.sort_unstable_by_key(|f| f.raw());
                                exact_mfids.dedup();
                                let is_view_target = view_class_sites.contains(&cls_site);
                                for mfid in exact_mfids {
                                    push_method(&mut inst_methods_by_class, cls_site, ksym, mfid);
                                    if is_view_target {
                                        bind_view_func(
                                            &mut view_func_class_sites,
                                            &mut saturated_view_funcs,
                                            mfid,
                                            cls_site,
                                        );
                                        direct_view_member_funcs.insert(mfid);
                                    } else if !matches!(
                                        module.func(mfid).map(|f| f.kind),
                                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                    ) {
                                        raw_non_view_funcs.insert(mfid);
                                    }
                                    if sdk_base_class_sites.contains(&cls_site) {
                                        bind_sdk_func(
                                            &mut sdk_func_class_site,
                                            &mut ambiguous_sdk_funcs,
                                            mfid,
                                            cls_site,
                                        );
                                        direct_sdk_member_funcs.insert(mfid);
                                    }
                                }
                            } else if let Some(ksym) = ksym_opt
                                && !saturated_val_cls.contains(object)
                                && !saturated_val_cls.contains(&pobj)
                                && !may_unknown_cls.contains(object)
                                && !may_unknown_cls.contains(&pobj)
                                && let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                                && let [cls_site] = cs.as_slice()
                            {
                                let mut st_mfids: Vec<FuncId> = Vec::new();
                                if let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    pmval,
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                ) {
                                    st_mfids.push(mfid);
                                }
                                st_mfids.extend(erek_taint::gap::resolve_callback_funcs(
                                    module,
                                    inputs.oracle,
                                    *value,
                                    iid,
                                ));
                                st_mfids.sort_unstable_by_key(|f| f.raw());
                                st_mfids.dedup();
                                for mfid in st_mfids {
                                    if matches!(inst.op, Op::StoreOwnPropDyn { .. })
                                        && locked_non_cfg_props.contains(&AccessorKey {
                                            class_site: *cls_site,
                                            placement: Placement::Static,
                                            prop: ksym,
                                        })
                                    {
                                        uninterrupted_same_block_classes.clear();
                                    }
                                    if sdk_base_class_sites.contains(cls_site) {
                                        bind_sdk_func(
                                            &mut sdk_func_class_site,
                                            &mut ambiguous_sdk_funcs,
                                            mfid,
                                            *cls_site,
                                        );
                                        direct_sdk_member_funcs.insert(mfid);
                                    }
                                }
                            } else if !direct_view_member_funcs.is_empty()
                                && !definitely_not_callable(module, peeled.mov(*value))
                                && peel_closure_func_with_policy(
                                    module,
                                    pmval,
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                )
                                .is_none()
                            {
                                for mfid in erek_taint::gap::resolve_callback_funcs(
                                    module,
                                    inputs.oracle,
                                    *value,
                                    iid,
                                ) {
                                    if !matches!(
                                        module.func(mfid).map(|f| f.kind),
                                        Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                    ) {
                                        raw_non_view_funcs.insert(mfid);
                                    }
                                }
                            }
                            if !is_sdk_proto
                                && let Some(pf) = proto_may_cls
                                    .get(object)
                                    .or_else(|| proto_may_cls.get(&pobj))
                            {
                                if let Some(ksym) = ksym_opt {
                                    let is_dunder_proto =
                                        module.sym.resolve(ksym) == Some("__proto__");
                                    let mut may_mfids: Vec<FuncId> = Vec::new();
                                    if !is_dunder_proto {
                                        if let Some(mfid) = peel_closure_func_with_policy(
                                            module,
                                            pmval,
                                            CarrierPolicy::METHOD_OR_CLOSURE,
                                        ) {
                                            may_mfids.push(mfid);
                                        }
                                        may_mfids.extend(erek_taint::gap::resolve_callback_funcs(
                                            module,
                                            inputs.oracle,
                                            *value,
                                            iid,
                                        ));
                                        may_mfids.sort_unstable_by_key(|f| f.raw());
                                        may_mfids.dedup();
                                    }
                                    let pf_has_non_view = pf.may_escaped_or_unknown
                                        || pf.saturated_classes
                                        || pf.sites.iter().any(|s| !view_class_sites.contains(s));
                                    if pf_has_non_view {
                                        for &mfid in &may_mfids {
                                            if !matches!(
                                                module.func(mfid).map(|f| f.kind),
                                                Some(
                                                    FunctionKind::Arrow | FunctionKind::AsyncArrow
                                                )
                                            ) {
                                                raw_non_view_funcs.insert(mfid);
                                            }
                                        }
                                    }
                                    for &cls_site in &pf.sites {
                                        own_inst_overrides.insert((cls_site, ksym));
                                        for &mfid in &may_mfids {
                                            push_method(
                                                &mut inst_methods_by_class,
                                                cls_site,
                                                ksym,
                                                mfid,
                                            );
                                            if view_class_sites.contains(&cls_site) {
                                                bind_view_func(
                                                    &mut view_func_class_sites,
                                                    &mut saturated_view_funcs,
                                                    mfid,
                                                    cls_site,
                                                );
                                                direct_view_member_funcs.insert(mfid);
                                            }
                                        }
                                        if is_dunder_proto {
                                            proto_mutated_classes.insert(cls_site);
                                            dyn_overridden_classes.insert(cls_site);
                                        }
                                    }
                                    if pf.may_escaped_or_unknown {
                                        escaped_proto_overrides.insert(ksym);
                                        for &mfid in &may_mfids {
                                            push_sym_func(
                                                &mut escaped_proto_methods_by_sym,
                                                ksym,
                                                mfid,
                                            );
                                            if has_any_escaped_view {
                                                escaped_proto_bound_funcs.insert(mfid);
                                                direct_view_member_funcs.insert(mfid);
                                            }
                                        }
                                        if is_dunder_proto {
                                            escaped_proto_mutated = true;
                                            escaped_dyn_overridden = true;
                                        }
                                        if !pf.sites.is_empty() {
                                            shadowed_sdk_view_methods.insert(ksym);
                                            if is_dunder_proto {
                                                global_proto_mutated = true;
                                                all_sdk_view_methods_shadowed = true;
                                            }
                                        }
                                    }
                                    if pf.saturated_classes {
                                        shadowed_sdk_view_methods.insert(ksym);
                                        for &mfid in &may_mfids {
                                            push_sym_func(
                                                &mut saturated_proto_methods_by_sym,
                                                ksym,
                                                mfid,
                                            );
                                            if !view_class_sites.is_empty() {
                                                saturated_view_funcs.insert(mfid);
                                                direct_view_member_funcs.insert(mfid);
                                            }
                                        }
                                        if is_dunder_proto {
                                            global_proto_mutated = true;
                                            all_sdk_view_methods_shadowed = true;
                                        }
                                    }
                                } else {
                                    for &cls_site in &pf.sites {
                                        dyn_overridden_classes.insert(cls_site);
                                        proto_mutated_classes.insert(cls_site);
                                    }
                                    if pf.may_escaped_or_unknown {
                                        escaped_dyn_overridden = true;
                                        escaped_proto_mutated = true;
                                        if !pf.sites.is_empty() {
                                            all_sdk_view_methods_shadowed = true;
                                            global_proto_mutated = true;
                                        }
                                    }
                                    if pf.saturated_classes {
                                        all_sdk_view_methods_shadowed = true;
                                        global_proto_mutated = true;
                                    }
                                }
                            }
                            let prop_s = ksym_opt.and_then(|ks| module.sym.resolve(ks));
                            if matches!(prop_s, Some("prototype" | "__proto__")) {
                                let sat = saturated_val_cls.contains(object)
                                    || saturated_val_cls.contains(&pobj);
                                let unk = may_unknown_cls.contains(object)
                                    || may_unknown_cls.contains(&pobj);
                                if let Some(cs) = val_cls
                                    .get(object)
                                    .or_else(|| val_cls.get(&pobj))
                                    .filter(|v| !v.is_empty())
                                {
                                    for &cls_site in cs {
                                        proto_mutated_classes.insert(cls_site);
                                        if prop_s == Some("prototype") {
                                            dyn_overridden_classes.insert(cls_site);
                                        }
                                    }
                                    if sat {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                    } else if unk {
                                        global_proto_mutated = true;
                                        all_sdk_view_methods_shadowed = true;
                                        escaped_proto_mutated = true;
                                        if prop_s == Some("prototype") {
                                            escaped_dyn_overridden = true;
                                        }
                                    }
                                } else if sat {
                                    global_proto_mutated = true;
                                    all_sdk_view_methods_shadowed = true;
                                } else if prop_s == Some("prototype")
                                    && !is_confirmed_non_class_ctor(peeled, module, *object)
                                {
                                    escaped_proto_mutated = true;
                                    escaped_dyn_overridden = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if self.escaped_cls.all_escaped {
            if escaped_proto_mutated {
                global_proto_mutated = true;
            }
            if escaped_dyn_overridden {
                all_sdk_view_methods_shadowed = true;
            }
        }

        for &mf in &direct_view_member_funcs {
            if raw_non_view_funcs.contains(&mf) {
                non_view_owned_funcs.insert(mf);
                if sdk_func_class_site
                    .get(&mf)
                    .is_some_and(|cs| view_class_sites.contains(cs))
                {
                    ambiguous_sdk_funcs.insert(mf);
                }
            }
        }

        // Close `sdk_func_class_site`, `view_func_class_sites`, `escaped_proto_bound_funcs`,
        // and `non_view_owned_funcs` over lexically nested closures (including composite literal
        // `ConstMethodIndex` children of `non_view_owned_funcs`).
        let non_view_const_methods = (!non_view_owned_funcs.is_empty())
            .then(|| erek_ir::consts::ConstMethodIndex::build(&module.consts));
        let mut visited_non_view_consts = BitSet::new(module.consts.len());
        let mut work = Worklist::<u32>::with_domain(module.functions.len());
        let mut init_sdk_fns: Vec<FuncId> = sdk_func_class_site
            .keys()
            .copied()
            .chain(view_func_class_sites.keys().copied())
            .chain(saturated_view_funcs.iter().copied())
            .chain(escaped_proto_bound_funcs.iter().copied())
            .chain(non_view_owned_funcs.iter().copied())
            .collect();
        init_sdk_fns.sort_unstable_by_key(|f| f.raw());
        init_sdk_fns.dedup();
        for f in init_sdk_fns {
            work.push(f.raw());
        }
        while let Some(raw_sf) = work.pop() {
            let sf = FuncId::new(raw_sf);
            let sdk_cs_opt = sdk_func_class_site.get(&sf).copied();
            let sf_ambig = ambiguous_sdk_funcs.contains(&sf);
            let sf_v_sat = saturated_view_funcs.contains(&sf);
            let sf_v_esc = escaped_proto_bound_funcs.contains(&sf);
            let sf_non_view = non_view_owned_funcs.contains(&sf);
            let sf_v_owners = view_func_class_sites.get(&sf).cloned().unwrap_or_default();
            let enc_ctor = ctor_of_sdk_func.get(&sf).copied();
            let Some(sfd) = module.func(sf) else { continue };
            for &b in &sfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if sf_non_view
                        && !matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_))
                        && let Some(cm) = non_view_const_methods.as_ref()
                    {
                        let mut visit_cid = |cid: ConstId| {
                            let cidx = cid.index();
                            if !visited_non_view_consts.contains(cidx) {
                                visited_non_view_consts.set(cidx);
                                for &nf in cm.get(cid) {
                                    let inherits_this = !direct_view_member_funcs.contains(&nf)
                                        || matches!(
                                            module.func(nf).map(|f| f.kind),
                                            Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                        );
                                    if inherits_this && non_view_owned_funcs.insert(nf) {
                                        ambiguous_sdk_funcs.insert(nf);
                                        work.push(nf.raw());
                                    }
                                }
                            }
                        };
                        inst.op.for_each_const_id(&mut visit_cid);
                        inst.op.for_each_operand(|ov| {
                            if let Some(ValueDef::Const(cid)) = module.value(ov).map(|v| v.def) {
                                visit_cid(cid);
                            }
                        });
                    }
                    let nested = match &inst.op {
                        Op::DefineFunc { body, .. } => Some(*body),
                        Op::AllocClosure { func }
                        | Op::CreateGenerator { func }
                        | Op::CreateAsyncGenerator { func } => {
                            peel_closure_func(module, peeled.get(*func))
                        }
                        _ => None,
                    };
                    if let Some(nf) = nested {
                        let mut changed = false;
                        if let Some(cs) = sdk_cs_opt {
                            let prev_sdk = sdk_func_class_site.get(&nf).copied();
                            let prev_ambig = ambiguous_sdk_funcs.contains(&nf);
                            bind_sdk_func(
                                &mut sdk_func_class_site,
                                &mut ambiguous_sdk_funcs,
                                nf,
                                cs,
                            );
                            if sf_ambig {
                                ambiguous_sdk_funcs.insert(nf);
                            }
                            if sdk_func_class_site.get(&nf).copied() != prev_sdk
                                || ambiguous_sdk_funcs.contains(&nf) != prev_ambig
                            {
                                changed = true;
                            }
                        }
                        if !sf_v_owners.is_empty() || sf_v_sat {
                            let prev_len = view_func_class_sites.get(&nf).map_or(0, Vec::len);
                            let prev_sat = saturated_view_funcs.contains(&nf);
                            for &vcs in &sf_v_owners {
                                bind_view_func(
                                    &mut view_func_class_sites,
                                    &mut saturated_view_funcs,
                                    nf,
                                    vcs,
                                );
                            }
                            if sf_v_sat {
                                saturated_view_funcs.insert(nf);
                            }
                            if view_func_class_sites.get(&nf).map_or(0, Vec::len) != prev_len
                                || saturated_view_funcs.contains(&nf) != prev_sat
                            {
                                changed = true;
                            }
                        }
                        if sf_v_esc && escaped_proto_bound_funcs.insert(nf) {
                            changed = true;
                        }
                        if sf_non_view {
                            let inherits_this = !direct_view_member_funcs.contains(&nf)
                                || matches!(
                                    module.func(nf).map(|f| f.kind),
                                    Some(FunctionKind::Arrow | FunctionKind::AsyncArrow)
                                );
                            if inherits_this && non_view_owned_funcs.insert(nf) {
                                ambiguous_sdk_funcs.insert(nf);
                                changed = true;
                            }
                        }
                        if let Some(cf) = enc_ctor
                            && module.func(nf).is_some_and(|nfd| {
                                matches!(nfd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
                            })
                            && !ctor_of_sdk_func.contains_key(&nf)
                        {
                            ctor_of_sdk_func.insert(nf, cf);
                            changed = true;
                        }
                        if changed {
                            work.push(nf.raw());
                        }
                    }
                }
            }
        }

        // Compute valid `this` values across `sdk_func_class_site` and check instance-field
        // arrow/callable assignments (`this.onPropChanged = (p) => ...` or `this.declareWatch = evil`).
        let mut valid_sdk_this: HashMap<FuncId, HashSet<ValueId>> = HashMap::new();
        let mut this_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut non_this_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut unmapped_any_this_slots: HashSet<(ClassId, LexEnvKind, u16)> = HashSet::new();
        let mut unmapped_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)> = HashSet::new();

        let mut tracked_this_fns_sorted: Vec<FuncId> = sdk_func_class_site
            .keys()
            .copied()
            .chain(view_func_class_sites.keys().copied())
            .chain(saturated_view_funcs.iter().copied())
            .chain(escaped_proto_bound_funcs.iter().copied())
            .collect();
        tracked_this_fns_sorted.sort_unstable_by_key(|f| f.raw());
        tracked_this_fns_sorted.dedup();

        let mut mixed_view_this_seeds: HashSet<(FuncId, ValueId)> = HashSet::new();
        for &sf in &tracked_this_fns_sorted {
            let Some(sfd) = module.func(sf) else { continue };
            if raw_non_view_funcs.contains(&sf)
                && !direct_view_member_funcs.contains(&sf)
                && !direct_sdk_member_funcs.contains(&sf)
            {
                continue;
            }
            let sf_non_view = non_view_owned_funcs.contains(&sf);
            let sf_super_may_non_self = sf_non_view
                || saturated_view_funcs.contains(&sf)
                || escaped_proto_bound_funcs.contains(&sf)
                || view_func_class_sites.get(&sf).is_some_and(|cs_list| {
                    cs_list
                        .iter()
                        .any(|cs| self.non_self_return_class_sites.contains(cs))
                })
                || sdk_func_class_site
                    .get(&sf)
                    .is_some_and(|cs| self.non_self_return_class_sites.contains(cs));
            let tset = valid_sdk_this.entry(sf).or_default();
            if (direct_sdk_member_funcs.contains(&sf)
                || direct_view_member_funcs.contains(&sf)
                || !matches!(sfd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow))
                && let ParamBinding::Precise {
                    this_slot: Some(ts),
                    ..
                } = param_binding(module, sf)
                && let Some(&tp) = sfd.params.get(ts)
            {
                if sf_non_view {
                    mixed_view_this_seeds.insert((sf, tp));
                } else {
                    tset.insert(tp);
                }
            }
            for &b in &sfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(inst) = module.inst(iid)
                        && matches!(
                            inst.op,
                            Op::Call {
                                kind: CallKind::Super
                                    | CallKind::SuperForwardAllArgs
                                    | CallKind::SuperSpread
                                    | CallKind::SuperArrow,
                                ..
                            }
                        )
                        && let Some(sr) = inst.result
                    {
                        if sf_super_may_non_self {
                            mixed_view_this_seeds.insert((sf, sr));
                        } else {
                            tset.insert(sr);
                        }
                    }
                }
            }
        }

        // Exact sparse worklist solver over the finite monotone `(may_this, may_non_this)` lattice
        // (`Unvisited (false, false) < ValidThis (true, false) < NonThis (_, true)`, `#166`):
        // - Pre-indexes `this_carriers` (`0..this_carriers.len()`) by `(FuncId, ValueId)` (and
        //   peeled `peel_movs` root) and `(eid, slot)` into deterministic reader lists.
        // - Drives `erek_ir::collections::Worklist<u32>` to exact mathematical fixed point with
        //   zero step-cap truncation (`O(|this_carriers| + |active_edges|)`).
        // - Uses `valid_sdk_this` (`may_this && !may_non_this`) for definite-`this` method
        //   attachment while checking `any_may_this` (`may_this` on any `Phi` / `LexVar` arm)
        //   when recording `own_inst_overrides`, so a view bookkeeping method stored through
        //   `Phi(this, other)` is never falsely sealed as a no-op.
        let mut seed_this: HashSet<(FuncId, ValueId)> = HashSet::new();
        for (&sf, vals) in &valid_sdk_this {
            for &v in vals {
                seed_this.insert((sf, v));
            }
        }

        let mut sdk_fn_set: HashSet<FuncId> = tracked_this_fns_sorted.iter().copied().collect();
        let mut conflicting_non_this_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut unmapped_conflicting_non_this_slots: HashSet<(ClassId, LexEnvKind, u16)> =
            HashSet::new();
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == harness_func
                || fd.role == erek_ir::FuncRole::SyntheticHarness
                || sdk_fn_set.contains(&fid)
                || fd.blocks.is_empty()
            {
                continue;
            }
            let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
            for &b in &fd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Op::PutLexVar {
                        slot, value, kind, ..
                    } = &inst.op
                        && *kind != LexEnvKind::Patch
                        && !peeled.is_nullish(module, *value)
                    {
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            let sk = (f_cid, *kind, *slot);
                            unmapped_non_this_slots.insert(sk);
                            unmapped_conflicting_non_this_slots.insert(sk);
                        } else {
                            for &eid in eids {
                                non_this_lex_slots.insert((eid, *slot));
                                conflicting_non_this_lex_slots.insert((eid, *slot));
                            }
                        }
                    }
                }
            }
        }
        let _ = &mut sdk_fn_set;

        let mut this_carriers: Vec<(FuncId, ClassId, InstId)> = Vec::new();
        let mut derived_this_vals: HashSet<(FuncId, ValueId)> = mixed_view_this_seeds.clone();
        let mut stored_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut val_readers: DetHashMap<(FuncId, ValueId), Vec<u32>> = DetHashMap::default();
        let mut lex_readers: DetHashMap<(u32, u16), Vec<u32>> = DetHashMap::default();
        let mut slot_get_readers: DetHashMap<(ClassId, LexEnvKind, u16), Vec<u32>> =
            DetHashMap::default();

        let push_reader = |list: &mut Vec<u32>, ci: u32| {
            if list.last() != Some(&ci) {
                list.push(ci);
            }
        };
        let mut add_val_reader = |sf: FuncId, v: ValueId, ci: u32| {
            push_reader(val_readers.entry((sf, v)).or_default(), ci);
            let pv = peeled.mov(v);
            if pv != v {
                push_reader(val_readers.entry((sf, pv)).or_default(), ci);
            }
        };

        let mut empty_eids_get_seeds: Vec<(FuncId, ValueId)> = Vec::new();
        for &sf in &tracked_this_fns_sorted {
            let Some(sfd) = module.func(sf) else { continue };
            let sf_cid = links.func_class(sf).unwrap_or(sfd.class_id);
            for &b in &sfd.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Mov { src }
                        | Op::ThrowUndefinedIfHole { value: src, .. }
                        | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                            if let Some(r) = inst.result
                                && let Ok(ci) = u32::try_from(this_carriers.len())
                            {
                                this_carriers.push((sf, sf_cid, iid));
                                add_val_reader(sf, *src, ci);
                                if !seed_this.contains(&(sf, r)) {
                                    derived_this_vals.insert((sf, r));
                                }
                            }
                        }
                        Op::Phi { entries } => {
                            if let Some(r) = inst.result
                                && !entries.is_empty()
                                && let Ok(ci) = u32::try_from(this_carriers.len())
                            {
                                this_carriers.push((sf, sf_cid, iid));
                                for e in entries {
                                    if e.value != r {
                                        add_val_reader(sf, e.value, ci);
                                    }
                                }
                                if !seed_this.contains(&(sf, r)) {
                                    derived_this_vals.insert((sf, r));
                                }
                            }
                        }
                        Op::PutLexVar {
                            slot, value, kind, ..
                        } if *kind != LexEnvKind::Patch => {
                            if let Ok(ci) = u32::try_from(this_carriers.len()) {
                                this_carriers.push((sf, sf_cid, iid));
                                add_val_reader(sf, *value, ci);
                            }
                            if !peeled.is_nullish(module, *value) {
                                for &eid in lex_env.env_ids_at(iid) {
                                    stored_lex_slots.insert((eid, *slot));
                                }
                            }
                        }
                        Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                            if let Some(r) = inst.result
                                && let Ok(ci) = u32::try_from(this_carriers.len())
                            {
                                this_carriers.push((sf, sf_cid, iid));
                                let eids = lex_env.env_ids_at(iid);
                                let slot_key = (sf_cid, *kind, *slot);
                                push_reader(slot_get_readers.entry(slot_key).or_default(), ci);
                                if eids.is_empty() {
                                    empty_eids_get_seeds.push((sf, r));
                                } else {
                                    for &eid in eids {
                                        push_reader(
                                            lex_readers.entry((eid, *slot)).or_default(),
                                            ci,
                                        );
                                    }
                                }
                                if !seed_this.contains(&(sf, r)) {
                                    derived_this_vals.insert((sf, r));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut may_this: HashSet<(FuncId, ValueId)> = seed_this.clone();
        let mut any_may_this: HashSet<(FuncId, ValueId)> = seed_this.clone();
        any_may_this.extend(mixed_view_this_seeds.iter().copied());
        let mut any_this_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut any_record_this_slots: HashSet<(ClassId, LexEnvKind, u16)> = HashSet::new();
        let mut may_non_this: HashSet<(FuncId, ValueId)> = mixed_view_this_seeds;
        let mut empty_eids_get_set: HashSet<(FuncId, ValueId)> = HashSet::new();
        for (sf, r) in empty_eids_get_seeds {
            empty_eids_get_set.insert((sf, r));
            may_non_this.insert((sf, r));
        }

        let val_is_in_set = |set: &HashSet<(FuncId, ValueId)>, sf: FuncId, v: ValueId| -> bool {
            let pv = peeled.mov(v);
            set.contains(&(sf, v)) || set.contains(&(sf, pv))
        };
        let val_is_may_non_this =
            |may_non_this: &HashSet<(FuncId, ValueId)>, sf: FuncId, v: ValueId| -> bool {
                let pv = peeled.mov(v);
                if seed_this.contains(&(sf, v)) || seed_this.contains(&(sf, pv)) {
                    return false;
                }
                if may_non_this.contains(&(sf, v)) || may_non_this.contains(&(sf, pv)) {
                    return true;
                }
                !derived_this_vals.contains(&(sf, pv))
            };

        let mut worklist = Worklist::<u32>::with_domain(this_carriers.len());
        for idx_u in 0..this_carriers.len() {
            if let Ok(ci) = u32::try_from(idx_u) {
                worklist.push(ci);
            }
        }

        let wake_val = |key: (FuncId, ValueId),
                        val_readers: &DetHashMap<(FuncId, ValueId), Vec<u32>>,
                        wl: &mut Worklist<u32>| {
            if let Some(readers) = val_readers.get(&key) {
                wl.extend(readers.iter().copied());
            }
        };

        while let Some(ci) = worklist.pop() {
            let Some(&(sf, sf_cid, iid)) = this_carriers.get(ci as usize) else {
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
                        if val_is_in_set(&may_this, sf, *src) {
                            val_changed |= may_this.insert((sf, r));
                        }
                        if val_is_in_set(&any_may_this, sf, *src) {
                            val_changed |= any_may_this.insert((sf, r));
                        }
                        if val_is_may_non_this(&may_non_this, sf, *src) {
                            val_changed |= may_non_this.insert((sf, r));
                        }
                        if val_changed {
                            wake_val((sf, r), &val_readers, &mut worklist);
                        }
                    }
                }
                Op::Phi { entries } => {
                    if let Some(r) = inst.result
                        && !entries.is_empty()
                    {
                        let mut val_changed = false;
                        for e in entries {
                            if e.value == r {
                                continue;
                            }
                            if val_is_in_set(&may_this, sf, e.value) {
                                val_changed |= may_this.insert((sf, r));
                            }
                            if val_is_in_set(&any_may_this, sf, e.value) {
                                val_changed |= any_may_this.insert((sf, r));
                            }
                            if val_is_may_non_this(&may_non_this, sf, e.value) {
                                val_changed |= may_non_this.insert((sf, r));
                            }
                        }
                        if val_changed {
                            wake_val((sf, r), &val_readers, &mut worklist);
                        }
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if *kind != LexEnvKind::Patch => {
                    if peeled.is_nullish(module, *value) {
                        continue;
                    }
                    let is_t = val_is_in_set(&may_this, sf, *value);
                    let is_any_t = val_is_in_set(&any_may_this, sf, *value);
                    let is_non_t = val_is_may_non_this(&may_non_this, sf, *value);
                    if is_t || is_any_t || is_non_t {
                        let slot_key = (sf_cid, *kind, *slot);
                        if (is_t || is_any_t)
                            && any_record_this_slots.insert(slot_key)
                            && let Some(readers) = slot_get_readers.get(&slot_key)
                        {
                            worklist.extend(readers.iter().copied());
                        }
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            let mut slot_changed = false;
                            if is_t || is_any_t {
                                slot_changed |= unmapped_any_this_slots.insert(slot_key);
                            }
                            if is_non_t {
                                slot_changed |= unmapped_non_this_slots.insert(slot_key);
                                if !is_t && !is_any_t {
                                    slot_changed |=
                                        unmapped_conflicting_non_this_slots.insert(slot_key);
                                }
                            }
                            if slot_changed && let Some(readers) = slot_get_readers.get(&slot_key) {
                                worklist.extend(readers.iter().copied());
                            }
                        } else {
                            for &eid in eids {
                                let key = (eid, *slot);
                                let mut slot_changed = false;
                                if is_t {
                                    slot_changed |= this_lex_slots.insert(key);
                                }
                                if is_any_t {
                                    slot_changed |= any_this_lex_slots.insert(key);
                                }
                                if is_non_t {
                                    slot_changed |= non_this_lex_slots.insert(key);
                                    if !is_t && !is_any_t {
                                        slot_changed |= conflicting_non_this_lex_slots.insert(key);
                                    }
                                }
                                if slot_changed && let Some(readers) = lex_readers.get(&key) {
                                    worklist.extend(readers.iter().copied());
                                }
                            }
                        }
                    }
                }
                Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                    if let Some(r) = inst.result {
                        let eids = lex_env.env_ids_at(iid);
                        let slot_key = (sf_cid, *kind, *slot);
                        let mut val_changed = false;
                        if eids.is_empty() {
                            if any_record_this_slots.contains(&slot_key) {
                                val_changed |= any_may_this.insert((sf, r));
                            }
                            val_changed |= may_non_this.insert((sf, r));
                        } else {
                            if !unmapped_non_this_slots.contains(&slot_key)
                                && eids
                                    .iter()
                                    .all(|&eid| this_lex_slots.contains(&(eid, *slot)))
                            {
                                val_changed |= may_this.insert((sf, r));
                            }
                            if unmapped_any_this_slots.contains(&slot_key)
                                || eids
                                    .iter()
                                    .any(|&eid| any_this_lex_slots.contains(&(eid, *slot)))
                            {
                                val_changed |= any_may_this.insert((sf, r));
                            }
                            if unmapped_non_this_slots.contains(&slot_key)
                                || eids.iter().any(|&eid| {
                                    non_this_lex_slots.contains(&(eid, *slot))
                                        || !stored_lex_slots.contains(&(eid, *slot))
                                })
                            {
                                val_changed |= may_non_this.insert((sf, r));
                            }
                        }
                        if val_changed {
                            wake_val((sf, r), &val_readers, &mut worklist);
                        }
                    }
                }
                _ => {}
            }
        }

        for &(sf, v) in &may_this {
            if !may_non_this.contains(&(sf, v)) {
                valid_sdk_this.entry(sf).or_default().insert(v);
            }
        }

        // Post-fixed-point positive `pos_may_this` pass excluding lexical slots poisoned by
        // conflicting pure-non-`this` `PutLexVar` stores (order-independent!).
        for &(sf, sf_cid, iid) in &this_carriers {
            if let Some(Op::PutLexVar {
                slot, value, kind, ..
            }) = module.inst(iid).map(|i| &i.op)
                && *kind != LexEnvKind::Patch
                && !peeled.is_nullish(module, *value)
                && !val_is_in_set(&any_may_this, sf, *value)
                && val_is_may_non_this(&may_non_this, sf, *value)
            {
                let eids = lex_env.env_ids_at(iid);
                if eids.is_empty() {
                    unmapped_conflicting_non_this_slots.insert((sf_cid, *kind, *slot));
                } else {
                    for &eid in eids {
                        conflicting_non_this_lex_slots.insert((eid, *slot));
                    }
                }
            }
        }
        let pos_may_this: HashSet<(FuncId, ValueId)> = if conflicting_non_this_lex_slots.is_empty()
            && unmapped_conflicting_non_this_slots.is_empty()
        {
            any_may_this.clone()
        } else {
            let mut p_may: HashSet<(FuncId, ValueId)> = seed_this.clone();
            for &kv in &any_may_this {
                if derived_this_vals.contains(&kv)
                    && !matches!(
                        module.value(kv.1).and_then(|v| match v.def {
                            erek_ir::ValueDef::Inst(di) => module.inst(di).map(|i| &i.op),
                            _ => None,
                        }),
                        Some(
                            Op::Mov { .. }
                                | Op::ThrowUndefinedIfHole { .. }
                                | Op::ThrowUndefinedIfHoleWithName { .. }
                                | Op::Phi { .. }
                                | Op::GetLexVar { .. }
                        )
                    )
                {
                    p_may.insert(kv);
                }
            }
            let mut p_lex: HashSet<(u32, u16)> = HashSet::new();
            let mut p_rec: HashSet<(ClassId, LexEnvKind, u16)> = HashSet::new();
            let mut p_unmap: HashSet<(ClassId, LexEnvKind, u16)> = HashSet::new();
            for idx_u in 0..this_carriers.len() {
                if let Ok(ci) = u32::try_from(idx_u) {
                    worklist.push(ci);
                }
            }
            while let Some(ci) = worklist.pop() {
                let Some(&(sf, sf_cid, iid)) = this_carriers.get(ci as usize) else {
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
                            && val_is_in_set(&p_may, sf, *src)
                            && p_may.insert((sf, r))
                        {
                            wake_val((sf, r), &val_readers, &mut worklist);
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result
                            && entries
                                .iter()
                                .any(|e| e.value != r && val_is_in_set(&p_may, sf, e.value))
                            && p_may.insert((sf, r))
                        {
                            wake_val((sf, r), &val_readers, &mut worklist);
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch && !peeled.is_nullish(module, *value) => {
                        if !val_is_in_set(&p_may, sf, *value) {
                            continue;
                        }
                        let slot_key = (sf_cid, *kind, *slot);
                        if !unmapped_conflicting_non_this_slots.contains(&slot_key)
                            && p_rec.insert(slot_key)
                            && let Some(readers) = slot_get_readers.get(&slot_key)
                        {
                            worklist.extend(readers.iter().copied());
                        }
                        let eids = lex_env.env_ids_at(iid);
                        if eids.is_empty() {
                            if !unmapped_conflicting_non_this_slots.contains(&slot_key)
                                && p_unmap.insert(slot_key)
                                && let Some(readers) = slot_get_readers.get(&slot_key)
                            {
                                worklist.extend(readers.iter().copied());
                            }
                        } else {
                            for &eid in eids {
                                let key = (eid, *slot);
                                if !conflicting_non_this_lex_slots.contains(&key)
                                    && p_lex.insert(key)
                                    && let Some(readers) = lex_readers.get(&key)
                                {
                                    worklist.extend(readers.iter().copied());
                                }
                            }
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            let slot_key = (sf_cid, *kind, *slot);
                            if unmapped_conflicting_non_this_slots.contains(&slot_key) {
                                continue;
                            }
                            let eids = lex_env.env_ids_at(iid);
                            let hit = if eids.is_empty() {
                                p_rec.contains(&slot_key)
                            } else {
                                p_unmap.contains(&slot_key)
                                    || eids.iter().any(|&eid| {
                                        p_lex.contains(&(eid, *slot))
                                            && !conflicting_non_this_lex_slots
                                                .contains(&(eid, *slot))
                                    })
                            };
                            if hit && p_may.insert((sf, r)) {
                                wake_val((sf, r), &val_readers, &mut worklist);
                            }
                        }
                    }
                    _ => {}
                }
            }
            p_may
        };

        for &sf in &tracked_this_fns_sorted {
            let v_sat = saturated_view_funcs.contains(&sf);
            let v_esc = escaped_proto_bound_funcs.contains(&sf);
            let v_owners = view_func_class_sites
                .get(&sf)
                .map_or(&[][..], Vec::as_slice);
            if v_owners.is_empty() && !v_sat && !v_esc {
                continue;
            }
            let Some(sfd) = module.func(sf) else { continue };
            for &b in &sfd.blocks {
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
                        }
                        | Op::DefineMethod {
                            object,
                            name,
                            func: value,
                            ..
                        } => {
                            let po = peeled.mov(*object);
                            let on_this = valid_sdk_this
                                .get(&sf)
                                .is_some_and(|s| s.contains(object) || s.contains(&po));
                            let on_may_this = on_this
                                || may_this.contains(&(sf, *object))
                                || may_this.contains(&(sf, po))
                                || any_may_this.contains(&(sf, *object))
                                || any_may_this.contains(&(sf, po))
                                || empty_eids_get_set.contains(&(sf, *object))
                                || empty_eids_get_set.contains(&(sf, po));
                            if on_may_this
                                && module
                                    .sym
                                    .resolve(*name)
                                    .is_some_and(is_modeled_sdk_view_method_name)
                                && !definitely_not_callable(module, peeled.mov(*value))
                            {
                                for &vcs in v_owners {
                                    own_inst_overrides.insert((vcs, *name));
                                }
                                if v_sat {
                                    shadowed_sdk_view_methods.insert(*name);
                                }
                                if v_esc {
                                    escaped_proto_overrides.insert(*name);
                                }
                            }
                            if on_may_this {
                                for mf in erek_taint::gap::resolve_callback_funcs(
                                    module,
                                    inputs.oracle,
                                    *value,
                                    iid,
                                ) {
                                    for &vcs in v_owners {
                                        push_method(&mut inst_methods_by_class, vcs, *name, mf);
                                    }
                                    if v_sat {
                                        push_sym_func(&mut saturated_view_prop_closures, *name, mf);
                                    }
                                    if v_esc {
                                        push_sym_func(&mut escaped_view_prop_closures, *name, mf);
                                    }
                                }
                            }
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            let po = peeled.mov(*object);
                            let on_this = valid_sdk_this
                                .get(&sf)
                                .is_some_and(|s| s.contains(object) || s.contains(&po));
                            let on_may_this = on_this
                                || may_this.contains(&(sf, *object))
                                || may_this.contains(&(sf, po))
                                || any_may_this.contains(&(sf, *object))
                                || any_may_this.contains(&(sf, po))
                                || empty_eids_get_set.contains(&(sf, *object))
                                || empty_eids_get_set.contains(&(sf, po));
                            let ksym_opt = const_string_sym(module, peeled.mov(*key));
                            if on_may_this && !definitely_not_callable(module, peeled.mov(*value)) {
                                if let Some(ksym) = ksym_opt {
                                    if module
                                        .sym
                                        .resolve(ksym)
                                        .is_some_and(is_modeled_sdk_view_method_name)
                                    {
                                        for &vcs in v_owners {
                                            own_inst_overrides.insert((vcs, ksym));
                                        }
                                        if v_sat {
                                            shadowed_sdk_view_methods.insert(ksym);
                                        }
                                        if v_esc {
                                            escaped_proto_overrides.insert(ksym);
                                        }
                                    }
                                } else {
                                    for &vcs in v_owners {
                                        dyn_overridden_classes.insert(vcs);
                                    }
                                    if v_sat {
                                        all_sdk_view_methods_shadowed = true;
                                    }
                                    if v_esc {
                                        escaped_dyn_overridden = true;
                                    }
                                }
                            }
                            if on_may_this && let Some(ksym) = ksym_opt {
                                for mf in erek_taint::gap::resolve_callback_funcs(
                                    module,
                                    inputs.oracle,
                                    *value,
                                    iid,
                                ) {
                                    for &vcs in v_owners {
                                        push_method(&mut inst_methods_by_class, vcs, ksym, mf);
                                    }
                                    if v_sat {
                                        push_sym_func(&mut saturated_view_prop_closures, ksym, mf);
                                    }
                                    if v_esc {
                                        push_sym_func(&mut escaped_view_prop_closures, ksym, mf);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if self.escaped_cls.all_escaped && escaped_dyn_overridden {
            all_sdk_view_methods_shadowed = true;
        }
        for list in inst_methods_by_class.values_mut() {
            list.sort_unstable_by_key(|f| f.raw());
            list.dedup();
        }
        for map in [
            &mut escaped_proto_methods_by_sym,
            &mut saturated_proto_methods_by_sym,
            &mut escaped_view_prop_closures,
            &mut saturated_view_prop_closures,
        ] {
            for list in map.values_mut() {
                list.sort_unstable_by_key(|f| f.raw());
                list.dedup();
            }
        }

        let any_may_view_this: HashSet<(FuncId, ValueId)> = pos_may_this
            .into_iter()
            .filter(|&(sf, _)| {
                view_func_class_sites.contains_key(&sf)
                    || saturated_view_funcs.contains(&sf)
                    || escaped_proto_bound_funcs.contains(&sf)
            })
            .collect();

        self.escaped_view_sites = escaped_view_sites;
        self.escaped_view_sites_saturated = escaped_view_sites_saturated;
        self.view_func_class_sites = view_func_class_sites;
        self.saturated_view_funcs = saturated_view_funcs;
        self.escaped_proto_bound_funcs = escaped_proto_bound_funcs;
        self.non_view_owned_funcs = non_view_owned_funcs;
        self.sdk_func_class_site = sdk_func_class_site;
        self.ambiguous_sdk_funcs = ambiguous_sdk_funcs;
        self.ctor_of_sdk_func = ctor_of_sdk_func;
        self.direct_sdk_member_funcs = direct_sdk_member_funcs;
        self.proto_mutated_classes = proto_mutated_classes;
        self.global_proto_mutated = global_proto_mutated;
        self.escaped_proto_overrides = escaped_proto_overrides;
        self.escaped_proto_mutated = escaped_proto_mutated;
        self.escaped_dyn_overridden = escaped_dyn_overridden;
        self.escaped_proto_methods_by_sym = escaped_proto_methods_by_sym;
        self.saturated_proto_methods_by_sym = saturated_proto_methods_by_sym;
        self.escaped_view_prop_closures = escaped_view_prop_closures;
        self.saturated_view_prop_closures = saturated_view_prop_closures;
        self.definite_own_inst_overrides = definite_own_inst_overrides;
        self.own_inst_overrides = own_inst_overrides;
        self.definite_method_sites = definite_method_sites;
        self.dyn_overridden_classes = dyn_overridden_classes;
        self.inst_methods_by_class = inst_methods_by_class;
        self.overflow_method_groups = overflow_method_groups;
        self.overflow_direct_groups = overflow_direct_groups;
        self.shadowed_sdk_view_methods = shadowed_sdk_view_methods;
        self.all_sdk_view_methods_shadowed = all_sdk_view_methods_shadowed;
        self.valid_sdk_this = valid_sdk_this;
        self.any_may_view_this = any_may_view_this;
        self.this_lex_slots = this_lex_slots;
        self.non_this_lex_slots = non_this_lex_slots;
        self.conflicting_non_this_lex_slots = conflicting_non_this_lex_slots;
        self.unmapped_non_this_slots = unmapped_non_this_slots;
        self.unmapped_conflicting_non_this_slots = unmapped_conflicting_non_this_slots;
    }
}
