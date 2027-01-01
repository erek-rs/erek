//! Reactive wrapper constructor/factory calls (`ObservedProperty*PU`, `SynchedProperty*`),
//! `addProvidedVar`, `ObservedObject.GetRawObject`, `LazyForEach.create`, `Context.animateTo`,
//! and root page registration call scanning.

use std::collections::{BTreeMap, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    AttachedClassAccessor, ContextProvideSite, DYNAMIC_CONTEXT_CHANNEL_SYM, DataSourceIterCall,
    ReactiveWrapperKind, ViewRenderCall, WrapperCallSite, WrapperMethodOp, WrapperMethodSite,
};
use erek_analysis::dataflow::{
    FieldKey, classify_dyn_prop_key, const_string_sym, definitely_not_callable,
};
use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::collections::DetHashMap;
use erek_ir::query::{CarrierPolicy, peel_closure_func_with_policy};
use erek_ir::{CallKind, FuncId, InstId, Module, Op, Sym, ValueDef, ValueId};

use super::accessors::{
    CollectedAccessors, PeeledVals, record_accessor_half_invalidation_seq,
    record_data_invalidation_seq,
};
use super::sdk_member_prop_bit;
use super::view_methods::{
    classify_confirmed_storage_recv, classify_wrapper_ctor_name, is_global_obj_val,
    is_view_prototype_val, resolve_clean_sdk_ident_peeled,
};
use super::{
    OhosChannelDomains, SDK_PROP_ANIMATE_TO, SDK_PROP_ANIMATE_TO_IMM, SDK_PROP_CREATE, SDK_PROP_GET,
};

pub(super) struct ScannedWrappersAndUi {
    pub(super) wrapper_calls: BTreeMap<InstId, WrapperCallSite>,
    pub(super) provide_calls_by_inst: BTreeMap<InstId, ContextProvideSite>,
    pub(super) providers_by_alias: BTreeMap<Sym, Vec<ContextProvideSite>>,
    pub(super) has_dynamic_provide_alias: bool,
    pub(super) wrapper_method_calls: BTreeMap<InstId, WrapperMethodSite>,
    pub(super) wrapper_method_loads: HashMap<InstId, ValueId>,
    pub(super) get_raw_object_calls: BTreeMap<InstId, ValueId>,
    pub(super) root_registration_calls: HashSet<InstId>,
    pub(super) route_factory_funcs: HashSet<FuncId>,
    pub(super) polyfill_reflect_set_calls: HashSet<InstId>,
    pub(super) animate_to_calls: HashMap<InstId, (ValueId, ValueId)>,
    pub(super) lazy_foreach_calls: HashMap<InstId, DataSourceIterCall>,
    pub(super) subscriber_manager_get_calls: HashSet<InstId>,
    pub(super) static_view_render_calls: HashMap<InstId, ViewRenderCall>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal reactive wrapper and UI call scanner over module/link/accessor state"
)]
pub(super) fn scan_wrappers_and_ui_calls(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    global_written_syms: &HashSet<Sym>,
    explicit_global_written_syms: &HashSet<Sym>,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    _view_class_sites: &HashSet<InstId>,
    channels: OhosChannelDomains,
    v2_decorator_bookkeeping_calls: &HashSet<InstId>,
    v2_define_property_inst_data_props: &[super::arkui_v2::DefinePropInstOverride],
    v2_define_property_static_overrides: &[(InstId, Sym)],
    v2_object_builtin_unmutated: bool,
    v2_object_proto_clean: bool,
    v2_objs_with_own_accessors: &erek_ir::collections::DetHashSet<ValueId>,
    acc_state: &mut CollectedAccessors,
) -> ScannedWrappersAndUi {
    let CollectedAccessors {
        ref proto_to_cls,
        ref view_related_funcs,
        ref class_accessor_funcs,
        ref mut class_accessors,
        ref mut attach_birth_seq,
        ref mut sealed_accessor_attach_insts,
        ref mut definite_accessor_attach_insts,
        ref mut opaque_inst_member_classes,
        ref mut named_invalidated_seq_by_cls,
        ref mut data_invalidated_seq_by_cls,
        ref mut unsealed_named_by_cls,
        ref mut unsealed_dyn_by_cls,
        ..
    } = *acc_state;
    for &(cs, prop) in v2_define_property_static_overrides {
        unsealed_named_by_cls.insert((cs, true, prop));
    }
    let mut pending_preloaded_attach_insts: HashSet<InstId> = HashSet::new();
    let mut preloaded_inst_accessors: DetHashMap<InstId, Vec<(InstId, Sym, bool, bool)>> =
        DetHashMap::default();
    for acc in class_accessors.iter() {
        if let Some(att_iid) = acc.attach_inst {
            pending_preloaded_attach_insts.insert(att_iid);
            if !acc.is_static {
                preloaded_inst_accessors.entry(att_iid).or_default().push((
                    acc.class_site,
                    acc.prop,
                    acc.getter.is_some(),
                    acc.setter.is_some(),
                ));
            }
        }
    }
    let mut preloaded_inst_data_props: DetHashMap<InstId, Vec<(InstId, Sym, bool)>> =
        DetHashMap::default();
    for ov in v2_define_property_inst_data_props {
        preloaded_inst_data_props
            .entry(ov.call_iid)
            .or_default()
            .push((ov.class_site, ov.prop, ov.is_definite_data));
    }
    let mut next_seq: u32 = 1;
    let mut wrapper_calls: BTreeMap<InstId, WrapperCallSite> = BTreeMap::new();
    let mut provide_calls_by_inst: BTreeMap<InstId, ContextProvideSite> = BTreeMap::new();
    let mut providers_by_alias: BTreeMap<Sym, Vec<ContextProvideSite>> = BTreeMap::new();
    let mut has_dynamic_provide_alias = false;
    let mut wrapper_method_calls: BTreeMap<InstId, WrapperMethodSite> = BTreeMap::new();
    let mut wrapper_method_loads: HashMap<InstId, ValueId> = HashMap::new();
    let mut get_raw_object_calls: BTreeMap<InstId, ValueId> = BTreeMap::new();
    let mut root_registration_calls: HashSet<InstId> = HashSet::new();
    let mut route_factory_funcs: HashSet<FuncId> = HashSet::new();
    let mut polyfill_reflect_set_calls: HashSet<InstId> = HashSet::new();
    let mut animate_to_calls: HashMap<InstId, (ValueId, ValueId)> = HashMap::new();
    let mut lazy_foreach_calls: HashMap<InstId, DataSourceIterCall> = HashMap::new();
    let mut subscriber_manager_get_calls: HashSet<InstId> = HashSet::new();
    let mut static_view_render_calls: HashMap<InstId, ViewRenderCall> = HashMap::new();

    // Precompute static member monkey-patching bits (`create`, `animateTo`,
    // `animateToImmediately`, `Get`) on non-fresh, non-user-class receivers so
    // `LazyForEach.create = evil` or `Context.animateTo = evil` stays conservative
    // while user `MyClass.create = fn` / `{ create: fn }` does not disable SDK modeling.
    let is_known_user_or_fresh_obj = |v: ValueId| -> bool {
        let pv = peeled.mov(v);
        ((val_cls.contains_key(&v)
            || val_cls.contains_key(&pv)
            || saturated_val_cls.contains(&v)
            || saturated_val_cls.contains(&pv))
            && !may_unknown_cls.contains(&v)
            && !may_unknown_cls.contains(&pv))
            || proto_to_cls.contains_key(&v)
            || proto_to_cls.contains_key(&pv)
            || matches!(
                module.value(pv).and_then(|val| match val.def {
                    ValueDef::Inst(oi) => module.inst(oi).map(|i| &i.op),
                    _ => None,
                }),
                Some(
                    Op::AllocObject { .. }
                        | Op::AllocArray { .. }
                        | Op::AllocClosure { .. }
                        | Op::CreateObjectWithExcludedKeys { .. }
                        | Op::DefineClass(_)
                        | Op::DefineSendableClass(_)
                )
            )
    };
    let mut shadowed_sdk_props = 0u8;
    let mark_sdk_root_dyn =
        |fid: FuncId, v: ValueId, mask: &mut u8| match resolve_clean_sdk_ident_peeled(
            peeled,
            module,
            links,
            global_written_syms,
            explicit_global_written_syms,
            fid,
            v,
        )
        .as_deref()
        {
            Some("Context") => *mask |= SDK_PROP_ANIMATE_TO | SDK_PROP_ANIMATE_TO_IMM,
            Some("LazyForEach") => {
                *mask |= SDK_PROP_CREATE;
            }
            Some(s) if crate::generated::arkui_tables::classify_arkui_view_base(s).is_some() => {
                *mask |= SDK_PROP_CREATE;
            }
            Some("SubscriberManager") => *mask |= SDK_PROP_GET,
            _ => {}
        };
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
                    } => {
                        let po = peeled.mov(*object);
                        if !is_global_obj_val(module, po)
                            && !is_known_user_or_fresh_obj(*object)
                            && !definitely_not_callable(module, peeled.mov(*value))
                            && let Some(bit) =
                                module.sym.resolve(*name).and_then(sdk_member_prop_bit)
                        {
                            shadowed_sdk_props |= bit;
                        }
                    }
                    Op::DefineMethod { object, name, .. } => {
                        if !is_global_obj_val(module, peeled.mov(*object))
                            && !is_known_user_or_fresh_obj(*object)
                            && let Some(bit) =
                                module.sym.resolve(*name).and_then(sdk_member_prop_bit)
                        {
                            shadowed_sdk_props |= bit;
                        }
                    }
                    Op::StorePropDyn { object, key, value }
                    | Op::StoreOwnPropDyn {
                        object, key, value, ..
                    } => {
                        if !is_global_obj_val(module, peeled.mov(*object))
                            && !is_known_user_or_fresh_obj(*object)
                        {
                            if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                                if !definitely_not_callable(module, peeled.mov(*value))
                                    && let Some(bit) =
                                        module.sym.resolve(ksym).and_then(sdk_member_prop_bit)
                                {
                                    shadowed_sdk_props |= bit;
                                }
                            } else {
                                mark_sdk_root_dyn(fid, *object, &mut shadowed_sdk_props);
                            }
                        }
                    }
                    Op::DefineGetterSetterByValue { obj, key, .. }
                    | Op::DeleteProp { object: obj, key } => {
                        if !is_global_obj_val(module, peeled.mov(*obj))
                            && !is_known_user_or_fresh_obj(*obj)
                        {
                            if let Some(ksym) = const_string_sym(module, peeled.mov(*key)) {
                                if let Some(bit) =
                                    module.sym.resolve(ksym).and_then(sdk_member_prop_bit)
                                {
                                    shadowed_sdk_props |= bit;
                                }
                            } else {
                                mark_sdk_root_dyn(fid, *obj, &mut shadowed_sdk_props);
                            }
                        }
                    }
                    Op::CopyDataProps { dst: obj, .. } | Op::SetObjectWithProto { obj, .. } => {
                        mark_sdk_root_dyn(fid, *obj, &mut shadowed_sdk_props);
                    }
                    Op::Call { callee, args, .. } if !args.is_empty() => {
                        let pcal = peeled.mov(*callee);
                        if let Some(ValueDef::Inst(ci)) = module.value(pcal).map(|v| v.def)
                            && let Some(Op::LoadProp { name, .. }) = module.inst(ci).map(|i| &i.op)
                        {
                            match module.sym.resolve(*name) {
                                Some("defineProperty" | "set") => {
                                    let target = args[0];
                                    if !is_global_obj_val(module, peeled.mov(target))
                                        && !is_known_user_or_fresh_obj(target)
                                    {
                                        if let Some(&k) = args.get(1)
                                            && let Some(ksym) =
                                                const_string_sym(module, peeled.mov(k))
                                        {
                                            if let Some(bit) = module
                                                .sym
                                                .resolve(ksym)
                                                .and_then(sdk_member_prop_bit)
                                            {
                                                shadowed_sdk_props |= bit;
                                            }
                                        } else {
                                            mark_sdk_root_dyn(fid, target, &mut shadowed_sdk_props);
                                        }
                                    }
                                }
                                Some("defineProperties" | "setPrototypeOf" | "assign") => {
                                    mark_sdk_root_dyn(fid, args[0], &mut shadowed_sdk_props);
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut uninterrupted_same_block_classes: HashSet<InstId> = HashSet::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            uninterrupted_same_block_classes.clear();
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if matches!(inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
                    uninterrupted_same_block_classes.insert(iid);
                    continue;
                }
                if !v2_decorator_bookkeeping_calls.contains(&iid)
                    && super::accessors::inst_may_interrupt_class_init_dominance(
                        module,
                        peeled,
                        inst,
                        v2_object_builtin_unmutated,
                        v2_object_proto_clean,
                        v2_objs_with_own_accessors,
                    )
                {
                    uninterrupted_same_block_classes.clear();
                }
                let was_preloaded_attach = pending_preloaded_attach_insts.remove(&iid);
                if was_preloaded_attach {
                    if definite_accessor_attach_insts.contains(&iid)
                        && let Some(entries) = preloaded_inst_accessors.get(&iid)
                    {
                        let inv_seq = next_seq;
                        next_seq = next_seq.saturating_add(1);
                        for &(cs, prop, has_g, has_s) in entries {
                            if uninterrupted_same_block_classes.contains(&cs) {
                                record_accessor_half_invalidation_seq(
                                    named_invalidated_seq_by_cls,
                                    (cs, prop),
                                    inv_seq,
                                    has_g,
                                    has_s,
                                );
                            }
                        }
                    }
                    attach_birth_seq.insert(iid, next_seq);
                    next_seq = next_seq.saturating_add(1);
                }
                if let Some(data_entries) = preloaded_inst_data_props.remove(&iid) {
                    let seq = next_seq;
                    next_seq = next_seq.saturating_add(1);
                    for (cs, prop, is_definite_data) in data_entries {
                        if is_definite_data && uninterrupted_same_block_classes.contains(&cs) {
                            record_data_invalidation_seq(
                                named_invalidated_seq_by_cls,
                                data_invalidated_seq_by_cls,
                                (cs, prop),
                                seq,
                            );
                        }
                        unsealed_named_by_cls.insert((cs, false, prop));
                    }
                    if !was_preloaded_attach {
                        continue;
                    }
                }
                match &inst.op {
                    Op::DefineMethod {
                        object, name, func, ..
                    } => {
                        let pobj = peeled.mov(*object);
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            let is_accessor_closure = peel_closure_func_with_policy(
                                module,
                                peeled.get(*func),
                                CarrierPolicy::CALLABLE_NO_GENERATORS,
                            )
                            .is_some_and(|mfid| class_accessor_funcs.contains(&(cls_site, mfid)));
                            if !is_accessor_closure {
                                if uninterrupted_same_block_classes.contains(&cls_site) {
                                    let seq = next_seq;
                                    next_seq = next_seq.saturating_add(1);
                                    record_data_invalidation_seq(
                                        named_invalidated_seq_by_cls,
                                        data_invalidated_seq_by_cls,
                                        (cls_site, *name),
                                        seq,
                                    );
                                }
                                unsealed_named_by_cls.insert((cls_site, false, *name));
                            }
                        }
                    }
                    Op::StoreOwnPropName { object, name, .. } => {
                        let pobj = peeled.mov(*object);
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            if uninterrupted_same_block_classes.contains(&cls_site) {
                                let seq = next_seq;
                                next_seq = next_seq.saturating_add(1);
                                record_data_invalidation_seq(
                                    named_invalidated_seq_by_cls,
                                    data_invalidated_seq_by_cls,
                                    (cls_site, *name),
                                    seq,
                                );
                            }
                            unsealed_named_by_cls.insert((cls_site, false, *name));
                        }
                    }
                    Op::StorePropDyn { object, key, .. }
                    | Op::StoreOwnPropDyn { object, key, .. } => {
                        let pobj = peeled.mov(*object);
                        let named_key_opt = match classify_dyn_prop_key(module, peeled.mov(*key)) {
                            FieldKey::Named(ksym) => Some(ksym),
                            _ => None,
                        };
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            match named_key_opt {
                                Some(ksym) => {
                                    unsealed_named_by_cls.insert((cls_site, false, ksym));
                                    if module.sym.resolve(ksym) == Some("__proto__") {
                                        unsealed_dyn_by_cls.insert((cls_site, false));
                                        opaque_inst_member_classes.insert(cls_site);
                                    }
                                }
                                None => {
                                    unsealed_dyn_by_cls.insert((cls_site, false));
                                    opaque_inst_member_classes.insert(cls_site);
                                }
                            }
                        } else if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                        {
                            for &cls_site in cs {
                                match named_key_opt {
                                    Some(ksym) => {
                                        unsealed_named_by_cls.insert((cls_site, true, ksym));
                                    }
                                    None => {
                                        unsealed_dyn_by_cls.insert((cls_site, true));
                                    }
                                }
                            }
                        }
                    }
                    Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. }
                    | Op::CopyDataProps { dst: object, .. }
                    | Op::StoreElem { arr: object, .. } => {
                        let pobj = peeled.mov(*object);
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            unsealed_dyn_by_cls.insert((cls_site, false));
                            opaque_inst_member_classes.insert(cls_site);
                        } else if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                        {
                            for &cls_site in cs {
                                unsealed_dyn_by_cls.insert((cls_site, true));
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
                        let pobj = peeled.mov(*obj);
                        let target = if let Some(&cls_site) =
                            proto_to_cls.get(obj).or_else(|| proto_to_cls.get(&pobj))
                        {
                            Some((cls_site, false))
                        } else if !may_unknown_cls.contains(obj)
                            && !may_unknown_cls.contains(&pobj)
                            && !saturated_val_cls.contains(obj)
                            && !saturated_val_cls.contains(&pobj)
                            && let Some(cs) = val_cls.get(obj).or_else(|| val_cls.get(&pobj))
                            && let [cls_site] = cs.as_slice()
                        {
                            Some((*cls_site, true))
                        } else {
                            None
                        };
                        let Some((cls_site, is_static)) = target else {
                            continue;
                        };
                        let FieldKey::Named(prop) = classify_dyn_prop_key(module, peeled.mov(*key))
                        else {
                            unsealed_dyn_by_cls.insert((cls_site, is_static));
                            if !is_static {
                                opaque_inst_member_classes.insert(cls_site);
                            }
                            continue;
                        };
                        if matches!(module.sym.resolve(prop), Some("__proto__" | "constructor"))
                            || (is_static && module.sym.resolve(prop) == Some("prototype"))
                        {
                            continue;
                        }
                        let g_opt = if peeled.is_nullish(module, *getter) {
                            Some(None)
                        } else {
                            peel_closure_func_with_policy(
                                module,
                                peeled.get(*getter),
                                CarrierPolicy::CALLABLE_NO_GENERATORS,
                            )
                            .map(Some)
                        };
                        let s_opt = if peeled.is_nullish(module, *setter) {
                            Some(None)
                        } else {
                            peel_closure_func_with_policy(
                                module,
                                peeled.get(*setter),
                                CarrierPolicy::CALLABLE_NO_GENERATORS,
                            )
                            .map(Some)
                        };
                        if let (Some(gf), Some(sf)) = (g_opt, s_opt) {
                            let is_dom =
                                is_static || uninterrupted_same_block_classes.contains(&cls_site);
                            if !is_static && is_dom {
                                let inv_seq = next_seq;
                                next_seq = next_seq.saturating_add(1);
                                record_accessor_half_invalidation_seq(
                                    named_invalidated_seq_by_cls,
                                    (cls_site, prop),
                                    inv_seq,
                                    !peeled.is_nullish(module, *getter),
                                    !peeled.is_nullish(module, *setter),
                                );
                                definite_accessor_attach_insts.insert(iid);
                            }
                            let seq = next_seq;
                            next_seq = next_seq.saturating_add(1);
                            attach_birth_seq.insert(iid, seq);
                            if is_dom {
                                sealed_accessor_attach_insts.insert(iid);
                            } else {
                                unsealed_named_by_cls.insert((cls_site, is_static, prop));
                            }
                            class_accessors.push(AttachedClassAccessor {
                                attach_inst: Some(iid),
                                class_site: cls_site,
                                is_static,
                                prop,
                                getter: gf,
                                setter: sf,
                            });
                        }
                    }
                    Op::Call {
                        callee,
                        this: _,
                        args,
                        kind: CallKind::New,
                    } => {
                        if let Some(ident) = resolve_clean_sdk_ident_peeled(
                            peeled,
                            module,
                            links,
                            global_written_syms,
                            explicit_global_written_syms,
                            fid,
                            *callee,
                        ) && let Some(wkind) = classify_wrapper_ctor_name(&ident)
                        {
                            wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: wkind,
                                    init_arg: args.first().copied(),
                                    channel_domain: None,
                                    channel_key_val: None,
                                    channel_key: None,
                                    channel_two_way: wkind == ReactiveWrapperKind::SynchedTwoWay,
                                },
                            );
                        }
                    }
                    Op::Call {
                        callee,
                        this,
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } => {
                        // 1. Root page registrations: `loadDocument(...)`, `registerNamedRoute(...)`.
                        if let Some(ident) = resolve_clean_sdk_ident_peeled(
                            peeled,
                            module,
                            links,
                            global_written_syms,
                            explicit_global_written_syms,
                            fid,
                            *callee,
                        ) {
                            if ident == "loadDocument" {
                                root_registration_calls.insert(iid);
                                continue;
                            }
                            if ident == "registerNamedRoute" {
                                root_registration_calls.insert(iid);
                                if let Some(&cb_val) = args.first()
                                    && let Some(rfid) = peel_closure_func_with_policy(
                                        module,
                                        peeled.get(cb_val),
                                        CarrierPolicy::CALLABLE_NO_GENERATORS,
                                    )
                                {
                                    route_factory_funcs.insert(rfid);
                                }
                                continue;
                            }
                        }

                        // 2. Member calls (`LoadProp { object, name }`).
                        let pcal = peeled.mov(*callee);
                        let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def)
                        else {
                            continue;
                        };
                        let Some(Op::LoadProp { object, name }) =
                            module.inst(load_iid).map(|i| &i.op)
                        else {
                            continue;
                        };
                        let Some(mname) = module.sym.resolve(*name) else {
                            continue;
                        };

                        // `ViewPU.create(page)` / `View.create(page)` / `ViewV2.create(comp)` /
                        // `BaseCustomDialog.create(dlg)` (and member `loadDocument(page)`).
                        if (mname == "loadDocument"
                            || (mname == "create" && (shadowed_sdk_props & SDK_PROP_CREATE) == 0))
                            && resolve_clean_sdk_ident_peeled(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                *object,
                            )
                            .is_some_and(|s| {
                                crate::generated::arkui_tables::classify_arkui_view_base(&s)
                                    .is_some()
                            })
                        {
                            root_registration_calls.insert(iid);
                            continue;
                        }

                        // `ViewPU.observeComponentCreation[2](cb, ViewCls)` /
                        // `ViewV2.observeComponentCreation[2](cb, ViewCls)` /
                        // `ViewPU.observeRecycleComponentCreation(name, cb)` static render calls.
                        if matches!(
                            mname,
                            "observeComponentCreation"
                                | "observeComponentCreation2"
                                | "observeRecycleComponentCreation"
                        ) && resolve_clean_sdk_ident_peeled(
                            peeled,
                            module,
                            links,
                            global_written_syms,
                            explicit_global_written_syms,
                            fid,
                            *object,
                        )
                        .is_some_and(|s| {
                            crate::generated::arkui_tables::classify_arkui_view_base(&s).is_some()
                        }) {
                            if mname == "observeRecycleComponentCreation" {
                                if args.len() >= 2 {
                                    static_view_render_calls.insert(
                                        iid,
                                        ViewRenderCall::ObserveComponent {
                                            cb: args[1],
                                            view_class: None,
                                        },
                                    );
                                    continue;
                                }
                            } else if !args.is_empty() {
                                static_view_render_calls.insert(
                                    iid,
                                    ViewRenderCall::ObserveComponent {
                                        cb: args[0],
                                        view_class: args.get(1).copied(),
                                    },
                                );
                                continue;
                            }
                        }

                        // `Context.animateTo(param, cb)` / `Context.animateToImmediately(param, cb)`
                        if matches!(mname, "animateTo" | "animateToImmediately")
                            && args.len() >= 2
                            && sdk_member_prop_bit(mname)
                                .is_some_and(|bit| (shadowed_sdk_props & bit) == 0)
                            && resolve_clean_sdk_ident_peeled(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                *object,
                            )
                            .as_deref()
                                == Some("Context")
                        {
                            animate_to_calls.insert(iid, (args[0], args[1]));
                            continue;
                        }

                        // `LazyForEach.create(id, parentView, dataSource, itemGen, keyGen, ...)`
                        if mname == "create"
                            && args.len() >= 4
                            && (shadowed_sdk_props & SDK_PROP_CREATE) == 0
                            && resolve_clean_sdk_ident_peeled(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                *object,
                            )
                            .as_deref()
                                == Some("LazyForEach")
                        {
                            let gen_end = args.len().min(6);
                            lazy_foreach_calls.insert(
                                iid,
                                DataSourceIterCall {
                                    data_source: args[2],
                                    generators: args[3..gen_end].to_vec().into_boxed_slice(),
                                },
                            );
                            continue;
                        }

                        // `ObservedObject.GetRawObject(x)` & `UIUtils.{makeObserved, getTarget, makeV1Observed}(x)`
                        if args.len() == 1
                            && matches!(
                                (
                                    resolve_clean_sdk_ident_peeled(
                                        peeled,
                                        module,
                                        links,
                                        global_written_syms,
                                        explicit_global_written_syms,
                                        fid,
                                        *object,
                                    )
                                    .as_deref(),
                                    mname,
                                ),
                                (Some("ObservedObject"), "GetRawObject")
                                    | (
                                        Some("UIUtils"),
                                        "makeObserved" | "getTarget" | "makeV1Observed",
                                    )
                            )
                        {
                            get_raw_object_calls.insert(iid, args[0]);
                            continue;
                        }

                        // `SubscriberManager.Get()`
                        if mname == "Get"
                            && args.is_empty()
                            && (shadowed_sdk_props & SDK_PROP_GET) == 0
                            && resolve_clean_sdk_ident_peeled(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                *object,
                            )
                            .as_deref()
                                == Some("SubscriberManager")
                        {
                            subscriber_manager_get_calls.insert(iid);
                            continue;
                        }

                        // `Reflect.set(ViewPU.prototype, "finalizeConstruction", ...)` polyfill
                        if mname == "set"
                            && args.len() >= 2
                            && resolve_clean_sdk_ident_peeled(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                *object,
                            )
                            .as_deref()
                                == Some("Reflect")
                            && is_view_prototype_val(
                                peeled,
                                module,
                                links,
                                global_written_syms,
                                explicit_global_written_syms,
                                fid,
                                args[0],
                            )
                            && const_string_sym(module, peeled.mov(args[1]))
                                .and_then(|s| module.sym.resolve(s))
                                == Some("finalizeConstruction")
                        {
                            polyfill_reflect_set_calls.insert(iid);
                            continue;
                        }

                        // `this.initializeConsume(alias, prop)` (inside ViewPU constructors/methods)
                        if mname == "initializeConsume"
                            && !args.is_empty()
                            && view_related_funcs.contains(&fid)
                            && this.is_none_or(|t| peeled.mov(t) == peeled.mov(*object))
                        {
                            let alias_opt = if peeled.is_nullish(module, args[0]) {
                                args.get(1)
                                    .and_then(|&v| const_string_sym(module, peeled.mov(v)))
                            } else {
                                const_string_sym(module, peeled.mov(args[0]))
                            };
                            if let Some(alias) = alias_opt {
                                wrapper_calls.insert(
                                    iid,
                                    WrapperCallSite {
                                        func: fid,
                                        kind: ReactiveWrapperKind::ContextConsume { alias },
                                        init_arg: None,
                                        channel_domain: None,
                                        channel_key_val: None,
                                        channel_key: None,
                                        channel_two_way: true,
                                    },
                                );
                            } else {
                                wrapper_calls.insert(
                                    iid,
                                    WrapperCallSite {
                                        func: fid,
                                        kind: ReactiveWrapperKind::ChannelBacked,
                                        init_arg: None,
                                        channel_domain: None,
                                        channel_key_val: None,
                                        channel_key: None,
                                        channel_two_way: false,
                                    },
                                );
                            }
                            continue;
                        }

                        // `this.addProvidedVar(alias, wrapper, ...)` (inside ViewPU constructors/methods)
                        if mname == "addProvidedVar"
                            && args.len() >= 2
                            && view_related_funcs.contains(&fid)
                            && this.is_none_or(|t| peeled.mov(t) == peeled.mov(*object))
                        {
                            let alias = match const_string_sym(module, peeled.mov(args[0])) {
                                Some(sym) => sym,
                                None => {
                                    has_dynamic_provide_alias = true;
                                    DYNAMIC_CONTEXT_CHANNEL_SYM
                                }
                            };
                            let info = ContextProvideSite {
                                call_inst: iid,
                                func: fid,
                                alias,
                                value: args[1],
                            };
                            provide_calls_by_inst.insert(iid, info);
                            providers_by_alias.entry(alias).or_default().push(info);
                            continue;
                        }

                        // Storage-backed factories (`createStorageLink`, `setAndLink`, …)
                        if matches!(
                            mname,
                            "createLocalStorageLink"
                                | "createLocalStorageProp"
                                | "setAndLink"
                                | "setAndProp"
                                | "createStorageLink"
                                | "createStorageProp"
                        ) && let Some(ch) = classify_confirmed_storage_recv(
                            peeled,
                            module,
                            links,
                            global_written_syms,
                            explicit_global_written_syms,
                            view_related_funcs,
                            channels,
                            fid,
                            *object,
                            *this,
                            mname,
                        ) {
                            let two_way = mname.ends_with("Link");
                            wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: args.get(1).copied(),
                                    channel_domain: Some(ch),
                                    channel_key_val: args.first().copied(),
                                    channel_key: args
                                        .first()
                                        .and_then(|&k| const_string_sym(module, peeled.mov(k))),
                                    channel_two_way: two_way,
                                },
                            );
                            continue;
                        }

                        // Wrapper `.get()` / `.getUnmonitored()` / `.set(v)` / `.reset(v)` / `.aboutToBeDeleted()`
                        let recv = peeled.mov(*object);
                        let recv_matches = this.is_none_or(|t| peeled.mov(t) == recv);
                        if recv_matches {
                            let wop = match (mname, args.as_slice()) {
                                ("get" | "getUnmonitored", []) => Some(WrapperMethodOp::Get),
                                ("set" | "reset", [val_arg, ..]) => {
                                    Some(WrapperMethodOp::Set(*val_arg))
                                }
                                (
                                    "aboutToBeDeleted"
                                    | "notifyPropertyHasBeenRead"
                                    | "syncPeerHasChanged"
                                    | "notifyPropertyHasChangedPU"
                                    | "purgeDependencyOnElmtId"
                                    | "delete",
                                    _,
                                ) => Some(WrapperMethodOp::LifecycleNoop),
                                _ => None,
                            };
                            if let Some(op) = wop {
                                wrapper_method_calls.insert(
                                    iid,
                                    WrapperMethodSite {
                                        func: fid,
                                        load_inst: load_iid,
                                        recv,
                                        op,
                                    },
                                );
                                wrapper_method_loads.insert(load_iid, recv);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    ScannedWrappersAndUi {
        wrapper_calls,
        provide_calls_by_inst,
        providers_by_alias,
        has_dynamic_provide_alias,
        wrapper_method_calls,
        wrapper_method_loads,
        get_raw_object_calls,
        root_registration_calls,
        route_factory_funcs,
        polyfill_reflect_set_calls,
        animate_to_calls,
        lazy_foreach_calls,
        subscriber_manager_get_calls,
        static_view_render_calls,
    }
}
