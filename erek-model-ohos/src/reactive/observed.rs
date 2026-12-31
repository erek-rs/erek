//! `ReactiveAccessorBridge` recognition, cross-module `#static_initializer`
//! `@Provide`/`@Consume` alias upgrade, and escaped `ViewPU` class constructor detection.

use std::collections::{BTreeMap, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    AttachedClassAccessor, DYNAMIC_CONTEXT_CHANNEL_SYM, ReactiveAccessorBridge,
    ReactiveWrapperKind, RecognizedReactiveGetter, ViewRenderCall, recognize_reactive_getter_body,
    recognize_reactive_setter_body,
};
use erek_analysis::dataflow::StaticLexEnvIndex;
use erek_analysis::dataflow::const_strings::{AccessorKey, AccessorPair, Placement};
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::{CallKind, ClassId, FuncId, InstId, LexEnvKind, Module, Op, Sym, ValueDef, ValueId};

use super::OhosChannelDomains;
use super::accessors::{CollectedAccessors, EscapedClasses, NamespaceCarrierIndex, PeeledVals};
use super::sdk::{IndexedSdkAndStorage, SdkStorageCtx};
use super::storage::index_sdk_super_and_storage;
use super::view_methods::{IndexedViewSdkCalls, index_view_sdk_member_calls};
use super::wrappers::ScannedWrappersAndUi;

pub(super) struct FinalizedBridgesAndViews {
    pub(super) bridges_by_class_prop: HashMap<(InstId, Sym), ReactiveAccessorBridge>,
    pub(super) bridges_by_class: BTreeMap<InstId, Vec<ReactiveAccessorBridge>>,
    pub(super) accessors_by_class: HashMap<InstId, Box<[AttachedClassAccessor]>>,
    pub(super) accessor_lookup: HashMap<AccessorKey, AccessorPair>,
    pub(super) escaped_view_classes: HashSet<InstId>,
    pub(super) view_sdk: IndexedViewSdkCalls,
    pub(super) sdk_and_storage: IndexedSdkAndStorage,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal finalization pass coordinating bridges, view SDK calls, and storage channels"
)]
pub(super) fn finalize_bridges_and_escaped_views(
    peeled: &PeeledVals,
    module: &Module,
    links: &ModuleLinkTable,
    lex_env: &StaticLexEnvIndex,
    ns_carriers: &NamespaceCarrierIndex,
    explicit_global_written_syms: &HashSet<Sym>,
    sdk_ident_carriers: &HashMap<ValueId, String>,
    escaped_cls: &EscapedClasses,
    class_sites_ordered: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    view_class_sites: &HashSet<InstId>,
    sdk_lifecycle_class_sites: HashSet<InstId>,
    class_super_site: &HashMap<InstId, InstId>,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
    saturated_val_cls: &HashSet<ValueId>,
    may_unknown_cls: &HashSet<ValueId>,
    observed_decorator_calls: &HashSet<InstId>,
    v2_safe_class_calls: &HashSet<InstId>,
    overflow_define_property_groups: &[super::arkui_v2::OverflowDefinePropertyGroup],
    carrier_insts: &[(ClassId, InstId)],
    channels: OhosChannelDomains,
    acc_state: &mut CollectedAccessors,
    wrap_state: &mut ScannedWrappersAndUi,
) -> FinalizedBridgesAndViews {
    let class_accessors = &acc_state.class_accessors;
    let sealed_accessor_attach_insts = &acc_state.sealed_accessor_attach_insts;
    let definite_accessor_attach_insts = &acc_state.definite_accessor_attach_insts;
    let escaped_proto = &acc_state.escaped_proto;
    let own_non_bridge_inst_members = &mut acc_state.own_non_bridge_inst_members;
    let may_own_non_bridge_inst_members = &mut acc_state.may_own_non_bridge_inst_members;
    let global_own_non_bridge_inst_member_syms = &acc_state.global_own_non_bridge_inst_member_syms;
    let opaque_inst_member_classes = &acc_state.opaque_inst_member_classes;
    let global_opaque_inst_members = acc_state.global_opaque_inst_members;
    let view_related_funcs = &acc_state.view_related_funcs;
    let view_inst_func_owners = &acc_state.view_inst_func_owners;
    let saturated_view_inst_funcs = &acc_state.saturated_view_inst_funcs;
    let non_view_owned_funcs = &acc_state.non_view_owned_funcs;
    let non_self_return_class_sites = &acc_state.non_self_return_class_sites;
    let proto_to_cls = &acc_state.proto_to_cls;
    let proto_may_cls = &acc_state.proto_may_cls;

    let wrapper_calls = &mut wrap_state.wrapper_calls;
    let provide_calls_by_inst = &mut wrap_state.provide_calls_by_inst;
    let providers_by_alias = &mut wrap_state.providers_by_alias;
    let mut has_dynamic_provide_alias = wrap_state.has_dynamic_provide_alias;
    let wrapper_method_calls = &mut wrap_state.wrapper_method_calls;
    let get_raw_object_calls = &wrap_state.get_raw_object_calls;
    // 4. Recognize `ReactiveAccessorBridge`s strictly among definite attached instance
    //    accessors (`attach_inst.is_none()` or `definite_accessor_attach_insts`), combining
    //    two-step `{ getter: Some(g), setter: None }` + `{ getter: None, setter: Some(s) }`
    //    `es2abc` prototype attaches per `(class_site, prop)`.
    let mut bridges_by_class_prop: HashMap<(InstId, Sym), ReactiveAccessorBridge> = HashMap::new();
    let mut bridges_by_class: BTreeMap<InstId, Vec<ReactiveAccessorBridge>> = BTreeMap::new();
    let mut cand_bridge_keys: Vec<(InstId, Sym)> = Vec::new();
    let mut definite_inst_pairs: HashMap<(InstId, Sym), (Option<FuncId>, Option<FuncId>)> =
        HashMap::new();
    for acc in class_accessors {
        if acc.is_static
            || !acc
                .attach_inst
                .is_none_or(|att| definite_accessor_attach_insts.contains(&att))
        {
            continue;
        }
        let key = (acc.class_site, acc.prop);
        let def_entry = definite_inst_pairs.entry(key).or_insert_with(|| {
            cand_bridge_keys.push(key);
            (None, None)
        });
        if let Some(g) = acc.getter {
            def_entry.0 = Some(g);
        }
        if let Some(s) = acc.setter {
            def_entry.1 = Some(s);
        }
    }
    for (cls_site, prop) in cand_bridge_keys {
        let Some((Some(gfid), s_opt)) = definite_inst_pairs.get(&(cls_site, prop)).copied() else {
            continue;
        };
        if let Some(RecognizedReactiveGetter {
            backing_prop,
            unwraps_observed,
        }) = recognize_reactive_getter_body(module, gfid, get_raw_object_calls)
        {
            let setter_ok =
                s_opt.is_none_or(|sfid| recognize_reactive_setter_body(module, sfid, backing_prop));
            if setter_ok {
                let bridge = ReactiveAccessorBridge {
                    class_site: cls_site,
                    prop,
                    backing_prop,
                    getter: gfid,
                    setter: s_opt,
                    unwraps_observed,
                };
                bridges_by_class_prop.insert((cls_site, prop), bridge);
                let list = bridges_by_class.entry(cls_site).or_default();
                if !list.iter().any(|b| b.prop == bridge.prop) {
                    list.push(bridge);
                }
            }
        }
    }

    for &(cls_site, prop) in bridges_by_class_prop.keys() {
        own_non_bridge_inst_members.remove(&(cls_site, prop));
    }

    let mut by_cls_tmp: HashMap<InstId, Vec<AttachedClassAccessor>> = HashMap::new();
    let mut accessor_lookup: HashMap<AccessorKey, AccessorPair> = HashMap::new();
    for &acc in class_accessors {
        by_cls_tmp.entry(acc.class_site).or_default().push(acc);
        let is_definite_acc = acc
            .attach_inst
            .is_none_or(|att| definite_accessor_attach_insts.contains(&att));
        if !acc.is_static
            && let Some(b) = bridges_by_class_prop.get(&(acc.class_site, acc.prop))
        {
            let alt_g = acc.getter.filter(|&g| g != b.getter);
            let alt_s = acc.setter.filter(|&s| b.setter != Some(s));
            if !is_definite_acc {
                may_own_non_bridge_inst_members.insert((acc.class_site, acc.prop));
            }
            if alt_g.is_some() || alt_s.is_some() {
                if is_definite_acc {
                    own_non_bridge_inst_members.insert((acc.class_site, acc.prop));
                }
                let entry = accessor_lookup
                    .entry(AccessorKey {
                        class_site: acc.class_site,
                        placement: Placement::Instance,
                        prop: acc.prop,
                    })
                    .or_default();
                if let Some(g) = alt_g {
                    entry.getter = Some(g);
                }
                if let Some(s) = alt_s {
                    entry.setter = Some(s);
                }
            }
            continue;
        }
        if !acc.is_static {
            if is_definite_acc {
                own_non_bridge_inst_members.insert((acc.class_site, acc.prop));
            } else {
                may_own_non_bridge_inst_members.insert((acc.class_site, acc.prop));
            }
        }
        let entry = accessor_lookup
            .entry(AccessorKey {
                class_site: acc.class_site,
                placement: Placement::from_is_static(acc.is_static),
                prop: acc.prop,
            })
            .or_default();
        if let Some(g) = acc.getter {
            entry.getter = Some(g);
        }
        if let Some(s) = acc.setter {
            entry.setter = Some(s);
        }
    }
    for grp in overflow_define_property_groups {
        if grp.getters.is_empty() && grp.setters.is_empty() {
            continue;
        }
        for &ak in &grp.accessor_keys {
            let bridge = (!ak.placement.is_static())
                .then(|| bridges_by_class_prop.get(&(ak.class_site, ak.prop)))
                .flatten();
            let bridge_g = bridge.map(|b| b.getter);
            let rep_g = grp
                .getters
                .first()
                .copied()
                .filter(|&g| Some(g) != bridge_g)
                .or_else(|| grp.getters.get(1).copied());
            let bridge_s = bridge.and_then(|b| b.setter);
            let rep_s = grp
                .setters
                .first()
                .copied()
                .filter(|&s| Some(s) != bridge_s)
                .or_else(|| grp.setters.get(1).copied());
            if !ak.placement.is_static() {
                may_own_non_bridge_inst_members.insert((ak.class_site, ak.prop));
            }
            if rep_g.is_some() || rep_s.is_some() {
                let entry = accessor_lookup.entry(ak).or_default();
                if entry.getter.is_none() {
                    entry.getter = rep_g;
                }
                if entry.setter.is_none() {
                    entry.setter = rep_s;
                }
            }
        }
    }
    let accessors_by_class: HashMap<InstId, Box<[AttachedClassAccessor]>> = by_cls_tmp
        .into_iter()
        .map(|(k, v)| (k, v.into_boxed_slice()))
        .collect();

    let view_sdk = index_view_sdk_member_calls(
        peeled,
        module,
        links,
        lex_env,
        view_class_sites,
        view_related_funcs,
        view_inst_func_owners,
        saturated_view_inst_funcs,
        non_view_owned_funcs,
        non_self_return_class_sites,
        val_cls,
        saturated_val_cls,
        may_unknown_cls,
        class_super_site,
        escaped_cls,
        escaped_proto,
        own_non_bridge_inst_members,
        may_own_non_bridge_inst_members,
        global_own_non_bridge_inst_member_syms,
        opaque_inst_member_classes,
        global_opaque_inst_members,
        &bridges_by_class_prop,
        &accessor_lookup,
    );

    let sdk_and_storage = index_sdk_super_and_storage(
        SdkStorageCtx {
            peeled,
            module,
            links,
            lex_env,
            channels,
            explicit_global_written_syms,
            sdk_ident_carriers,
            escaped_cls,
            escaped_proto,
            class_sites_ordered,
            view_class_sites,
            view_related_funcs,
            view_inst_func_owners,
            saturated_view_inst_funcs,
            non_view_owned_funcs,
            non_self_return_class_sites,
            class_super_site,
            proto_to_cls,
            proto_may_cls,
            val_cls,
            saturated_val_cls,
            may_unknown_cls,
            own_non_bridge_inst_members,
            may_own_non_bridge_inst_members,
            global_own_non_bridge_inst_member_syms,
            opaque_inst_member_classes,
            global_opaque_inst_members,
            bridges_by_class_prop: &bridges_by_class_prop,
            accessor_lookup: &accessor_lookup,
            observed_decorator_calls,
            carrier_insts,
        },
        sdk_lifecycle_class_sites,
        wrapper_calls,
        wrapper_method_calls,
    );
    for &siid in sdk_and_storage.storage_api_calls.keys() {
        wrapper_method_calls.remove(&siid);
    }
    let const_strings = &sdk_and_storage.const_strings;
    // Upgrade cross-module / `#static_initializer` `@Provide` and `@Consume` aliases!
    if has_dynamic_provide_alias {
        providers_by_alias.clear();
        has_dynamic_provide_alias = false;
        for info in provide_calls_by_inst.values_mut() {
            if info.alias == DYNAMIC_CONTEXT_CHANNEL_SYM
                && let Some(Op::Call { args, .. }) = module.inst(info.call_inst).map(|i| &i.op)
                && let Some(&a0) = args.first()
                && let Some(resolved_sym) = const_strings.const_string_sym(module, peeled.mov(a0))
            {
                info.alias = resolved_sym;
            }
            if info.alias == DYNAMIC_CONTEXT_CHANNEL_SYM {
                has_dynamic_provide_alias = true;
            }
            providers_by_alias
                .entry(info.alias)
                .or_default()
                .push(*info);
        }
    }
    for (&wiid, wc) in wrapper_calls.iter_mut() {
        if wc.kind == ReactiveWrapperKind::ChannelBacked
            && wc.channel_domain.is_none()
            && let Some(Op::Call { callee, args, .. }) = module.inst(wiid).map(|i| &i.op)
            && let Some(&a0) = args.first()
            && let Some(alias) = if peeled.is_nullish(module, a0) {
                args.get(1)
                    .and_then(|&v| const_strings.const_string_sym(module, peeled.mov(v)))
            } else {
                const_strings.const_string_sym(module, peeled.mov(a0))
            }
            && let Some(ValueDef::Inst(liid)) = module.value(peeled.mov(*callee)).map(|v| v.def)
            && let Some(Op::LoadProp { name, .. }) = module.inst(liid).map(|i| &i.op)
            && module.sym.resolve(*name) == Some("initializeConsume")
        {
            wc.kind = ReactiveWrapperKind::ContextConsume { alias };
            wc.channel_two_way = true;
        }
    }

    // 5. Identify `ViewPU` classes whose class constructor value escapes to
    //    an unknown external caller (so external code could invoke `new View(parent, params)`
    //    with arbitrary `params`).
    let mut escaped_view_classes: HashSet<InstId> = HashSet::new();
    let mut all_views_escaped = false;
    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let f_cid = links.func_class(fid).unwrap_or(fd.class_id);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if all_views_escaped {
                    break;
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if sealed_accessor_attach_insts.contains(&iid) {
                    continue;
                }
                let mut used_cls_vals: Vec<(ValueId, Option<InstId>)> = Vec::new();
                inst.op.for_each_operand(|ov| {
                    let pov = peeled.get(ov);
                    if let Some(cs) = val_cls.get(&ov).or_else(|| val_cls.get(&pov)) {
                        for &c in cs {
                            if view_class_sites.contains(&c)
                                && !escaped_view_classes.contains(&c)
                                && !used_cls_vals.contains(&(ov, Some(c)))
                            {
                                used_cls_vals.push((ov, Some(c)));
                            }
                        }
                    }
                    if !all_views_escaped
                        && (saturated_val_cls.contains(&ov) || saturated_val_cls.contains(&pov))
                        && !used_cls_vals.contains(&(ov, None))
                    {
                        used_cls_vals.push((ov, None));
                    }
                });
                for (ov, cls_site_opt) in used_cls_vals {
                    if cls_site_opt.is_none() && all_views_escaped {
                        continue;
                    }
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
                        | Op::Switch(_) => true,
                        Op::PutLexVar { kind, .. } => {
                            *kind != LexEnvKind::Patch && !lex_env.env_ids_at(iid).is_empty()
                        }
                        Op::StoreModuleVar { index, .. } => {
                            let sr = ModuleSlotRef {
                                class_id: f_cid,
                                slot: *index,
                            };
                            links.has_multi_record_esm()
                                && !links.is_module_slot_dynamically_imported(sr)
                                && !ns_carriers.is_open_exported_slot(sr)
                        }
                        Op::LoadProp { object, name } if *object == ov => {
                            module.sym.resolve(*name) != Some("__proto__")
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
                        } if *object == ov && *value != ov => {
                            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
                        }
                        Op::DefineMethod {
                            object,
                            name,
                            func: mval,
                            ..
                        } if *object == ov && *mval != ov => {
                            !matches!(module.sym.resolve(*name), Some("prototype" | "__proto__"))
                        }
                        Op::DefineClass(sub) | Op::DefineSendableClass(sub)
                            if sub.heritage == Some(ov) =>
                        {
                            true
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::New,
                        } => *callee == ov && this.is_none_or(|t| t != ov) && !args.contains(&ov),
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } if observed_decorator_calls.contains(&iid) => {
                            *callee != ov && *this != Some(ov) && args.as_slice() == [ov]
                        }
                        Op::Call {
                            callee,
                            this,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if get_raw_object_calls.get(&iid) == Some(&ov) => {
                            *callee != ov && *this != Some(ov)
                        }
                        Op::Call {
                            callee,
                            this,
                            kind: CallKind::Direct | CallKind::Dynamic,
                            ..
                        } if view_sdk.view_this_bookkeeping_calls.contains(&iid)
                            || sdk_and_storage.storage_api_calls.contains_key(&iid)
                            || v2_safe_class_calls.contains(&iid) =>
                        {
                            *callee != ov && *this != Some(ov)
                        }
                        Op::Call {
                            callee,
                            this,
                            args,
                            kind: CallKind::Direct | CallKind::Dynamic,
                        } if !view_sdk.uncertain_view_sdk_calls.contains(&iid)
                            && matches!(
                                view_sdk.view_render_calls.get(&iid),
                                Some(ViewRenderCall::ObserveComponent {
                                    view_class: Some(vc),
                                    ..
                                }) if *vc == ov
                            ) =>
                        {
                            *callee != ov
                                && *this != Some(ov)
                                && args.iter().enumerate().all(|(i, &av)| av != ov || i == 1)
                        }
                        _ => false,
                    };
                    if !safe {
                        match cls_site_opt {
                            Some(cls_site) => {
                                escaped_view_classes.insert(cls_site);
                            }
                            None => {
                                all_views_escaped = true;
                                break;
                            }
                        }
                    }
                }
            }
            if all_views_escaped {
                break;
            }
        }
        if all_views_escaped {
            break;
        }
    }
    if all_views_escaped {
        escaped_view_classes.extend(view_class_sites.iter().copied());
    }

    wrap_state.has_dynamic_provide_alias = has_dynamic_provide_alias;
    FinalizedBridgesAndViews {
        bridges_by_class_prop,
        bridges_by_class,
        accessors_by_class,
        accessor_lookup,
        escaped_view_classes,
        view_sdk,
        sdk_and_storage,
    }
}
