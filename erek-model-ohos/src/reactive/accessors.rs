//! Prototype load tracking, `DefineClass` / `DefineGetterSetterByValue` accessor
//! extraction, and transitive `ViewPU` member-closure discovery.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    AttachedClassAccessor, ViewLifecycleEntry, peel_callable_func,
};
use erek_analysis::dataflow::{FieldKey, classify_dyn_prop_key, peel_movs};
use erek_ir::op::ClassMemberValue;
use erek_ir::query::{
    CarrierPolicy, ConstPropKey, peel_closure_func_with_policy, resolve_const_prop_key,
};
use erek_ir::{ConstId, ConstView, FuncId, FunctionKind, InstId, Module, Op, Sym, ValueId};

use super::view_methods::classify_view_lifecycle_method_name;

/// Resolve a class member key [`ConstId`] (and optional pre-decoded [`Sym`])
/// to a three-state [`ConstPropKey`] via [`erek_ir::query::resolve_const_prop_key`].
#[must_use]
#[inline]
pub(crate) fn resolve_class_member_key(
    module: &Module,
    key_cid: ConstId,
    key_sym: Option<Sym>,
) -> ConstPropKey {
    key_sym.map_or_else(
        || resolve_const_prop_key(module, key_cid),
        ConstPropKey::Sym,
    )
}

pub(super) struct CollectedAccessors {
    pub(super) proto_to_cls: HashMap<ValueId, InstId>,
    pub(super) class_accessors: Vec<AttachedClassAccessor>,
    pub(super) sealed_accessor_attach_insts: HashSet<InstId>,
    pub(super) own_non_bridge_inst_members: HashSet<(InstId, Sym)>,
    pub(super) opaque_inst_member_classes: HashSet<InstId>,
    pub(super) view_related_funcs: HashSet<FuncId>,
    pub(super) view_inst_func_owners: HashMap<FuncId, Vec<InstId>>,
    pub(super) view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>>,
}

pub(super) fn collect_prototypes_and_accessors(
    module: &Module,
    class_sites_ordered: &[(InstId, FuncId, FuncId, Option<ValueId>)],
    view_class_sites: &HashSet<InstId>,
    _class_super_site: &HashMap<InstId, InstId>,
    val_cls: &HashMap<ValueId, Vec<InstId>>,
) -> CollectedAccessors {
    // 3. Collect prototype loads (`Cls.prototype`), accessors (`DefineClass` +
    //    `DefineGetterSetterByValue`), `ReactiveAccessorBridge`s, wrapper calls,
    //    `addProvidedVar`, `ObservedObject.GetRawObject`, `loadDocument` /
    //    `registerNamedRoute`, and `finalizeConstruction` polyfill `Reflect.set`.
    let mut proto_to_cls: HashMap<ValueId, InstId> = HashMap::new();
    for fd in &module.functions {
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name }
                        if module.sym.resolve(*name) == Some("prototype") =>
                    {
                        let pobj = peel_movs(module, *object);
                        if let Some(r) = inst.result
                            && let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                            && let [cls_site] = cs.as_slice()
                        {
                            proto_to_cls.insert(r, *cls_site);
                        }
                    }
                    Op::Mov { src } => {
                        if let Some(r) = inst.result
                            && let Some(&cls_site) = proto_to_cls.get(src)
                        {
                            proto_to_cls.insert(r, cls_site);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut class_accessors: Vec<AttachedClassAccessor> = Vec::new();
    let mut sealed_accessor_attach_insts: HashSet<InstId> = HashSet::new();
    let mut own_non_bridge_inst_members: HashSet<(InstId, Sym)> = HashSet::new();
    let mut opaque_inst_member_classes: HashSet<InstId> = HashSet::new();
    let mut view_related_funcs: HashSet<FuncId> = HashSet::new();
    let mut view_inst_func_owners: HashMap<FuncId, Vec<InstId>> = HashMap::new();
    let mut view_lifecycle_methods: HashMap<InstId, Vec<ViewLifecycleEntry>> = HashMap::new();
    let record_view_owner =
        |map: &mut HashMap<FuncId, Vec<InstId>>, fn_id: FuncId, cls_site: InstId| {
            let list = map.entry(fn_id).or_default();
            if !list.contains(&cls_site) && list.len() < 16 {
                list.push(cls_site);
            }
        };
    let record_view_lifecycle = |map: &mut HashMap<InstId, Vec<ViewLifecycleEntry>>,
                                 cls_site: InstId,
                                 sym: Sym,
                                 mfid: FuncId| {
        if let Some(takes_params) = module
            .sym
            .resolve(sym)
            .and_then(classify_view_lifecycle_method_name)
        {
            let list = map.entry(cls_site).or_default();
            if !list.iter().any(|e| e.prop == sym && e.func == mfid) {
                list.push(ViewLifecycleEntry {
                    prop: sym,
                    func: mfid,
                    takes_params_obj: takes_params,
                });
            }
        }
    };

    // Accessors and own methods declared inside `DefineClass` / `DefineSendableClass` member arrays.
    for &(cls_site, _enc_fid, ctor, _heritage) in class_sites_ordered {
        let is_view_cls = view_class_sites.contains(&cls_site);
        if is_view_cls {
            view_related_funcs.insert(ctor);
            record_view_owner(&mut view_inst_func_owners, ctor, cls_site);
        }
        let Some(cls_inst) = module.inst(cls_site) else {
            continue;
        };
        if !matches!(cls_inst.op, Op::DefineClass(_) | Op::DefineSendableClass(_)) {
            continue;
        }
        let mut inline_getters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        let mut inline_setters: BTreeMap<(bool, Sym), FuncId> = BTreeMap::new();
        cls_inst.op.for_each_class_member(module, |m| {
            if let ClassMemberValue::Method { func, .. } = m.value {
                if is_view_cls {
                    view_related_funcs.insert(func);
                }
                if is_view_cls && !m.is_static {
                    record_view_owner(&mut view_inst_func_owners, func, cls_site);
                }
            }
            let name_sym = match resolve_class_member_key(module, m.key, m.key_sym) {
                ConstPropKey::UninternedScalar => return,
                ConstPropKey::Opaque => {
                    inline_getters.retain(|&(is_st, _), _| is_st != m.is_static);
                    inline_setters.retain(|&(is_st, _), _| is_st != m.is_static);
                    if !m.is_static {
                        opaque_inst_member_classes.insert(cls_site);
                    }
                    return;
                }
                ConstPropKey::Sym(name_sym) => name_sym,
            };
            match m.value {
                ClassMemberValue::Method { func, kind, .. } => match kind {
                    FunctionKind::Getter => {
                        inline_getters.insert((m.is_static, name_sym), func);
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    FunctionKind::Setter => {
                        inline_setters.insert((m.is_static, name_sym), func);
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    _ => {
                        inline_getters.remove(&(m.is_static, name_sym));
                        inline_setters.remove(&(m.is_static, name_sym));
                        if !m.is_static {
                            own_non_bridge_inst_members.insert((cls_site, name_sym));
                            if is_view_cls {
                                if let Some(list) = view_lifecycle_methods.get_mut(&cls_site) {
                                    list.retain(|e| e.prop != name_sym);
                                }
                                record_view_lifecycle(
                                    &mut view_lifecycle_methods,
                                    cls_site,
                                    name_sym,
                                    func,
                                );
                            }
                        }
                    }
                },
                ClassMemberValue::Value(val_cid) => {
                    if !matches!(
                        module.consts.get(val_cid),
                        Some(ConstView::AccessorPlaceholder)
                    ) {
                        inline_getters.remove(&(m.is_static, name_sym));
                        inline_setters.remove(&(m.is_static, name_sym));
                        if !m.is_static
                            && is_view_cls
                            && let Some(list) = view_lifecycle_methods.get_mut(&cls_site)
                        {
                            list.retain(|e| e.prop != name_sym);
                        }
                    }
                    if !m.is_static {
                        own_non_bridge_inst_members.insert((cls_site, name_sym));
                    }
                }
            }
        });
        let mut all_keys: BTreeSet<(bool, Sym)> = BTreeSet::new();
        all_keys.extend(inline_getters.keys().copied());
        all_keys.extend(inline_setters.keys().copied());
        for (is_static, prop) in all_keys {
            class_accessors.push(AttachedClassAccessor {
                attach_inst: None,
                class_site: cls_site,
                is_static,
                prop,
                getter: inline_getters.get(&(is_static, prop)).copied(),
                setter: inline_setters.get(&(is_static, prop)).copied(),
            });
        }
    }

    // Pre-scan prototype method/accessor attachments onto `view_class_sites` (and
    // non-bridge prototype member overrides across all classes), then close
    // `view_related_funcs` over lexically nested closures (`DefineFunc` / `AllocClosure`).
    for fd in &module.functions {
        if fd.blocks.is_empty() {
            continue;
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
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
                        let pobj = peel_movs(module, *object);
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            own_non_bridge_inst_members.insert((cls_site, *name));
                            if view_class_sites.contains(&cls_site)
                                && let Some(mfid) = peel_closure_func_with_policy(
                                    module,
                                    *mval,
                                    CarrierPolicy::METHOD_OR_CLOSURE,
                                )
                            {
                                view_related_funcs.insert(mfid);
                                record_view_owner(&mut view_inst_func_owners, mfid, cls_site);
                                if !matches!(
                                    module.func(mfid).map(|f| f.kind),
                                    Some(FunctionKind::Getter | FunctionKind::Setter)
                                ) {
                                    record_view_lifecycle(
                                        &mut view_lifecycle_methods,
                                        cls_site,
                                        *name,
                                        mfid,
                                    );
                                }
                            }
                        } else if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                            && let [cls_site] = cs.as_slice()
                            && view_class_sites.contains(cls_site)
                            && let Some(mfid) = peel_closure_func_with_policy(
                                module,
                                *mval,
                                CarrierPolicy::METHOD_OR_CLOSURE,
                            )
                        {
                            view_related_funcs.insert(mfid);
                        }
                    }
                    Op::StorePropDyn { object, .. }
                    | Op::StoreOwnPropDyn { object, .. }
                    | Op::StorePropIdx { object, .. }
                    | Op::StoreOwnPropIdx { object, .. }
                    | Op::CopyDataProps { dst: object, .. }
                    | Op::StoreElem { arr: object, .. } => {
                        let pobj = peel_movs(module, *object);
                        if let Some(&cls_site) =
                            proto_to_cls.get(object).or_else(|| proto_to_cls.get(&pobj))
                        {
                            class_accessors.retain(|a| {
                                let remove = a.class_site == cls_site && !a.is_static;
                                if remove && let Some(att_iid) = a.attach_inst {
                                    sealed_accessor_attach_insts.remove(&att_iid);
                                }
                                !remove
                            });
                            opaque_inst_member_classes.insert(cls_site);
                        } else if let Some(cs) = val_cls.get(object).or_else(|| val_cls.get(&pobj))
                            && let [cls_site] = cs.as_slice()
                        {
                            class_accessors.retain(|a| {
                                let remove = a.class_site == *cls_site && a.is_static;
                                if remove && let Some(att_iid) = a.attach_inst {
                                    sealed_accessor_attach_insts.remove(&att_iid);
                                }
                                !remove
                            });
                        }
                    }
                    Op::DefineGetterSetterByValue {
                        obj,
                        key,
                        getter,
                        setter,
                        ..
                    } => {
                        let pobj = peel_movs(module, *obj);
                        let proto_cls_opt = proto_to_cls
                            .get(obj)
                            .copied()
                            .or_else(|| proto_to_cls.get(&pobj).copied());
                        let cls_opt = proto_cls_opt.or_else(|| {
                            val_cls
                                .get(obj)
                                .or_else(|| val_cls.get(&pobj))
                                .and_then(|cs| match cs.as_slice() {
                                    [c] => Some(*c),
                                    _ => None,
                                })
                        });
                        if let Some(cls_site) = cls_opt {
                            let is_static = proto_cls_opt.is_none();
                            if !matches!(classify_dyn_prop_key(module, *key), FieldKey::Named(_)) {
                                class_accessors.retain(|a| {
                                    let remove =
                                        a.class_site == cls_site && a.is_static == is_static;
                                    if remove && let Some(att_iid) = a.attach_inst {
                                        sealed_accessor_attach_insts.remove(&att_iid);
                                    }
                                    !remove
                                });
                                if !is_static {
                                    opaque_inst_member_classes.insert(cls_site);
                                }
                            }
                            if view_class_sites.contains(&cls_site) {
                                for &v in [getter, setter] {
                                    if let Some(mfid) = peel_closure_func_with_policy(
                                        module,
                                        v,
                                        CarrierPolicy::METHOD_OR_CLOSURE,
                                    ) {
                                        view_related_funcs.insert(mfid);
                                        if !is_static {
                                            record_view_owner(
                                                &mut view_inst_func_owners,
                                                mfid,
                                                cls_site,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut view_fn_work: Vec<FuncId> = view_related_funcs.iter().copied().collect();
    while let Some(vf) = view_fn_work.pop() {
        let Some(vfd) = module.func(vf) else { continue };
        for &b in &vfd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                let inner_fid = match &inst.op {
                    Op::DefineFunc { body, .. } => Some(*body),
                    Op::AllocClosure { func }
                    | Op::CreateGenerator { func }
                    | Op::CreateAsyncGenerator { func } => peel_callable_func(module, *func),
                    _ => None,
                };
                if let Some(cfid) = inner_fid
                    && view_related_funcs.insert(cfid)
                {
                    view_fn_work.push(cfid);
                }
            }
        }
    }

    CollectedAccessors {
        proto_to_cls,
        class_accessors,
        sealed_accessor_attach_insts,
        own_non_bridge_inst_members,
        opaque_inst_member_classes,
        view_related_funcs,
        view_inst_func_owners,
        view_lifecycle_methods,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use erek_analysis::callgraph::CallGraph;
    use erek_analysis::dataflow::const_strings::AccessorPair;
    use erek_analysis::dataflow::pta::{
        PtaConfig, PtaParts, Rung2AliasOracle, analyze_with_links_and_roots,
    };
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::consts::{Const, LitMethodKind};
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::{BlockId, ClassId};
    use erek_ir::module::{ClassData, FuncRole, Modifiers};
    use erek_ir::op::{CallKind, DefineClassData, StaticElemTy};
    use erek_ir::ty::Ty;
    use erek_ir::{ValueDef, verify_module};

    use crate::ohmurl::OHOS_SPECIFIER_POLICY;
    use crate::reactive::{OhosChannels, build_ohos_reactive_index};

    use super::*;

    fn add_js_fn(
        m: &mut Module,
        cid: ClassId,
        name: &str,
        kind: FunctionKind,
        params: u16,
    ) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        if name == "func_main_0" {
            fd.role = FuncRole::ModuleInit;
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        for idx in 0..params {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            fd.params.push(vid);
        }
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.blocks[b.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.blocks[b.index()].insts.push(iid);
    }

    #[test]
    fn subclass_own_instance_data_members_shadow_inherited_accessors_and_bridges() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_bridged = m.sym.intern("bridgedTitle");
        let s_backing = m.sym.intern("__bridgedTitle");
        let s_cons_sh = m.sym.intern("__cons_sh");
        let s_random_dunder = m.sym.intern("__randomArbitrarySlot");
        let s_unwrapped_dunder = m.sym.intern("__unwrappedSlot");
        let s_declare_watch = m.sym.intern("declareWatch");
        let s_dunder_proto = m.sym.intern("__proto__");
        let s_local_storage_slot = m.sym.intern("__localStorage_");
        let s_shared_internal = m.sym.intern("__useSharedStorage__Internal");
        let s_obs_simple = m.sym.intern("ObservedPropertySimplePU");
        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_named = m.sym.intern("namedProp");
        let s_zero = m.sym.intern("0");
        let s_unshadowed = m.sym.intern("unshadowedProp");
        let c_empty_obj = m.consts.push_object([]);

        // BaseView:
        // - `ReactiveAccessorBridge` on `bridgedTitle` (`this.__bridgedTitle.get()` / `.set(v)`)
        //   plus an `AccessorPlaceholder` in the literal buffer (ensuring `AccessorPlaceholder`
        //   on the defining class itself does not block its own bridge),
        // - non-bridge getter on `namedProp` (allocates `site_named`),
        // - non-bridge getter on `"0"` (allocates `site_zero`),
        // - non-bridge getter on `unshadowedProp` (allocates `site_unsh`).
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        let p_cbase_this = m.functions[ctor_base.index()].params[2];
        let v_obs_ctor = emit_val(
            &mut m,
            b_cbase,
            Op::TryGetGlobal {
                name: s_obs_simple,
                default: None,
            },
        )
        .1;
        let v_cons_wrap = emit_val(
            &mut m,
            b_cbase,
            Op::Call {
                callee: v_obs_ctor,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let v_cons_wrap_mov = emit_val(&mut m, b_cbase, Op::Mov { src: v_cons_wrap }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_cons_sh,
                value: v_cons_wrap_mov,
            },
        );
        let v_plain_slot_obj = emit_val(&mut m, b_cbase, Op::AllocObject { shape: c_empty_obj }).1;
        emit_void(
            &mut m,
            b_cbase,
            Op::StoreProp {
                object: p_cbase_this,
                name: s_unwrapped_dunder,
                value: v_plain_slot_obj,
            },
        );
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_br_get, b_bg) = add_js_fn(&mut m, cid, "get_bridgedTitle", FunctionKind::Getter, 3);
        let p_bg_this = m.functions[f_br_get.index()].params[2];
        let v_bg_back = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: p_bg_this,
                name: s_backing,
            },
        )
        .1;
        let v_bg_fn = emit_val(
            &mut m,
            b_bg,
            Op::LoadProp {
                object: v_bg_back,
                name: s_get,
            },
        )
        .1;
        let v_bg_ret = emit_val(
            &mut m,
            b_bg,
            Op::Call {
                callee: v_bg_fn,
                this: Some(v_bg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_bg,
            Op::Return {
                value: Some(v_bg_ret),
            },
        );

        let (f_br_set, b_bs) = add_js_fn(&mut m, cid, "set_bridgedTitle", FunctionKind::Setter, 4);
        let p_bs_this = m.functions[f_br_set.index()].params[2];
        let p_bs_val = m.functions[f_br_set.index()].params[3];
        let v_bs_back = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: p_bs_this,
                name: s_backing,
            },
        )
        .1;
        let v_bs_fn = emit_val(
            &mut m,
            b_bs,
            Op::LoadProp {
                object: v_bs_back,
                name: s_set,
            },
        )
        .1;
        let _ = emit_val(
            &mut m,
            b_bs,
            Op::Call {
                callee: v_bs_fn,
                this: Some(v_bs_back),
                args: vec![p_bs_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_bs, Op::Return { value: None });

        let (f_named_get, b_ng) = add_js_fn(&mut m, cid, "get_namedProp", FunctionKind::Getter, 3);
        let (site_named, v_named_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_named_obj),
            },
        );

        let (f_zero_get, b_zg) = add_js_fn(&mut m, cid, "get_zeroProp", FunctionKind::Getter, 3);
        let (site_zero, v_zero_obj) =
            emit_val(&mut m, b_zg, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_zg,
            Op::Return {
                value: Some(v_zero_obj),
            },
        );

        let (f_unsh_get, b_ug) =
            add_js_fn(&mut m, cid, "get_unshadowedProp", FunctionKind::Getter, 3);
        let (site_unsh, v_unsh_obj) =
            emit_val(&mut m, b_ug, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ug,
            Op::Return {
                value: Some(v_unsh_obj),
            },
        );

        let c_k_bridged = m.consts.push(Const::String(s_bridged));
        let c_acc_placeholder = m.consts.push(Const::AccessorPlaceholder);
        let c_m_br_get = m.consts.push(Const::MethodRef {
            func: f_br_get,
            kind: LitMethodKind::Getter,
        });
        let c_m_br_set = m.consts.push(Const::MethodRef {
            func: f_br_set,
            kind: LitMethodKind::Setter,
        });
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_k_named = m.consts.push(Const::String(s_named));
        let c_m_named_get = m.consts.push(Const::MethodRef {
            func: f_named_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_zero_str = m.consts.push(Const::String(s_zero));
        let c_m_zero_get = m.consts.push(Const::MethodRef {
            func: f_zero_get,
            kind: LitMethodKind::Getter,
        });
        let c_k_unsh = m.consts.push(Const::String(s_unshadowed));
        let c_m_unsh_get = m.consts.push(Const::MethodRef {
            func: f_unsh_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(6));
        let base_members = m.consts.push_array(vec![
            c_k_bridged,
            c_acc_placeholder,
            c_k_bridged,
            c_m_br_get,
            c_aff0,
            c_k_bridged,
            c_m_br_set,
            c_aff1,
            c_k_named,
            c_m_named_get,
            c_aff0,
            c_k_zero_str,
            c_m_zero_get,
            c_aff0,
            c_k_unsh,
            c_m_unsh_get,
            c_aff0,
            c_ns_base,
        ]);

        // SubView extends BaseView (`DefineSendableClass`):
        // - Pair 0 (instance data): `("bridgedTitle", String("ownTitle"))` -> shadows inherited bridge!
        // - Pair 1 (instance data): `("namedProp", Int32(7))` -> shadows inherited getter!
        // - Pair 2 (instance data, canonical scalar `Int32(0)` key): `(Int32(0), Int32(42))` -> shadows `"0"` getter!
        // - Pair 3 (STATIC data, `pair_index = 3 >= nonStaticNum = 3`): `("unshadowedProp", Int32(99))` -> MUST NOT shadow instance getter!
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let c_v_own_title = m.consts.push(Const::String(m.sym.intern("ownTitle")));
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_k_zero_i32 = m.consts.push(Const::Int32(0));
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_v_ninety_nine = m.consts.push(Const::Int32(99));
        let c_ns_sub = m.consts.push(Const::Int32(3));
        let c_layout = m.consts.push_array(vec![c_k_named, c_v_seven]);
        let sub_members = m.consts.push_array(vec![
            c_k_bridged,
            c_v_own_title,
            c_k_named,
            c_v_seven,
            c_k_zero_i32,
            c_v_forty_two,
            c_k_unsh,
            c_v_ninety_nine,
            c_ns_sub,
            c_layout,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineSendableClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_named_iid, v_sub_named) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_named,
            },
        );
        let (load_zero_iid, v_sub_zero) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_zero,
            },
        );
        let (load_unsh_iid, v_sub_unsh) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_unshadowed,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` retains its own `ReactiveAccessorBridge` despite the `AccessorPlaceholder` slot.
        assert!(reactive.bridge_on(base_cls_site, s_bridged).is_some());
        assert!(!reactive.has_own_non_bridge_inst_member(base_cls_site, s_bridged));
        assert!(reactive.is_reactive_view_setter_free_prop(s_backing));
        assert!(reactive.is_reactive_view_setter_free_prop(s_cons_sh));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_random_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_unwrapped_dunder));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_declare_watch));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_dunder_proto));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_local_storage_slot));
        assert!(!reactive.is_reactive_view_setter_free_prop(s_shared_internal));

        // `SubView`'s own non-static data pairs (`"bridgedTitle"`, `"namedProp"`, `Int32(0)` -> `"0"`)
        // record own-member shadowing and stop `bridge_on` from walking up to `BaseView`,
        // whereas `SubView`'s static `"unshadowedProp"` data pair does not shadow instance lookup.
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_bridged));
        assert!(reactive.bridge_on(sub_cls_site, s_bridged).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_named));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_zero));
        assert!(!reactive.has_own_non_bridge_inst_member(sub_cls_site, s_unshadowed));

        // Verify Rung-2 PTA suppresses inherited getters on `sub.namedProp` and `sub["0"]`
        // while still firing the unshadowed inherited getter on `sub.unshadowedProp`.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);

        assert!(
            !oracle
                .query(v_sub_named, load_named_iid)
                .sites
                .contains(site_named),
            "subclass own instance data member `namedProp` must shadow BaseView getter in PTA"
        );
        assert!(
            !oracle
                .query(v_sub_zero, load_zero_iid)
                .sites
                .contains(site_zero),
            "subclass own scalar-keyed instance data member `0` must shadow BaseView getter in PTA"
        );
        assert!(
            oracle
                .query(v_sub_unsh, load_unsh_iid)
                .sites
                .contains(site_unsh),
            "static subclass data member must not shadow inherited instance getter `unshadowedProp`"
        );
    }

    fn add_bridge_getter_setter(
        m: &mut Module,
        cid: ClassId,
        prefix: &str,
        backing_sym: Sym,
        get_sym: Sym,
        set_sym: Sym,
    ) -> (FuncId, FuncId) {
        let (fg, bg) = add_js_fn(m, cid, &format!("get_{prefix}"), FunctionKind::Getter, 3);
        let pg_this = m.functions[fg.index()].params[2];
        let vg_back = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: pg_this,
                name: backing_sym,
            },
        )
        .1;
        let vg_fn = emit_val(
            m,
            bg,
            Op::LoadProp {
                object: vg_back,
                name: get_sym,
            },
        )
        .1;
        let vg_ret = emit_val(
            m,
            bg,
            Op::Call {
                callee: vg_fn,
                this: Some(vg_back),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        )
        .1;
        emit_void(
            m,
            bg,
            Op::Return {
                value: Some(vg_ret),
            },
        );

        let (fs, bs) = add_js_fn(m, cid, &format!("set_{prefix}"), FunctionKind::Setter, 4);
        let ps_this = m.functions[fs.index()].params[2];
        let ps_val = m.functions[fs.index()].params[3];
        let vs_back = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: ps_this,
                name: backing_sym,
            },
        )
        .1;
        let vs_fn = emit_val(
            m,
            bs,
            Op::LoadProp {
                object: vs_back,
                name: set_sym,
            },
        )
        .1;
        let _ = emit_val(
            m,
            bs,
            Op::Call {
                callee: vs_fn,
                this: Some(vs_back),
                args: vec![ps_val],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(m, bs, Op::Return { value: None });
        (fg, fs)
    }

    #[test]
    fn same_class_later_data_or_method_overwrites_inline_reactive_accessors_and_resolves_lit_null()
    {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_data_prop = m.sym.intern("dataShadowed");
        let s_method_prop = m.sym.intern("methodShadowed");
        let s_null = m.sym.intern("null");
        let s_base_back_data = m.sym.intern("__baseDataShadowed");
        let s_base_back_method = m.sym.intern("__baseMethodShadowed");
        let s_sub_back_data = m.sym.intern("__subDataShadowed");
        let s_sub_back_method = m.sym.intern("__subMethodShadowed");
        let c_empty_obj = m.consts.push_object([]);
        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));

        // `BaseView extends ViewPU` defines reactive bridges on `dataShadowed` and
        // `methodShadowed`, plus a non-bridge getter on `"null"`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });

        let (f_base_dg, f_base_ds) =
            add_bridge_getter_setter(&mut m, cid, "base_data", s_base_back_data, s_get, s_set);
        let (f_base_mg, f_base_ms) =
            add_bridge_getter_setter(&mut m, cid, "base_method", s_base_back_method, s_get, s_set);
        let (f_null_get, b_ng) = add_js_fn(&mut m, cid, "get_nullProp", FunctionKind::Getter, 3);
        let (site_null_obj, v_null_obj) =
            emit_val(&mut m, b_ng, Op::AllocObject { shape: c_empty_obj });
        emit_void(
            &mut m,
            b_ng,
            Op::Return {
                value: Some(v_null_obj),
            },
        );

        let c_k_data = m.consts.push(Const::String(s_data_prop));
        let c_k_method = m.consts.push(Const::String(s_method_prop));
        let c_k_null_str = m.consts.push(Const::String(s_null));
        let c_m_base_dg = m.consts.push(Const::MethodRef {
            func: f_base_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ds = m.consts.push(Const::MethodRef {
            func: f_base_ds,
            kind: LitMethodKind::Setter,
        });
        let c_m_base_mg = m.consts.push(Const::MethodRef {
            func: f_base_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_ms = m.consts.push(Const::MethodRef {
            func: f_base_ms,
            kind: LitMethodKind::Setter,
        });
        let c_m_null_get = m.consts.push(Const::MethodRef {
            func: f_null_get,
            kind: LitMethodKind::Getter,
        });
        let c_ns_base = m.consts.push(Const::Int32(5));
        let base_members = m.consts.push_array(vec![
            c_k_data,
            c_m_base_dg,
            c_aff0,
            c_k_data,
            c_m_base_ds,
            c_aff1,
            c_k_method,
            c_m_base_mg,
            c_aff0,
            c_k_method,
            c_m_base_ms,
            c_aff1,
            c_k_null_str,
            c_m_null_get,
            c_aff0,
            c_ns_base,
        ]);

        // `SubView extends BaseView`:
        // 1) Declares reactive-bridge-shaped `getter` + `setter` on `dataShadowed`, then
        //    overwrites `dataShadowed` in the SAME buffer with `Const::Int32(7)`.
        // 2) Declares reactive-bridge-shaped `getter` on `methodShadowed`, then overwrites
        //    `methodShadowed` in the SAME buffer with a plain method `f_plain_override`.
        // 3) Declares `(Const::Null, Const::Int32(42))` which resolves via
        //    `erek_ir::query::resolve_const_prop_key` to `"null"` and shadows `BaseView`'s getter.
        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        let p_csub_fn = m.functions[ctor_sub.index()].params[0];
        let v_csub_this = emit_val(
            &mut m,
            b_csub,
            Op::Call {
                callee: p_csub_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_csub,
            Op::Return {
                value: Some(v_csub_this),
            },
        );

        let (f_sub_dg, f_sub_ds) =
            add_bridge_getter_setter(&mut m, cid, "sub_data", s_sub_back_data, s_get, s_set);
        let (f_sub_mg, _f_sub_ms) =
            add_bridge_getter_setter(&mut m, cid, "sub_method", s_sub_back_method, s_get, s_set);
        let (f_plain_override, b_po) =
            add_js_fn(&mut m, cid, "methodShadowed", FunctionKind::Function, 3);
        emit_void(&mut m, b_po, Op::Return { value: None });

        let c_m_sub_dg = m.consts.push(Const::MethodRef {
            func: f_sub_dg,
            kind: LitMethodKind::Getter,
        });
        let c_m_sub_ds = m.consts.push(Const::MethodRef {
            func: f_sub_ds,
            kind: LitMethodKind::Setter,
        });
        let c_v_seven = m.consts.push(Const::Int32(7));
        let c_m_sub_mg = m.consts.push(Const::MethodRef {
            func: f_sub_mg,
            kind: LitMethodKind::Getter,
        });
        let c_m_plain = m.consts.push(Const::MethodRef {
            func: f_plain_override,
            kind: LitMethodKind::Method,
        });
        let c_k_lit_null = m.consts.push(Const::Null);
        let c_v_forty_two = m.consts.push(Const::Int32(42));
        let c_ns_sub = m.consts.push(Const::Int32(6));

        let sub_members = m.consts.push_array(vec![
            c_k_data,
            c_m_sub_dg,
            c_aff0,
            c_k_data,
            c_m_sub_ds,
            c_aff1,
            c_k_data,
            c_v_seven,
            c_k_method,
            c_m_sub_mg,
            c_aff0,
            c_k_method,
            c_m_plain,
            c_aff0,
            c_k_lit_null,
            c_v_forty_two,
            c_ns_sub,
        ]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, sub_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let sub_inst = emit_val(
            &mut m,
            b_main,
            Op::Call {
                callee: sub_cls_val,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        )
        .1;
        let (load_null_iid, v_sub_null) = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: sub_inst,
                name: s_null,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `BaseView` has active bridges on both properties and a non-bridge getter on `"null"`.
        assert!(reactive.bridge_for(base_cls_site, s_data_prop).is_some());
        assert!(reactive.bridge_for(base_cls_site, s_method_prop).is_some());
        assert_eq!(
            reactive.non_bridge_accessor_on(base_cls_site, false, s_null),
            Some(AccessorPair {
                getter: Some(f_null_get),
                setter: None,
            })
        );

        // `SubView` must expose zero stale `AttachedClassAccessor`s or `ReactiveAccessorBridge`s
        // for the overwritten properties, retain `own_non_bridge_inst_members` shadowing markers
        // so `BaseView`'s bridges do not leak through `bridge_for(sub_cls_site, ...)`, and
        // resolve `Const::Null` to `"null"`.
        assert!(
            reactive.accessors_of_class(sub_cls_site).is_empty(),
            "overwritten inline getters/setters must not emit stale AttachedClassAccessors"
        );
        assert!(
            !reactive
                .class_accessors
                .iter()
                .any(|a| a.class_site == sub_cls_site)
        );
        assert!(reactive.bridges_of_class(sub_cls_site).is_empty());
        assert!(reactive.bridge_for(sub_cls_site, s_data_prop).is_none());
        assert!(reactive.bridge_for(sub_cls_site, s_method_prop).is_none());
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_data_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_method_prop));
        assert!(reactive.has_own_non_bridge_inst_member(sub_cls_site, s_null));
        assert_eq!(
            resolve_class_member_key(&m, c_k_lit_null, None),
            ConstPropKey::Sym(s_null)
        );

        // Rung-2 PTA confirms `sub["null"]` does not invoke `BaseView`'s shadowed `"null"` getter.
        let pta_cfg = PtaConfig {
            reactive_model: Some(Arc::new(reactive)),
            canary_policy: OhosChannels::CANARY_POLICY,
            ..PtaConfig::default()
        };
        let base_cg =
            CallGraph::build_with_reactive(&m, &links, pta_cfg.reactive_model.as_ref().unwrap());
        let pta = analyze_with_links_and_roots(&m, &links, &base_cg, &pta_cfg, None);
        let PtaParts { tables, stats, .. } = pta.into_parts();
        assert!(!stats.capped);
        let oracle = Rung2AliasOracle::new(&m, tables, stats);
        assert!(
            !oracle
                .query(v_sub_null, load_null_iid)
                .sites
                .contains(site_null_obj),
            "Const::Null own instance data member must shadow BaseView `null` getter in PTA"
        );
    }

    #[test]
    fn opaque_vs_uninterned_scalar_keys_and_accessor_placeholder_preserve_soundness() {
        let mut m = Module::new();
        let g = m.sym.intern("_GLOBAL");
        m.classes.push(ClassData::new(g, g));
        let cid = ClassId::new(0);

        let s_get = m.sym.intern("get");
        let s_set = m.sym.intern("set");
        let s_one_dot_five = m.sym.intern("1.5");
        let s_kept = m.sym.intern("kept");
        let s_placeholder = m.sym.intern("withAccessorPlaceholder");
        let s_base_only = m.sym.intern("baseBridged");
        let s_back_15 = m.sym.intern("__back15");
        let s_back_kept = m.sym.intern("__backKept");
        let s_back_ph = m.sym.intern("__backPh");
        let s_back_base = m.sym.intern("__backBase");
        assert!(
            m.sym.lookup("88888").is_none(),
            "88888 must remain uninterned to exercise ConstPropKey::UninternedScalar"
        );

        let c_aff0 = m.consts.push(Const::MethodAffiliate(0));
        let c_aff1 = m.consts.push(Const::MethodAffiliate(1));
        let c_seven = m.consts.push(Const::Int32(7));
        let c_accessor_placeholder = m.consts.push(Const::AccessorPlaceholder);

        // 1. `StandaloneView extends ViewPU`:
        //    - `[String("1.5") -> bridge getter/setter, Number(1.5) -> Int32(7)]`
        //      (`Opaque` invalidates `"1.5"`'s earlier inline getter/setter and bridge)
        //    - `[String("kept") -> bridge getter/setter, Int32(88888) -> Int32(7)]`
        //      (`UninternedScalar` does NOT invalidate `"kept"`'s bridge)
        //    - `[String("withAccessorPlaceholder") -> bridge getter, AccessorPlaceholder]`
        //      (`AccessorPlaceholder` does NOT clear the preceding getter/bridge)
        let (ctor_standalone, b_cst) =
            add_js_fn(&mut m, cid, "StandaloneView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cst, Op::Return { value: None });

        let (f_15_g, f_15_s) =
            add_bridge_getter_setter(&mut m, cid, "p15", s_back_15, s_get, s_set);
        let (f_kept_g, f_kept_s) =
            add_bridge_getter_setter(&mut m, cid, "kept", s_back_kept, s_get, s_set);
        let (f_ph_g, _f_ph_s) =
            add_bridge_getter_setter(&mut m, cid, "ph", s_back_ph, s_get, s_set);

        let c_k_str_15 = m.consts.push(Const::String(s_one_dot_five));
        let c_k_num_15 = m.consts.push(Const::number(1.5));
        let c_k_kept = m.consts.push(Const::String(s_kept));
        let c_k_uninterned = m.consts.push(Const::Int32(88_888));
        let c_k_ph = m.consts.push(Const::String(s_placeholder));

        let c_m_15_g = m.consts.push(Const::MethodRef {
            func: f_15_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_15_s = m.consts.push(Const::MethodRef {
            func: f_15_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_kept_g = m.consts.push(Const::MethodRef {
            func: f_kept_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_kept_s = m.consts.push(Const::MethodRef {
            func: f_kept_s,
            kind: LitMethodKind::Setter,
        });
        let c_m_ph_g = m.consts.push(Const::MethodRef {
            func: f_ph_g,
            kind: LitMethodKind::Getter,
        });
        let c_ns_standalone = m.consts.push(Const::Int32(8));
        let standalone_members = m.consts.push_array(vec![
            c_k_str_15,
            c_m_15_g,
            c_aff0,
            c_k_str_15,
            c_m_15_s,
            c_aff1,
            c_k_num_15,
            c_seven,
            c_k_kept,
            c_m_kept_g,
            c_aff0,
            c_k_kept,
            c_m_kept_s,
            c_aff1,
            c_k_uninterned,
            c_seven,
            c_k_ph,
            c_m_ph_g,
            c_aff0,
            c_k_ph,
            c_accessor_placeholder,
            c_ns_standalone,
        ]);

        // 2. `BaseView extends ViewPU` + `SubView extends BaseView`:
        //    `SubView` contains `Number(1.5) -> Int32(7)` (`ConstPropKey::Opaque`),
        //    which must populate `opaque_inst_member_classes` and block inheritance
        //    of `BaseView`'s `baseBridged` bridge via `bridge_for(sub_cls_site, s_base_only)`.
        let (ctor_base, b_cbase) = add_js_fn(&mut m, cid, "BaseView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cbase, Op::Return { value: None });
        let (f_base_g, f_base_s) =
            add_bridge_getter_setter(&mut m, cid, "baseOnly", s_back_base, s_get, s_set);
        let c_k_base_only = m.consts.push(Const::String(s_base_only));
        let c_m_base_g = m.consts.push(Const::MethodRef {
            func: f_base_g,
            kind: LitMethodKind::Getter,
        });
        let c_m_base_s = m.consts.push(Const::MethodRef {
            func: f_base_s,
            kind: LitMethodKind::Setter,
        });
        let c_ns_base = m.consts.push(Const::Int32(2));
        let base_members = m.consts.push_array(vec![
            c_k_base_only,
            c_m_base_g,
            c_aff0,
            c_k_base_only,
            c_m_base_s,
            c_aff1,
            c_ns_base,
        ]);

        let (ctor_sub, b_csub) = add_js_fn(&mut m, cid, "SubView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_csub, Op::Return { value: None });
        let c_ns_sub = m.consts.push(Const::Int32(1));
        let sub_members = m.consts.push_array(vec![c_k_num_15, c_seven, c_ns_sub]);

        let (_, b_main) = add_js_fn(&mut m, cid, "func_main_0", FunctionKind::Function, 3);
        let s_view_pu = m.sym.intern("ViewPU");
        let view_pu = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_view_pu,
                default: None,
            },
        )
        .1;
        let (standalone_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_standalone,
                heritage: Some(view_pu),
                members: standalone_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (base_cls_site, base_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_base,
                heritage: Some(view_pu),
                members: base_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (sub_cls_site, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_sub,
                heritage: Some(base_cls_val),
                members: sub_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );

        // 3. `DynProtoView` & `CleanProtoView`:
        //    Attach a named accessor on `DynProtoView.prototype` via `DefineGetterSetterByValue`
        //    (`att_iid`), then execute `Op::StoreElem` on `DynProtoView.prototype`, verifying
        //    both `accessors_of_class(dyn_cls_site)` and `is_sealed_accessor_attach(att_iid)`
        //    are invalidated (whereas `CleanProtoView`'s `clean_att_iid` stays sealed).
        let (ctor_dyn, b_cdyn) =
            add_js_fn(&mut m, cid, "DynProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cdyn, Op::Return { value: None });
        let (ctor_clean, b_cclean) =
            add_js_fn(&mut m, cid, "CleanProtoView", FunctionKind::Constructor, 3);
        emit_void(&mut m, b_cclean, Op::Return { value: None });
        let (f_att_get, b_attg) = add_js_fn(&mut m, cid, "get_attProp", FunctionKind::Getter, 3);
        emit_void(&mut m, b_attg, Op::Return { value: None });

        let c_ns_zero = m.consts.push(Const::Int32(0));
        let empty_cls_members = m.consts.push_array(vec![c_ns_zero]);
        let s_prototype = m.sym.intern("prototype");
        let s_att_prop = m.sym.intern("attProp");
        let s_dyn_idx_global = m.sym.intern("dynIdxGlobal");
        let c_att_key = m.consts.push(Const::String(s_att_prop));
        let c_null = m.consts.push(Const::Null);
        let c_false = m.consts.push(Const::Bool(false));

        let (dyn_cls_site, dyn_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_dyn,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let (_, clean_cls_val) = emit_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_clean,
                heritage: Some(view_pu),
                members: empty_cls_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let dyn_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: dyn_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let clean_proto = emit_val(
            &mut m,
            b_main,
            Op::LoadProp {
                object: clean_cls_val,
                name: s_prototype,
            },
        )
        .1;
        let v_att_key = emit_val(&mut m, b_main, Op::LoadConst(c_att_key)).1;
        let v_null = emit_val(&mut m, b_main, Op::LoadConst(c_null)).1;
        let v_false = emit_val(&mut m, b_main, Op::LoadConst(c_false)).1;
        let v_att_getter = emit_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_att_get,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        )
        .1;
        let (clean_att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: clean_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let (att_iid, _) = emit_val(
            &mut m,
            b_main,
            Op::DefineGetterSetterByValue {
                obj: dyn_proto,
                key: v_att_key,
                getter: v_att_getter,
                setter: v_null,
                set_name: v_false,
            },
        );
        let v_dyn_idx = emit_val(
            &mut m,
            b_main,
            Op::TryGetGlobal {
                name: s_dyn_idx_global,
                default: None,
            },
        )
        .1;
        emit_void(
            &mut m,
            b_main,
            Op::StoreElem {
                arr: dyn_proto,
                idx: v_dyn_idx,
                val: v_null,
                elem_ty: StaticElemTy::I32,
            },
        );
        emit_void(&mut m, b_main, Op::Return { value: None });

        assert!(verify_module(&m).is_ok());
        assert_eq!(
            resolve_class_member_key(&m, c_k_num_15, None),
            ConstPropKey::Opaque
        );
        assert_eq!(
            resolve_class_member_key(&m, c_k_uninterned, None),
            ConstPropKey::UninternedScalar
        );

        let links = ModuleLinkTable::build_with_policy(&m, None, OHOS_SPECIFIER_POLICY);
        let reactive = build_ohos_reactive_index(&m, &links);

        // `"1.5"` was declared before `Number(1.5)` (`Opaque`), so both its
        // `ReactiveAccessorBridge` and `AttachedClassAccessor` must be invalidated.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_one_dot_five)
                .is_none()
        );
        assert!(
            !reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_one_dot_five),
            "ConstPropKey::Opaque must invalidate earlier inline accessors on the same placement"
        );

        // `"kept"` was declared after `Number(1.5)` and followed by `Int32(88888)`
        // (`UninternedScalar`), so its bridge and accessor must remain intact.
        assert!(
            reactive.bridge_for(standalone_cls_site, s_kept).is_some(),
            "ConstPropKey::UninternedScalar must not invalidate preceding inline bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| {
                    a.prop == s_kept && a.getter == Some(f_kept_g) && a.setter == Some(f_kept_s)
                })
        );

        // `[Getter, AccessorPlaceholder]` order must preserve the preceding getter and its bridge.
        assert!(
            reactive
                .bridge_for(standalone_cls_site, s_placeholder)
                .is_some(),
            "Const::AccessorPlaceholder must not wipe out preceding inline getter/bridge"
        );
        assert!(
            reactive
                .accessors_of_class(standalone_cls_site)
                .iter()
                .any(|a| a.prop == s_placeholder && a.getter == Some(f_ph_g))
        );

        // `SubView` is recorded in `opaque_inst_member_classes` and blocks `BaseView` bridge lookup.
        assert!(
            reactive
                .opaque_inst_member_classes
                .contains(&standalone_cls_site)
        );
        assert!(reactive.opaque_inst_member_classes.contains(&sub_cls_site));
        assert!(reactive.bridge_for(base_cls_site, s_base_only).is_some());
        assert!(
            reactive.bridge_for(sub_cls_site, s_base_only).is_none(),
            "opaque_inst_member_classes on SubView must block inherited bridge lookup"
        );
        assert!(reactive.is_sealed_accessor_attach(clean_att_iid));
        assert!(
            !reactive.is_sealed_accessor_attach(att_iid),
            "dynamic write on Cls.prototype must unseal invalidated DefineGetterSetterByValue attach_inst"
        );
        assert!(reactive.accessors_of_class(dyn_cls_site).is_empty());
        assert!(reactive.has_opaque_inst_member(dyn_cls_site));
    }
}
