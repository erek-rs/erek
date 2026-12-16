//! ArkUI `LazyForEach` `IDataSource.getData` target & return-site resolution (`0` recursion).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use erek_analysis::dataflow::heap::{AllocSiteSet, peel_movs};
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::collections::HybridBitSet;
use erek_ir::{CallKind, ClassId, ConstId, ConstView, FuncId, InstId, Op, ValueDef, ValueId};
use erek_taint::platform::ReactiveTaintViewCtx;

pub(super) fn has_closure_arg_at(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    call_iid: InstId,
    args: &[ValueId],
) -> bool {
    let module = ctx.module();
    let mut stack = Vec::new();
    let mut seen = Vec::new();
    for &a in args {
        let known = ctx.oracle().known_sites_at(a, call_iid);
        for s in known.iter() {
            if matches!(
                module.inst(s).map(|i| &i.op),
                Some(Op::DefineFunc { .. } | Op::AllocClosure { .. })
            ) {
                return true;
            }
        }
        stack.clear();
        seen.clear();
        stack.push(a);
        while let Some(raw_v) = stack.pop() {
            let v = peel_movs(module, raw_v);
            if seen.contains(&v) || seen.len() >= 16 {
                continue;
            }
            seen.push(v);
            match module.value(v).map(|val| val.def) {
                Some(ValueDef::Const(cid)) => {
                    if matches!(module.consts.get(cid), Some(ConstView::MethodRef { .. })) {
                        return true;
                    }
                }
                Some(ValueDef::Inst(diid)) => match module.inst(diid).map(|i| &i.op) {
                    Some(Op::DefineFunc { .. } | Op::AllocClosure { .. }) => return true,
                    Some(Op::LoadConst(cid))
                        if matches!(module.consts.get(*cid), Some(ConstView::MethodRef { .. })) =>
                    {
                        return true;
                    }
                    Some(Op::Phi { entries }) => {
                        for entry in entries {
                            stack.push(entry.value);
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
    false
}

pub(super) fn resolve_lazy_datasource_get_data(
    ctx: &ReactiveTaintViewCtx<'_, '_>,
    caller_cid: ClassId,
    create_iid: InstId,
    ds_val: ValueId,
    gen_set: &BTreeSet<FuncId>,
    ctor_to_class_site: &HashMap<FuncId, InstId>,
) -> Vec<FuncId> {
    let module = ctx.module();
    let mut out: BTreeSet<FuncId> = BTreeSet::new();
    let is_valid_body = |f: FuncId| -> bool {
        module
            .func(f)
            .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
    };
    for &f in ctx.callgraph().callees_of_call_at(create_iid) {
        if !gen_set.contains(&f)
            && is_valid_body(f)
            && module
                .func(f)
                .and_then(|fd| module.sym.resolve(fd.name))
                .is_some_and(|n| {
                    n == "getData" || n.ends_with(".getData") || n.ends_with("#getData")
                })
        {
            out.insert(f);
        }
    }

    let mut ds_sites = AllocSiteSet::new();
    {
        let oracle = ctx.oracle();
        ds_sites.union_with(&oracle.site_info_at(ds_val, create_iid).sites);
        ds_sites.union_with(&oracle.known_sites_at(ds_val, create_iid));
        ds_sites.union_with(&oracle.may_sites_at(ds_val, create_iid));
        let p_ds = peel_movs(module, ds_val);
        if let Some(ValueDef::Inst(liid)) = module.value(p_ds).map(|v| v.def)
            && let Some(Op::LoadProp {
                object: ds_obj,
                name: ds_prop,
            }) = module.inst(liid).map(|i| &i.op)
        {
            let stores = match ctx.links().inst_func(module, create_iid) {
                Some(fid) => ctx.prop_stores().stores_for_load(
                    module,
                    Some(ctx.links()),
                    fid,
                    *ds_obj,
                    *ds_prop,
                ),
                None => std::borrow::Cow::Borrowed(ctx.prop_stores().get(caller_cid, *ds_prop)),
            };
            for &(_, sval) in stores.iter() {
                ds_sites.union_with(&oracle.site_info_at(sval, create_iid).sites);
                ds_sites.union_with(&oracle.known_sites_at(sval, create_iid));
                ds_sites.union_with(&oracle.may_sites_at(sval, create_iid));
            }
        }
    }

    let extract_const_get_data = |cid: ConstId, acc: &mut BTreeSet<FuncId>| {
        let mut stack = vec![cid];
        let mut seen = HybridBitSet::new();
        while let Some(cur) = stack.pop() {
            if !seen.insert(cur.raw()) {
                continue;
            }
            match module.consts.get(cur) {
                Some(ConstView::ArrayLiteral(items)) => {
                    let mut prev_is_gd = false;
                    for &ic in items {
                        match module.consts.get(ic) {
                            Some(ConstView::String(s)) => {
                                prev_is_gd = module.sym.resolve(s) == Some("getData");
                            }
                            Some(ConstView::MethodRef { func, .. }) => {
                                if prev_is_gd && is_valid_body(func) {
                                    acc.insert(func);
                                }
                                prev_is_gd = false;
                            }
                            Some(ConstView::LiteralBufferRef(inner)) => {
                                prev_is_gd = false;
                                stack.push(inner);
                            }
                            Some(ConstView::ArrayLiteral(_) | ConstView::ObjectLiteral(_)) => {
                                prev_is_gd = false;
                                stack.push(ic);
                            }
                            _ => {
                                prev_is_gd = false;
                            }
                        }
                    }
                }
                Some(ConstView::ObjectLiteral(entries)) => {
                    for entry in entries {
                        if let (Some(ConstView::String(s)), Some(ConstView::MethodRef { func, .. })) =
                            (module.consts.get(entry.key), module.consts.get(entry.value))
                            && module.sym.resolve(s) == Some("getData")
                            && is_valid_body(func)
                        {
                            acc.insert(func);
                        }
                        stack.push(entry.value);
                    }
                }
                Some(ConstView::LiteralBufferRef(inner)) => stack.push(inner),
                _ => {}
            }
        }
    };

    for s in ds_sites.iter() {
        let Some(s_inst) = module.inst(s) else {
            continue;
        };
        match &s_inst.op {
            Op::Call {
                callee: cls_v,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            } => {
                let mut cls_queue: VecDeque<InstId> = VecDeque::new();
                let mut seen_cls: HashSet<InstId> = HashSet::new();
                let p_cls = peel_movs(module, *cls_v);
                if let Some(ValueDef::Inst(ciid)) = module.value(p_cls).map(|v| v.def)
                    && matches!(
                        module.inst(ciid).map(|i| &i.op),
                        Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
                    )
                    && seen_cls.insert(ciid)
                {
                    cls_queue.push_back(ciid);
                }
                for &ctor_f in ctx.callgraph().callees_of_call_at(s) {
                    if let Some(&ciid) = ctor_to_class_site.get(&ctor_f)
                        && seen_cls.insert(ciid)
                    {
                        cls_queue.push_back(ciid);
                    }
                }
                while let Some(ciid) = cls_queue.pop_front() {
                    if seen_cls.len() > 16 {
                        break;
                    }
                    let Some(Op::DefineClass(cls) | Op::DefineSendableClass(cls)) =
                        module.inst(ciid).map(|i| &i.op)
                    else {
                        continue;
                    };
                    extract_const_get_data(cls.members, &mut out);
                    if let Some(ctor_fd) = module.func(cls.ctor) {
                        let oracle = ctx.oracle();
                        for &cb in &ctor_fd.blocks {
                            let Some(cbb) = module.block(cb) else {
                                continue;
                            };
                            for &ci in &cbb.insts {
                                if let Some(
                                    Op::StoreProp { name, value, .. }
                                    | Op::StoreOwnPropName { name, value, .. }
                                    | Op::DefineMethod {
                                        name, func: value, ..
                                    },
                                ) = module.inst(ci).map(|i| &i.op)
                                    && module.sym.resolve(*name) == Some("getData")
                                {
                                    for f in erek_taint::gap::resolve_callback_funcs(
                                        module, &oracle, *value, ci,
                                    ) {
                                        out.insert(f);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(her_v) = cls.heritage {
                        let ph = peel_movs(module, her_v);
                        if let Some(ValueDef::Inst(hiid)) = module.value(ph).map(|v| v.def)
                            && matches!(
                                module.inst(hiid).map(|i| &i.op),
                                Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
                            )
                            && seen_cls.insert(hiid)
                        {
                            cls_queue.push_back(hiid);
                        }
                        let oracle = ctx.oracle();
                        for hs in oracle.known_sites_at(her_v, ciid).iter() {
                            if matches!(
                                module.inst(hs).map(|i| &i.op),
                                Some(Op::DefineClass(_) | Op::DefineSendableClass(_))
                            ) && seen_cls.insert(hs)
                            {
                                cls_queue.push_back(hs);
                            }
                        }
                    }
                }
            }
            Op::AllocObject { shape } => {
                extract_const_get_data(*shape, &mut out);
                if let Some(owner_f) = ctx.links().inst_func(module, s)
                    && let Some(ofd) = module.func(owner_f)
                {
                    let oracle = ctx.oracle();
                    for &ob in &ofd.blocks {
                        let Some(obb) = module.block(ob) else {
                            continue;
                        };
                        for &oi in &obb.insts {
                            if let Some(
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
                                },
                            ) = module.inst(oi).map(|i| &i.op)
                                && module.sym.resolve(*name) == Some("getData")
                                && (matches!(
                                    module.value(peel_movs(module, *object)).map(|v| v.def),
                                    Some(ValueDef::Inst(di)) if di == s
                                ) || oracle.known_sites_at(*object, oi).contains(s))
                            {
                                for f in erek_taint::gap::resolve_callback_funcs(
                                    module, &oracle, *value, oi,
                                ) {
                                    out.insert(f);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out.into_iter().collect()
}
