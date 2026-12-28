//! Callee, component-provider, class-definition, and object-property resolution
//! helpers for [`super::discover_rn_entries`].

use std::collections::{BTreeMap, BTreeSet};

use erek_analysis::dataflow::peel_movs;
use erek_analysis::module_link::{ModuleLinkTable, ModuleSlotRef};
use erek_ir::collections::HybridBitSet;
use erek_ir::consts::ConstView;
use erek_ir::function::{Inst, ValueDef};
use erek_ir::id::{ClassId, ConstId, FuncId, ModuleRecordId, ValueId};
use erek_ir::module::{Module, ModuleRecordKind};
use erek_ir::op::{CallKind, LexEnvKind, Op};

use crate::metro::{
    InteropCalleeIndex, const_string_from_val, const_string_sym_str, peel_closure_func, sym_str,
};
use crate::specifier::{normalize_rn_specifier, rn_canonical_import_alias};

#[derive(Clone, Debug)]
pub(super) struct ClassDefSummary {
    pub(super) ctor: FuncId,
    pub(super) methods: BTreeMap<String, Vec<FuncId>>,
}

#[derive(Clone, Debug)]
pub(super) enum ComponentTarget {
    Class(ClassDefSummary),
    Func(FuncId),
}

pub(super) fn resolve_provider_targets(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    prov_fid: FuncId,
    class_defs: &BTreeMap<ValueId, ClassDefSummary>,
    cjs_exports: &BTreeMap<FuncId, Vec<ValueId>>,
) -> Vec<ComponentTarget> {
    let Some(fd) = module.func(prov_fid) else {
        return Vec::new();
    };
    let mut vals = Vec::new();
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else { continue };
        for &iid in &bb.insts {
            if let Some(Inst {
                op: Op::Return { value: Some(rv) },
                ..
            }) = module.inst(iid)
            {
                vals.push((prov_fid, *rv));
            }
        }
    }
    resolve_component_values(module, links, interop_idx, vals, class_defs, cjs_exports)
}

pub(super) fn resolve_component_values(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    seed_vals: Vec<(FuncId, ValueId)>,
    class_defs: &BTreeMap<ValueId, ClassDefSummary>,
    cjs_exports: &BTreeMap<FuncId, Vec<ValueId>>,
) -> Vec<ComponentTarget> {
    let mut out = Vec::new();
    let mut visited: BTreeSet<(FuncId, ValueId)> = BTreeSet::new();
    let mut stack = seed_vals;

    while let Some((in_fid, raw_v)) = stack.pop() {
        let owner_cid = links
            .func_class(in_fid)
            .or_else(|| module.func(in_fid).map(|f| f.class_id));
        let v = interop_idx.peel_interop_wrapper_val(owner_cid, raw_v);
        if !visited.insert((in_fid, v)) || visited.len() > 64 {
            continue;
        }
        if let Some(cls_sum) = class_defs.get(&v) {
            out.push(ComponentTarget::Class(cls_sum.clone()));
            continue;
        }
        if let Some(fid) = peel_closure_func(module, v) {
            if module
                .func(fid)
                .is_some_and(|fd| !fd.is_external && !fd.blocks.is_empty())
            {
                out.push(ComponentTarget::Func(fid));
            }
            continue;
        }
        let Some(ValueDef::Inst(iid)) = module.value(v).map(|val| val.def) else {
            continue;
        };
        let Some(inst) = module.inst(iid) else {
            continue;
        };
        match &inst.op {
            Op::Phi { entries } => {
                for entry in entries {
                    stack.push((in_fid, entry.value));
                }
            }
            Op::LoadModuleVar { index, kind } => {
                if let Some(cid) = owner_cid {
                    if kind.is_local() {
                        let sr = ModuleSlotRef {
                            class_id: cid,
                            slot: *index,
                        };
                        for &(sfid, sv) in links.stored_values(sr) {
                            stack.push((sfid, sv));
                        }
                    } else if let Some(ext) = links.external_load(cid, *index) {
                        for &sr in &ext.slots {
                            for &(sfid, sv) in links.stored_values(sr) {
                                stack.push((sfid, sv));
                            }
                        }
                    }
                }
            }
            Op::RequireModule { specifier } => {
                for efid in links.resolve_require_module(module, Some(in_fid), *specifier) {
                    if let Some(exp_vals) = cjs_exports.get(&efid) {
                        for &ev in exp_vals {
                            stack.push((efid, ev));
                        }
                    }
                }
            }
            Op::LoadProp { object, .. } => {
                stack.push((in_fid, *object));
            }
            Op::LoadPropDyn { object, key } if const_string_sym_str(module, *key).is_some() => {
                stack.push((in_fid, *object));
            }
            Op::Call {
                callee,
                args,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } if args.len() == 1 && interop_idx.classify_callee(owner_cid, *callee).is_some() => {
                stack.push((in_fid, args[0]));
            }
            Op::GetLexVar { slot, .. } => {
                if let Some(cid) = module.func(in_fid).map(|f| f.class_id)
                    && let Some(cls) = module.class(cid)
                {
                    for &mfid in &cls.methods {
                        let Some(mfd) = module.func(mfid) else {
                            continue;
                        };
                        for &mb in &mfd.blocks {
                            let Some(mbb) = module.block(mb) else {
                                continue;
                            };
                            for &miid in &mbb.insts {
                                if let Some(Op::PutLexVar {
                                    slot: pslot, value, ..
                                }) = module.inst(miid).map(|i| &i.op)
                                    && pslot == slot
                                {
                                    stack.push((mfid, *value));
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

pub(super) fn index_module_class_defs(module: &Module) -> BTreeMap<ValueId, ClassDefSummary> {
    let mut out: BTreeMap<ValueId, ClassDefSummary> = BTreeMap::new();
    for fd in &module.functions {
        if fd.is_external || fd.blocks.is_empty() {
            continue;
        }
        let mut proto_to_cls: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineClass(dc) | Op::DefineSendableClass(dc) => {
                        if let Some(res) = inst.result {
                            let mut methods = BTreeMap::<String, Vec<FuncId>>::new();
                            inst.op.for_each_class_method(module, |m| {
                                if let Some(key_sym) = m.key_sym {
                                    let mname = sym_str(module, key_sym);
                                    if !mname.is_empty() {
                                        let list = methods.entry(mname.to_owned()).or_default();
                                        if !list.contains(&m.func) {
                                            list.push(m.func);
                                        }
                                    }
                                }
                            });
                            for (mname, funcs) in collect_const_class_members(module, dc.members) {
                                let list = methods.entry(mname).or_default();
                                for func in funcs {
                                    if !list.contains(&func) {
                                        list.push(func);
                                    }
                                }
                            }
                            out.insert(
                                res,
                                ClassDefSummary {
                                    ctor: dc.ctor,
                                    methods,
                                },
                            );
                        }
                    }
                    Op::LoadProp { object, name } if sym_str(module, *name) == "prototype" => {
                        let root = peel_movs(module, *object);
                        if out.contains_key(&root)
                            && let Some(res) = inst.result
                        {
                            proto_to_cls.insert(res, root);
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
                    }
                    | Op::DefineMethod {
                        object,
                        name,
                        func: value,
                        ..
                    } => {
                        let root = peel_movs(module, *object);
                        if let Some(&cls_v) = proto_to_cls.get(&root)
                            && let Some(mfid) = peel_closure_func(module, *value)
                            && let Some(sum) = out.get_mut(&cls_v)
                        {
                            let mname = sym_str(module, *name);
                            if !mname.is_empty() {
                                let list = sum.methods.entry(mname.to_owned()).or_default();
                                if !list.contains(&mfid) {
                                    list.push(mfid);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

fn collect_const_class_members(module: &Module, members: ConstId) -> BTreeMap<String, Vec<FuncId>> {
    let mut map: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    let mut cids = vec![members];
    let mut seen = HybridBitSet::new();
    let mut nested = Vec::new();
    while let Some(cid) = cids.pop() {
        if !seen.insert(cid.raw()) {
            continue;
        }
        nested.clear();
        match module.consts.get(cid) {
            Some(ConstView::ArrayLiteral(items)) => {
                let mut pending: Option<String> = None;
                for &ic in items {
                    match module.consts.get(ic) {
                        Some(ConstView::String(s)) => {
                            pending = Some(sym_str(module, s).to_owned());
                        }
                        Some(ConstView::MethodRef { func, .. }) => {
                            if let Some(mname) = pending.take()
                                && !mname.is_empty()
                            {
                                let list = map.entry(mname).or_default();
                                if !list.contains(&func) {
                                    list.push(func);
                                }
                            }
                        }
                        Some(c) if c.is_composite() => {
                            pending = None;
                            if !seen.contains(ic.raw()) {
                                nested.push(ic);
                            }
                        }
                        _ => {
                            pending = None;
                        }
                    }
                }
                for &child in nested.iter().rev() {
                    cids.push(child);
                }
            }
            Some(ConstView::ObjectLiteral(entries)) => {
                for entry in entries {
                    match (module.consts.get(entry.key), module.consts.get(entry.value)) {
                        (Some(ConstView::String(s)), Some(ConstView::MethodRef { func, .. })) => {
                            let mname = sym_str(module, s);
                            if !mname.is_empty() {
                                let list = map.entry(mname.to_owned()).or_default();
                                if !list.contains(&func) {
                                    list.push(func);
                                }
                            }
                        }
                        (_, Some(vc_const))
                            if vc_const.is_composite() && !seen.contains(entry.value.raw()) =>
                        {
                            nested.push(entry.value);
                        }
                        _ => {}
                    }
                }
                for &child in nested.iter().rev() {
                    cids.push(child);
                }
            }
            _ => {}
        }
    }
    map
}

pub(super) fn index_cjs_default_exports(module: &Module) -> BTreeMap<FuncId, Vec<ValueId>> {
    let mut out: BTreeMap<FuncId, Vec<ValueId>> = BTreeMap::new();
    for rec in &module.module_records {
        let Some(efid) = rec.entry_func else { continue };
        if !matches!(
            rec.kind,
            ModuleRecordKind::Metro { .. } | ModuleRecordKind::Cjs { .. }
        ) {
            continue;
        }
        let Some(fd) = module.func(efid) else {
            continue;
        };
        let mut vals = Vec::new();
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreProp { name, value, .. }
                    | Op::StoreOwnPropName { name, value, .. }
                        if matches!(sym_str(module, *name), "exports" | "default") =>
                    {
                        vals.push(*value);
                    }
                    Op::Return { value: Some(rv) } => vals.push(*rv),
                    _ => {}
                }
            }
        }
        if !vals.is_empty() {
            out.insert(efid, vals);
        }
    }
    out
}

pub(super) fn collect_object_callable_props(
    module: &Module,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller_fid: FuncId,
    obj_val: ValueId,
    class_defs: &BTreeMap<ValueId, ClassDefSummary>,
) -> BTreeMap<String, Vec<FuncId>> {
    let mut out: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    let owner_cid = module.func(caller_fid).map(|f| f.class_id);
    let root = interop_idx.peel_interop_wrapper_val(owner_cid, obj_val);
    if let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def) {
        match module.inst(iid).map(|i| &i.op) {
            Some(Op::Call {
                callee,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            }) => {
                let pc = interop_idx.peel_interop_wrapper_val(owner_cid, *callee);
                if let Some(sum) = class_defs.get(&pc) {
                    return sum.methods.clone();
                }
            }
            Some(Op::AllocObject { shape }) => {
                if let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape) {
                    for entry in entries {
                        if let (
                            Some(ConstView::String(ks)),
                            Some(ConstView::MethodRef { func, .. }),
                        ) = (module.consts.get(entry.key), module.consts.get(entry.value))
                        {
                            let k = sym_str(module, ks);
                            if !k.is_empty() {
                                out.entry(k.to_owned()).or_default().push(func);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for (k, v) in extract_all_object_prop_vals(module, caller_fid, root) {
        if let Some(fid) = peel_closure_func(module, v) {
            let list = out.entry(k).or_default();
            if !list.contains(&fid) {
                list.push(fid);
            }
        }
    }
    out
}

pub(super) fn extract_named_object_props(
    module: &Module,
    interop_idx: &mut InteropCalleeIndex<'_>,
    caller_fid: FuncId,
    obj_val: ValueId,
    want_prop: &str,
) -> Vec<(FuncId, ValueId)> {
    let mut out = Vec::new();
    let owner_cid = module.func(caller_fid).map(|f| f.class_id);
    let root = interop_idx.peel_interop_wrapper_val(owner_cid, obj_val);
    if let Some(ValueDef::Inst(iid)) = module.value(root).map(|v| v.def)
        && let Some(Op::AllocObject { shape }) = module.inst(iid).map(|i| &i.op)
        && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
    {
        for entry in entries {
            if let (Some(ConstView::String(ks)), Some(ConstView::MethodRef { .. })) =
                (module.consts.get(entry.key), module.consts.get(entry.value))
                && sym_str(module, ks) == want_prop
            {
                for (vi, val_entry) in module.values.iter().enumerate() {
                    if val_entry.def == ValueDef::Const(entry.value) {
                        out.push((caller_fid, ValueId::new(vi as u32)));
                        break;
                    }
                }
            }
        }
    }
    for (k, v) in extract_all_object_prop_vals(module, caller_fid, root) {
        if k == want_prop {
            out.push((caller_fid, v));
        }
    }
    out
}

pub(super) fn extract_all_object_prop_vals(
    module: &Module,
    caller_fid: FuncId,
    obj_root: ValueId,
) -> Vec<(String, ValueId)> {
    let mut out = Vec::new();
    let Some(fd) = module.func(caller_fid) else {
        return out;
    };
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
                }
                | Op::DefineMethod {
                    object,
                    name,
                    func: value,
                    ..
                } => {
                    if peel_movs(module, *object) == obj_root {
                        out.push((sym_str(module, *name).to_owned(), *value));
                    }
                }
                Op::StorePropDyn { object, key, value }
                | Op::StoreOwnPropDyn {
                    object, key, value, ..
                } => {
                    if peel_movs(module, *object) == obj_root
                        && let Some(k) = const_string_from_val(module, *key)
                    {
                        out.push((k, *value));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Iteratively resolve a React Native SDK / bridge callee [`ValueId`] into its
/// canonical dotted name.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "single-site convenience wrapper over resolve_rn_callee_name_indexed"
    )
)]
#[must_use]
pub(crate) fn resolve_rn_callee_name(
    module: &Module,
    links: &ModuleLinkTable,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    let mut interop_idx = InteropCalleeIndex::new(module);
    resolve_rn_callee_name_indexed(module, links, &mut interop_idx, in_func, val)
}

/// Iteratively resolve a React Native SDK / bridge callee [`ValueId`] into its
/// canonical dotted name, reusing `interop_idx` across whole-module scans.
#[must_use]
pub(crate) fn resolve_rn_callee_name_indexed(
    module: &Module,
    links: &ModuleLinkTable,
    interop_idx: &mut InteropCalleeIndex<'_>,
    in_func: FuncId,
    val: ValueId,
) -> Option<String> {
    let mut cur_func = in_func;
    let mut cur = val;
    let mut suffixes: Vec<&str> = Vec::new();
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();

    let mut base = loop {
        let owner_cid = links
            .func_class(cur_func)
            .or_else(|| module.func(cur_func).map(|f| f.class_id));
        let root = interop_idx.peel_interop_wrapper_val(owner_cid, cur);
        if !visited.insert(root) || visited.len() > 24 {
            return None;
        }
        let ValueDef::Inst(iid) = module.value(root)?.def else {
            return None;
        };
        match &module.inst(iid)?.op {
            Op::TryGetGlobal { name, .. } => break sym_str(module, *name).to_owned(),
            Op::LoadGlobalObject => break String::new(),
            Op::LoadProp { object, name } => {
                suffixes.push(sym_str(module, *name));
                cur = *object;
            }
            Op::LoadPropDyn { object, key } => {
                let k = const_string_sym_str(module, *key)?;
                if k.is_empty() {
                    return None;
                }
                suffixes.push(k);
                cur = *object;
            }
            Op::RequireModule { specifier } => {
                return resolve_require_spec_name(module, links, cur_func, *specifier).map(
                    |mut b| {
                        append_suffixes(&mut b, suffixes);
                        b
                    },
                );
            }
            Op::LoadModuleVar { index, kind } if kind.is_local() => {
                let cid = owner_cid?;
                let &(sfid, sv) = links
                    .stored_values(ModuleSlotRef {
                        class_id: cid,
                        slot: *index,
                    })
                    .first()?;
                cur_func = sfid;
                cur = sv;
            }
            Op::LoadModuleVar { index, kind } if !kind.is_local() => {
                let cid = owner_cid?;
                let ext = links.external_load(cid, *index)?;
                if let Some(&(spec_sym, imp_sym)) = ext.external_imports.first() {
                    let raw_spec = sym_str(module, spec_sym);
                    let norm_spec =
                        normalize_rn_specifier(raw_spec).unwrap_or_else(|| raw_spec.to_owned());
                    let imp = sym_str(module, imp_sym);
                    if imp == "default" || imp == "*" {
                        break norm_spec;
                    }
                    if let Some(canon) = rn_canonical_import_alias(&norm_spec, imp) {
                        break canon.to_owned();
                    }
                    break format!("{norm_spec}.{imp}");
                }
                if let Some(&sr) = ext.slots.first() {
                    if let Some(&(sfid, sv)) = links.stored_values(sr).first() {
                        cur_func = sfid;
                        cur = sv;
                        continue;
                    }
                    if let Some(rec) = module.class_module_record(sr.class_id) {
                        let rname = sym_str(module, rec.name);
                        break normalize_rn_specifier(rname).unwrap_or_else(|| rname.to_owned());
                    }
                }
                return None;
            }
            Op::GetModuleNamespace { index } => {
                let cid = owner_cid?;
                if let Some(spec_sym) = links.namespace_external(cid, *index) {
                    let raw = sym_str(module, spec_sym);
                    break normalize_rn_specifier(raw).unwrap_or_else(|| raw.to_owned());
                }
                if let Some(tcid) = links.namespace_target(cid, *index)
                    && let Some(rec) = module.class_module_record(tcid)
                {
                    let raw = sym_str(module, rec.name);
                    break normalize_rn_specifier(raw).unwrap_or_else(|| raw.to_owned());
                }
                return None;
            }
            Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                let cid = owner_cid?;
                let (sfid, sv) = unique_class_lex_store(module, cid, *slot)?;
                cur_func = sfid;
                cur = sv;
            }
            Op::Call {
                callee: inner_cal,
                args: inner_args,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => {
                if inner_args.len() == 1
                    && interop_idx.classify_callee(owner_cid, *inner_cal).is_some()
                {
                    cur = inner_args[0];
                    continue;
                }
                let inner_root = interop_idx.peel_interop_wrapper_val(owner_cid, *inner_cal);
                if let Some(ValueDef::Inst(ciid)) = module.value(inner_root).map(|v| v.def)
                    && let Some(Op::TryGetGlobal { name, .. } | Op::LoadProp { name, .. }) =
                        module.inst(ciid).map(|i| &i.op)
                {
                    let s = sym_str(module, *name);
                    if s.contains("Navigator") {
                        break "Navigator".to_owned();
                    }
                    if matches!(
                        s,
                        "TurboModuleRegistry" | "getEnforcing" | "get" | "__turboModuleProxy"
                    ) {
                        if let Some(&spec_arg) = inner_args.first()
                            && let Some(spec_s) = const_string_from_val(module, spec_arg)
                        {
                            break format!("TurboModule.{spec_s}");
                        }
                        break "TurboModule".to_owned();
                    }
                }
                return None;
            }
            Op::Call {
                callee: new_cal,
                kind: CallKind::New | CallKind::NewSpread,
                ..
            } => {
                cur = *new_cal;
            }
            _ => return None,
        }
    };

    append_suffixes(&mut base, suffixes);
    if base.is_empty() { None } else { Some(base) }
}

fn unique_class_lex_store(module: &Module, cid: ClassId, slot: u16) -> Option<(FuncId, ValueId)> {
    let cls = module.class(cid)?;
    let mut found: Option<(FuncId, ValueId)> = None;
    for &mfid in &cls.methods {
        let Some(mfd) = module.func(mfid) else {
            continue;
        };
        for &mb in &mfd.blocks {
            let Some(mbb) = module.block(mb) else {
                continue;
            };
            for &miid in &mbb.insts {
                if let Some(Op::PutLexVar {
                    slot: pslot,
                    value,
                    kind,
                    ..
                }) = module.inst(miid).map(|i| &i.op)
                    && *kind != LexEnvKind::Patch
                    && *pslot == slot
                {
                    let pv = peel_movs(module, *value);
                    match found {
                        None => found = Some((mfid, pv)),
                        Some((_, prev)) if prev == pv => {}
                        Some(_) => return None,
                    }
                }
            }
        }
    }
    found
}

fn append_suffixes(base: &mut String, suffixes: Vec<&str>) {
    for suf in suffixes.into_iter().rev() {
        if suf == "default" {
            if let Some(canon) = rn_canonical_import_alias(base, "default") {
                *base = canon.to_owned();
            }
            continue;
        }
        if base.is_empty() || matches!(base.as_str(), "global" | "globalThis" | "window") {
            *base = suf.to_owned();
            continue;
        }
        if let Some(canon) = rn_canonical_import_alias(base, suf) {
            *base = canon.to_owned();
        } else {
            base.push('.');
            base.push_str(suf);
        }
    }
}

fn resolve_require_spec_name(
    module: &Module,
    links: &ModuleLinkTable,
    in_func: FuncId,
    specifier: ValueId,
) -> Option<String> {
    if let Some(raw_s) = const_string_from_val(module, specifier)
        && !raw_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Some(normalize_rn_specifier(&raw_s).unwrap_or(raw_s));
    }
    let targets = links.resolve_require_module(module, Some(in_func), specifier);
    if let Some(&efid) = targets.first()
        && let Some(cid) = module.func(efid).map(|f| f.class_id)
        && let Some(mid) = module.class(cid).and_then(|c| c.module_record)
    {
        return record_canonical_name(module, mid);
    }
    None
}

fn record_canonical_name(module: &Module, mid: ModuleRecordId) -> Option<String> {
    let rec = module.module_record(mid)?;
    let raw = sym_str(module, rec.name);
    if raw.is_empty() {
        None
    } else {
        Some(normalize_rn_specifier(raw).unwrap_or_else(|| raw.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::specifier::RN_SPECIFIER_POLICY;
    use erek_ir::consts::{Const, ObjectEntry};
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, FunctionData, Value};
    use erek_ir::id::{BlockId, InstId};
    use erek_ir::module::{ClassData, ClassRole, FuncRole, FunctionKind};
    use erek_ir::ty::Ty;
    use erek_ir::verify_module;

    fn emit_val(module: &mut Module, bid: BlockId, op: Op) -> ValueId {
        let iid = InstId::new(module.insts.len() as u32);
        let vid = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        module.insts.push(Inst {
            op,
            result: Some(vid),
            block: bid,
            loc: None,
        });
        module.blocks[bid.index()].insts.push(iid);
        vid
    }

    #[test]
    fn resolve_rn_callee_peels_babel_and_metro_interop_wrappers_and_default() {
        let mut m = Module::new();
        let desc = m.sym.intern("L_GLOBAL;");
        let gname = m.sym.intern("_GLOBAL");
        let mut cls = ClassData::new(desc, gname);
        cls.role = ClassRole::Global;
        let cid = ClassId::new(0);
        m.classes.push(cls);

        let fn_sym = m.sym.intern("entry");
        let fid = FuncId::new(0);
        let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
        fd.role = FuncRole::ModuleInit;
        fd.frame_abi = FrameAbi::HERMES_DEFAULT;
        let bid = BlockId::new(0);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);

        let rn_sym = m.sym.intern("react-native");
        let rn_cid = m.consts.intern(Const::String(rn_sym));
        let spec_v = emit_val(&mut m, bid, Op::LoadConst(rn_cid));
        let req_v = emit_val(&mut m, bid, Op::RequireModule { specifier: spec_v });
        let undef_cid = m.consts.intern(Const::Undefined);
        let undef_v = emit_val(&mut m, bid, Op::LoadConst(undef_cid));

        let mut check_helper = |helper: &str, with_default: bool| -> ValueId {
            let hsym = m.sym.intern(helper);
            let hfn = emit_val(
                &mut m,
                bid,
                Op::TryGetGlobal {
                    name: hsym,
                    default: Some(undef_v),
                },
            );
            let mut obj = emit_val(
                &mut m,
                bid,
                Op::Call {
                    callee: hfn,
                    this: Some(undef_v),
                    args: vec![req_v],
                    kind: CallKind::Direct,
                },
            );
            if with_default {
                let dsym = m.sym.intern("default");
                obj = emit_val(
                    &mut m,
                    bid,
                    Op::LoadProp {
                        object: obj,
                        name: dsym,
                    },
                );
            }
            let lsym = m.sym.intern("Linking");
            let lnk = emit_val(
                &mut m,
                bid,
                Op::LoadProp {
                    object: obj,
                    name: lsym,
                },
            );
            let osym = m.sym.intern("openURL");
            emit_val(
                &mut m,
                bid,
                Op::LoadProp {
                    object: lnk,
                    name: osym,
                },
            )
        };

        let c_def = check_helper("_interopRequireDefault", true);
        let c_wild = check_helper("_interopRequireWildcard", false);
        let c_imp_def = check_helper("importDefault", true);
        let c_imp_all = check_helper("importAll", false);
        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(ret_iid);
        assert!(verify_module(&m).is_ok());

        let links = ModuleLinkTable::build_with_policy(&m, None, RN_SPECIFIER_POLICY);
        for v in [c_def, c_wild, c_imp_def, c_imp_all] {
            assert_eq!(
                resolve_rn_callee_name(&m, &links, fid, v).as_deref(),
                Some("Linking.openURL")
            );
        }
    }

    #[test]
    fn collect_const_class_members_handles_deep_nested_composites_and_object_literals_past_16_cap()
    {
        let mut m = Module::new();
        let f_render = FuncId::new(10);
        let f_mount = FuncId::new(11);
        let f_unmount = FuncId::new(12);

        // Build an ObjectLiteral with 24 methods + 1 nested ObjectLiteral + 1 nested ArrayLiteral
        // wrapped behind 20 nested composite hops (well past the legacy 16-constant cap).
        let mount_k = m.sym.intern("componentDidMount");
        let mount_kc = m.consts.intern(Const::String(mount_k));
        let mount_vc = m.consts.intern(Const::method_ref(f_mount));
        let nested_obj = m.consts.push_object([ObjectEntry::new(mount_kc, mount_vc)]);
        let unmount_k = m.sym.intern("componentWillUnmount");
        let unmount_kc = m.consts.intern(Const::String(unmount_k));
        let unmount_vc = m.consts.intern(Const::method_ref(f_unmount));
        let nested_arr = m.consts.push_array([unmount_kc, unmount_vc]);

        let mut entries = Vec::new();
        for i in 0..24u32 {
            let k = m.sym.intern(&format!("helper_{i}"));
            let kc = m.consts.intern(Const::String(k));
            let vc = m.consts.intern(Const::method_ref(FuncId::new(100 + i)));
            entries.push(ObjectEntry::new(kc, vc));
        }
        let nested_obj_k = m.sym.intern("__lifecycle_obj");
        entries.push(ObjectEntry::new(
            m.consts.intern(Const::String(nested_obj_k)),
            nested_obj,
        ));
        let nested_arr_k = m.sym.intern("__lifecycle_arr");
        entries.push(ObjectEntry::new(
            m.consts.intern(Const::String(nested_arr_k)),
            nested_arr,
        ));
        let render_k = m.sym.intern("render");
        entries.push(ObjectEntry::new(
            m.consts.intern(Const::String(render_k)),
            m.consts.intern(Const::method_ref(f_render)),
        ));

        let mut root = m.consts.push_object(entries);
        for i in 0..20u32 {
            if i % 2 == 0 {
                let hop_k = m.sym.intern(&format!("__nested_hop_{i}"));
                let hop_kc = m.consts.intern(Const::String(hop_k));
                root = m.consts.push_object([ObjectEntry::new(hop_kc, root)]);
            } else {
                root = m.consts.push_array([root]);
            }
        }

        let members = collect_const_class_members(&m, root);
        assert_eq!(members.get("render"), Some(&vec![f_render]));
        assert_eq!(members.get("componentDidMount"), Some(&vec![f_mount]));
        assert_eq!(members.get("componentWillUnmount"), Some(&vec![f_unmount]));
        assert_eq!(members.get("helper_23"), Some(&vec![FuncId::new(123)]));
    }

    #[test]
    fn index_module_class_defs_combines_for_each_class_method_and_nested_composites() {
        let mut m = Module::new();
        let desc = m.sym.intern("L_GLOBAL;");
        let gname = m.sym.intern("_GLOBAL");
        let mut cls = ClassData::new(desc, gname);
        cls.role = ClassRole::Global;
        let cid = ClassId::new(0);
        m.classes.push(cls);

        let make_stub_fn = |m: &mut Module, name: &str| {
            let fn_sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
            fd.frame_abi = FrameAbi::HERMES_DEFAULT;
            fd.blocks.push(bid);
            let ret_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            m.blocks[bid.index()].insts.push(ret_iid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };

        let (f_init, b_init) = make_stub_fn(&mut m, "init");
        m.functions[f_init.index()].role = FuncRole::ModuleInit;
        let (f_ctor, _) = make_stub_fn(&mut m, "ScreenCtor");
        let (f_render, _) = make_stub_fn(&mut m, "render");
        let (f_computed, _) = make_stub_fn(&mut m, "computed_7");
        let (f_mount, _) = make_stub_fn(&mut m, "componentDidMount");

        // Remove the early return from `b_init` so we can emit `DefineClass` + `Return`.
        m.blocks[b_init.index()].insts.clear();

        let render_kc = {
            let s = m.sym.intern("render");
            m.consts.intern(Const::String(s))
        };
        let render_vc = m.consts.intern(Const::method_ref(f_render));
        let aff_c = m.consts.intern(Const::MethodAffiliate(0));
        let prop_kc = {
            let s = m.sym.intern("nonMethodProp");
            m.consts.intern(Const::String(s))
        };
        let prop_vc = m.consts.intern(Const::Int32(42));
        let idx_kc = m.consts.intern(Const::Int32(7));
        let computed_vc = m.consts.intern(Const::method_ref(f_computed));
        let mount_kc = {
            let s = m.sym.intern("componentDidMount");
            m.consts.intern(Const::String(s))
        };
        let mount_vc = m.consts.intern(Const::method_ref(f_mount));
        let nested_obj = m.consts.push_object([ObjectEntry::new(mount_kc, mount_vc)]);
        let nested_kc = {
            let s = m.sym.intern("__lifecycle_nested");
            m.consts.intern(Const::String(s))
        };
        let members = m.consts.push_array([
            render_kc,
            render_vc,
            aff_c,
            prop_kc,
            prop_vc,
            idx_kc,
            computed_vc,
            nested_kc,
            nested_obj,
        ]);

        let cls_v = emit_val(
            &mut m,
            b_init,
            Op::DefineClass(Box::new(erek_ir::op::DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 4,
            })),
        );
        let ret_iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b_init,
            loc: None,
        });
        m.blocks[b_init.index()].insts.push(ret_iid);
        assert!(verify_module(&m).is_ok());

        let defs = index_module_class_defs(&m);
        let summary = defs.get(&cls_v).expect("DefineClass summary must exist");
        assert_eq!(summary.ctor, f_ctor);
        assert_eq!(summary.methods.get("render"), Some(&vec![f_render]));
        assert_eq!(
            summary.methods.get("componentDidMount"),
            Some(&vec![f_mount])
        );
        assert_eq!(summary.methods.get("nonMethodProp"), None);
    }
}
