//! Precise dynamic property-key classification (`classify_dyn_prop_key_precise`)
//! and whole-module write/sealing pre-index (`DynKeyWriteIndex`; `#98`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};

use erek_analysis::callgraph::ClosedDispatchOracle;
use erek_analysis::dataflow::classify_dyn_prop_key;
use erek_analysis::dataflow::heap::FieldKey;
use erek_analysis::dataflow::ifds::CallGraphOracle;
use erek_ir::op::{ClassMemberValue, SuperKey};
use erek_ir::query::const_string_sym;
use erek_ir::ty::{DynPrim, StaticTy, Ty};
use erek_ir::{
    BinOp, BlockId, CallKind, ClassId, ConstId, ConstView, FuncId, FunctionKind, InstId,
    LexEnvKind, LitMethodKind, Module, ObjectEntry, Op, Sym, UnOp, ValueDef, ValueId,
};

use crate::names::{callee_name_candidates_indexed_with_rules, resolve_namespace_classes_cached};
use crate::oracle::Oracle;
use crate::reactive::RenderClosureKind;

use super::indexes::is_global_object;
use super::{DetHashMap, DetHashSet, ParamBinding, SiteClass, TaintProblem, param_binding};

// Soundness of bounded MAX_TRACKED_WRITES cap (#166): `push_write_slot` records up to
// `MAX_TRACKED_WRITES + 1` stores (`65`), and every reader treats `acc.len() > MAX_TRACKED_WRITES`
// as `None` -> `all_numeric = false`, conservatively widening the dynamic key to `FieldKey::AnyDynamic`.
const MAX_TRACKED_WRITES: usize = 64;

/// Whole-module write/mutation pre-index over all non-harness functions (`#98`).
pub(super) struct DynKeyWriteIndex {
    lex_writes_by_site: HashMap<(InstId, u16, LexEnvKind), Vec<ValueId>>,
    unmapped_lex_writes: HashSet<(Option<ClassId>, u16, LexEnvKind)>,
    module_var_writes: HashMap<(ClassId, u32), Vec<ValueId>>,
    mutated_ns_classes: HashSet<ClassId>,
    site_prop_writes: HashMap<(InstId, Sym), Vec<ValueId>>,
    non_numeric_site_props: HashSet<(InstId, Sym)>,
    numeric_lit_inited_site_props: HashSet<(InstId, Sym)>,
    unk_non_numeric_props: HashSet<Sym>,
    deleted_props: HashSet<Sym>,
    getter_or_dyn_accessor_props: HashSet<Sym>,
    has_any_dyn_accessor: bool,
    dyn_mutated_sites: HashSet<InstId>,
    unsealed_numeric_builtins: HashSet<Sym>,
    ctor_inits_memo: RefCell<DetHashMap<(FuncId, Sym), bool>>,
}

#[inline]
fn is_num_const_id(module: &Module, cid: ConstId) -> bool {
    matches!(
        module.consts.get(cid),
        Some(
            ConstView::Int32(_)
                | ConstView::Float32(_)
                | ConstView::Number(_)
                | ConstView::Int64(_)
                | ConstView::UInt64(_)
                | ConstView::BigInt(_)
        )
    )
}

fn push_write_slot(list: &mut Vec<ValueId>, val: ValueId) {
    if list.len() <= MAX_TRACKED_WRITES {
        list.push(val);
    }
}

fn record_const_accessors(module: &Module, root_cid: ConstId, out: &mut HashSet<Sym>) {
    if !module.consts.is_composite(root_cid) {
        return;
    }
    let mut stack = vec![root_cid];
    let mut seen = erek_ir::collections::HybridBitSet::new();
    while let Some(cid) = stack.pop() {
        if !seen.insert(cid.raw()) {
            continue;
        }
        match module.consts.get(cid) {
            Some(ConstView::ArrayLiteral(items)) => {
                let mut pending_str: Option<Sym> = None;
                for &ic in items {
                    match module.consts.get(ic) {
                        Some(ConstView::String(s)) => pending_str = Some(s),
                        Some(ConstView::MethodRef {
                            kind: LitMethodKind::Getter | LitMethodKind::Setter,
                            ..
                        }) => {
                            if let Some(s) = pending_str {
                                out.insert(s);
                            }
                            pending_str = None;
                        }
                        Some(ConstView::MethodRef { .. }) => pending_str = None,
                        Some(c) if c.is_composite() => {
                            pending_str = None;
                            if !seen.contains(ic.raw()) {
                                stack.push(ic);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some(ConstView::TypedArrayLiteral { items, .. }) => {
                for &ic in items {
                    if module.consts.is_composite(ic) && !seen.contains(ic.raw()) {
                        stack.push(ic);
                    }
                }
            }
            Some(ConstView::ObjectLiteral(entries)) => {
                for &ObjectEntry { key: kc, value: vc } in entries {
                    if let (
                        Some(ConstView::String(s)),
                        Some(ConstView::MethodRef {
                            kind: LitMethodKind::Getter | LitMethodKind::Setter,
                            ..
                        }),
                    ) = (module.consts.get(kc), module.consts.get(vc))
                    {
                        out.insert(s);
                    }
                    if module.consts.is_composite(vc) && !seen.contains(vc.raw()) {
                        stack.push(vc);
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn is_induction_step_of(module: &Module, arm_val: ValueId, phi_val: ValueId) -> bool {
    let step = crate::names::peel_movs_fast(module, arm_val);
    let Some(ValueDef::Inst(step_iid)) = module.value(step).map(|v| v.def) else {
        return false;
    };
    let Some(Op::UnaryOp {
        op: UnOp::Inc | UnOp::Dec,
        operand,
    }) = module.inst(step_iid).map(|i| &i.op)
    else {
        return false;
    };
    let mut cur = crate::names::peel_movs_fast(module, *operand);
    // Soundness of bounded 4-step peel (#166): peels at most 4 nested `ToNumeric` /
    // `ToNumber` coercions around a `Phi` loop-induction operand (`i++` / `i--`).
    // Deeper nesting returns `false`, refusing to discharge the `Phi` back-edge as an
    // induction step and conservatively widening the key to `FieldKey::AnyDynamic`.
    for _ in 0..4 {
        if cur == phi_val {
            return true;
        }
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|v| v.def) else {
            break;
        };
        let Some(Op::UnaryOp {
            op: UnOp::ToNumeric | UnOp::ToNumber,
            operand: inner,
        }) = module.inst(iid).map(|i| &i.op)
        else {
            break;
        };
        cur = crate::names::peel_movs_fast(module, *inner);
    }
    cur == phi_val
}

fn is_pure_numeric_builtin_name(cand: &str, argc: usize) -> bool {
    if cand == "Date.now" {
        return argc == 0;
    }
    if matches!(cand, "Number.parseInt" | "Number.parseFloat") {
        return true;
    }
    cand.strip_prefix("Math.").is_some_and(|m| {
        matches!(
            m,
            "abs"
                | "acos"
                | "acosh"
                | "asin"
                | "asinh"
                | "atan"
                | "atan2"
                | "atanh"
                | "cbrt"
                | "ceil"
                | "clz32"
                | "cos"
                | "cosh"
                | "exp"
                | "expm1"
                | "floor"
                | "fround"
                | "hypot"
                | "imul"
                | "log"
                | "log1p"
                | "log2"
                | "log10"
                | "max"
                | "min"
                | "pow"
                | "random"
                | "round"
                | "sign"
                | "sin"
                | "sinh"
                | "sqrt"
                | "tan"
                | "tanh"
                | "trunc"
        )
    })
}

fn has_tdz_hole_guard_in_block(module: &Module, def_iid: InstId, target_val: ValueId) -> bool {
    let Some(inst) = module.inst(def_iid) else {
        return false;
    };
    let Some(bb) = module.block(inst.block) else {
        return false;
    };
    let Some(pos) = bb.insts.iter().position(|&x| x == def_iid) else {
        return false;
    };
    let root = crate::names::peel_movs_fast(module, target_val);
    for &niid in &bb.insts[pos + 1..] {
        let Some(ninst) = module.inst(niid) else {
            continue;
        };
        match &ninst.op {
            Op::ThrowUndefinedIfHole { value, .. }
            | Op::ThrowUndefinedIfHoleWithName { value, .. }
                if crate::names::peel_movs_fast(module, *value) == root =>
            {
                return true;
            }
            Op::LoadPropDyn { .. }
            | Op::StorePropDyn { .. }
            | Op::StoreOwnPropDyn { .. }
            | Op::Call { .. }
            | Op::CallStatic { .. }
            | Op::CallVirt { .. }
            | Op::EtsCallByName { .. }
            | Op::SuspendGenerator { .. }
            | Op::ResumeGenerator { .. } => return false,
            _ => {}
        }
    }
    false
}

impl<'m> TaintProblem<'m> {
    pub(super) fn ensure_dyn_key_writes(&self) {
        if self.dyn_key_writes.borrow().is_some() {
            return;
        }
        let module = self.module;
        let is_rung2 = matches!(*self.oracle.borrow(), Oracle::Rung2(..));
        let mut lex_writes_by_site: HashMap<(InstId, u16, LexEnvKind), Vec<ValueId>> =
            HashMap::new();
        let mut unmapped_lex_writes: HashSet<(Option<ClassId>, u16, LexEnvKind)> = HashSet::new();
        let mut module_var_writes: HashMap<(ClassId, u32), Vec<ValueId>> = HashMap::new();
        let mut mutated_ns_classes: HashSet<ClassId> = HashSet::new();
        let mut site_prop_writes: HashMap<(InstId, Sym), Vec<ValueId>> = HashMap::new();
        let mut non_numeric_site_props: HashSet<(InstId, Sym)> = HashSet::new();
        let mut numeric_lit_inited_site_props: HashSet<(InstId, Sym)> = HashSet::new();
        let mut unk_non_numeric_props: HashSet<Sym> = HashSet::new();
        let mut deleted_props: HashSet<Sym> = HashSet::new();
        let mut getter_or_dyn_accessor_props: HashSet<Sym> = HashSet::new();
        let mut has_any_dyn_accessor = false;
        let mut dyn_mutated_sites = self.collect_non_plain_data_sites();
        let mut unsealed_numeric_builtins: HashSet<Sym> = HashSet::new();

        let mut tracked_builtin_syms: HashSet<Sym> = HashSet::new();
        for idx in 0..module.sym.len() {
            let sym = Sym::new(idx as u32);
            if matches!(module.sym.resolve(sym), Some("Math" | "Date" | "Number")) {
                tracked_builtin_syms.insert(sym);
                if self.global_stores.contains_key(&sym) {
                    unsealed_numeric_builtins.insert(sym);
                }
            }
        }

        let mark_dst_mutated = |fid: FuncId,
                                dst: ValueId,
                                at: InstId,
                                sites: &mut HashSet<InstId>,
                                ns: &mut HashSet<ClassId>| {
            {
                let oracle = self.oracle.borrow();
                for s in oracle.known_sites_at(dst, at).iter() {
                    sites.insert(s);
                }
                for s in oracle.site_info_at(dst, at).sites.iter() {
                    sites.insert(s);
                }
            }
            for &nc in resolve_namespace_classes_cached(
                module,
                &self.links,
                Some(&self.prop_stores),
                fid,
                dst,
            )
            .iter()
            {
                ns.insert(nc);
            }
        };

        for (fi, f) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if Some(fid) == self.harness.fid || f.blocks.is_empty() {
                continue;
            }
            let f_cid_opt = self.links.func_class(fid);
            let f_cid = f_cid_opt.unwrap_or(f.class_id);

            let mut fn_builtin_vals: HashMap<ValueId, Sym> = HashMap::new();
            for &b in &f.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if let Some(rv) = inst.result {
                        match &inst.op {
                            Op::TryGetGlobal { name, .. }
                                if tracked_builtin_syms.contains(name) =>
                            {
                                fn_builtin_vals.insert(rv, *name);
                            }
                            Op::LoadProp { object, name }
                                if tracked_builtin_syms.contains(name)
                                    && is_global_object(module, *object) =>
                            {
                                fn_builtin_vals.insert(rv, *name);
                            }
                            Op::Mov { src } => {
                                if let Some(&bsym) = fn_builtin_vals.get(src) {
                                    fn_builtin_vals.insert(rv, bsym);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            if !fn_builtin_vals.is_empty() {
                let mut changed = true;
                while changed {
                    changed = false;
                    for &b in &f.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            if let Some(inst) = module.inst(iid)
                                && let Op::Mov { src } = &inst.op
                                && let Some(rv) = inst.result
                                && let Some(&bsym) = fn_builtin_vals.get(src)
                            {
                                changed |= fn_builtin_vals.insert(rv, bsym).is_none();
                            }
                        }
                    }
                }
            }

            for &b in &f.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if !fn_builtin_vals.is_empty() {
                        inst.op.for_each_operand(|ov| {
                            let Some(&bsym) = fn_builtin_vals.get(&ov) else {
                                return;
                            };
                            let benign = match &inst.op {
                                Op::Mov { .. } => true,
                                Op::LoadProp { object, .. } => *object == ov,
                                Op::Call {
                                    callee, this, args, ..
                                } => {
                                    *this == Some(ov)
                                        && *callee != ov
                                        && !args.contains(&ov)
                                        && !self.call_has_body_callee(iid)
                                }
                                _ => false,
                            };
                            if !benign {
                                unsealed_numeric_builtins.insert(bsym);
                            }
                        });
                    }
                    match &inst.op {
                        Op::PutLexVar {
                            env,
                            level,
                            slot,
                            value,
                            kind,
                        } => {
                            if self.explicit_lex_env.has_explicit_ssa() || env.as_value().is_some()
                            {
                                let resolved = self.resolve_lex_env_sites(iid, *env, *level);
                                if resolved.has_unknown || resolved.sites.is_empty() {
                                    unmapped_lex_writes.insert((f_cid_opt, *slot, *kind));
                                } else {
                                    for es in resolved.sites.iter() {
                                        push_write_slot(
                                            lex_writes_by_site
                                                .entry((es, *slot, *kind))
                                                .or_default(),
                                            *value,
                                        );
                                    }
                                }
                            } else {
                                let es_list = self.static_lex_env.explicit_sites_at(iid);
                                if es_list.is_empty() {
                                    unmapped_lex_writes.insert((f_cid_opt, *slot, *kind));
                                } else {
                                    for &es in es_list {
                                        push_write_slot(
                                            lex_writes_by_site
                                                .entry((es, *slot, *kind))
                                                .or_default(),
                                            *value,
                                        );
                                    }
                                }
                            }
                        }
                        Op::StoreModuleVar { index, value } => {
                            push_write_slot(
                                module_var_writes.entry((f_cid, *index)).or_default(),
                                *value,
                            );
                        }
                        Op::StoreStaticField { class, field, val } => {
                            if let Some(slot) = crate::names::canonical_static_field_slot(
                                module,
                                &self.links,
                                *class,
                                *field,
                            ) {
                                push_write_slot(module_var_writes.entry(slot).or_default(), *val);
                            }
                        }
                        Op::StoreField {
                            obj: object,
                            class,
                            field,
                            val: value,
                        } => {
                            if is_rung2
                                && let Some(name) =
                                    crate::names::resolve_static_field_sym(module, *class, *field)
                            {
                                self.record_site_prop_write(
                                    *object,
                                    name,
                                    *value,
                                    iid,
                                    &mut site_prop_writes,
                                    &mut unk_non_numeric_props,
                                );
                            }
                        }
                        Op::EtsStoreByName {
                            obj: object,
                            field: name,
                            val: value,
                        } => {
                            if is_rung2 {
                                self.record_site_prop_write(
                                    *object,
                                    *name,
                                    *value,
                                    iid,
                                    &mut site_prop_writes,
                                    &mut unk_non_numeric_props,
                                );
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
                            if is_rung2 {
                                self.record_site_prop_write(
                                    *object,
                                    *name,
                                    *value,
                                    iid,
                                    &mut site_prop_writes,
                                    &mut unk_non_numeric_props,
                                );
                            }
                            for &nc in resolve_namespace_classes_cached(
                                module,
                                &self.links,
                                Some(&self.prop_stores),
                                fid,
                                *object,
                            )
                            .iter()
                            {
                                mutated_ns_classes.insert(nc);
                            }
                        }
                        Op::StoreSuper {
                            key: SuperKey::Name(name),
                            this_value,
                            value,
                        } => {
                            if is_rung2 {
                                self.record_site_prop_write(
                                    *this_value,
                                    *name,
                                    *value,
                                    iid,
                                    &mut site_prop_writes,
                                    &mut unk_non_numeric_props,
                                );
                            }
                        }
                        Op::StoreSuper {
                            key: SuperKey::Dynamic(_),
                            this_value,
                            ..
                        } => {
                            mark_dst_mutated(
                                fid,
                                *this_value,
                                iid,
                                &mut dyn_mutated_sites,
                                &mut mutated_ns_classes,
                            );
                        }
                        Op::StorePropDyn { object, key, value }
                        | Op::StoreOwnPropDyn {
                            object, key, value, ..
                        } => {
                            if let Some(name) = const_string_sym(module, *key) {
                                if is_rung2 {
                                    self.record_site_prop_write(
                                        *object,
                                        name,
                                        *value,
                                        iid,
                                        &mut site_prop_writes,
                                        &mut unk_non_numeric_props,
                                    );
                                }
                                for &nc in resolve_namespace_classes_cached(
                                    module,
                                    &self.links,
                                    Some(&self.prop_stores),
                                    fid,
                                    *object,
                                )
                                .iter()
                                {
                                    mutated_ns_classes.insert(nc);
                                }
                            } else {
                                mark_dst_mutated(
                                    fid,
                                    *object,
                                    iid,
                                    &mut dyn_mutated_sites,
                                    &mut mutated_ns_classes,
                                );
                            }
                        }
                        Op::StorePropIdx { object, .. } | Op::StoreOwnPropIdx { object, .. } => {
                            for &nc in resolve_namespace_classes_cached(
                                module,
                                &self.links,
                                Some(&self.prop_stores),
                                fid,
                                *object,
                            )
                            .iter()
                            {
                                mutated_ns_classes.insert(nc);
                            }
                        }
                        Op::CopyDataProps { dst, .. } => {
                            mark_dst_mutated(
                                fid,
                                *dst,
                                iid,
                                &mut dyn_mutated_sites,
                                &mut mutated_ns_classes,
                            );
                        }
                        Op::DeleteProp { object: dst, key } => {
                            if let Some(ksym) = const_string_sym(module, *key) {
                                deleted_props.insert(ksym);
                            }
                            mark_dst_mutated(
                                fid,
                                *dst,
                                iid,
                                &mut dyn_mutated_sites,
                                &mut mutated_ns_classes,
                            );
                        }
                        Op::DefineGetterSetterByValue { obj, key, .. } => {
                            mark_dst_mutated(
                                fid,
                                *obj,
                                iid,
                                &mut dyn_mutated_sites,
                                &mut mutated_ns_classes,
                            );
                            if let Some(name) = const_string_sym(module, *key) {
                                getter_or_dyn_accessor_props.insert(name);
                            } else {
                                has_any_dyn_accessor = true;
                            }
                        }
                        Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                            inst.op.for_each_class_member(module, |m| match m.value {
                                ClassMemberValue::Method { kind, .. } => {
                                    if matches!(kind, FunctionKind::Getter | FunctionKind::Setter)
                                        && let Some(s) = m.key_sym
                                    {
                                        getter_or_dyn_accessor_props.insert(s);
                                    }
                                }
                                ClassMemberValue::Value(val_cid) => {
                                    record_const_accessors(
                                        module,
                                        val_cid,
                                        &mut getter_or_dyn_accessor_props,
                                    );
                                }
                            });
                        }
                        Op::AllocObject { shape } => {
                            record_const_accessors(
                                module,
                                *shape,
                                &mut getter_or_dyn_accessor_props,
                            );
                            match module.consts.get(*shape) {
                                Some(ConstView::ObjectLiteral(entries)) => {
                                    for &ObjectEntry { key: kc, value: vc } in entries {
                                        if let Some(ConstView::String(s)) = module.consts.get(kc)
                                            && !matches!(
                                                module.consts.get(vc),
                                                Some(ConstView::MethodRef {
                                                    kind: LitMethodKind::Getter
                                                        | LitMethodKind::Setter,
                                                    ..
                                                })
                                            )
                                        {
                                            if is_num_const_id(module, vc) {
                                                numeric_lit_inited_site_props.insert((iid, s));
                                            } else {
                                                non_numeric_site_props.insert((iid, s));
                                            }
                                        }
                                    }
                                }
                                Some(ConstView::ArrayLiteral(items)) => {
                                    let mut pending_prop: Option<Sym> = None;
                                    for &ic in items {
                                        match module.consts.get(ic) {
                                            Some(ConstView::String(s))
                                                if pending_prop.is_none() =>
                                            {
                                                pending_prop = Some(s);
                                            }
                                            Some(ConstView::MethodRef {
                                                kind: LitMethodKind::Getter | LitMethodKind::Setter,
                                                ..
                                            }) => {
                                                pending_prop = None;
                                            }
                                            _ => {
                                                if let Some(ps) = pending_prop.take() {
                                                    if is_num_const_id(module, ic) {
                                                        numeric_lit_inited_site_props
                                                            .insert((iid, ps));
                                                    } else {
                                                        non_numeric_site_props.insert((iid, ps));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        Op::Call { args, .. } => {
                            if let Some(ps) = self.reactive.param_sync_call(iid) {
                                match ps.key {
                                    FieldKey::Named(sname) => {
                                        if is_rung2 {
                                            self.record_site_prop_write(
                                                ps.recv_this,
                                                sname,
                                                ps.val,
                                                iid,
                                                &mut site_prop_writes,
                                                &mut unk_non_numeric_props,
                                            );
                                        }
                                    }
                                    FieldKey::AnyDynamic | FieldKey::AnyIndex => {
                                        mark_dst_mutated(
                                            fid,
                                            ps.recv_this,
                                            iid,
                                            &mut dyn_mutated_sites,
                                            &mut mutated_ns_classes,
                                        );
                                    }
                                }
                            }
                            if let SiteClass::Summary { name, .. } = self.compute_class(iid, true).0
                                && name.as_ref() == "Object.assign"
                                && args.len() >= 2
                            {
                                mark_dst_mutated(
                                    fid,
                                    args[0],
                                    iid,
                                    &mut dyn_mutated_sites,
                                    &mut mutated_ns_classes,
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        *self.dyn_key_writes.borrow_mut() = Some(DynKeyWriteIndex {
            lex_writes_by_site,
            unmapped_lex_writes,
            module_var_writes,
            mutated_ns_classes,
            site_prop_writes,
            non_numeric_site_props,
            numeric_lit_inited_site_props,
            unk_non_numeric_props,
            deleted_props,
            getter_or_dyn_accessor_props,
            has_any_dyn_accessor,
            dyn_mutated_sites,
            unsealed_numeric_builtins,
            ctor_inits_memo: RefCell::new(DetHashMap::default()),
        });
    }

    fn record_site_prop_write(
        &self,
        sobj: ValueId,
        sname: Sym,
        sval: ValueId,
        siid: InstId,
        site_prop_writes: &mut HashMap<(InstId, Sym), Vec<ValueId>>,
        unk_non_numeric_props: &mut HashSet<Sym>,
    ) {
        let p_obj = crate::names::peel_movs_fast(self.module, sobj);
        if let Some(ValueDef::Inst(diid)) = self.module.value(p_obj).map(|v| v.def)
            && matches!(
                self.module.inst(diid).map(|i| &i.op),
                Some(
                    Op::AllocObject { .. }
                        | Op::AllocArray { .. }
                        | Op::NewObject { .. }
                        | Op::NewArray { .. }
                )
            )
        {
            push_write_slot(site_prop_writes.entry((diid, sname)).or_default(), sval);
            return;
        }
        let (eff_sites, has_unk) = {
            let oracle = self.oracle.borrow();
            let s_info = oracle.site_info_at(sobj, siid);
            let sites = if !s_info.sites.is_empty() {
                s_info.sites.clone()
            } else {
                ClosedDispatchOracle::known_sites_ignoring_unknown(&*oracle, sobj, siid)
                    .unwrap_or_default()
            };
            (sites, s_info.has_unknown)
        };
        for s in eff_sites.iter() {
            push_write_slot(site_prop_writes.entry((s, sname)).or_default(), sval);
        }
        let is_extra_numeric = {
            let pv = crate::names::peel_movs_fast(self.module, sval);
            matches!(
                self.module.value(pv).map(|v| v.def),
                Some(ValueDef::Inst(viid))
                    if matches!(
                        self.module.inst(viid).map(|i| &i.op),
                        Some(Op::GetResumeMode { .. })
                    ) || self.is_immutable_builtin_numeric_load(viid)
            )
        };
        if (has_unk || eff_sites.is_empty())
            && !is_extra_numeric
            && classify_dyn_prop_key(self.module, sval) != FieldKey::AnyIndex
        {
            unk_non_numeric_props.insert(sname);
        }
    }

    fn alloc_obj_unconditionally_inits_prop(
        &self,
        alloc_iid: InstId,
        prop: Sym,
        dw: &DynKeyWriteIndex,
    ) -> bool {
        if dw
            .numeric_lit_inited_site_props
            .contains(&(alloc_iid, prop))
        {
            return true;
        }
        let Some(alloc_inst) = self.module.inst(alloc_iid) else {
            return false;
        };
        let Some(alloc_res) = alloc_inst.result else {
            return false;
        };
        let Some(bb) = self.module.block(alloc_inst.block) else {
            return false;
        };
        let Some(pos) = bb.insts.iter().position(|&x| x == alloc_iid) else {
            return false;
        };
        for &niid in &bb.insts[pos + 1..] {
            let Some(ninst) = self.module.inst(niid) else {
                continue;
            };
            match &ninst.op {
                Op::StoreProp { object, name, .. } | Op::StoreOwnPropName { object, name, .. }
                    if *name == prop
                        && crate::names::peel_movs_fast(self.module, *object) == alloc_res =>
                {
                    return true;
                }
                Op::Call { .. }
                | Op::CallStatic { .. }
                | Op::CallVirt { .. }
                | Op::EtsCallByName { .. }
                | Op::RequireModule { .. }
                | Op::Return { .. }
                | Op::Throw { .. }
                | Op::Branch { .. }
                | Op::CondBranch { .. }
                | Op::Switch(_)
                | Op::SuspendGenerator { .. } => return false,
                _ => {}
            }
        }
        false
    }

    fn callees_never_read_prop(&self, root_call: InstId, prop: Sym) -> bool {
        if self.call_resolution_incomplete(root_call) {
            return false;
        }
        let mut queue: VecDeque<FuncId> = VecDeque::new();
        let mut visited: Vec<FuncId> = Vec::new();
        let enqueue = |f: FuncId, q: &mut VecDeque<FuncId>, vis: &mut Vec<FuncId>| -> bool {
            if vis.contains(&f) {
                return true;
            }
            if vis.len() >= 8 {
                return false;
            }
            vis.push(f);
            q.push_back(f);
            true
        };

        for &f in self.callgraph.callees_of_call_at(root_call) {
            if !enqueue(f, &mut queue, &mut visited) {
                return false;
            }
        }
        if let Some(gs) = self.gap_edges.get(&root_call) {
            for &f in gs {
                if !enqueue(f, &mut queue, &mut visited) {
                    return false;
                }
            }
        }
        if visited.is_empty() {
            return false;
        }

        while let Some(cf) = queue.pop_front() {
            let Some(cfd) = self.module.func(cf) else {
                return false;
            };
            if cfd.is_external || cfd.blocks.is_empty() {
                return false;
            }
            for &b in &cfd.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = self.module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::LoadProp { name, .. } | Op::EtsLoadByName { field: name, .. }
                            if *name == prop =>
                        {
                            return false;
                        }
                        Op::LoadField { class, field, .. } => {
                            if crate::names::resolve_static_field_sym(self.module, *class, *field)
                                == Some(prop)
                            {
                                return false;
                            }
                        }
                        Op::LoadPropDyn { key, .. } => {
                            if const_string_sym(self.module, *key).is_none_or(|s| s == prop) {
                                return false;
                            }
                        }
                        Op::LoadSuper {
                            key: SuperKey::Name(name),
                            ..
                        } if *name == prop => return false,
                        Op::LoadSuper {
                            key: SuperKey::Dynamic(_),
                            ..
                        }
                        | Op::CopyDataProps { .. }
                        | Op::CreateObjectWithExcludedKeys { .. } => return false,
                        op if crate::names::is_call_op(op) => {
                            let has_body = self.call_has_body_callee(iid);
                            let has_gap = self.gap_edges.contains_key(&iid);
                            if has_body || has_gap {
                                if self.call_resolution_incomplete(iid) {
                                    return false;
                                }
                                for &sub in self.callgraph.callees_of_call_at(iid) {
                                    if !enqueue(sub, &mut queue, &mut visited) {
                                        return false;
                                    }
                                }
                                if let Some(gs) = self.gap_edges.get(&iid) {
                                    for &sub in gs {
                                        if !enqueue(sub, &mut queue, &mut visited) {
                                            return false;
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
        true
    }

    fn ctor_pre_prefix_safe(
        &self,
        ctor_fid: FuncId,
        entry_b: BlockId,
        stop: (BlockId, usize),
        this_aliases: &HashSet<ValueId>,
        prop: Sym,
    ) -> bool {
        let module = self.module;
        let Some(ctor_fd) = module.func(ctor_fid) else {
            return false;
        };
        let (stop_b, stop_pos) = stop;
        let is_this = |v: ValueId| -> bool {
            this_aliases.contains(&v)
                || this_aliases.contains(&crate::names::peel_movs_fast(module, v))
        };

        let mut reachable_pre: Vec<BlockId> = vec![entry_b];
        let mut bfs: VecDeque<BlockId> = VecDeque::from([entry_b]);
        while let Some(u) = bfs.pop_front() {
            if u == stop_b {
                continue;
            }
            for s in erek_ir::cfg::augmented_succs(module, ctor_fid, u) {
                if !reachable_pre.contains(&s) {
                    reachable_pre.push(s);
                    bfs.push_back(s);
                }
            }
        }
        // Keep `ctor_fd.blocks` declaration/RPO order so early flags (`this_passed_or_captured`)
        // conservatively cover every pre-stop instruction.
        let mut this_passed_or_captured = false;
        let mut check_calls: Vec<(InstId, bool, bool)> = Vec::new();
        for &b in &ctor_fd.blocks {
            if !reachable_pre.contains(&b) {
                continue;
            }
            let Some(bb) = module.block(b) else { continue };
            let slice = if b == stop_b {
                &bb.insts[..stop_pos.min(bb.insts.len())]
            } else {
                bb.insts.as_slice()
            };
            for &iid in slice {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadProp { object, name } if *name == prop && is_this(*object) => {
                        return false;
                    }
                    Op::LoadPropDyn { object, key }
                        if is_this(*object)
                            && const_string_sym(module, *key).is_none_or(|s| s == prop) =>
                    {
                        return false;
                    }
                    Op::LoadSuper {
                        key: SuperKey::Name(name),
                        this_value,
                    } if *name == prop && is_this(*this_value) => {
                        return false;
                    }
                    Op::LoadSuper {
                        key: SuperKey::Dynamic(_),
                        this_value,
                    } if is_this(*this_value) => {
                        return false;
                    }
                    Op::CopyDataProps { dst, src } => {
                        if is_this(*src) || is_this(*dst) {
                            return false;
                        }
                    }
                    Op::CreateObjectWithExcludedKeys { obj, .. } if is_this(*obj) => {
                        return false;
                    }
                    Op::StoreProp { value, .. }
                    | Op::StoreOwnPropName { value, .. }
                    | Op::StorePropDyn { value, .. }
                    | Op::StoreOwnPropDyn { value, .. }
                    | Op::StorePropIdx { value, .. }
                    | Op::StoreOwnPropIdx { value, .. }
                    | Op::StorePrivate { value, .. }
                    | Op::DefinePrivate { value, .. }
                    | Op::StoreSuper { value, .. }
                    | Op::StoreGlobal { value, .. }
                    | Op::StoreGlobalRecord { value, .. }
                    | Op::TryStoreGlobal { value, .. }
                    | Op::StoreModuleVar { value, .. }
                    | Op::StoreField { val: value, .. }
                    | Op::EtsStoreByName { val: value, .. }
                    | Op::StoreElem { val: value, .. }
                    | Op::StoreStaticField { val: value, .. }
                    | Op::Throw { value } => {
                        if is_this(*value) {
                            return false;
                        }
                    }
                    Op::PutLexVar { value, .. } => {
                        if is_this(*value) {
                            this_passed_or_captured = true;
                        }
                    }
                    op if crate::names::is_call_op(op) => {
                        let mut op_has_this = false;
                        inst.op.for_each_operand(|ov| {
                            if is_this(ov) {
                                op_has_this = true;
                            }
                        });
                        let is_super = matches!(
                            op,
                            Op::Call {
                                kind: CallKind::Super
                                    | CallKind::SuperForwardAllArgs
                                    | CallKind::SuperSpread,
                                ..
                            }
                        );
                        if op_has_this && !is_super {
                            this_passed_or_captured = true;
                        }
                        check_calls.push((iid, op_has_this, is_super));
                    }
                    Op::SuspendGenerator { .. } | Op::ResumeGenerator { .. } => return false,
                    _ => {}
                }
            }
        }

        for (call_iid, op_has_this, is_super) in check_calls {
            if is_super {
                if self.call_resolution_incomplete(call_iid) {
                    return false;
                }
                if !self.callgraph.callees_of_call_at(call_iid).is_empty()
                    && !self.callees_never_read_prop(call_iid, prop)
                {
                    return false;
                }
                continue;
            }
            let has_internal =
                self.call_has_body_callee(call_iid) || self.gap_edges.contains_key(&call_iid);
            if (op_has_this || (this_passed_or_captured && has_internal))
                && !self.callees_never_read_prop(call_iid, prop)
            {
                return false;
            }
        }
        true
    }

    fn ctor_unconditionally_inits_prop(
        &self,
        root_ctor: FuncId,
        prop: Sym,
        dw: &DynKeyWriteIndex,
    ) -> bool {
        if let Some(&hit) = dw.ctor_inits_memo.borrow().get(&(root_ctor, prop)) {
            return hit;
        }
        let ans = self.ctor_unconditionally_inits_prop_uncached(root_ctor, prop);
        dw.ctor_inits_memo
            .borrow_mut()
            .insert((root_ctor, prop), ans);
        ans
    }

    fn solve_ctor_this_aliases(
        &self,
        ctor_fd: &erek_ir::FunctionData,
        rpo_blocks: &[BlockId],
        initial_this: &HashSet<ValueId>,
    ) -> (HashSet<ValueId>, HashSet<ValueId>) {
        #[derive(Clone, Copy)]
        enum MayUse {
            DirectVal(u32),
            PutUnknownSlot(u16),
            PutEnvSlots(u32),
        }

        struct MayPut {
            slot: u16,
            eids: Vec<u32>,
            fired: bool,
        }

        #[derive(Clone, Copy)]
        enum MustUse {
            Mov(u32),
            Phi(u32),
            Put(u32),
        }

        struct MustPhi {
            res: u32,
            rem_deps: u32,
        }

        struct MustPut {
            slot: u16,
            eids: Vec<u32>,
            fired: bool,
        }

        #[derive(Default)]
        struct MustEnvSlotState {
            total_puts: u32,
            rem_non_this_puts: u32,
            get_readers: Vec<u32>,
        }

        struct MustGet {
            res: u32,
            rem_unready_eids: u32,
        }

        #[inline]
        fn dedup_eids(raw: &[u32]) -> Vec<u32> {
            let mut out = raw.to_vec();
            out.sort_unstable();
            out.dedup();
            out
        }

        #[inline]
        fn intern_local(
            v: ValueId,
            val_to_local: &mut DetHashMap<ValueId, u32>,
            local_vals: &mut Vec<ValueId>,
        ) -> u32 {
            if let Some(&id) = val_to_local.get(&v) {
                id
            } else {
                let id = local_vals.len() as u32;
                local_vals.push(v);
                val_to_local.insert(v, id);
                id
            }
        }

        let module = self.module;
        let mut seeds_sorted: Vec<ValueId> = initial_this.iter().copied().collect();
        seeds_sorted.sort_unstable();

        let mut val_to_local: DetHashMap<ValueId, u32> = DetHashMap::default();
        let mut local_vals: Vec<ValueId> = Vec::new();
        let seed_locals: Vec<u32> = seeds_sorted
            .iter()
            .map(|&v| intern_local(v, &mut val_to_local, &mut local_vals))
            .collect();

        // 1. Pre-index `may_this_aliases` postings once across `&ctor_fd.blocks`.
        let mut may_val_users: Vec<Vec<MayUse>> = vec![Vec::new(); local_vals.len()];
        let mut may_puts: Vec<MayPut> = Vec::new();
        let mut may_all_gets_by_slot: HashMap<u16, Vec<u32>> = HashMap::new();
        let mut may_empty_eid_gets_by_slot: HashMap<u16, Vec<u32>> = HashMap::new();
        let mut may_gets_by_env_slot: HashMap<(u32, u16), Vec<u32>> = HashMap::new();

        for &b in &ctor_fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if let Some(r) = inst.result {
                            let l_src = intern_local(*src, &mut val_to_local, &mut local_vals);
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            may_val_users.resize_with(local_vals.len(), Vec::new);
                            may_val_users[l_src as usize].push(MayUse::DirectVal(l_r));
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result {
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            let mut seen_in: Vec<u32> = entries
                                .iter()
                                .map(|entry| {
                                    intern_local(entry.value, &mut val_to_local, &mut local_vals)
                                })
                                .collect();
                            seen_in.sort_unstable();
                            seen_in.dedup();
                            may_val_users.resize_with(local_vals.len(), Vec::new);
                            for l_in in seen_in {
                                may_val_users[l_in as usize].push(MayUse::DirectVal(l_r));
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } => {
                        let pv = crate::names::peel_movs_fast(module, *value);
                        let l_v = intern_local(*value, &mut val_to_local, &mut local_vals);
                        let l_pv = intern_local(pv, &mut val_to_local, &mut local_vals);
                        may_val_users.resize_with(local_vals.len(), Vec::new);
                        let use_item = if *kind == LexEnvKind::Patch {
                            MayUse::PutUnknownSlot(*slot)
                        } else {
                            let eids = dedup_eids(self.lex_env_ids_at(iid));
                            if eids.is_empty() {
                                MayUse::PutUnknownSlot(*slot)
                            } else {
                                let pidx = may_puts.len() as u32;
                                may_puts.push(MayPut {
                                    slot: *slot,
                                    eids,
                                    fired: false,
                                });
                                MayUse::PutEnvSlots(pidx)
                            }
                        };
                        may_val_users[l_v as usize].push(use_item);
                        if l_pv != l_v {
                            may_val_users[l_pv as usize].push(use_item);
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } => {
                        if let Some(r) = inst.result {
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            may_val_users.resize_with(local_vals.len(), Vec::new);
                            may_all_gets_by_slot.entry(*slot).or_default().push(l_r);
                            if *kind != LexEnvKind::Patch {
                                let eids = dedup_eids(self.lex_env_ids_at(iid));
                                if eids.is_empty() {
                                    may_empty_eid_gets_by_slot
                                        .entry(*slot)
                                        .or_default()
                                        .push(l_r);
                                } else {
                                    for eid in eids {
                                        may_gets_by_env_slot
                                            .entry((eid, *slot))
                                            .or_default()
                                            .push(l_r);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 2. Pre-index `must_this_aliases` postings once across `rpo_blocks`.
        let mut must_val_users: Vec<Vec<MustUse>> = vec![Vec::new(); local_vals.len()];
        let mut must_phis: Vec<MustPhi> = Vec::new();
        let mut must_puts: Vec<MustPut> = Vec::new();
        let mut unknown_non_this_by_slot: HashMap<u16, u32> = HashMap::new();
        let mut env_slot_state: HashMap<(u32, u16), MustEnvSlotState> = HashMap::new();
        let mut raw_must_gets: Vec<(u32, u16, Vec<u32>)> = Vec::new();

        for &b in rpo_blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if let Some(r) = inst.result {
                            let l_src = intern_local(*src, &mut val_to_local, &mut local_vals);
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            must_val_users.resize_with(local_vals.len(), Vec::new);
                            must_val_users[l_src as usize].push(MustUse::Mov(l_r));
                        }
                    }
                    Op::Phi { entries } => {
                        if let Some(r) = inst.result
                            && !entries.is_empty()
                        {
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            let mut deps: Vec<u32> = entries
                                .iter()
                                .filter(|entry| entry.value != r)
                                .map(|entry| {
                                    intern_local(entry.value, &mut val_to_local, &mut local_vals)
                                })
                                .collect();
                            deps.sort_unstable();
                            deps.dedup();
                            must_val_users.resize_with(local_vals.len(), Vec::new);
                            if !deps.is_empty() {
                                let phi_idx = must_phis.len() as u32;
                                must_phis.push(MustPhi {
                                    res: l_r,
                                    rem_deps: deps.len() as u32,
                                });
                                for l_in in deps {
                                    must_val_users[l_in as usize].push(MustUse::Phi(phi_idx));
                                }
                            }
                        }
                    }
                    Op::PutLexVar {
                        slot, value, kind, ..
                    } if *kind != LexEnvKind::Patch => {
                        let pv = crate::names::peel_movs_fast(module, *value);
                        let l_v = intern_local(*value, &mut val_to_local, &mut local_vals);
                        let l_pv = intern_local(pv, &mut val_to_local, &mut local_vals);
                        must_val_users.resize_with(local_vals.len(), Vec::new);
                        let eids = dedup_eids(self.lex_env_ids_at(iid));
                        if eids.is_empty() {
                            *unknown_non_this_by_slot.entry(*slot).or_default() += 1;
                        } else {
                            for &eid in &eids {
                                let st = env_slot_state.entry((eid, *slot)).or_default();
                                st.total_puts += 1;
                                st.rem_non_this_puts += 1;
                            }
                        }
                        let put_idx = must_puts.len() as u32;
                        must_puts.push(MustPut {
                            slot: *slot,
                            eids,
                            fired: false,
                        });
                        must_val_users[l_v as usize].push(MustUse::Put(put_idx));
                        if l_pv != l_v {
                            must_val_users[l_pv as usize].push(MustUse::Put(put_idx));
                        }
                    }
                    Op::GetLexVar { slot, kind, .. } if *kind != LexEnvKind::Patch => {
                        if let Some(r) = inst.result {
                            let l_r = intern_local(r, &mut val_to_local, &mut local_vals);
                            must_val_users.resize_with(local_vals.len(), Vec::new);
                            let eids = dedup_eids(self.lex_env_ids_at(iid));
                            if !eids.is_empty() {
                                raw_must_gets.push((l_r, *slot, eids));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let n_local = local_vals.len();
        may_val_users.resize_with(n_local, Vec::new);
        must_val_users.resize_with(n_local, Vec::new);

        let mut must_gets: Vec<MustGet> = Vec::new();
        let mut must_gets_by_slot: HashMap<u16, Vec<u32>> = HashMap::new();
        for (l_r, slot, eids) in raw_must_gets {
            if eids.iter().all(|&eid| {
                env_slot_state
                    .get(&(eid, slot))
                    .is_some_and(|st| st.total_puts > 0)
            }) {
                let get_idx = must_gets.len() as u32;
                must_gets.push(MustGet {
                    res: l_r,
                    rem_unready_eids: eids.len() as u32,
                });
                must_gets_by_slot.entry(slot).or_default().push(get_idx);
                for eid in eids {
                    if let Some(st) = env_slot_state.get_mut(&(eid, slot)) {
                        st.get_readers.push(get_idx);
                    }
                }
            }
        }

        // 3. Solve `may_this_aliases` via sparse `Worklist<u32>` in `O(|ctor|)`.
        let mut may_bits = erek_ir::collections::BitSet::new(n_local);
        let mut may_wl = erek_ir::collections::Worklist::<u32>::with_domain(n_local);
        let mut may_this_lex_slots: HashSet<(u32, u16)> = HashSet::new();
        let mut may_slot_has_any_env: HashSet<u16> = HashSet::new();
        let mut may_unknown_this_slots: HashSet<u16> = HashSet::new();

        for &lv in &seed_locals {
            if may_bits.set(lv as usize) {
                may_wl.push(lv);
            }
        }
        while let Some(lv) = may_wl.pop() {
            for &u in &may_val_users[lv as usize] {
                match u {
                    MayUse::DirectVal(lr) => {
                        if may_bits.set(lr as usize) {
                            may_wl.push(lr);
                        }
                    }
                    MayUse::PutUnknownSlot(slot) => {
                        if may_unknown_this_slots.insert(slot)
                            && let Some(readers) = may_all_gets_by_slot.get(&slot)
                        {
                            for &lr in readers {
                                if may_bits.set(lr as usize) {
                                    may_wl.push(lr);
                                }
                            }
                        }
                    }
                    MayUse::PutEnvSlots(pidx) => {
                        let put = &mut may_puts[pidx as usize];
                        if !put.fired {
                            put.fired = true;
                            let slot = put.slot;
                            if may_slot_has_any_env.insert(slot)
                                && let Some(readers) = may_empty_eid_gets_by_slot.get(&slot)
                            {
                                for &lr in readers {
                                    if may_bits.set(lr as usize) {
                                        may_wl.push(lr);
                                    }
                                }
                            }
                            for &eid in &put.eids {
                                if may_this_lex_slots.insert((eid, slot))
                                    && let Some(readers) = may_gets_by_env_slot.get(&(eid, slot))
                                {
                                    for &lr in readers {
                                        if may_bits.set(lr as usize) {
                                            may_wl.push(lr);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Solve `must_this_aliases` via sparse `Worklist<u32>` in `O(|ctor|)`.
        let mut must_bits = erek_ir::collections::BitSet::new(n_local);
        let mut must_wl = erek_ir::collections::Worklist::<u32>::with_domain(n_local);
        for &lv in &seed_locals {
            if must_bits.set(lv as usize) {
                must_wl.push(lv);
            }
        }
        while let Some(lv) = must_wl.pop() {
            for &u in &must_val_users[lv as usize] {
                match u {
                    MustUse::Mov(lr) => {
                        if must_bits.set(lr as usize) {
                            must_wl.push(lr);
                        }
                    }
                    MustUse::Phi(phi_idx) => {
                        let phi = &mut must_phis[phi_idx as usize];
                        if phi.rem_deps > 0 {
                            phi.rem_deps -= 1;
                            if phi.rem_deps == 0 && must_bits.set(phi.res as usize) {
                                must_wl.push(phi.res);
                            }
                        }
                    }
                    MustUse::Put(put_idx) => {
                        let put = &mut must_puts[put_idx as usize];
                        if !put.fired {
                            put.fired = true;
                            let slot = put.slot;
                            if put.eids.is_empty() {
                                let rem = unknown_non_this_by_slot
                                    .get_mut(&slot)
                                    .map(|cnt| {
                                        *cnt = cnt.saturating_sub(1);
                                        *cnt
                                    })
                                    .unwrap_or(0);
                                if rem == 0
                                    && let Some(gids) = must_gets_by_slot.get(&slot)
                                {
                                    for &gid in gids {
                                        let g = &must_gets[gid as usize];
                                        if g.rem_unready_eids == 0 && must_bits.set(g.res as usize)
                                        {
                                            must_wl.push(g.res);
                                        }
                                    }
                                }
                            } else {
                                let slot_unknown_clear =
                                    unknown_non_this_by_slot.get(&slot).copied().unwrap_or(0) == 0;
                                for &eid in &put.eids {
                                    if let Some(st) = env_slot_state.get_mut(&(eid, slot))
                                        && st.rem_non_this_puts > 0
                                    {
                                        st.rem_non_this_puts -= 1;
                                        if st.rem_non_this_puts == 0 {
                                            for &gid in &st.get_readers {
                                                let g = &mut must_gets[gid as usize];
                                                if g.rem_unready_eids > 0 {
                                                    g.rem_unready_eids -= 1;
                                                    if g.rem_unready_eids == 0
                                                        && slot_unknown_clear
                                                        && must_bits.set(g.res as usize)
                                                    {
                                                        must_wl.push(g.res);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let may_out: HashSet<ValueId> = may_bits.iter_ones().map(|i| local_vals[i]).collect();
        let must_out: HashSet<ValueId> = must_bits.iter_ones().map(|i| local_vals[i]).collect();
        (may_out, must_out)
    }

    fn ctor_unconditionally_inits_prop_uncached(&self, root_ctor: FuncId, prop: Sym) -> bool {
        let module = self.module;
        let mut work: Vec<(FuncId, u8)> = vec![(root_ctor, 0)];
        let mut seen: Vec<FuncId> = Vec::new();
        while let Some((ctor_fid, depth)) = work.pop() {
            if seen.contains(&ctor_fid) {
                return false;
            }
            seen.push(ctor_fid);
            let Some(ctor_fd) = module.func(ctor_fid) else {
                return false;
            };
            let Some(entry_b) = ctor_fd.entry() else {
                return false;
            };
            let ParamBinding::Precise {
                this_slot: Some(ts),
                ..
            } = param_binding(module, ctor_fid)
            else {
                return false;
            };
            let Some(&this_param) = ctor_fd.params.get(ts) else {
                return false;
            };
            let Some(dom) = erek_ir::cfg::DomTree::compute_augmented(module, ctor_fid) else {
                return false;
            };

            let mut ret_blocks: Vec<BlockId> = Vec::new();
            for &b in &ctor_fd.blocks {
                if !dom.is_reachable(b) {
                    continue;
                }
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    if let Some(inst) = module.inst(iid) {
                        match &inst.op {
                            Op::Return { .. } => {
                                if !ret_blocks.contains(&b) {
                                    ret_blocks.push(b);
                                }
                            }
                            Op::SuspendGenerator { .. } | Op::ResumeGenerator { .. } => {
                                return false;
                            }
                            _ => {}
                        }
                    }
                }
            }
            if ret_blocks.is_empty() {
                return false;
            }

            let inevitable_blocks: Vec<BlockId> = dom
                .rpo()
                .iter()
                .copied()
                .filter(|&b| {
                    !ctor_fd.try_regions.iter().any(|r| r.protected.contains(&b))
                        && ret_blocks.iter().all(|&rb| dom.dominates(b, rb))
                })
                .collect();
            if inevitable_blocks.is_empty() {
                return false;
            }

            let mut this_aliases: HashSet<ValueId> = HashSet::from([this_param]);
            let mut delegated_supers: Option<(BlockId, usize, Vec<FuncId>)> = None;
            let mut saw_super = false;

            for &b in &inevitable_blocks {
                let Some(bb) = module.block(b) else { continue };
                for (pos, &iid) in bb.insts.iter().enumerate() {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    if !saw_super
                        && let Op::Call { kind, .. } = &inst.op
                        && matches!(
                            kind,
                            CallKind::Super | CallKind::SuperForwardAllArgs | CallKind::SuperSpread
                        )
                    {
                        if self.call_resolution_incomplete(iid) {
                            return false;
                        }
                        saw_super = true;
                        if let Some(sr) = inst.result {
                            this_aliases.insert(sr);
                        }
                        let scs = self.callgraph.callees_of_call_at(iid);
                        if !scs.is_empty() {
                            delegated_supers = Some((b, pos, scs.to_vec()));
                        }
                    }
                }
            }

            // Propagate both `may_this_aliases` (for conservative pre-init read/escape
            // rejection in `ctor_pre_prefix_safe`) and `must_this_aliases` (for positive
            // `return this` and `this.<prop> = ...` store attribution) via constructor-local
            // postings and deterministic sparse `Worklist<u32>`s in `O(|ctor|)` (`#166`).
            let (may_this_aliases, must_this_aliases) =
                self.solve_ctor_this_aliases(ctor_fd, dom.rpo(), &this_aliases);

            // Reject constructors explicitly returning a non-`this` object (`return otherObj`).
            for &rb in &ret_blocks {
                let Some(rbb) = module.block(rb) else {
                    continue;
                };
                for &iid in &rbb.insts {
                    if let Some(Op::Return { value: Some(rv) }) = module.inst(iid).map(|i| &i.op) {
                        let prv = crate::names::peel_movs_fast(module, *rv);
                        let is_undef = match module.value(prv).map(|v| v.def) {
                            Some(ValueDef::Const(cid)) => {
                                matches!(module.consts.get(cid), Some(ConstView::Undefined))
                            }
                            Some(ValueDef::Inst(ciid)) => matches!(
                                module.inst(ciid).map(|i| &i.op),
                                Some(Op::LoadConst(cid))
                                    if matches!(module.consts.get(*cid), Some(ConstView::Undefined))
                            ),
                            _ => false,
                        };
                        if !is_undef
                            && !must_this_aliases.contains(rv)
                            && !must_this_aliases.contains(&prv)
                        {
                            return false;
                        }
                    }
                }
            }

            let mut init_loc: Option<(BlockId, usize)> = None;
            'find_init: for &b in &inevitable_blocks {
                let Some(bb) = module.block(b) else { continue };
                for (pos, &iid) in bb.insts.iter().enumerate() {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    let matched_store = match &inst.op {
                        Op::StoreProp { object, name, .. }
                        | Op::StoreOwnPropName { object, name, .. }
                            if *name == prop =>
                        {
                            Some(*object)
                        }
                        Op::StorePropDyn { object, key, .. }
                        | Op::StoreOwnPropDyn { object, key, .. }
                            if const_string_sym(module, *key) == Some(prop) =>
                        {
                            Some(*object)
                        }
                        _ => None,
                    };
                    if let Some(obj) = matched_store {
                        let root = crate::names::peel_movs_fast(module, obj);
                        if must_this_aliases.contains(&obj) || must_this_aliases.contains(&root) {
                            init_loc = Some((b, pos));
                            break 'find_init;
                        }
                    }
                }
            }

            if let Some(init_stop) = init_loc {
                if !self.ctor_pre_prefix_safe(ctor_fid, entry_b, init_stop, &may_this_aliases, prop)
                {
                    return false;
                }
                continue;
            }

            let Some((sup_b, sup_pos, scs)) = delegated_supers else {
                return false;
            };
            // Soundness of bounded 4-level super-ctor peel (#166): exceeding 4 super
            // inheritance levels returns `false` (refusing must-init proof -> conservative `AnyDynamic`).
            if depth >= 4
                || !self.ctor_pre_prefix_safe(
                    ctor_fid,
                    entry_b,
                    (sup_b, sup_pos),
                    &may_this_aliases,
                    prop,
                )
            {
                return false;
            }
            for sc in scs {
                work.push((sc, depth + 1));
            }
        }
        true
    }

    /// Closed-caller, TDZ-const, and host-sealed-field-aware dynamic property-key
    /// classifier (`#98`).
    pub(super) fn classify_dyn_prop_key_precise(&self, key: ValueId) -> FieldKey {
        if let Some(hit) = self.dyn_key_memo.borrow().get(&key).copied() {
            return hit;
        }
        if self.in_path_replay {
            return classify_dyn_prop_key(self.module, key);
        }
        if let Some(sym) = const_string_sym(self.module, key) {
            let fk = FieldKey::Named(sym);
            self.dyn_key_memo.borrow_mut().insert(key, fk);
            return fk;
        }
        let module = self.module;
        let is_num_const = |cid: ConstId| -> bool {
            matches!(
                module.consts.get(cid),
                Some(
                    ConstView::Int32(_)
                        | ConstView::Float32(_)
                        | ConstView::Number(_)
                        | ConstView::Int64(_)
                        | ConstView::UInt64(_)
                        | ConstView::BigInt(_)
                )
            )
        };
        let is_num_ty = |ty: &Ty| -> bool {
            matches!(
                ty,
                Ty::DynPrim(DynPrim::Number | DynPrim::BigInt)
                    | Ty::Static(
                        StaticTy::I8
                            | StaticTy::U8
                            | StaticTy::I16
                            | StaticTy::U16
                            | StaticTy::I32
                            | StaticTy::U32
                            | StaticTy::I64
                            | StaticTy::U64
                            | StaticTy::F32
                            | StaticTy::F64
                    )
            )
        };

        let mut stack: Vec<(ValueId, u8)> = vec![(key, 0u8)];
        let mut visited: DetHashSet<ValueId> = DetHashSet::default();
        let mut all_numeric = true;

        while let Some((raw_v, param_depth)) = stack.pop() {
            let v = crate::names::peel_movs_fast(module, raw_v);
            if visited.contains(&v) {
                continue;
            }
            // Soundness of bounded 512-node expression walk (#166): hitting the visited
            // node budget aborts must-numeric proof (`all_numeric = false`), conservatively
            // widening the dynamic property key to `FieldKey::AnyDynamic`.
            if visited.len() >= 512 {
                all_numeric = false;
                break;
            }
            visited.insert(v);
            let Some(val) = module.value(v) else {
                all_numeric = false;
                break;
            };
            if is_num_ty(&val.ty) {
                continue;
            }
            match val.def {
                ValueDef::Const(cid) => {
                    if !is_num_const(cid) {
                        all_numeric = false;
                        break;
                    }
                }
                ValueDef::Inst(iid) => {
                    let Some(inst) = module.inst(iid) else {
                        all_numeric = false;
                        break;
                    };
                    match &inst.op {
                        Op::LoadConst(cid) => {
                            if !is_num_const(*cid) {
                                all_numeric = false;
                                break;
                            }
                        }
                        Op::GetResumeMode { .. }
                        | Op::UnaryOp {
                            op:
                                UnOp::Minus
                                | UnOp::BitNot
                                | UnOp::Inc
                                | UnOp::Dec
                                | UnOp::ToNumber
                                | UnOp::ToNumeric,
                            ..
                        } => {}
                        Op::BinaryOp { op, lhs, rhs } => match op {
                            BinOp::Add => {
                                stack.push((*lhs, param_depth));
                                stack.push((*rhs, param_depth));
                            }
                            BinOp::Sub
                            | BinOp::Mul
                            | BinOp::Div
                            | BinOp::Mod
                            | BinOp::Exp
                            | BinOp::Shl
                            | BinOp::Shr
                            | BinOp::Ashr
                            | BinOp::BitAnd
                            | BinOp::BitOr
                            | BinOp::BitXor => {}
                        },
                        Op::Phi { entries } => {
                            if entries.is_empty() {
                                all_numeric = false;
                                break;
                            }
                            let mut any_base_arm = false;
                            for entry in entries {
                                if is_induction_step_of(module, entry.value, v) {
                                    continue;
                                }
                                any_base_arm = true;
                                stack.push((entry.value, param_depth));
                            }
                            if !any_base_arm {
                                all_numeric = false;
                                break;
                            }
                        }
                        Op::GetLexVar {
                            env,
                            level,
                            slot,
                            kind,
                        } => {
                            if *kind == LexEnvKind::Patch
                                || !has_tdz_hole_guard_in_block(module, iid, v)
                            {
                                all_numeric = false;
                                break;
                            }
                            let es_vec: Vec<InstId> = if self.explicit_lex_env.has_explicit_ssa()
                                || env.as_value().is_some()
                            {
                                let resolved = self.resolve_lex_env_sites(iid, *env, *level);
                                if resolved.has_unknown {
                                    Vec::new()
                                } else {
                                    resolved.sites.iter().collect()
                                }
                            } else {
                                self.static_lex_env.explicit_sites_at(iid).to_vec()
                            };
                            let es_list = es_vec.as_slice();
                            if es_list.is_empty() || es_list.len() > 4 {
                                all_numeric = false;
                                break;
                            }
                            self.ensure_closed_dispatch();
                            self.ensure_dyn_key_writes();
                            let unsealed_env =
                                self.closed_dispatch.borrow().as_ref().is_none_or(|cd| {
                                    es_list.iter().any(|es| {
                                        cd.unsealed_lex_env_sites().contains(es)
                                            || self.explicit_lex_env.is_site_non_lex_escaped(*es)
                                    })
                                });
                            if unsealed_env {
                                all_numeric = false;
                                break;
                            }
                            let owner_cid = self
                                .links
                                .inst_func(module, iid)
                                .and_then(|f| self.links.func_class(f));
                            let writes_opt: Option<Vec<ValueId>> = {
                                let dw_borrow = self.dyn_key_writes.borrow();
                                match dw_borrow.as_ref() {
                                    None => None,
                                    Some(dw) => {
                                        if dw
                                            .unmapped_lex_writes
                                            .contains(&(owner_cid, *slot, *kind))
                                        {
                                            None
                                        } else {
                                            let mut acc = Vec::new();
                                            let mut over = false;
                                            for &es in es_list {
                                                if let Some(ws) =
                                                    dw.lex_writes_by_site.get(&(es, *slot, *kind))
                                                {
                                                    acc.extend_from_slice(ws);
                                                    if acc.len() > MAX_TRACKED_WRITES {
                                                        over = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if over || acc.is_empty() {
                                                None
                                            } else {
                                                Some(acc)
                                            }
                                        }
                                    }
                                }
                            };
                            let Some(writes) = writes_opt else {
                                all_numeric = false;
                                break;
                            };
                            if visited.len() == 1 && stack.is_empty() {
                                let first_sym = const_string_sym(module, writes[0]);
                                if let Some(s0) = first_sym
                                    && writes[1..]
                                        .iter()
                                        .all(|&wv| const_string_sym(module, wv) == Some(s0))
                                {
                                    let fk = FieldKey::Named(s0);
                                    self.dyn_key_memo.borrow_mut().insert(key, fk);
                                    return fk;
                                }
                            }
                            for wv in writes {
                                stack.push((wv, param_depth));
                            }
                        }
                        Op::LoadModuleVar { index, kind } => {
                            if !has_tdz_hole_guard_in_block(module, iid, v) {
                                all_numeric = false;
                                break;
                            }
                            let Some(f_cid) = self.links.inst_class(module, iid) else {
                                all_numeric = false;
                                break;
                            };
                            let mut target_slots: Vec<(ClassId, u32)> = Vec::new();
                            if kind.is_local() {
                                target_slots.push((f_cid, *index));
                            } else if let Some(ext) = self.links.external_load(f_cid, *index) {
                                for sr in &ext.slots {
                                    target_slots.push((sr.class_id, sr.slot));
                                }
                                if !ext.external_imports.is_empty() {
                                    target_slots.clear();
                                }
                            }
                            if target_slots.is_empty() || target_slots.len() > 4 {
                                all_numeric = false;
                                break;
                            }
                            self.ensure_dyn_key_writes();
                            let writes_opt: Option<Vec<ValueId>> = {
                                let dw_borrow = self.dyn_key_writes.borrow();
                                match dw_borrow.as_ref() {
                                    None => None,
                                    Some(dw) => {
                                        if target_slots
                                            .iter()
                                            .any(|(c, _)| dw.mutated_ns_classes.contains(c))
                                        {
                                            None
                                        } else {
                                            let mut acc = Vec::new();
                                            let mut over = false;
                                            for ts in &target_slots {
                                                if let Some(ws) = dw.module_var_writes.get(ts) {
                                                    acc.extend_from_slice(ws);
                                                    if acc.len() > MAX_TRACKED_WRITES {
                                                        over = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if over || acc.is_empty() {
                                                None
                                            } else {
                                                Some(acc)
                                            }
                                        }
                                    }
                                }
                            };
                            let Some(writes) = writes_opt else {
                                all_numeric = false;
                                break;
                            };
                            if visited.len() == 1 && stack.is_empty() {
                                let first_sym = const_string_sym(module, writes[0]);
                                if let Some(s0) = first_sym
                                    && writes[1..]
                                        .iter()
                                        .all(|&wv| const_string_sym(module, wv) == Some(s0))
                                {
                                    let fk = FieldKey::Named(s0);
                                    self.dyn_key_memo.borrow_mut().insert(key, fk);
                                    return fk;
                                }
                            }
                            for wv in writes {
                                stack.push((wv, param_depth));
                            }
                        }
                        Op::LoadProp { object, name } => {
                            if self.is_immutable_builtin_numeric_load(iid) {
                                continue;
                            }
                            if !matches!(*self.oracle.borrow(), Oracle::Rung2(..)) {
                                all_numeric = false;
                                break;
                            }
                            let info = self.oracle.borrow().site_info_at(*object, iid);
                            if info.has_unknown || info.sites.is_empty() || info.sites.len() > 128 {
                                all_numeric = false;
                                break;
                            }
                            self.ensure_dyn_key_writes();
                            let sites_host_sealed = {
                                let oracle_ref = self.oracle.borrow();
                                info.sites.iter().all(|s| {
                                    ClosedDispatchOracle::site_may_escape_to_host(&*oracle_ref, s)
                                        == Some(false)
                                })
                            };
                            if !sites_host_sealed {
                                all_numeric = false;
                                break;
                            }
                            let writes_opt: Option<Vec<ValueId>> = {
                                let dw_borrow = self.dyn_key_writes.borrow();
                                match dw_borrow.as_ref() {
                                    None => None,
                                    Some(dw) => {
                                        if dw.has_any_dyn_accessor
                                            || dw.deleted_props.contains(name)
                                            || dw.getter_or_dyn_accessor_props.contains(name)
                                            || dw.unk_non_numeric_props.contains(name)
                                            || info.sites.iter().any(|s| {
                                                dw.dyn_mutated_sites.contains(&s)
                                                    || dw
                                                        .non_numeric_site_props
                                                        .contains(&(s, *name))
                                            })
                                        {
                                            None
                                        } else {
                                            let all_inited = info.sites.iter().all(|s| {
                                                match module.inst(s).map(|i| &i.op) {
                                                    Some(Op::Call {
                                                        kind: CallKind::New,
                                                        ..
                                                    }) => {
                                                        !self.call_resolution_incomplete(s) && {
                                                            let cals =
                                                                self.callgraph.callees_of_call_at(s);
                                                            !cals.is_empty()
                                                                && cals.iter().all(|&cf| {
                                                                    self.ctor_unconditionally_inits_prop(
                                                                        cf, *name, dw,
                                                                    )
                                                                })
                                                        }
                                                    }
                                                    Some(Op::AllocObject { .. }) => {
                                                        self.alloc_obj_unconditionally_inits_prop(
                                                            s, *name, dw,
                                                        )
                                                    }
                                                    _ => false,
                                                }
                                            });
                                            if !all_inited {
                                                None
                                            } else {
                                                let mut acc = Vec::new();
                                                let mut over = false;
                                                for s in info.sites.iter() {
                                                    if let Some(ws) =
                                                        dw.site_prop_writes.get(&(s, *name))
                                                    {
                                                        for &wv in ws {
                                                            if !acc.contains(&wv) {
                                                                acc.push(wv);
                                                                if acc.len() > MAX_TRACKED_WRITES {
                                                                    over = true;
                                                                    break;
                                                                }
                                                            }
                                                        }
                                                        if over {
                                                            break;
                                                        }
                                                    }
                                                }
                                                let all_lit_num = info.sites.iter().all(|s| {
                                                    dw.numeric_lit_inited_site_props
                                                        .contains(&(s, *name))
                                                });
                                                if over || (acc.is_empty() && !all_lit_num) {
                                                    None
                                                } else {
                                                    Some(acc)
                                                }
                                            }
                                        }
                                    }
                                }
                            };
                            let Some(writes) = writes_opt else {
                                all_numeric = false;
                                break;
                            };
                            for wv in writes {
                                stack.push((wv, param_depth));
                            }
                        }
                        Op::Call {
                            callee, args, kind, ..
                        } if !matches!(kind, CallKind::New | CallKind::NewSpread) => {
                            if self.call_has_body_callee(iid) {
                                all_numeric = false;
                                break;
                            }
                            let p_cal = crate::names::peel_movs_fast(module, *callee);
                            let root_sym_opt = match module.value(p_cal).map(|v| v.def) {
                                Some(ValueDef::Inst(liid)) => {
                                    match module.inst(liid).map(|i| &i.op) {
                                        Some(Op::LoadProp { object: b_obj, .. }) => {
                                            let pb = crate::names::peel_movs_fast(module, *b_obj);
                                            match module.value(pb).map(|v| v.def) {
                                                Some(ValueDef::Inst(biid)) => {
                                                    match module.inst(biid).map(|i| &i.op) {
                                                        Some(Op::TryGetGlobal { name, .. }) => {
                                                            Some(*name)
                                                        }
                                                        Some(Op::LoadProp { object: go, name })
                                                            if is_global_object(module, *go) =>
                                                        {
                                                            Some(*name)
                                                        }
                                                        _ => None,
                                                    }
                                                }
                                                _ => None,
                                            }
                                        }
                                        _ => None,
                                    }
                                }
                                _ => None,
                            };
                            let Some(root_sym) = root_sym_opt else {
                                all_numeric = false;
                                break;
                            };
                            if !matches!(
                                module.sym.resolve(root_sym),
                                Some("Math" | "Date" | "Number")
                            ) {
                                all_numeric = false;
                                break;
                            }
                            self.ensure_dyn_key_writes();
                            let unsealed =
                                self.dyn_key_writes.borrow().as_ref().is_none_or(|dw| {
                                    dw.unsealed_numeric_builtins.contains(&root_sym)
                                });
                            if unsealed {
                                all_numeric = false;
                                break;
                            }
                            let Some(caller_fid) = self.links.inst_func(module, iid) else {
                                all_numeric = false;
                                break;
                            };
                            let cands = callee_name_candidates_indexed_with_rules(
                                module,
                                &self.links,
                                Some(&self.prop_stores),
                                self.name_rules(),
                                caller_fid,
                                *callee,
                            );
                            if cands.is_empty()
                                || !cands
                                    .iter()
                                    .all(|c| is_pure_numeric_builtin_name(c, args.len()))
                            {
                                all_numeric = false;
                                break;
                            }
                        }
                        _ => {
                            all_numeric = false;
                            break;
                        }
                    }
                }
                ValueDef::Param(_) => {
                    // Soundness of bounded 6-hop caller-param peel (#166): exceeding 6
                    // interprocedural parameter hops sets `all_numeric = false`, conservatively
                    // widening the dynamic property key to `FieldKey::AnyDynamic`.
                    if param_depth >= 6 {
                        all_numeric = false;
                        break;
                    }
                    self.ensure_param_owner();
                    let owner_opt = self
                        .param_owner
                        .borrow()
                        .as_ref()
                        .and_then(|m| m.get(&v).copied());
                    let Some((fid, slot)) = owner_opt else {
                        all_numeric = false;
                        break;
                    };
                    if self.oracle.borrow().is_func_externally_invocable(fid)
                        || Some(fid) == self.harness.fid
                        || self.param_seeds.iter().any(|(sf, _)| *sf == fid)
                    {
                        all_numeric = false;
                        break;
                    }
                    let ParamBinding::Precise {
                        this_slot,
                        formal_base,
                    } = param_binding(module, fid)
                    else {
                        all_numeric = false;
                        break;
                    };
                    if this_slot == Some(slot) || slot < formal_base {
                        all_numeric = false;
                        break;
                    }
                    let base_callers = self.callgraph.callers_of(fid);
                    let gap_callers = self
                        .rev_gap_call_insts
                        .get(&fid)
                        .map_or(&[][..], Vec::as_slice);
                    if (base_callers.is_empty() && gap_callers.is_empty())
                        || base_callers.len().saturating_add(gap_callers.len()) > 256
                    {
                        all_numeric = false;
                        break;
                    }
                    let arg_idx = slot - formal_base;
                    let mut any_non_self_caller = false;
                    let mut seen_callers: Vec<InstId> =
                        Vec::with_capacity(base_callers.len() + gap_callers.len());
                    for &call_iid in base_callers.iter().chain(gap_callers.iter()) {
                        if seen_callers.contains(&call_iid) {
                            continue;
                        }
                        seen_callers.push(call_iid);
                        if self.reactive.is_uncertain_reactive_call(call_iid) {
                            if self.reactive.has_custom_call_flow(call_iid)
                                || self.gap_edges.contains_key(&call_iid)
                            {
                                all_numeric = false;
                                break;
                            }
                        } else {
                            if let Some(lf) = self.reactive.lazy_create_at(call_iid) {
                                let is_gd_idx = lf.get_data_funcs.contains(&fid) && arg_idx == 0;
                                let is_gen_idx = arg_idx == 1
                                    && (lf.unpaired_gen_funcs.contains(&fid)
                                        || lf
                                            .paired_pop
                                            .and_then(|pi| self.reactive.lazy_pop_at(pi))
                                            .is_some_and(|p| p.gen_funcs.contains(&fid)));
                                if is_gd_idx || is_gen_idx {
                                    any_non_self_caller = true;
                                    continue;
                                }
                                all_numeric = false;
                                break;
                            }
                            if let Some(lp) = self.reactive.lazy_pop_at(call_iid) {
                                if lp.gen_funcs.contains(&fid) && arg_idx == 1 {
                                    any_non_self_caller = true;
                                    continue;
                                }
                                all_numeric = false;
                                break;
                            }
                            if let Some(fe) = self.reactive.foreach_update_at(call_iid) {
                                if fe.wrap_field.is_none()
                                    && fe.gen_funcs.contains(&fid)
                                    && arg_idx == 1
                                {
                                    any_non_self_caller = true;
                                    continue;
                                }
                                all_numeric = false;
                                break;
                            }
                            if let Some(rc) = self.reactive.render_closure_at(call_iid) {
                                if rc.kind == RenderClosureKind::ObserveComponent
                                    && rc.cb_funcs.contains(&fid)
                                    && arg_idx == 0
                                {
                                    any_non_self_caller = true;
                                    continue;
                                }
                                all_numeric = false;
                                break;
                            }
                            if self.reactive.declare_watch_at(call_iid).is_some()
                                || self.gap_edges.contains_key(&call_iid)
                                || self.reactive.is_animate_to_call(call_iid)
                            {
                                all_numeric = false;
                                break;
                            }
                        }
                        let Some(Op::Call {
                            args,
                            kind:
                                CallKind::Direct
                                | CallKind::Dynamic
                                | CallKind::New
                                | CallKind::Super
                                | CallKind::SuperArrow
                                | CallKind::ClassInit,
                            ..
                        }) = module.inst(call_iid).map(|i| &i.op)
                        else {
                            all_numeric = false;
                            break;
                        };
                        let Some(&av) = args.get(arg_idx) else {
                            all_numeric = false;
                            break;
                        };
                        if crate::names::peel_movs_fast(module, av) != v {
                            any_non_self_caller = true;
                        }
                        stack.push((av, param_depth + 1));
                    }
                    if !all_numeric || !any_non_self_caller {
                        all_numeric = false;
                        break;
                    }
                }
                ValueDef::ExceptionParam(_) => {
                    all_numeric = false;
                    break;
                }
            }
        }

        let fk = if all_numeric && !visited.is_empty() {
            FieldKey::AnyIndex
        } else {
            FieldKey::AnyDynamic
        };
        self.dyn_key_memo.borrow_mut().insert(key, fk);
        fk
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use erek_ir::{
        ClassData, ClassRole, Const, Dialect, FrameAbi, FuncBuilder, FuncRole, FunctionKind,
        LitMethodKind, Module, ObjectEntry, Ty, verify_module,
    };

    use super::record_const_accessors;

    #[test]
    fn record_const_accessors_traverses_past_64_nodes_and_deep_nested_composites() {
        let mut module = Module::new();
        let global_sym = module.sym.intern("L_GLOBAL;");
        let mut global_cls = ClassData::new(global_sym, global_sym);
        global_cls.role = ClassRole::Global;
        module.classes.push(global_cls);

        let dyn_params = [Ty::Any, Ty::Any, Ty::Any];
        let mut mk_fn = |name: &str, kind: FunctionKind, role: FuncRole| {
            let sym = module.sym.intern(name);
            let mut b = FuncBuilder::new(
                &mut module,
                sym,
                kind,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &dyn_params,
            );
            b.set_role(role);
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };
        let _ = mk_fn("func_main_0", FunctionKind::Function, FuncRole::ModuleInit);
        let getter_fid = mk_fn("late_getter", FunctionKind::Getter, FuncRole::Normal);
        let setter_fid = mk_fn("late_setter", FunctionKind::Setter, FuncRole::Normal);
        let method_fid = mk_fn("plain_method", FunctionKind::Function, FuncRole::Normal);

        let acc_arr_sym = module.sym.intern("lateArrGetter");
        let acc_obj_sym = module.sym.intern("lateObjSetter");
        let normal_sym = module.sym.intern("plainMethod");
        let placeholder_sym = module.sym.intern("placeholderSlot");

        let c_acc_arr_key = module.consts.intern(Const::String(acc_arr_sym));
        let c_acc_obj_key = module.consts.intern(Const::String(acc_obj_sym));
        let c_normal_key = module.consts.intern(Const::String(normal_sym));
        let c_placeholder_key = module.consts.intern(Const::String(placeholder_sym));
        let c_acc_placeholder = module.consts.intern(Const::AccessorPlaceholder);

        let c_getter = module.consts.intern(Const::method_ref_with_kind(
            getter_fid,
            LitMethodKind::Getter,
        ));
        let c_setter = module.consts.intern(Const::method_ref_with_kind(
            setter_fid,
            LitMethodKind::Setter,
        ));
        let c_plain_method = module.consts.intern(Const::method_ref(method_fid));

        // Nested `ArrayLiteral` inside a 40-hop `ArrayLiteral` chain:
        let inner_arr = module.consts.push_array(vec![
            c_placeholder_key,
            c_acc_placeholder,
            c_normal_key,
            c_plain_method,
            c_acc_arr_key,
            c_getter,
        ]);
        let mut nested_in_arr = inner_arr;
        for _ in 0..40 {
            nested_in_arr = module.consts.push_array(vec![nested_in_arr]);
        }

        // Nested `ObjectLiteral` inside a 40-hop `ObjectLiteral` chain placed past index 80 of an
        // outer `ObjectLiteral` (past the old `seen.len() >= 64` truncation cap):
        let inner_obj = module.consts.push_object([
            ObjectEntry::new(c_placeholder_key, c_acc_placeholder),
            ObjectEntry::new(c_acc_obj_key, c_setter),
        ]);
        let wrap_sym = module.sym.intern("innerWrap");
        let k_wrap_cid = module.consts.intern(Const::String(wrap_sym));
        let mut nested_in_obj = inner_obj;
        for _ in 0..40 {
            nested_in_obj = module
                .consts
                .push_object([ObjectEntry::new(k_wrap_cid, nested_in_obj)]);
        }

        let mut entries: Vec<ObjectEntry> = Vec::with_capacity(82);
        for i in 0..80u32 {
            let ks = module.sym.intern(&format!("k_{i}"));
            let k_cid = module.consts.intern(Const::String(ks));
            let v_cid = module.consts.intern(Const::Int32(i));
            entries.push(ObjectEntry::new(k_cid, v_cid));
        }
        let k_arr_child = module.sym.intern("nestedArr");
        let k_obj_child = module.sym.intern("nestedObj");
        let k_arr_cid = module.consts.intern(Const::String(k_arr_child));
        let v_arr_cid = module.consts.push_array(vec![nested_in_arr]);
        entries.push(ObjectEntry::new(k_arr_cid, v_arr_cid));
        let k_obj_cid = module.consts.intern(Const::String(k_obj_child));
        entries.push(ObjectEntry::new(k_obj_cid, nested_in_obj));

        let root = module.consts.push_object(entries);

        let vrep = verify_module(&module);
        assert!(
            vrep.is_ok(),
            "positive fixture must verify cleanly: {vrep:?}"
        );

        let mut out = HashSet::new();
        record_const_accessors(&module, root, &mut out);
        assert!(
            out.contains(&acc_arr_sym),
            "must discover getter behind 40-hop nested ArrayLiteral chain"
        );
        assert!(
            out.contains(&acc_obj_sym),
            "must discover setter behind 40-hop nested ObjectLiteral chain past 80 ObjectLiteral properties"
        );
        assert!(
            !out.contains(&normal_sym) && !out.contains(&placeholder_sym),
            "non-accessor LitMethodKind::Method and AccessorPlaceholder must not be recorded as static accessors"
        );

        // Deep 512-hop alternating `ArrayLiteral` / `ObjectLiteral` chain + malformed
        // self-referential `ArrayLiteral` cycle under a `256 KiB` stack budget.
        let mut deep_cid = root;
        for _ in 0..512 {
            let arr_cid = module.consts.push_array(vec![deep_cid]);
            deep_cid = module
                .consts
                .push_object([ObjectEntry::new(k_wrap_cid, arr_cid)]);
        }
        let cyc_cid = erek_ir::ConstId::new(module.consts.len() as u32);
        let _ = module.consts.push_array(vec![cyc_cid, deep_cid]);

        let cyclic_out = std::thread::Builder::new()
            .name("dyn-key-256k".to_owned())
            .stack_size(256 * 1024)
            .spawn(move || {
                let mut acc = HashSet::new();
                record_const_accessors(&module, cyc_cid, &mut acc);
                acc
            })
            .expect("spawn 256 KiB thread")
            .join()
            .expect("256 KiB thread must not overflow stack or loop on cycle");
        assert!(cyclic_out.contains(&acc_arr_sym));
        assert!(cyclic_out.contains(&acc_obj_sym));
    }

    #[test]
    fn define_class_member_attrs_override_raw_getter_tag_while_value_members_scan_nested_accessors()
    {
        use std::borrow::Cow;

        use erek_analysis::callgraph::CallGraph;
        use erek_analysis::dataflow::heap::FieldKey;
        use erek_analysis::dataflow::pta::{
            PtaConfig, Rung2AliasOracle, analyze_with_links_and_roots,
        };
        use erek_analysis::module_link::ModuleLinkTable;
        use erek_ir::op::{DefineClassData, MemberAttrs};
        use erek_ir::{ClassId, EsModule, Modifiers, ModuleRecord, ModuleRecordKind, Op};

        use crate::driver::TaintConfig;
        use crate::names::ClassPropStores;
        use crate::oracle::Oracle;
        use crate::problem::TaintProblem;
        use crate::summary::SummaryRegistry;

        let mut module = Module::new();
        let rec_sym = module.sym.intern("Ldyn_key_member_attrs;");
        let mut rec_cls = ClassData::new(rec_sym, rec_sym);
        rec_cls.role = ClassRole::ModuleRecord;
        module.classes.push(rec_cls);
        let mrid = module.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });

        let dyn_params = [Ty::Any, Ty::Any, Ty::Any];
        let mut mk_fn = |name: &str, kind: FunctionKind| {
            let sym = module.sym.intern(name);
            let mut b = FuncBuilder::new(
                &mut module,
                sym,
                kind,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &dyn_params,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            let fid = b.finish();
            module.functions[fid.index()].modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            fid
        };

        let ctor_fid = mk_fn("Cls_ctor", FunctionKind::Constructor);
        let overridden_fn_fid = mk_fn("idx_fn", FunctionKind::Function);
        let real_get_fid = mk_fn("real_getter", FunctionKind::Getter);
        let nested_get_fid = mk_fn("nested_data_getter", FunctionKind::Getter);

        let sym_idx = module.sym.intern("idx");
        let sym_real_get = module.sym.intern("realGetter");
        let sym_data_bag = module.sym.intern("dataBag");
        let sym_nested_acc = module.sym.intern("nestedAcc");

        let k_idx = module.consts.intern(Const::String(sym_idx));
        let k_real_get = module.consts.intern(Const::String(sym_real_get));
        let k_data_bag = module.consts.intern(Const::String(sym_data_bag));
        let k_nested_acc = module.consts.intern(Const::String(sym_nested_acc));

        // Raw `LitMethodKind::Getter` tag on `"idx"`, overridden to `FunctionKind::Function`
        // via `DefineClassData::member_attrs[0]`!
        let v_raw_getter_tag = module.consts.intern(Const::method_ref_with_kind(
            overridden_fn_fid,
            LitMethodKind::Getter,
        ));
        // Raw `LitMethodKind::Method` tag on `"realGetter"`, overridden to `FunctionKind::Getter`
        // via `DefineClassData::member_attrs[1]`!
        let v_raw_method_tag = module.consts.intern(Const::method_ref(real_get_fid));
        // Nested `ObjectLiteral` inside a `ClassMemberValue::Value` data member containing a getter:
        let v_nested_getter = module.consts.intern(Const::method_ref_with_kind(
            nested_get_fid,
            LitMethodKind::Getter,
        ));
        let nested_obj = module
            .consts
            .push_object([ObjectEntry::new(k_nested_acc, v_nested_getter)]);
        let nested_obj_arr = module.consts.push_array(vec![nested_obj]);

        let cls_members = module.consts.push_object([
            ObjectEntry::new(k_idx, v_raw_getter_tag),
            ObjectEntry::new(k_real_get, v_raw_method_tag),
            ObjectEntry::new(k_data_bag, nested_obj_arr),
        ]);

        let c_zero = module.consts.intern(Const::Int32(0));
        let box_shape = module.consts.push_object([
            ObjectEntry::new(k_idx, c_zero),
            ObjectEntry::new(k_real_get, c_zero),
            ObjectEntry::new(k_nested_acc, c_zero),
        ]);

        let main_sym = module.sym.intern("func_main_0");
        let (f_main, v_idx_load, v_real_load, v_nested_load) = {
            let mut b = FuncBuilder::new(
                &mut module,
                main_sym,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &dyn_params,
            );
            b.set_role(FuncRole::ModuleInit);
            let _cls = b.emit_val(
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fid,
                    heritage: None,
                    members: cls_members,
                    member_attrs: vec![
                        MemberAttrs {
                            is_static: false,
                            kind: FunctionKind::Function,
                        },
                        MemberAttrs {
                            is_static: false,
                            kind: FunctionKind::Getter,
                        },
                        MemberAttrs {
                            is_static: false,
                            kind: FunctionKind::Function,
                        },
                    ],
                    count: 0,
                })),
                Ty::Any,
            );
            let box_obj = b.emit_val(Op::AllocObject { shape: box_shape }, Ty::Any);
            let v_idx = b.emit_val(
                Op::LoadProp {
                    object: box_obj,
                    name: sym_idx,
                },
                Ty::Any,
            );
            let v_real = b.emit_val(
                Op::LoadProp {
                    object: box_obj,
                    name: sym_real_get,
                },
                Ty::Any,
            );
            let v_nested = b.emit_val(
                Op::LoadProp {
                    object: box_obj,
                    name: sym_nested_acc,
                },
                Ty::Any,
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            (b.finish(), v_idx, v_real, v_nested)
        };
        module.functions[f_main.index()].modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        module
            .module_record_mut(mrid)
            .expect("module record")
            .entry_func = Some(f_main);

        let vrep = verify_module(&module);
        assert!(vrep.is_ok(), "fixture must verify cleanly: {vrep:?}");

        let links = ModuleLinkTable::build(&module);
        let prop_stores = ClassPropStores::build(&module);
        let base_cg = CallGraph::build_with_links(&module, &links);
        let erek_analysis::dataflow::pta::PtaParts {
            graph: cg,
            tables,
            stats,
        } = analyze_with_links_and_roots(&module, &links, &base_cg, &PtaConfig::default(), None)
            .into_parts();
        let oracle = Oracle::rung2(Rung2AliasOracle::new(&module, tables, stats));
        let reg = SummaryRegistry::with_builtins();
        let cfg = TaintConfig::default();
        let prob = TaintProblem::new_with_indexed(
            &module,
            Cow::Borrowed(&links),
            prop_stores,
            &cg,
            oracle,
            &reg,
            &cfg,
            None,
        );

        assert_eq!(
            prob.classify_dyn_prop_key_precise(v_idx_load),
            FieldKey::AnyIndex,
            "raw LitMethodKind::Getter overridden by MemberAttrs(Function) must NOT poison numeric-key precision on `idx`"
        );
        assert_eq!(
            prob.classify_dyn_prop_key_precise(v_real_load),
            FieldKey::AnyDynamic,
            "projected FunctionKind::Getter via MemberAttrs must block numeric-key classification on `realGetter`"
        );
        assert_eq!(
            prob.classify_dyn_prop_key_precise(v_nested_load),
            FieldKey::AnyDynamic,
            "nested getter inside ClassMemberValue::Value composite literal must block numeric-key classification on `nestedAcc`"
        );

        let dw_borrow = prob.dyn_key_writes.borrow();
        let dw = dw_borrow.as_ref().expect("dyn_key_writes initialized");
        assert!(!dw.getter_or_dyn_accessor_props.contains(&sym_idx));
        assert!(dw.getter_or_dyn_accessor_props.contains(&sym_real_get));
        assert!(dw.getter_or_dyn_accessor_props.contains(&sym_nested_acc));
    }
}
