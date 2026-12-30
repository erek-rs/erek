//! Built-in and reactive model
//! non-mutating / non-escaping call classification for [`super::sealing`].

use std::collections::{HashMap, HashSet, VecDeque};

use erek_ir::query::{ConstPropKey, peel_closure_func, resolve_const_prop_key};
use erek_ir::usedef::ModuleUses;
use erek_ir::{
    CallKind, ConstView, FuncId, FunctionKind, InstId, Module, Op, Sym, ValueDef, ValueId,
};

use super::eval::{
    callee_prop_load, edge_is_pruned_exceptional, is_fresh_plain_alloc_val,
    is_object_or_reflect_global, may_be_null_val, plain_alloc_inst_id,
};
use super::param_flow::FuncParamFlowSummaries;
use super::pta_sealing::is_proxy_callee;
use crate::callgraph::CallGraph;
use crate::callgraph::reactive::{ReactiveModelIndex, ViewRenderCall};
use crate::dataflow::FuncBitSet;
use crate::dataflow::callable::{classify_dyn_prop_key, definitely_not_callable};
use crate::dataflow::heap::{FieldKey, peel_movs};
use crate::dataflow::ifds::CallGraphOracle;
use crate::dataflow::lex_env::StaticLexEnvIndex;
use crate::module_link::ModuleLinkTable;

/// Whether `call_iid` is a modeled reactive component or channel
/// call that does not escape receiver or argument instances to host mutators
/// (excluding dynamic-key `initParam` / `updateParam` with potentially callable values).
pub(super) fn is_non_mutating_reactive_call(
    module: &Module,
    reactive: &ReactiveModelIndex,
    call_iid: InstId,
) -> bool {
    if reactive.is_uncertain_view_sdk_call(call_iid) {
        return false;
    }
    if let Some(psc) = reactive.view_param_sync_call(call_iid) {
        return psc.prop.is_some() || definitely_not_callable(module, psc.value);
    }
    if reactive.wrapper_call(call_iid).is_some()
        || reactive.provide_call(call_iid).is_some()
        || reactive.get_raw_object_arg(call_iid).is_some()
        || reactive.is_root_registration_call(call_iid)
        || reactive.animate_to_call(call_iid).is_some()
        || reactive.data_source_call(call_iid).is_some()
        || reactive.is_polyfill_reflect_set(call_iid)
        || reactive.declare_watch_call(call_iid).is_some()
        || reactive.view_render_call(call_iid).is_some()
        || reactive.is_view_this_bookkeeping_call(call_iid)
        || reactive.is_view_cand_bookkeeping_call(call_iid)
        || reactive.is_subscriber_registry_get_call(call_iid)
        || reactive.sdk_super_method_call(call_iid).is_some()
        || reactive.is_channel_api_call(call_iid)
    {
        return true;
    }
    is_subscriber_manager_stub_noop_call(module, reactive, call_iid)
}

/// Whether `call_iid` is `subscriber registry.Get().delete(...)` or `.id__(...)`.
pub(super) fn is_subscriber_manager_stub_noop_call(
    module: &Module,
    reactive: &ReactiveModelIndex,
    call_iid: InstId,
) -> bool {
    let Some(Op::Call {
        callee,
        this,
        kind: CallKind::Direct | CallKind::Dynamic,
        ..
    }) = module.inst(call_iid).map(|i| &i.op)
    else {
        return false;
    };
    let pcal = peel_movs(module, *callee);
    let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
        return false;
    };
    let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op) else {
        return false;
    };
    if !reactive.is_subscriber_registry_noop_sym(*name) {
        return false;
    }
    let recv = peel_movs(module, *object);
    if !this.is_none_or(|t| peel_movs(module, t) == recv) {
        return false;
    }
    matches!(
        module.value(recv).map(|v| v.def),
        Some(ValueDef::Inst(sm_iid)) if reactive.is_subscriber_registry_get_call(sm_iid)
    )
}

/// Whether `v` (`val_cls` class constructor value) at `call_iid` is passed solely
/// as `args[1]` (`ViewClass`) of a modeled `this.observeComponentCreation*` call.
pub(super) fn is_safe_view_render_class_arg(
    module: &Module,
    reactive: &ReactiveModelIndex,
    call_iid: InstId,
    v: ValueId,
) -> bool {
    if reactive.is_uncertain_view_sdk_call(call_iid) {
        return false;
    }
    let vc = match reactive.view_render_call(call_iid) {
        Some(ViewRenderCall::ObserveComponent {
            view_class: Some(vc),
            ..
        }) => *vc,
        Some(
            ViewRenderCall::ObserveComponent {
                view_class: None, ..
            }
            | ViewRenderCall::IfElseBranch { .. }
            | ViewRenderCall::Callbacks { .. }
            | ViewRenderCall::ForEachUpdate { .. }
            | ViewRenderCall::ForEachWrappedUpdate { .. },
        )
        | None => return false,
    };
    let Some(Op::Call {
        callee, this, args, ..
    }) = module.inst(call_iid).map(|i| &i.op)
    else {
        return false;
    };
    vc == v
        && *callee != v
        && *this != Some(v)
        && args.iter().enumerate().all(|(i, &av)| av != v || i == 1)
}

/// Whether `ov` at `call_iid` is the bound `this.<watchCb>` callback operand of
/// `this.declareWatch(prop, this.onChanged)` (invoked with `this = component`,
/// never torn off with an unbound `this`).
pub(super) fn is_bound_declare_watch_cb_operand(
    module: &Module,
    reactive: &ReactiveModelIndex,
    call_iid: InstId,
    ov: ValueId,
) -> bool {
    if reactive.is_uncertain_view_sdk_call(call_iid) {
        return false;
    }
    let Some(dc) = reactive.declare_watch_call(call_iid) else {
        return false;
    };
    if peel_movs(module, ov) != peel_movs(module, dc.cb) {
        return false;
    }
    let pov = peel_movs(module, ov);
    let Some(ValueDef::Inst(load_iid)) = module.value(pov).map(|v| v.def) else {
        return false;
    };
    let Some(Op::LoadProp { object, .. }) = module.inst(load_iid).map(|i| &i.op) else {
        return false;
    };
    peel_movs(module, *object) == peel_movs(module, dc.recv)
}

fn is_standard_math_method_name(s: &str) -> bool {
    matches!(
        s,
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
            | "log10"
            | "log1p"
            | "log2"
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
}

pub(super) fn is_clean_builtin_member_sym(module: &Module, s: Sym) -> bool {
    let Some(name) = module.sym.resolve(s) else {
        return false;
    };
    is_standard_math_method_name(name)
        || matches!(
            name,
            "Boolean"
                | "isArray"
                | "is"
                | "isNaN"
                | "isFinite"
                | "isInteger"
                | "isSafeInteger"
                | "now"
                | "push"
                | "unshift"
                | "pop"
                | "shift"
                | "includes"
                | "indexOf"
                | "slice"
                | "splice"
                | "length"
                | "info"
                | "warn"
                | "error"
                | "debug"
                | "stringify"
                | "keys"
                | "values"
                | "entries"
                | "hasOwn"
                | "getOwnPropertyNames"
                | "defineProperty"
                | "defineProperties"
                | "setPrototypeOf"
                | "assign"
                | "set"
                | "getPrototypeOf"
        )
}

pub(super) fn is_accessor_or_open_define_method(module: &Module, func_val: ValueId) -> bool {
    peel_closure_func(module, func_val)
        .and_then(|mf| module.func(mf))
        .is_none_or(|mfd| matches!(mfd.kind, FunctionKind::Getter | FunctionKind::Setter))
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks unshadowed global builtin callee shape and call-site operands without allocation"
)]
pub(super) fn is_non_mutating_clean_builtin_call(
    module: &Module,
    global_written_syms: &HashSet<Sym>,
    shadowed_clean_builtin_props: &HashSet<Sym>,
    has_dyn_global_store: bool,
    peeled_callee: ValueId,
    kind: CallKind,
    args_len: usize,
    rv_aliases: &HashSet<ValueId>,
    raw_callee: ValueId,
) -> bool {
    if has_dyn_global_store
        || !matches!(kind, CallKind::Direct | CallKind::Dynamic)
        || rv_aliases.contains(&raw_callee)
        || rv_aliases.contains(&peeled_callee)
    {
        return false;
    }
    let Some(ValueDef::Inst(ciid)) = module.value(peeled_callee).map(|v| v.def) else {
        return false;
    };
    match module.inst(ciid).map(|i| &i.op) {
        Some(Op::TryGetGlobal { name: gname, .. }) => {
            !global_written_syms.contains(gname)
                && !shadowed_clean_builtin_props.contains(gname)
                && module.sym.resolve(*gname) == Some("Boolean")
        }
        Some(Op::LoadProp { object, name }) => {
            let pobj = peel_movs(module, *object);
            let Some(ValueDef::Inst(oiid)) = module.value(pobj).map(|v| v.def) else {
                return false;
            };
            if matches!(module.inst(oiid).map(|i| &i.op), Some(Op::LoadGlobalObject)) {
                return !global_written_syms.contains(name)
                    && !shadowed_clean_builtin_props.contains(name)
                    && module.sym.resolve(*name) == Some("Boolean");
            }
            if shadowed_clean_builtin_props.contains(name) {
                return false;
            }
            let Some(method_name) = module.sym.resolve(*name) else {
                return false;
            };
            let root_sym = match module.inst(oiid).map(|i| &i.op) {
                Some(Op::TryGetGlobal { name: gname, .. }) => *gname,
                Some(Op::LoadProp {
                    object: gobj,
                    name: gname,
                }) => {
                    let pg = peel_movs(module, *gobj);
                    if !matches!(
                        module.value(pg).and_then(|v| match v.def {
                            ValueDef::Inst(gi) => module.inst(gi).map(|i| &i.op),
                            _ => None,
                        }),
                        Some(Op::LoadGlobalObject)
                    ) {
                        return false;
                    }
                    *gname
                }
                _ => return false,
            };
            if global_written_syms.contains(&root_sym) {
                return false;
            }
            match module.sym.resolve(root_sym) {
                Some("console") => {
                    matches!(method_name, "log" | "info" | "warn" | "error" | "debug")
                }
                Some("JSON") => method_name == "stringify",
                Some("Object") => matches!(
                    method_name,
                    "keys" | "values" | "entries" | "is" | "hasOwn" | "getOwnPropertyNames"
                ),
                Some("Array") => method_name == "isArray",
                Some("Number") => matches!(
                    method_name,
                    "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"
                ),
                Some("Date") => method_name == "now" && args_len == 0,
                Some("Math") => is_standard_math_method_name(method_name),
                _ => false,
            }
        }
        _ => false,
    }
}

fn is_specific_global_root(module: &Module, val: ValueId, target_name: &str) -> bool {
    let pv = peel_movs(module, val);
    let Some(ValueDef::Inst(iid)) = module.value(pv).map(|v| v.def) else {
        return false;
    };
    if let Some(Op::TryGetGlobal { name, .. }) = module.inst(iid).map(|i| &i.op) {
        return module.sym.resolve(*name) == Some(target_name);
    }
    if let Some((object, name)) = callee_prop_load(module, pv)
        && module.sym.resolve(name) == Some(target_name)
    {
        let pg = peel_movs(module, object);
        return matches!(
            module.value(pg).and_then(|v| match v.def {
                ValueDef::Inst(giid) => module.inst(giid).map(|gi| &gi.op),
                _ => None,
            }),
            Some(Op::LoadGlobalObject)
        );
    }
    false
}

pub(super) fn is_provably_empty_plain_obj_source(
    module: &Module,
    fd: &erek_ir::FunctionData,
    raw_v: ValueId,
    assign_call_iid: InstId,
) -> bool {
    let root = peel_movs(module, raw_v);
    let Some(ValueDef::Inst(alloc_iid)) = module.value(root).map(|v| v.def) else {
        return false;
    };
    let is_empty_obj_lit = match module.inst(alloc_iid).map(|i| &i.op) {
        Some(Op::AllocObject { shape }) => matches!(
            module.consts.get(*shape),
            Some(ConstView::ObjectLiteral(entries)) if entries.is_empty()
        ),
        _ => false,
    };
    if !is_empty_obj_lit {
        return false;
    }
    let mut mov_aliases: HashSet<ValueId> = HashSet::from([root]);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else {
                continue;
            };
            for &ui in &bb.insts {
                if let Some(uinst) = module.inst(ui)
                    && let Op::Mov { src } = &uinst.op
                    && mov_aliases.contains(src)
                    && let Some(r) = uinst.result
                    && mov_aliases.insert(r)
                {
                    changed = true;
                }
            }
        }
    }
    for &b in &fd.blocks {
        let Some(bb) = module.block(b) else {
            continue;
        };
        for &ui in &bb.insts {
            if ui == alloc_iid {
                continue;
            }
            let Some(uinst) = module.inst(ui) else {
                continue;
            };
            let mut uses_alias = false;
            uinst.op.for_each_operand(|ov| {
                if mov_aliases.contains(&ov) {
                    uses_alias = true;
                }
            });
            if !uses_alias {
                continue;
            }
            match &uinst.op {
                Op::Mov { src } if mov_aliases.contains(src) => {}
                Op::Call {
                    callee, this, args, ..
                } if ui == assign_call_iid
                    && !mov_aliases.contains(callee)
                    && !this.is_some_and(|t| mov_aliases.contains(&t))
                    && !args.first().is_some_and(|a0| mov_aliases.contains(a0)) => {}
                _ => return false,
            }
        }
    }
    true
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates unshadowed own builtin receiver calls without intermediate allocation"
)]
pub(super) fn is_safe_own_builtin_carrier_recv_call(
    module: &Module,
    global_written_syms: &HashSet<Sym>,
    shadowed_clean_builtin_props: &HashSet<Sym>,
    has_dyn_global_store: bool,
    callee: ValueId,
    recv: ValueId,
    args_len: usize,
    kind: CallKind,
    args0_open: bool,
    assign_noop_empty_srcs: bool,
) -> bool {
    let pcal = peel_movs(module, callee);
    let precv = peel_movs(module, recv);
    let Some(ValueDef::Inst(ciid)) = module.value(pcal).map(|v| v.def) else {
        return false;
    };
    let Some(Op::LoadProp {
        object: load_obj,
        name: m_sym,
    }) = module.inst(ciid).map(|i| &i.op)
    else {
        return false;
    };
    if peel_movs(module, *load_obj) != precv {
        return false;
    }
    let empty_aliases: HashSet<ValueId> = HashSet::new();
    if is_non_mutating_clean_builtin_call(
        module,
        global_written_syms,
        shadowed_clean_builtin_props,
        has_dyn_global_store,
        pcal,
        kind,
        args_len,
        &empty_aliases,
        callee,
    ) {
        return true;
    }
    if has_dyn_global_store
        || !matches!(kind, CallKind::Direct | CallKind::Dynamic)
        || !is_object_or_reflect_global(module, recv)
        || shadowed_clean_builtin_props.contains(m_sym)
    {
        return false;
    }
    if module
        .sym
        .lookup("Object")
        .is_some_and(|s| global_written_syms.contains(&s))
        || module
            .sym
            .lookup("Reflect")
            .is_some_and(|s| global_written_syms.contains(&s))
    {
        return false;
    }
    match module.sym.resolve(*m_sym) {
        Some("getPrototypeOf") => true,
        Some("defineProperty" | "defineProperties" | "setPrototypeOf") => !args0_open,
        Some("set") => !args0_open && is_specific_global_root(module, recv, "Reflect"),
        Some("assign") => {
            (!args0_open || assign_noop_empty_srcs)
                && is_specific_global_root(module, recv, "Object")
        }
        _ => false,
    }
}

pub(super) fn func_escaped_as_val_for_ret(
    module: &Module,
    fid: FuncId,
    callgraph: &CallGraph,
) -> bool {
    callgraph.callers_of(fid).is_empty()
        && !module
            .func(fid)
            .is_some_and(|fd| crate::module_link::is_singleton_init_func(module, fd))
}

/// Zero-allocation function-scoped consumer view over [`ModuleUses`].
#[derive(Clone, Copy)]
pub(super) struct FuncUsesView<'a> {
    uses: &'a ModuleUses,
    func: FuncId,
}

impl<'a> FuncUsesView<'a> {
    #[inline]
    pub(super) const fn new(uses: &'a ModuleUses, func: FuncId) -> Self {
        Self { uses, func }
    }

    #[inline]
    pub(super) fn raw_all_users(self, val: ValueId) -> &'a [InstId] {
        self.uses.all_user_insts(val)
    }

    #[inline]
    pub(super) fn owns_inst(self, iid: InstId) -> bool {
        self.uses.inst_owner(iid) == Some(self.func)
    }

    #[inline]
    pub(super) fn has_users_in_func(self, val: ValueId) -> bool {
        self.uses
            .all_user_insts(val)
            .iter()
            .any(|&iid| self.uses.inst_owner(iid) == Some(self.func))
    }

    #[inline]
    pub(super) fn mov_root(self, val: ValueId) -> ValueId {
        self.uses.mov_root(val)
    }
}

pub(super) fn is_reflective_mut_call(
    module: &Module,
    fd: &erek_ir::FunctionData,
    call_iid: InstId,
    pcal: ValueId,
    args: &[ValueId],
) -> bool {
    match callee_prop_load(module, pcal) {
        Some((_, name))
            if matches!(
                module.sym.resolve(name),
                Some(
                    "defineProperty"
                        | "defineProperties"
                        | "setPrototypeOf"
                        | "__defineGetter__"
                        | "__defineSetter__"
                )
            ) =>
        {
            true
        }
        Some((object, name))
            if module.sym.resolve(name) == Some("set")
                && is_object_or_reflect_global(module, object) =>
        {
            true
        }
        Some((object, name))
            if module.sym.resolve(name) == Some("assign")
                && is_object_or_reflect_global(module, object) =>
        {
            let assign_noop_empty_srcs = args.len() >= 2
                && args[1..]
                    .iter()
                    .all(|&s| is_provably_empty_plain_obj_source(module, fd, s, call_iid));
            !assign_noop_empty_srcs
        }
        Some((object, name)) if is_proxy_callee(module, object, name) => true,
        _ => matches!(
            module.value(pcal).and_then(|v| match v.def {
                ValueDef::Inst(ci) => module.inst(ci).map(|i| &i.op),
                _ => None,
            }),
            Some(Op::TryGetGlobal { name, .. }) if module.sym.resolve(*name) == Some("Proxy")
        ),
    }
}

fn must_all_paths_reach_base(
    module: &Module,
    raw_v: ValueId,
    is_base_inst: impl Fn(InstId, &Op) -> bool,
) -> bool {
    let mut stack: Vec<ValueId> = vec![raw_v];
    let mut visited_set: HashSet<ValueId> = HashSet::from([raw_v]);
    let mut visited_order: Vec<ValueId> = vec![raw_v];

    while let Some(cur) = stack.pop() {
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|v| v.def) else {
            return false;
        };
        let Some(inst) = module.inst(iid) else {
            return false;
        };
        if is_base_inst(iid, &inst.op) {
            continue;
        }
        match &inst.op {
            Op::Mov { src }
            | Op::ThrowUndefinedIfHole { value: src, .. }
            | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => {
                if visited_set.insert(*src) {
                    visited_order.push(*src);
                    stack.push(*src);
                }
            }
            Op::Phi { entries } => {
                let mut non_pruned = 0usize;
                for entry in entries {
                    if edge_is_pruned_exceptional(module, &entry.edge) {
                        continue;
                    }
                    non_pruned += 1;
                    if visited_set.insert(entry.value) {
                        visited_order.push(entry.value);
                        stack.push(entry.value);
                    }
                }
                if non_pruned == 0 {
                    return false;
                }
            }
            _ => return false,
        }
    }

    let mut grounded: HashSet<ValueId> = HashSet::new();
    for &v in &visited_order {
        if let Some(ValueDef::Inst(iid)) = module.value(v).map(|val| val.def)
            && let Some(inst) = module.inst(iid)
            && is_base_inst(iid, &inst.op)
        {
            grounded.insert(v);
        }
    }
    if grounded.is_empty() {
        return false;
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &v in &visited_order {
            if grounded.contains(&v) {
                continue;
            }
            let Some(ValueDef::Inst(iid)) = module.value(v).map(|val| val.def) else {
                continue;
            };
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            let is_now_grounded = match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => grounded.contains(src),
                Op::Phi { entries } => entries.iter().any(|entry| {
                    !edge_is_pruned_exceptional(module, &entry.edge)
                        && grounded.contains(&entry.value)
                }),
                _ => false,
            };
            if is_now_grounded {
                grounded.insert(v);
                changed = true;
            }
        }
    }

    grounded.len() == visited_order.len()
}

#[cfg(test)]
pub(super) fn must_be_user_cls_val(module: &Module, raw_v: ValueId) -> bool {
    must_all_paths_reach_base(module, raw_v, |_iid, op| {
        matches!(op, Op::DefineClass(_) | Op::DefineSendableClass(_))
    })
}

pub(super) fn must_be_obj_lit_val(module: &Module, raw_v: ValueId) -> bool {
    must_all_paths_reach_base(module, raw_v, |_iid, op| {
        matches!(op, Op::AllocObject { .. })
    })
}

pub(super) fn must_be_user_cls_val_with_carriers(
    module: &Module,
    must_cls_carriers: &HashSet<ValueId>,
    raw_v: ValueId,
) -> bool {
    must_cls_carriers.contains(&raw_v)
        || must_all_paths_reach_base(module, raw_v, |iid, op| {
            matches!(op, Op::DefineClass(_) | Op::DefineSendableClass(_))
                || module
                    .inst(iid)
                    .and_then(|i| i.result)
                    .is_some_and(|r| must_cls_carriers.contains(&r))
        })
}

pub(super) fn must_be_user_cls_or_sealed_proto(
    module: &Module,
    must_cls_carriers: &HashSet<ValueId>,
    sealed_proto_loads: &HashMap<InstId, u32>,
    raw_v: ValueId,
) -> bool {
    must_cls_carriers.contains(&raw_v)
        || must_all_paths_reach_base(module, raw_v, |iid, op| {
            matches!(op, Op::DefineClass(_) | Op::DefineSendableClass(_))
                || sealed_proto_loads.contains_key(&iid)
                || module
                    .inst(iid)
                    .and_then(|i| i.result)
                    .is_some_and(|r| must_cls_carriers.contains(&r))
        })
}

fn collect_unshadowed_array_mov_aliases(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    root: ValueId,
) -> Option<Vec<ValueId>> {
    let mut mov_aliases: HashSet<ValueId> = HashSet::from([root]);
    let mut alias_vec: Vec<ValueId> = vec![root];
    let mut cursor = 0usize;
    while cursor < alias_vec.len() {
        let cur = alias_vec[cursor];
        cursor += 1;
        for &ui in uses_of.raw_all_users(cur) {
            if !uses_of.owns_inst(ui) {
                continue;
            }
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            let Some(r) = inst.result else {
                continue;
            };
            let forward = match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => mov_aliases.contains(src),
                Op::Phi { entries } => entries.iter().any(|e| mov_aliases.contains(&e.value)),
                _ => false,
            };
            if forward && mov_aliases.insert(r) {
                alias_vec.push(r);
            }
        }
    }
    for &mv in &alias_vec {
        for &ui in uses_of.raw_all_users(mv) {
            if !uses_of.owns_inst(ui) {
                continue;
            }
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            match &inst.op {
                Op::StoreProp { object, .. }
                | Op::StoreOwnPropName { object, .. }
                | Op::DefineMethod { object, .. }
                    if mov_aliases.contains(object) =>
                {
                    return None;
                }
                Op::StorePropDyn { object, key, .. } | Op::StoreOwnPropDyn { object, key, .. }
                    if mov_aliases.contains(object) =>
                {
                    if !matches!(classify_dyn_prop_key(module, *key), FieldKey::AnyIndex) {
                        return None;
                    }
                }
                Op::CopyDataProps { dst, .. }
                | Op::DefineGetterSetterByValue { obj: dst, .. }
                | Op::SetObjectWithProto { obj: dst, .. }
                | Op::DeleteProp { object: dst, .. }
                    if mov_aliases.contains(dst) =>
                {
                    return None;
                }
                Op::Call {
                    callee, this, args, ..
                } => {
                    if mov_aliases.contains(callee)
                        || args.iter().any(|a0| mov_aliases.contains(a0))
                    {
                        return None;
                    }
                    if this.is_some_and(|t| mov_aliases.contains(&t)) {
                        let pcal = peel_movs(module, *callee);
                        let is_own_array_method_load = matches!(
                            module.value(pcal).and_then(|v| match v.def {
                                ValueDef::Inst(ci) => module.inst(ci).map(|i| &i.op),
                                _ => None,
                            }),
                            Some(Op::LoadProp { object, name })
                                if mov_aliases.contains(&peel_movs(module, *object))
                                    && matches!(
                                        module.sym.resolve(*name),
                                        Some(
                                            "push"
                                                | "unshift"
                                                | "pop"
                                                | "shift"
                                                | "includes"
                                                | "indexOf"
                                                | "slice"
                                                | "splice"
                                        )
                                    )
                        );
                        if !is_own_array_method_load {
                            return None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Some(alias_vec)
}

pub(super) fn is_clean_plain_container_val(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    raw_v: ValueId,
    current_store_iid: InstId,
) -> bool {
    let Some(alloc_iid) = plain_alloc_inst_id(module, raw_v) else {
        return false;
    };
    if let Some(Op::AllocObject { shape }) = module.inst(alloc_iid).map(|i| &i.op)
        && let Some(ConstView::ObjectLiteral(entries)) = module.consts.get(*shape)
    {
        for entry in entries {
            if matches!(
                module.consts.get(entry.value),
                Some(ConstView::AccessorPlaceholder)
            ) || matches!(
                resolve_const_prop_key(module, entry.key),
                ConstPropKey::Sym(s) if module.sym.resolve(s) == Some("__proto__")
            ) {
                return false;
            }
        }
    }
    let root = uses_of.mov_root(raw_v);
    let mut mov_aliases: HashSet<ValueId> = HashSet::from([root]);
    let mut alias_vec: Vec<ValueId> = vec![root];
    let mut cursor = 0usize;
    while cursor < alias_vec.len() {
        let cur = alias_vec[cursor];
        cursor += 1;
        for &ui in uses_of.raw_all_users(cur) {
            if !uses_of.owns_inst(ui) {
                continue;
            }
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            let Some(r) = inst.result else {
                continue;
            };
            let forward = match &inst.op {
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. } => mov_aliases.contains(src),
                Op::Phi { entries } => entries.iter().any(|e| mov_aliases.contains(&e.value)),
                _ => false,
            };
            if forward && mov_aliases.insert(r) {
                alias_vec.push(r);
            }
        }
    }
    for &mv in &alias_vec {
        for &ui in uses_of.raw_all_users(mv) {
            if !uses_of.owns_inst(ui) {
                continue;
            }
            let Some(inst) = module.inst(ui) else {
                continue;
            };
            match &inst.op {
                Op::StoreProp { object, name, .. } | Op::StoreOwnPropName { object, name, .. }
                    if mov_aliases.contains(object)
                        && module.sym.resolve(*name) == Some("__proto__") =>
                {
                    return false;
                }
                Op::DefineMethod {
                    object,
                    name,
                    func: mval,
                    ..
                } if mov_aliases.contains(object) => {
                    if module.sym.resolve(*name) == Some("__proto__")
                        || is_accessor_or_open_define_method(module, *mval)
                    {
                        return false;
                    }
                }
                Op::StorePropDyn { object, key, .. } | Op::StoreOwnPropDyn { object, key, .. }
                    if mov_aliases.contains(object) =>
                {
                    match classify_dyn_prop_key(module, *key) {
                        FieldKey::Named(s) if module.sym.resolve(s) == Some("__proto__") => {
                            return false;
                        }
                        FieldKey::AnyDynamic if ui != current_store_iid => {
                            return false;
                        }
                        FieldKey::Named(_) | FieldKey::AnyIndex | FieldKey::AnyDynamic => {}
                    }
                }
                Op::SetObjectWithProto { obj, .. } | Op::DefineGetterSetterByValue { obj, .. }
                    if mov_aliases.contains(obj) =>
                {
                    return false;
                }
                Op::Call {
                    callee, this, args, ..
                } => {
                    if let Some((load_obj, name)) = callee_prop_load(module, *callee) {
                        let args0_hit = args.first().is_some_and(|a0| mov_aliases.contains(a0));
                        match module.sym.resolve(name) {
                            Some("defineProperty" | "defineProperties" | "setPrototypeOf")
                                if args0_hit =>
                            {
                                return false;
                            }
                            Some("__defineGetter__" | "__defineSetter__")
                                if this.is_some_and(|t| mov_aliases.contains(&t)) =>
                            {
                                return false;
                            }
                            _ if args0_hit && is_proxy_callee(module, load_obj, name) => {
                                return false;
                            }
                            _ => {}
                        }
                    } else if args.first().is_some_and(|a0| mov_aliases.contains(a0)) {
                        let pcal = peel_movs(module, *callee);
                        if matches!(
                            module.value(pcal).and_then(|v| match v.def {
                                ValueDef::Inst(ci) => module.inst(ci).map(|i| &i.op),
                                _ => None,
                            }),
                            Some(Op::TryGetGlobal { name, .. })
                                if module.sym.resolve(*name) == Some("Proxy")
                        ) {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

pub(super) fn may_reach_unclean_fresh_alloc_val(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    raw_v: ValueId,
    exclude_iid: InstId,
) -> bool {
    let mut stack: Vec<ValueId> = vec![raw_v];
    let mut visited: HashSet<ValueId> = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if is_fresh_plain_alloc_val(module, cur)
            && !is_clean_plain_container_val(module, uses_of, cur, exclude_iid)
        {
            return true;
        }
        let Some(ValueDef::Inst(iid)) = module.value(cur).map(|val| val.def) else {
            continue;
        };
        match module.inst(iid).map(|i| &i.op) {
            Some(
                Op::Mov { src }
                | Op::ThrowUndefinedIfHole { value: src, .. }
                | Op::ThrowUndefinedIfHoleWithName { value: src, .. },
            ) => stack.push(*src),
            Some(Op::Phi { entries }) => {
                for entry in entries {
                    if !edge_is_pruned_exceptional(module, &entry.edge) {
                        stack.push(entry.value);
                    }
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn is_verified_unshadowed_fresh_array(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    raw_v: ValueId,
    unshadowed_fresh_arrays: &mut HashSet<ValueId>,
    not_unshadowed_arrays: &mut HashSet<ValueId>,
) -> bool {
    let root = uses_of.mov_root(raw_v);
    if unshadowed_fresh_arrays.contains(&root) {
        return true;
    }
    if not_unshadowed_arrays.contains(&root) {
        return false;
    }
    let is_alloc_array = matches!(
        module.value(root).and_then(|v| match v.def {
            ValueDef::Inst(ai) => module.inst(ai).map(|i| &i.op),
            _ => None,
        }),
        Some(Op::AllocArray { .. })
    );
    if !is_alloc_array {
        not_unshadowed_arrays.insert(root);
        return false;
    }
    match collect_unshadowed_array_mov_aliases(module, uses_of, root) {
        Some(aliases) => {
            unshadowed_fresh_arrays.extend(aliases);
            true
        }
        None => {
            not_unshadowed_arrays.insert(root);
            false
        }
    }
}

pub(super) fn certify_fresh_array_result_if_unshadowed(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    res_v: ValueId,
    unshadowed_fresh_arrays: &mut HashSet<ValueId>,
    not_unshadowed_arrays: &mut HashSet<ValueId>,
) {
    let root = uses_of.mov_root(res_v);
    if unshadowed_fresh_arrays.contains(&root) || not_unshadowed_arrays.contains(&root) {
        return;
    }
    match collect_unshadowed_array_mov_aliases(module, uses_of, root) {
        Some(aliases) => {
            unshadowed_fresh_arrays.extend(aliases);
        }
        None => {
            not_unshadowed_arrays.insert(root);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks global/prototype cleanliness and unshadowed AllocArray status without extra wrapper allocation"
)]
pub(super) fn is_unshadowed_fresh_array_builtin_prop_load(
    module: &Module,
    uses_of: &FuncUsesView<'_>,
    global_written_syms: &HashSet<Sym>,
    shadowed_clean_builtin_props: &HashSet<Sym>,
    has_dyn_global_store: bool,
    object: ValueId,
    prop: Sym,
    unshadowed_fresh_arrays: &mut HashSet<ValueId>,
    not_unshadowed_arrays: &mut HashSet<ValueId>,
) -> bool {
    if has_dyn_global_store || shadowed_clean_builtin_props.contains(&prop) {
        return false;
    }
    if !matches!(
        module.sym.resolve(prop),
        Some(
            "length"
                | "push"
                | "unshift"
                | "pop"
                | "shift"
                | "includes"
                | "indexOf"
                | "slice"
                | "splice"
        )
    ) {
        return false;
    }
    if module
        .sym
        .lookup("Array")
        .is_some_and(|s| global_written_syms.contains(&s))
        || module
            .sym
            .lookup("Object")
            .is_some_and(|s| global_written_syms.contains(&s))
    {
        return false;
    }
    is_verified_unshadowed_fresh_array(
        module,
        uses_of,
        object,
        unshadowed_fresh_arrays,
        not_unshadowed_arrays,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies unshadowed fresh AllocArray receiver, global/prototype cleanliness, and coercion-free operands"
)]
pub(super) fn is_unshadowed_fresh_array_method_call<'a>(
    module: &'a Module,
    uses_of: &FuncUsesView<'_>,
    global_written_syms: &HashSet<Sym>,
    shadowed_clean_builtin_props: &HashSet<Sym>,
    has_dyn_global_store: bool,
    callee: ValueId,
    this: Option<ValueId>,
    args: &[ValueId],
    kind: CallKind,
    aliases_set: &HashSet<ValueId>,
    unshadowed_fresh_arrays: &mut HashSet<ValueId>,
    not_unshadowed_arrays: &mut HashSet<ValueId>,
) -> Option<&'a str> {
    if has_dyn_global_store || !matches!(kind, CallKind::Direct | CallKind::Dynamic) {
        return None;
    }
    if module
        .sym
        .lookup("Array")
        .is_some_and(|s| global_written_syms.contains(&s))
        || module
            .sym
            .lookup("Object")
            .is_some_and(|s| global_written_syms.contains(&s))
    {
        return None;
    }
    let receiver = this?;
    let is_alias =
        |v: ValueId| aliases_set.contains(&v) || aliases_set.contains(&peel_movs(module, v));
    if is_alias(callee) {
        return None;
    }
    let pcal = peel_movs(module, callee);
    let ValueDef::Inst(ci) = module.value(pcal)?.def else {
        return None;
    };
    let Op::LoadProp {
        object: load_object,
        name: method_sym,
    } = &module.inst(ci)?.op
    else {
        return None;
    };
    if shadowed_clean_builtin_props.contains(method_sym) {
        return None;
    }
    let root_arr = peel_movs(module, receiver);
    if root_arr != peel_movs(module, *load_object) {
        return None;
    }
    if !is_verified_unshadowed_fresh_array(
        module,
        uses_of,
        root_arr,
        unshadowed_fresh_arrays,
        not_unshadowed_arrays,
    ) {
        return None;
    }
    let mname = module.sym.resolve(*method_sym)?;
    let ok = match mname {
        "push" | "unshift" | "pop" | "shift" => true,
        "includes" | "indexOf" => args.get(1).is_none_or(|&from_idx| !is_alias(from_idx)),
        "slice" => args.iter().all(|&a| !is_alias(a)),
        "splice" => {
            args.first().is_none_or(|&a| !is_alias(a)) && args.get(1).is_none_or(|&a| !is_alias(a))
        }
        _ => false,
    };
    ok.then_some(mname)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CallerEscape {
    pub(super) escapes: bool,
    pub(super) pta_unmodeled: bool,
}

pub(super) struct CallerEscapeEnv<'a> {
    pub(super) module: &'a Module,
    pub(super) links: &'a ModuleLinkTable,
    pub(super) static_lex_env: &'a StaticLexEnvIndex,
    pub(super) unsealed_lex_env_sites: &'a HashSet<InstId>,
    pub(super) pta_active: bool,
    pub(super) reactive: &'a ReactiveModelIndex,
    pub(super) callgraph: &'a CallGraph,
    pub(super) global_written_syms: &'a HashSet<Sym>,
    pub(super) shadowed_clean_builtin_props: &'a HashSet<Sym>,
    pub(super) has_dyn_global_store: bool,
    pub(super) may_have_open_inherited_setter: bool,
    pub(super) has_pta_unmodeled_proto_or_global_mut: bool,
    pub(super) has_pta_unmodeled_hazard: bool,
    pub(super) inst_mutator_funcs: &'a FuncBitSet,
    pub(super) func_writes_shared_nonprim: &'a [bool],
    pub(super) func_has_pta_unmodeled_mut: &'a FuncBitSet,
    pub(super) param_flow: &'a FuncParamFlowSummaries,
}

pub(super) fn caller_escapes_call_result(
    env: &CallerEscapeEnv<'_>,
    caller_fn: FuncId,
    call_iid: InstId,
    uses: &ModuleUses,
) -> CallerEscape {
    let module = env.module;
    let reactive = env.reactive;
    let callgraph = env.callgraph;
    let global_written_syms = env.global_written_syms;
    let shadowed_clean_builtin_props = env.shadowed_clean_builtin_props;
    let has_dyn_global_store = env.has_dyn_global_store;
    let may_have_open_inherited_setter = env.may_have_open_inherited_setter;
    let has_pta_unmodeled_proto_or_global_mut = env.has_pta_unmodeled_proto_or_global_mut;
    let has_pta_unmodeled_hazard = env.has_pta_unmodeled_hazard;
    let inst_mutator_funcs = env.inst_mutator_funcs;
    let func_writes_shared_nonprim = env.func_writes_shared_nonprim;
    let func_has_pta_unmodeled_mut = env.func_has_pta_unmodeled_mut;
    let param_flow = env.param_flow;
    let Some(res_v) = module.inst(call_iid).and_then(|i| i.result) else {
        return CallerEscape::default();
    };
    let Some(fd) = module.func(caller_fn) else {
        return CallerEscape {
            escapes: true,
            pta_unmodeled: has_pta_unmodeled_hazard,
        };
    };
    let uses_view = FuncUsesView::new(uses, caller_fn);
    let uses_of = &uses_view;
    if !uses_of.has_users_in_func(res_v) {
        return CallerEscape::default();
    }
    let mut aliases: HashSet<ValueId> = HashSet::from([res_v]);
    let mut direct_aliases: HashSet<ValueId> = HashSet::from([res_v]);
    let mut local_containers: HashSet<ValueId> = HashSet::new();
    let mut holds_direct: HashSet<ValueId> = HashSet::new();
    let mut holds_container: HashSet<ValueId> = HashSet::new();
    let mut unshadowed_fresh_arrays: HashSet<ValueId> = HashSet::new();
    let mut not_unshadowed_arrays: HashSet<ValueId> = HashSet::new();
    let mut alias_list: Vec<ValueId> = vec![res_v];
    let mut work_q: VecDeque<ValueId> = VecDeque::from([res_v]);
    while let Some(v) = work_q.pop_front() {
        for &iid in uses_of.raw_all_users(v) {
            if !uses_of.owns_inst(iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Some(r) = inst.result {
                let mut new_direct = false;
                let mut new_local_cont = false;
                let mut new_hdir = false;
                let mut new_hcont = false;
                let hit = match &inst.op {
                    Op::Mov { src }
                    | Op::ThrowUndefinedIfHole { value: src, .. }
                    | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
                        if aliases.contains(src) =>
                    {
                        if direct_aliases.contains(src) {
                            new_direct = direct_aliases.insert(r);
                        }
                        if local_containers.contains(src) {
                            new_local_cont = local_containers.insert(r);
                        }
                        if holds_direct.contains(src) {
                            new_hdir = holds_direct.insert(r);
                        }
                        if holds_container.contains(src) {
                            new_hcont = holds_container.insert(r);
                        }
                        true
                    }
                    Op::Phi { entries } => {
                        let any_alias = entries.iter().any(|entry| aliases.contains(&entry.value));
                        if entries
                            .iter()
                            .any(|entry| direct_aliases.contains(&entry.value))
                        {
                            new_direct = direct_aliases.insert(r);
                        }
                        if entries
                            .iter()
                            .any(|entry| holds_direct.contains(&entry.value))
                        {
                            new_hdir = holds_direct.insert(r);
                        }
                        if entries
                            .iter()
                            .any(|entry| holds_container.contains(&entry.value))
                        {
                            new_hcont = holds_container.insert(r);
                        }
                        any_alias
                    }
                    Op::ArraySpread { src, .. } if aliases.contains(src) => {
                        if holds_direct.contains(src) || direct_aliases.contains(src) {
                            new_hdir = holds_direct.insert(r);
                        }
                        if holds_container.contains(src) {
                            new_hcont = holds_container.insert(r);
                        }
                        true
                    }
                    Op::CreateObjectWithExcludedKeys { obj, .. } if aliases.contains(obj) => {
                        new_local_cont = local_containers.insert(r);
                        if holds_direct.contains(obj) {
                            new_hdir = holds_direct.insert(r);
                        }
                        if holds_container.contains(obj) {
                            new_hcont = holds_container.insert(r);
                        }
                        true
                    }
                    Op::LoadProp { object, name } => {
                        let pobj = peel_movs(module, *object);
                        let is_builtin_arr_prop = is_unshadowed_fresh_array_builtin_prop_load(
                            module,
                            uses_of,
                            global_written_syms,
                            shadowed_clean_builtin_props,
                            has_dyn_global_store,
                            pobj,
                            *name,
                            &mut unshadowed_fresh_arrays,
                            &mut not_unshadowed_arrays,
                        );
                        if !is_builtin_arr_prop {
                            let hdir =
                                holds_direct.contains(object) || holds_direct.contains(&pobj);
                            let hcont =
                                holds_container.contains(object) || holds_container.contains(&pobj);
                            if hdir {
                                new_direct = direct_aliases.insert(r);
                            }
                            if hcont {
                                new_hdir = holds_direct.insert(r);
                                new_hcont = holds_container.insert(r);
                            }
                            hdir || hcont
                        } else {
                            false
                        }
                    }
                    Op::LoadPropIdx { object, .. } | Op::LoadPropDyn { object, .. } => {
                        let pobj = peel_movs(module, *object);
                        let hdir = holds_direct.contains(object) || holds_direct.contains(&pobj);
                        let hcont =
                            holds_container.contains(object) || holds_container.contains(&pobj);
                        if hdir {
                            new_direct = direct_aliases.insert(r);
                        }
                        if hcont {
                            new_hdir = holds_direct.insert(r);
                            new_hcont = holds_container.insert(r);
                        }
                        hdir || hcont
                    }
                    _ => false,
                };
                let new_alias = hit && aliases.insert(r);
                if new_alias {
                    alias_list.push(r);
                }
                if new_alias || new_direct || new_local_cont || new_hdir || new_hcont {
                    work_q.push_back(r);
                }
            }
            match &inst.op {
                Op::StoreProp { object, value, .. }
                | Op::StorePropIdx { object, value, .. }
                | Op::StorePropDyn { object, value, .. }
                    if !may_have_open_inherited_setter
                        && aliases.contains(value)
                        && is_clean_plain_container_val(module, uses_of, *object, iid) =>
                {
                    let v_dir = direct_aliases.contains(value);
                    let v_cont = holds_direct.contains(value) || holds_container.contains(value);
                    let pobj = peel_movs(module, *object);
                    for cand in [*object, pobj] {
                        let c1 = local_containers.insert(cand);
                        let c2 = (v_dir && holds_direct.insert(cand))
                            || (v_cont && holds_container.insert(cand));
                        let c3 = aliases.insert(cand);
                        if c3 {
                            alias_list.push(cand);
                        }
                        if c1 || c2 || c3 {
                            work_q.push_back(cand);
                        }
                    }
                }
                Op::StoreOwnPropName { object, value, .. }
                | Op::StoreOwnPropIdx { object, value, .. }
                | Op::StoreOwnPropDyn { object, value, .. }
                    if aliases.contains(value)
                        && is_clean_plain_container_val(module, uses_of, *object, iid) =>
                {
                    let v_dir = direct_aliases.contains(value);
                    let v_cont = holds_direct.contains(value) || holds_container.contains(value);
                    let pobj = peel_movs(module, *object);
                    for cand in [*object, pobj] {
                        let c1 = local_containers.insert(cand);
                        let c2 = (v_dir && holds_direct.insert(cand))
                            || (v_cont && holds_container.insert(cand));
                        let c3 = aliases.insert(cand);
                        if c3 {
                            alias_list.push(cand);
                        }
                        if c1 || c2 || c3 {
                            work_q.push_back(cand);
                        }
                    }
                }
                Op::ArraySpread {
                    dst: object,
                    src: value,
                    ..
                }
                | Op::CopyDataProps {
                    dst: object,
                    src: value,
                } if aliases.contains(value)
                    && is_clean_plain_container_val(module, uses_of, *object, iid) =>
                {
                    let v_hdir = holds_direct.contains(value) || direct_aliases.contains(value);
                    let v_hcont = holds_container.contains(value);
                    let pobj = peel_movs(module, *object);
                    for cand in [*object, pobj] {
                        let c1 = local_containers.insert(cand);
                        let c2 = (v_hdir && holds_direct.insert(cand))
                            || (v_hcont && holds_container.insert(cand));
                        let c3 = aliases.insert(cand);
                        if c3 {
                            alias_list.push(cand);
                        }
                        if c1 || c2 || c3 {
                            work_q.push_back(cand);
                        }
                    }
                }
                Op::Call {
                    callee,
                    this,
                    args,
                    kind,
                } => {
                    if let Some(mname) = is_unshadowed_fresh_array_method_call(
                        module,
                        uses_of,
                        global_written_syms,
                        shadowed_clean_builtin_props,
                        has_dyn_global_store,
                        *callee,
                        *this,
                        args,
                        *kind,
                        &aliases,
                        &mut unshadowed_fresh_arrays,
                        &mut not_unshadowed_arrays,
                    ) && let Some(t) = *this
                    {
                        let pt = peel_movs(module, t);
                        if matches!(mname, "push" | "unshift" | "splice")
                            && args.iter().any(|a| aliases.contains(a))
                        {
                            let any_dir = args.iter().any(|a| direct_aliases.contains(a));
                            let any_cont = args
                                .iter()
                                .any(|a| holds_direct.contains(a) || holds_container.contains(a));
                            for cand in [t, pt] {
                                let c1 = local_containers.insert(cand);
                                let c2 = (any_dir && holds_direct.insert(cand))
                                    || (any_cont && holds_container.insert(cand));
                                let c3 = aliases.insert(cand);
                                if c3 {
                                    alias_list.push(cand);
                                }
                                if c1 || c2 || c3 {
                                    work_q.push_back(cand);
                                }
                            }
                        }
                        let t_hdir = holds_direct.contains(&t) || holds_direct.contains(&pt);
                        let t_hcont = holds_container.contains(&t) || holds_container.contains(&pt);
                        if (t_hdir || t_hcont)
                            && let Some(r) = inst.result
                            && matches!(mname, "pop" | "shift" | "slice" | "splice")
                        {
                            let mut c0 = false;
                            let mut c1 = false;
                            let mut c2 = false;
                            if matches!(mname, "slice" | "splice") {
                                c1 = local_containers.insert(r);
                                c2 = (t_hdir && holds_direct.insert(r))
                                    || (t_hcont && holds_container.insert(r));
                                certify_fresh_array_result_if_unshadowed(
                                    module,
                                    uses_of,
                                    r,
                                    &mut unshadowed_fresh_arrays,
                                    &mut not_unshadowed_arrays,
                                );
                            } else {
                                if t_hdir {
                                    c0 = direct_aliases.insert(r);
                                }
                                if t_hcont {
                                    c2 = holds_direct.insert(r) | holds_container.insert(r);
                                }
                            }
                            let c3 = aliases.insert(r);
                            if c3 {
                                alias_list.push(r);
                            }
                            if c0 || c1 || c2 || c3 {
                                work_q.push_back(r);
                            }
                        }
                    } else if let Some(r) = inst.result
                        && !is_non_mutating_reactive_call(module, reactive, iid)
                        && !is_non_mutating_clean_builtin_call(
                            module,
                            global_written_syms,
                            shadowed_clean_builtin_props,
                            has_dyn_global_store,
                            peel_movs(module, *callee),
                            *kind,
                            args.len(),
                            &aliases,
                            *callee,
                        )
                        && callgraph
                            .edge_at(iid)
                            .is_some_and(|e| e.resolution_complete)
                    {
                        let cals = callgraph.callees_of_call_at(iid);
                        if !cals.is_empty() {
                            let mut any_cont_set = holds_direct.clone();
                            any_cont_set.extend(holds_container.iter().copied());
                            let (ret_dir, ret_cont) = param_flow.eval_call_return_passthrough(
                                cals,
                                *this,
                                args,
                                *kind,
                                &direct_aliases,
                                &any_cont_set,
                            );
                            if ret_dir || ret_cont {
                                let c0 = ret_dir && direct_aliases.insert(r);
                                let c2 = ret_cont
                                    && (holds_direct.insert(r) | holds_container.insert(r));
                                let c3 = aliases.insert(r);
                                if c3 {
                                    alias_list.push(r);
                                }
                                if c0 || c2 || c3 {
                                    work_q.push_back(r);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut may_hold_container = holds_direct;
    may_hold_container.extend(holds_container);
    let is_local_cont =
        |v: ValueId| local_containers.contains(&v) || local_containers.contains(&uses.mov_root(v));
    let mut seen_iid: HashSet<InstId> = HashSet::new();
    let mut out = CallerEscape::default();
    'scan_esc: for &av in &alias_list {
        for &iid in uses_of.raw_all_users(av) {
            if !uses_of.owns_inst(iid) {
                continue;
            }
            if !seen_iid.insert(iid) {
                continue;
            }
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::Call {
                    callee,
                    this,
                    args,
                    kind,
                } => {
                    if is_unshadowed_fresh_array_method_call(
                        module,
                        uses_of,
                        global_written_syms,
                        shadowed_clean_builtin_props,
                        has_dyn_global_store,
                        *callee,
                        *this,
                        args,
                        *kind,
                        &aliases,
                        &mut unshadowed_fresh_arrays,
                        &mut not_unshadowed_arrays,
                    )
                    .is_some()
                    {
                        continue;
                    }
                    let pcal = peel_movs(module, *callee);
                    let uses_res = aliases.contains(callee)
                        || this.is_some_and(|t| aliases.contains(&t))
                        || args.iter().any(|a| aliases.contains(a));
                    if uses_res && !is_non_mutating_reactive_call(module, reactive, iid) {
                        if is_reflective_mut_call(module, fd, iid, pcal, args) {
                            out.escapes = true;
                            out.pta_unmodeled = true;
                        } else if aliases.contains(callee) {
                            out.escapes = true;
                            if has_pta_unmodeled_hazard
                                || func_has_pta_unmodeled_mut.get(caller_fn.index())
                            {
                                out.pta_unmodeled = true;
                            }
                        } else {
                            let cals = callgraph.callees_of_call_at(iid);
                            let edge_complete = callgraph
                                .edge_at(iid)
                                .is_some_and(|e| e.resolution_complete);
                            if edge_complete && !cals.is_empty() {
                                let (cal_esc, cal_unmod) = param_flow.eval_call_operand_escape(
                                    cals,
                                    *this,
                                    args,
                                    *kind,
                                    &direct_aliases,
                                    &may_hold_container,
                                );
                                if cal_esc
                                    || cals.iter().any(|&hf| {
                                        inst_mutator_funcs.get(hf.index())
                                            || func_writes_shared_nonprim[hf.index()]
                                    })
                                {
                                    out.escapes = true;
                                }
                                if cal_unmod
                                    || cals
                                        .iter()
                                        .any(|&hf| func_has_pta_unmodeled_mut.get(hf.index()))
                                {
                                    out.escapes = true;
                                    out.pta_unmodeled = true;
                                }
                            } else if !is_non_mutating_clean_builtin_call(
                                module,
                                global_written_syms,
                                shadowed_clean_builtin_props,
                                has_dyn_global_store,
                                pcal,
                                *kind,
                                args.len(),
                                &aliases,
                                *callee,
                            ) {
                                out.escapes = true;
                                if has_pta_unmodeled_hazard
                                    || func_has_pta_unmodeled_mut.get(caller_fn.index())
                                {
                                    out.pta_unmodeled = true;
                                }
                            }
                        }
                    }
                }
                Op::StoreProp {
                    object,
                    name,
                    value,
                } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *object, iid);
                    if aliases.contains(value)
                        && (has_pta_unmodeled_proto_or_global_mut
                            || (!clean_cont
                                && (has_pta_unmodeled_hazard
                                    || may_reach_unclean_fresh_alloc_val(
                                        module, uses_of, *object, iid,
                                    ))))
                    {
                        out.pta_unmodeled = true;
                    }
                    if (aliases.contains(value)
                        && (may_have_open_inherited_setter
                            || (!is_local_cont(*object) && !clean_cont)))
                        || (aliases.contains(object)
                            && !is_local_cont(*object)
                            && module.sym.resolve(*name) == Some("__proto__"))
                    {
                        out.escapes = true;
                    }
                }
                Op::StoreOwnPropName {
                    object,
                    name,
                    value,
                    ..
                } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *object, iid);
                    if aliases.contains(value)
                        && !clean_cont
                        && (has_pta_unmodeled_hazard
                            || may_reach_unclean_fresh_alloc_val(module, uses_of, *object, iid))
                    {
                        out.pta_unmodeled = true;
                    }
                    if (aliases.contains(value) && !is_local_cont(*object) && !clean_cont)
                        || (aliases.contains(object)
                            && !is_local_cont(*object)
                            && module.sym.resolve(*name) == Some("__proto__"))
                    {
                        out.escapes = true;
                    }
                }
                Op::DefineMethod { object, .. }
                    if aliases.contains(object) && !is_local_cont(*object) =>
                {
                    out.escapes = true;
                }
                Op::StorePropIdx { object, value, .. } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *object, iid);
                    if aliases.contains(value)
                        && (has_pta_unmodeled_proto_or_global_mut
                            || (!clean_cont
                                && (has_pta_unmodeled_hazard
                                    || may_reach_unclean_fresh_alloc_val(
                                        module, uses_of, *object, iid,
                                    ))))
                    {
                        out.pta_unmodeled = true;
                    }
                    if aliases.contains(value)
                        && (may_have_open_inherited_setter
                            || (!is_local_cont(*object) && !clean_cont))
                    {
                        out.escapes = true;
                    }
                }
                Op::StoreOwnPropIdx { object, value, .. }
                | Op::ArraySpread {
                    dst: object,
                    src: value,
                    ..
                } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *object, iid);
                    if aliases.contains(value)
                        && !clean_cont
                        && (has_pta_unmodeled_hazard
                            || may_reach_unclean_fresh_alloc_val(module, uses_of, *object, iid))
                    {
                        out.pta_unmodeled = true;
                    }
                    if aliases.contains(value) && !is_local_cont(*object) && !clean_cont {
                        out.escapes = true;
                    }
                }
                Op::StorePropDyn { object, key, value } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *object, iid);
                    if aliases.contains(value)
                        && (has_pta_unmodeled_proto_or_global_mut
                            || (!clean_cont
                                && (has_pta_unmodeled_hazard
                                    || may_reach_unclean_fresh_alloc_val(
                                        module, uses_of, *object, iid,
                                    ))))
                    {
                        out.pta_unmodeled = true;
                    }
                    let fk = classify_dyn_prop_key(module, *key);
                    let is_proto_key = matches!(
                        fk,
                        FieldKey::Named(sname) if module.sym.resolve(sname) == Some("__proto__")
                    );
                    let hit = (aliases.contains(value)
                        && (may_have_open_inherited_setter
                            || (!is_local_cont(*object) && !clean_cont)))
                        || (!is_local_cont(*object)
                            && aliases.contains(object)
                            && (is_proto_key
                                || (fk == FieldKey::AnyDynamic
                                    && (!definitely_not_callable(module, *value)
                                        || may_be_null_val(module, *value)))));
                    if hit {
                        out.escapes = true;
                    }
                }
                Op::StoreOwnPropDyn {
                    object, key, value, ..
                } => {
                    if !is_local_cont(*object) {
                        let clean_cont =
                            is_clean_plain_container_val(module, uses_of, *object, iid);
                        if aliases.contains(value)
                            && !clean_cont
                            && (has_pta_unmodeled_hazard
                                || may_reach_unclean_fresh_alloc_val(module, uses_of, *object, iid))
                        {
                            out.pta_unmodeled = true;
                        }
                        let fk = classify_dyn_prop_key(module, *key);
                        let is_proto_key = matches!(
                            fk,
                            FieldKey::Named(sname) if module.sym.resolve(sname) == Some("__proto__")
                        );
                        let hit = (aliases.contains(object)
                            && (is_proto_key
                                || (fk == FieldKey::AnyDynamic
                                    && (!definitely_not_callable(module, *value)
                                        || may_be_null_val(module, *value)))))
                            || (aliases.contains(value) && !clean_cont);
                        if hit {
                            out.escapes = true;
                        }
                    }
                }
                Op::CopyDataProps { dst, src } => {
                    let clean_cont = is_clean_plain_container_val(module, uses_of, *dst, iid);
                    if (aliases.contains(src) || aliases.contains(dst))
                        && !clean_cont
                        && (has_pta_unmodeled_hazard
                            || may_reach_unclean_fresh_alloc_val(module, uses_of, *dst, iid))
                    {
                        out.pta_unmodeled = true;
                    }
                    if (aliases.contains(src) || aliases.contains(dst))
                        && !is_local_cont(*dst)
                        && !clean_cont
                    {
                        out.escapes = true;
                    }
                }
                Op::DefineGetterSetterByValue { obj: object, .. }
                | Op::SetObjectWithProto { obj: object, .. }
                    if aliases.contains(object) =>
                {
                    out.escapes = true;
                    if is_fresh_plain_alloc_val(module, *object) {
                        out.pta_unmodeled = true;
                    }
                }
                Op::StoreGlobal { value, .. }
                | Op::StoreGlobalRecord { value, .. }
                | Op::TryStoreGlobal { value, .. }
                | Op::Throw { value }
                    if aliases.contains(value) =>
                {
                    out.escapes = true;
                    if has_pta_unmodeled_hazard {
                        out.pta_unmodeled = true;
                    }
                }
                Op::PutLexVar {
                    slot, value, kind, ..
                } if aliases.contains(value) => {
                    out.escapes = true;
                    if has_pta_unmodeled_hazard
                        && (!env.pta_active
                            || param_flow.put_lex_escapes_unmodeled(
                                env.static_lex_env,
                                env.unsealed_lex_env_sites,
                                fd.class_id,
                                iid,
                                *slot,
                                *kind,
                                direct_aliases.contains(value),
                                may_hold_container.contains(value),
                            ))
                    {
                        out.pta_unmodeled = true;
                    }
                }
                Op::StoreModuleVar { index, value } if aliases.contains(value) => {
                    out.escapes = true;
                    if has_pta_unmodeled_hazard
                        && (!env.pta_active
                            || param_flow.store_mod_escapes_unmodeled(
                                env.links,
                                fd.class_id,
                                *index,
                                direct_aliases.contains(value),
                                may_hold_container.contains(value),
                            ))
                    {
                        out.pta_unmodeled = true;
                    }
                }
                Op::Return { value: Some(ret_v) } | Op::AsyncResolve { value: ret_v, .. }
                    if aliases.contains(ret_v) && !reactive.is_route_factory_func(caller_fn) =>
                {
                    out.escapes = true;
                    if has_pta_unmodeled_hazard {
                        out.pta_unmodeled = true;
                    }
                }
                _ => {}
            }
            if out.escapes && out.pta_unmodeled {
                break 'scan_esc;
            }
        }
    }
    out
}
