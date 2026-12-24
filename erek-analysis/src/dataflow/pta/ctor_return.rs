//! N66 call, constructor `new` / `super(...)`, and custom constructor-return
//! (`Ptr::CtorCustomRet` / `Ptr::SuperCustomRet`) resolution and wiring for
//! Rung-2 PTA (`#98`, `#104`).

use std::collections::{BTreeSet, HashSet};

use erek_ir::{BlockId, CallKind, FuncId, InstId, LexEnvKind, Op, ValueDef, ValueId};

use crate::dataflow::heap::peel_movs;
use crate::dataflow::ifds::CallGraphOracle;
use crate::frame::frame_slots_of;

use super::reactive::ReactiveCallHandler;
use super::scan::{
    is_numeric_prop_sym, is_pure_primitive_op, is_static_scalar_val, is_super_call_kind,
};
use super::solver::Pta;
use super::this_filter::extract_instance_method_call_prop;
use super::{Handler, Obj, ObjLoc, PackedCtx, PackedFunc, Ptr, Slot};

impl<'m> Pta<'m> {
    pub(super) fn is_clean_external_super_call(&self, call: InstId) -> bool {
        if !matches!(
            self.module.inst(call).map(|i| &i.op),
            Some(Op::Call { kind, .. }) if is_super_call_kind(*kind)
        ) {
            return false;
        }
        let Some(caller_fn) = self
            .base
            .edge_at(call)
            .map(|e| e.caller)
            .or_else(|| self.links.inst_func(self.module, call))
        else {
            return false;
        };
        if !self.external_super_ctors.contains(&caller_fn)
            && !self.sdk_view_super_ctors.contains(&caller_fn)
            && !self.sdk_lifecycle_super_ctors.contains(&caller_fn)
        {
            return false;
        }
        self.base
            .callees_of_call_at(call)
            .iter()
            .all(|&t| t == caller_fn)
    }

    /// Returned SSA values of `callee` in deterministic block/inst order,
    /// populated lazily on first non-constructor `wire_call` into `callee`.
    pub(super) fn returns_of_func(&mut self, callee: FuncId) -> Vec<ValueId> {
        if let Some(cached) = self.returns_of.get(&callee) {
            return cached.clone();
        }
        let mut returns = Vec::new();
        if let Some(f) = self.module.func(callee) {
            for &b in &f.blocks {
                let Some(bb) = self.module.block(b) else {
                    continue;
                };
                for &iid in &bb.insts {
                    let Some(inst) = self.module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::Return { value: Some(v) }
                        | Op::EtsAsyncOp {
                            kind: erek_ir::op::EtsAsyncKind::Resolve,
                            arg: Some(v),
                        } => {
                            returns.push(*v);
                        }
                        _ => {}
                    }
                }
            }
        }
        self.returns_of.insert(callee, returns.clone());
        returns
    }

    /// Scan `Op::Return { value: Some(rv) }` in `func` at `ctx`, wiring only
    /// genuine custom non-`this` / non-`super()` object returns (and `SuperCustomRet`
    /// chains) into `Ptr::CtorCustomRet(func, ctx)` so `0-CFA` (`COLLAPSED`)
    /// constructors never cross-contaminate `new C()` / `super()` sites with
    /// `this@COLLAPSED` (`es2abc` emits `return this` / `return super()` on every
    /// class constructor).
    pub(super) fn scan_ctor_custom_return(
        &mut self,
        func: FuncId,
        ctx: PackedCtx,
        rv: ValueId,
        func_params: &[ValueId],
        func_block_set: &HashSet<BlockId>,
    ) {
        let func_this_param = frame_slots_of(self.module, func)
            .filter(|slots| func_params.len() >= slots.implicit_count())
            .and_then(|slots| slots.this_index())
            .and_then(|idx| func_params.get(idx).copied());

        let mut stack = vec![rv];
        let mut visited = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            if Some(cur) == func_this_param {
                continue;
            }
            let Some(val) = self.module.value(cur) else {
                continue;
            };
            match val.def {
                ValueDef::Const(cid) => {
                    if !is_pure_primitive_op(self.module, &Op::LoadConst(cid)) {
                        self.add_edge(Ptr::Local(cur, ctx), Ptr::CtorCustomRet(func, ctx));
                    }
                }
                ValueDef::Param(_) | ValueDef::ExceptionParam(_) => {
                    self.add_edge(Ptr::Local(cur, ctx), Ptr::CtorCustomRet(func, ctx));
                }
                ValueDef::Inst(leaf_iid) => {
                    let Some(leaf_inst) = self.module.inst(leaf_iid) else {
                        continue;
                    };
                    match &leaf_inst.op {
                        Op::Mov { src } => {
                            stack.push(*src);
                        }
                        Op::Phi { entries } => {
                            if entries.is_empty() {
                                self.add_edge(Ptr::Local(cur, ctx), Ptr::CtorCustomRet(func, ctx));
                            } else {
                                for entry in entries {
                                    stack.push(entry.value);
                                }
                            }
                        }
                        op if is_pure_primitive_op(self.module, op) => {}
                        Op::Call {
                            this: sup_this,
                            args: sup_args,
                            kind: sup_kind,
                            ..
                        } if is_super_call_kind(*sup_kind)
                            && func_block_set.contains(&leaf_inst.block)
                            && func_this_param.is_some_and(|own_this| {
                                let eff_this = sup_this
                                    .or_else(|| {
                                        (*sup_kind == CallKind::SuperForwardAllArgs)
                                            .then(|| sup_args.first().copied())
                                            .flatten()
                                    })
                                    .unwrap_or(own_this);
                                peel_movs(self.module, eff_this) == own_this
                            }) =>
                        {
                            self.add_edge(
                                Ptr::SuperCustomRet(leaf_iid, ctx),
                                Ptr::CtorCustomRet(func, ctx),
                            );
                        }
                        Op::GetLexVar {
                            level, slot, kind, ..
                        } if func_block_set.contains(&leaf_inst.block) => {
                            if let Some(put_vals) = self.local_unmutated_lex_puts_in_func(
                                func, leaf_iid, *level, *slot, *kind,
                            ) {
                                stack.extend(put_vals);
                            } else {
                                self.add_edge(Ptr::Local(cur, ctx), Ptr::CtorCustomRet(func, ctx));
                            }
                        }
                        _ => {
                            self.add_edge(Ptr::Local(cur, ctx), Ptr::CtorCustomRet(func, ctx));
                        }
                    }
                }
            }
        }
    }

    fn local_unmutated_lex_puts_in_func(
        &self,
        func: FuncId,
        get_iid: InstId,
        level: u16,
        slot: u16,
        kind: LexEnvKind,
    ) -> Option<Vec<ValueId>> {
        let entry = self
            .env_stack_at
            .get(get_iid.index())
            .and_then(|es| es.chain(kind))
            .and_then(|ch| ch.at_level(level))?;
        if entry.unknown || entry.sites.is_empty() {
            return None;
        }
        for &env_site in &entry.sites {
            if self.links.inst_func(self.module, env_site) != Some(func)
                || self.lex_captured_mutated.contains(&(env_site, slot))
            {
                return None;
            }
        }
        let fd = self.module.func(func)?;
        let mut out = Vec::new();
        for &b in &fd.blocks {
            let bb = self.module.block(b)?;
            for &iid in &bb.insts {
                let Some(inst) = self.module.inst(iid) else {
                    continue;
                };
                if let Op::PutLexVar {
                    level: pl,
                    slot: ps,
                    value: pv,
                    kind: pk,
                    ..
                } = &inst.op
                    && *pk == kind
                    && *ps == slot
                {
                    let p_entry = self
                        .env_stack_at
                        .get(iid.index())
                        .and_then(|es| es.chain(*pk))
                        .and_then(|ch| ch.at_level(*pl))?;
                    if p_entry.unknown || p_entry.sites.is_empty() {
                        return None;
                    }
                    if p_entry.sites.iter().any(|s| entry.sites.contains(s)) && !out.contains(pv) {
                        out.push(*pv);
                    }
                }
            }
        }
        Some(out)
    }

    /// An object reached a callee pointer: `Unknown` marks the site
    /// partial and poisons the result (except for clean external `super(...)`
    /// constructor calls); a callable object wires the edge.
    pub(super) fn resolve_call(&mut self, call: InstId, caller_ctx: PackedCtx, o: Obj) {
        match o {
            Obj::Unknown => {
                if self.is_clean_external_super_call(call) {
                    return;
                }
                if self.call_unknown.insert((call, caller_ctx)) {
                    self.stats.call_sites_partial += 1;
                    self.activate_incomplete_call_targets(call, caller_ctx);
                }
                if let Some(inst) = self.module.inst(call) {
                    if let Some(result) = inst.result {
                        self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
                    }
                    if matches!(&inst.op, Op::Call { kind, .. } if is_super_call_kind(*kind)) {
                        self.add_fact(Ptr::SuperCustomRet(call, caller_ctx), Obj::Unknown);
                    }
                }
            }
            Obj::Site { site, callable, .. } if callable.is_some() => {
                let Some(body) = callable.to_opt() else {
                    return;
                };
                let is_super = matches!(
                    self.module.inst(call).map(|i| &i.op),
                    Some(Op::Call { kind, .. }) if is_super_call_kind(*kind)
                );
                let caller_fn = self
                    .base
                    .edge_at(call)
                    .map(|e| e.caller)
                    .or_else(|| self.links.inst_func(self.module, call));
                let is_derived_self = is_super
                    && (caller_fn == Some(body)
                        || matches!(
                            self.module.inst(site).map(|i| &i.op),
                            Some(Op::LoadFunction)
                        ));
                if is_derived_self {
                    let super_targets: Vec<FuncId> = self
                        .base
                        .callees_of_call_at(call)
                        .iter()
                        .copied()
                        .filter(|&t| t != body && Some(t) != caller_fn)
                        .collect();
                    if super_targets.is_empty() {
                        if let Some(cls_acts) = self
                            .ctor_class_activations
                            .get(&body)
                            .cloned()
                            .filter(|s| !s.is_empty())
                        {
                            for (cls_site, cls_ctx) in cls_acts {
                                let sup_ptr = Ptr::SuperCtor(cls_site, cls_ctx);
                                let sub_id = self.handlers.len() as u32;
                                self.handlers
                                    .push((sup_ptr, Handler::Call { call, caller_ctx }));
                                self.graph.attach_handler_no_catchup(sub_id, sup_ptr);
                                for so in self.graph.pts_vec(sup_ptr) {
                                    if !matches!(
                                        so,
                                        Obj::Site { callable, .. }
                                            if callable.to_opt().is_some_and(|f| f == body || Some(f) == caller_fn)
                                    ) {
                                        self.resolve_call_direct(call, caller_ctx, so);
                                    }
                                }
                            }
                        } else if !self.is_clean_external_super_call(call) {
                            if self.call_unknown.insert((call, caller_ctx)) {
                                self.stats.call_sites_partial += 1;
                                self.activate_incomplete_call_targets(call, caller_ctx);
                            }
                            if let Some(result) = self.module.inst(call).and_then(|i| i.result) {
                                self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
                            }
                            self.add_fact(Ptr::SuperCustomRet(call, caller_ctx), Obj::Unknown);
                        }
                    } else {
                        let next_hop = caller_fn
                            .and_then(|f| self.func_hop.get(f.index()).copied())
                            .unwrap_or(u8::MAX)
                            .saturating_add(1);
                        let already_inc = self.demand_base_ctx
                            && (self.call_unknown.contains(&(call, caller_ctx))
                                || self.tainted_calls.contains(&(call, caller_ctx)));
                        for super_ctor in super_targets {
                            if self
                                .call_targets
                                .entry((call, caller_ctx))
                                .or_default()
                                .insert(super_ctor)
                            {
                                self.stats.call_edges_resolved += 1;
                            }
                            if already_inc {
                                self.activate(super_ctor, PackedCtx::NONE);
                            }
                            if self.try_record_dyn_hop(super_ctor, next_hop) {
                                self.wire_call(call, caller_ctx, super_ctor);
                            } else {
                                self.hop_cut_calls.insert(call);
                            }
                        }
                    }
                    return;
                }
                if self
                    .call_targets
                    .entry((call, caller_ctx))
                    .or_default()
                    .insert(body)
                {
                    self.stats.call_edges_resolved += 1;
                }
                if self.demand_base_ctx
                    && (self.call_unknown.contains(&(call, caller_ctx))
                        || self.tainted_calls.contains(&(call, caller_ctx)))
                {
                    self.activate(body, PackedCtx::NONE);
                }
                let next_hop = caller_fn
                    .and_then(|f| self.func_hop.get(f.index()).copied())
                    .unwrap_or(u8::MAX)
                    .saturating_add(1);
                if self.try_record_dyn_hop(body, next_hop) {
                    self.wire_call(call, caller_ctx, body);
                } else {
                    self.hop_cut_calls.insert(call);
                }
            }
            Obj::Proto(loc) => {
                if let Some(grp) = self.mega_canary_group(loc) {
                    self.taint_mega_canary_deferred(grp);
                }
            }
            Obj::Site { .. } | Obj::GlobalThis => {}
        }
    }

    fn resolve_call_direct(&mut self, call: InstId, caller_ctx: PackedCtx, o: Obj) {
        match o {
            Obj::Proto(loc) => {
                if let Some(grp) = self.mega_canary_group(loc) {
                    self.taint_mega_canary_deferred(grp);
                }
            }
            Obj::Unknown => {
                if self.is_clean_external_super_call(call) {
                    return;
                }
                if self.call_unknown.insert((call, caller_ctx)) {
                    self.stats.call_sites_partial += 1;
                    self.activate_incomplete_call_targets(call, caller_ctx);
                }
                if let Some(inst) = self.module.inst(call) {
                    if let Some(result) = inst.result {
                        self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
                    }
                    if matches!(&inst.op, Op::Call { kind, .. } if is_super_call_kind(*kind)) {
                        self.add_fact(Ptr::SuperCustomRet(call, caller_ctx), Obj::Unknown);
                    }
                }
            }
            Obj::Site { callable, .. } if callable.is_some() => {
                let Some(body) = callable.to_opt() else {
                    return;
                };
                if self
                    .call_targets
                    .entry((call, caller_ctx))
                    .or_default()
                    .insert(body)
                {
                    self.stats.call_edges_resolved += 1;
                }
                if self.demand_base_ctx
                    && (self.call_unknown.contains(&(call, caller_ctx))
                        || self.tainted_calls.contains(&(call, caller_ctx)))
                {
                    self.activate(body, PackedCtx::NONE);
                }
                let caller_fn = self
                    .base
                    .edge_at(call)
                    .map(|e| e.caller)
                    .or_else(|| self.links.inst_func(self.module, call));
                let next_hop = caller_fn
                    .and_then(|f| self.func_hop.get(f.index()).copied())
                    .unwrap_or(u8::MAX)
                    .saturating_add(1);
                if self.try_record_dyn_hop(body, next_hop) {
                    self.wire_call(call, caller_ctx, body);
                } else {
                    self.hop_cut_calls.insert(call);
                }
            }
            _ => {}
        }
    }

    /// On-the-fly virtual/interface dispatch for [`Op::CallVirt`] (`#67`, `#146`).
    pub(super) fn resolve_call_virt_pta(
        &mut self,
        call: InstId,
        caller_ctx: PackedCtx,
        callee: FuncId,
        o: Obj,
    ) {
        let mut is_ets_null_site = false;
        let static_class_opt = match o {
            Obj::Site { site, .. } => match self.module.inst(site).map(|i| &i.op) {
                Some(
                    Op::NewObject { class: ocid }
                    | Op::NewArray {
                        array_class: ocid, ..
                    },
                ) => Some(crate::callgraph::canonicalize_class_id_in(
                    *ocid,
                    &self.shared_static_tables().canonical_static_record,
                )),
                Some(Op::EtsNullValue) => {
                    is_ets_null_site = true;
                    self.ets_null_class_of_inst(site)
                }
                _ => None,
            },
            _ => None,
        };
        let caller_fn = self
            .base
            .edge_at(call)
            .map(|e| e.caller)
            .or_else(|| self.links.inst_func(self.module, call));
        let next_hop = caller_fn
            .and_then(|f| self.func_hop.get(f.index()).copied())
            .unwrap_or(u8::MAX)
            .saturating_add(1);

        if is_ets_null_site && static_class_opt.is_none() {
            if self.call_unknown.insert((call, caller_ctx)) {
                self.stats.call_sites_partial += 1;
                self.activate_incomplete_call_targets(call, caller_ctx);
            }
            if let Some(result) = self.module.inst(call).and_then(|i| i.result)
                && !is_static_scalar_val(self.module, result)
            {
                self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
            }
            return;
        }

        if let Some(ocid) = static_class_opt {
            let tables = self.shared_static_tables();
            if is_ets_null_site
                && let Some(decl_owner) = self.module.func(callee).map(|fd| {
                    crate::callgraph::canonicalize_class_id_in(
                        fd.class_id,
                        &tables.canonical_static_record,
                    )
                })
                && !tables.static_types.is_class_subtype(
                    ocid,
                    decl_owner,
                    erek_ir::ty::ArrayVariance::Covariant,
                )
            {
                return;
            }
            let resolved_internal = self
                .module
                .class(ocid)
                .is_some_and(|cls| !cls.is_external())
                .then(|| {
                    crate::callgraph::resolve_static_virtual_method_on_class_indexed(
                        self.module,
                        ocid,
                        callee,
                        &tables.canonical_static_record,
                        &tables.static_types,
                    )
                })
                .flatten()
                .filter(|&tfid| {
                    self.module
                        .func(tfid)
                        .is_some_and(|fd| !fd.is_bodyless() && !fd.blocks.is_empty())
                });
            if let Some(tfid) = resolved_internal {
                if self
                    .call_targets
                    .entry((call, caller_ctx))
                    .or_default()
                    .insert(tfid)
                {
                    self.stats.call_edges_resolved += 1;
                }
                if self.demand_base_ctx
                    && (self.call_unknown.contains(&(call, caller_ctx))
                        || self.tainted_calls.contains(&(call, caller_ctx)))
                {
                    self.activate(tfid, PackedCtx::NONE);
                }
                if self.try_record_dyn_hop(tfid, next_hop) {
                    self.wire_call(call, caller_ctx, tfid);
                } else {
                    self.hop_cut_calls.insert(call);
                }
            } else {
                if self.call_unknown.insert((call, caller_ctx)) {
                    self.stats.call_sites_partial += 1;
                    self.activate_incomplete_call_targets(call, caller_ctx);
                }
                if let Some(result) = self.module.inst(call).and_then(|i| i.result)
                    && !is_static_scalar_val(self.module, result)
                {
                    self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
                }
            }
            return;
        }

        if let Obj::Proto(loc) = o
            && let Some(grp) = self.mega_canary_group(loc)
        {
            self.taint_mega_canary_deferred(grp);
        }
        if self.call_unknown.insert((call, caller_ctx)) {
            self.stats.call_sites_partial += 1;
            self.activate_incomplete_call_targets(call, caller_ctx);
        }
        if let Some(result) = self.module.inst(call).and_then(|i| i.result)
            && !is_static_scalar_val(self.module, result)
        {
            self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
        }
        let cha_targets: Vec<FuncId> = self.base.callees_of_call_at(call).to_vec();
        for tfid in cha_targets {
            if self
                .call_targets
                .entry((call, caller_ctx))
                .or_default()
                .insert(tfid)
            {
                self.stats.call_edges_resolved += 1;
            }
            if self.try_record_dyn_hop(tfid, next_hop) {
                self.wire_call(call, caller_ctx, tfid);
            } else {
                self.hop_cut_calls.insert(call);
            }
        }
    }

    /// On-the-fly name-based static/interop method dispatch for [`Op::EtsCallByName`] (`#67`, `#146`).
    pub(super) fn resolve_ets_call_by_name_pta(
        &mut self,
        call: InstId,
        caller_ctx: PackedCtx,
        method: erek_ir::Sym,
        explicit_arity: usize,
        o: Obj,
    ) {
        let mut is_ets_null_site = false;
        let static_class_opt = match o {
            Obj::Site { site, .. } => match self.module.inst(site).map(|i| &i.op) {
                Some(
                    Op::NewObject { class: ocid }
                    | Op::NewArray {
                        array_class: ocid, ..
                    },
                ) => Some(crate::callgraph::canonicalize_class_id_in(
                    *ocid,
                    &self.shared_static_tables().canonical_static_record,
                )),
                Some(Op::EtsNullValue) => {
                    is_ets_null_site = true;
                    self.ets_null_class_of_inst(site)
                }
                _ => None,
            },
            _ => None,
        };
        let caller_fn = self
            .base
            .edge_at(call)
            .map(|e| e.caller)
            .or_else(|| self.links.inst_func(self.module, call));
        let next_hop = caller_fn
            .and_then(|f| self.func_hop.get(f.index()).copied())
            .unwrap_or(u8::MAX)
            .saturating_add(1);

        if is_ets_null_site && static_class_opt.is_none() {
            if self.call_unknown.insert((call, caller_ctx)) {
                self.stats.call_sites_partial += 1;
                self.activate_incomplete_call_targets(call, caller_ctx);
            }
            if let Some(result) = self.module.inst(call).and_then(|i| i.result)
                && !is_static_scalar_val(self.module, result)
            {
                self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
            }
            return;
        }

        if let Some(ocid) = static_class_opt {
            let tables = self.shared_static_tables();
            let resolved_internal = self
                .module
                .class(ocid)
                .is_some_and(|cls| !cls.is_external())
                .then(|| {
                    crate::callgraph::resolve_static_named_method_on_class_indexed(
                        self.module,
                        ocid,
                        method,
                        Some(explicit_arity),
                        &tables.canonical_static_record,
                        &tables.static_types,
                    )
                })
                .flatten()
                .filter(|&tfid| {
                    self.module
                        .func(tfid)
                        .is_some_and(|fd| !fd.is_bodyless() && !fd.blocks.is_empty())
                });
            if let Some(tfid) = resolved_internal {
                if self
                    .call_targets
                    .entry((call, caller_ctx))
                    .or_default()
                    .insert(tfid)
                {
                    self.stats.call_edges_resolved += 1;
                }
                if self.demand_base_ctx
                    && (self.call_unknown.contains(&(call, caller_ctx))
                        || self.tainted_calls.contains(&(call, caller_ctx)))
                {
                    self.activate(tfid, PackedCtx::NONE);
                }
                if self.try_record_dyn_hop(tfid, next_hop) {
                    self.wire_call(call, caller_ctx, tfid);
                } else {
                    self.hop_cut_calls.insert(call);
                }
            } else {
                if self.call_unknown.insert((call, caller_ctx)) {
                    self.stats.call_sites_partial += 1;
                    self.activate_incomplete_call_targets(call, caller_ctx);
                }
                if let Some(result) = self.module.inst(call).and_then(|i| i.result)
                    && !is_static_scalar_val(self.module, result)
                {
                    self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
                }
            }
            return;
        }

        if let Obj::Proto(loc) = o
            && let Some(grp) = self.mega_canary_group(loc)
        {
            self.taint_mega_canary_deferred(grp);
        }
        if self.call_unknown.insert((call, caller_ctx)) {
            self.stats.call_sites_partial += 1;
            self.activate_incomplete_call_targets(call, caller_ctx);
        }
        if let Some(result) = self.module.inst(call).and_then(|i| i.result)
            && !is_static_scalar_val(self.module, result)
        {
            self.add_fact(Ptr::Local(result, caller_ctx), Obj::Unknown);
        }
        let cha_targets: Vec<FuncId> = self.base.callees_of_call_at(call).to_vec();
        for tfid in cha_targets {
            if self
                .call_targets
                .entry((call, caller_ctx))
                .or_default()
                .insert(tfid)
            {
                self.stats.call_edges_resolved += 1;
            }
            if self.try_record_dyn_hop(tfid, next_hop) {
                self.wire_call(call, caller_ctx, tfid);
            } else {
                self.hop_cut_calls.insert(call);
            }
        }
    }

    /// Wire call `call` (in `caller_ctx`) into `callee` with adaptive
    /// `1-CFA -> 0-CFA` (`PackedCtx::COLLAPSED`) promotion (`#98`).
    pub(super) fn wire_call(&mut self, call: InstId, caller_ctx: PackedCtx, callee: FuncId) {
        let Some(fd) = self.module.func(callee) else {
            return;
        };
        if fd.is_bodyless() || fd.blocks.is_empty() {
            return;
        }
        if !self.wired.insert((call, caller_ctx, callee)) {
            return;
        }

        // Set up `constructed_instance` prototype/method links once per `(call, caller_ctx, callee)`.
        if let Some(Op::Call {
            callee: callee_val,
            kind: CallKind::New | CallKind::NewSpread,
            ..
        }) = self.module.inst(call).map(|i| &i.op)
        {
            let callee_val = *callee_val;
            self.wired_news_by_ctor
                .entry(callee)
                .or_default()
                .push((call, caller_ctx));
            let inst_loc = ObjLoc::Site(call, caller_ctx);
            self.register_constructed_instance_classes(inst_loc, callee);
            if let Some(methods) = self.ctor_inst_methods.get(&callee).cloned() {
                for (msym, mfid) in methods {
                    let slot = Slot::Named(msym);
                    let method_obj = Obj::Site {
                        site: call,
                        ctx: PackedCtx::NONE,
                        callable: PackedFunc::some(mfid),
                        keyed: false,
                    };
                    self.own_class_members.insert((inst_loc, slot));
                    self.add_fact(Ptr::Field(inst_loc, slot), method_obj);
                    self.note_bucket_deferred(inst_loc, slot);
                    if is_numeric_prop_sym(self.module, msym) {
                        self.add_fact(Ptr::Field(inst_loc, Slot::Index), method_obj);
                        self.note_bucket_deferred(inst_loc, Slot::Index);
                    }
                }
            }
            if let Some(cls_acts) = self.ctor_class_activations.get(&callee).cloned() {
                for (cls_site, cls_ctx) in cls_acts {
                    self.link_proto_locs_deferred(inst_loc, ObjLoc::ClassProto(cls_site, cls_ctx));
                }
            }
            let ps_list = self.proto_syms.clone();
            if !ps_list.is_empty() {
                for co in self.graph.pts_vec(Ptr::Local(callee_val, caller_ctx)) {
                    if let Obj::Site {
                        site: fn_site,
                        ctx: fn_ctx,
                        ..
                    } = co
                        && !self.class_sites.contains(&fn_site)
                    {
                        for &psym in &ps_list {
                            self.register_deferred(
                                Ptr::Field(ObjLoc::Site(fn_site, fn_ctx), Slot::Named(psym)),
                                Handler::LinkProtoFromBase {
                                    child_loc: inst_loc,
                                },
                            );
                        }
                    }
                }
            }
        }

        let ci = callee.index();
        if self.collapsed_0cfa.get(ci).copied().unwrap_or(false) {
            if let Some(cnt) = self.counted_collapsed.get_mut(ci)
                && !*cnt
            {
                *cnt = true;
                self.stats.collapsed_0cfa_funcs += 1;
            }
            self.wire_call_into_ctx(call, caller_ctx, callee, PackedCtx::COLLAPSED);
            return;
        }

        if let Some(k) = self.config.context_collapse_threshold {
            let distinct_len = {
                let set = self
                    .distinct_call_sites_by_callee
                    .entry(callee)
                    .or_default();
                set.insert(call);
                set.len()
            };
            self.recorded_calls_by_callee
                .entry(callee)
                .or_default()
                .push((call, caller_ctx));

            if distinct_len > k || PackedCtx::some(call).is_none() {
                if let Some(slot) = self.collapsed_0cfa.get_mut(ci) {
                    *slot = true;
                }
                if let Some(cnt) = self.counted_collapsed.get_mut(ci)
                    && !*cnt
                {
                    *cnt = true;
                    self.stats.collapsed_0cfa_funcs += 1;
                }
                self.distinct_call_sites_by_callee.remove(&callee);
                let prev_pairs = self
                    .recorded_calls_by_callee
                    .remove(&callee)
                    .unwrap_or_default();
                for (prev_call, prev_caller_ctx) in prev_pairs {
                    self.wire_call_into_ctx(
                        prev_call,
                        prev_caller_ctx,
                        callee,
                        PackedCtx::COLLAPSED,
                    );
                }
                return;
            }
        }

        let callee_ctx = PackedCtx::some(call).unwrap_or(PackedCtx::COLLAPSED);
        self.wire_call_into_ctx(call, caller_ctx, callee, callee_ctx);
    }

    pub(super) fn wire_call_into_ctx(
        &mut self,
        call: InstId,
        caller_ctx: PackedCtx,
        callee: FuncId,
        callee_ctx: PackedCtx,
    ) {
        self.activate(callee, callee_ctx);
        let Some(fd) = self.module.func(callee) else {
            return;
        };
        let callee_dialect = fd.dialect;
        let callee_owner_cid = fd.class_id;
        let callee_params = fd.params.clone();
        match self.module.inst(call).map(|i| (&i.op, i.result)) {
            Some((Op::CallStatic { args, .. }, opt_res)) => {
                let args_vec: Vec<ValueId> = args.to_vec();
                match callee_dialect {
                    erek_ir::Dialect::StaticArkTS => {
                        for (i, a) in args_vec.into_iter().enumerate() {
                            if !is_static_scalar_val(self.module, a)
                                && let Some(&p) = callee_params.get(i)
                            {
                                self.add_edge(Ptr::Local(a, caller_ctx), Ptr::Local(p, callee_ctx));
                            }
                        }
                    }
                    erek_ir::Dialect::DynamicEcma => {
                        let callee_variadics = self
                            .variadic_sinks
                            .get(&callee)
                            .cloned()
                            .unwrap_or_default();
                        match crate::dataflow::param_binding(self.module, callee) {
                            crate::dataflow::ParamBinding::Precise { formal_base, .. } => {
                                for (i, a) in args_vec.into_iter().enumerate() {
                                    if is_static_scalar_val(self.module, a) {
                                        continue;
                                    }
                                    if let Some(&p) = callee_params.get(formal_base + i) {
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Local(p, callee_ctx),
                                        );
                                    }
                                    for &(var_iid, skip) in &callee_variadics {
                                        if i >= skip {
                                            let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                            self.note_bucket_deferred(var_loc, Slot::Index);
                                            self.add_edge(
                                                Ptr::Local(a, caller_ctx),
                                                Ptr::Field(var_loc, Slot::Index),
                                            );
                                        }
                                    }
                                }
                            }
                            crate::dataflow::ParamBinding::OverApproxAll => {
                                for a in args_vec {
                                    if is_static_scalar_val(self.module, a) {
                                        continue;
                                    }
                                    for &p in &callee_params {
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Local(p, callee_ctx),
                                        );
                                    }
                                    for &(var_iid, _) in &callee_variadics {
                                        let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                        self.note_bucket_deferred(var_loc, Slot::Index);
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Field(var_loc, Slot::Index),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(result) = opt_res
                    && !is_static_scalar_val(self.module, result)
                {
                    let returns = self.returns_of_func(callee);
                    for v in returns {
                        self.add_edge(Ptr::Local(v, callee_ctx), Ptr::Local(result, caller_ctx));
                    }
                }
                return;
            }
            Some((
                Op::CallVirt { receiver, args, .. } | Op::EtsCallByName { receiver, args, .. },
                opt_res,
            )) => {
                let recv_val = *receiver;
                let args_vec: Vec<ValueId> = args.to_vec();
                match callee_dialect {
                    erek_ir::Dialect::StaticArkTS => {
                        if let Some(&this_p) = callee_params.first() {
                            self.register_deferred(
                                Ptr::Local(recv_val, caller_ctx),
                                Handler::CheckCastFilter {
                                    dst: Ptr::Local(this_p, callee_ctx),
                                    target: callee_owner_cid,
                                },
                            );
                        }
                        for (i, a) in args_vec.into_iter().enumerate() {
                            if !is_static_scalar_val(self.module, a)
                                && let Some(&p) = callee_params.get(1 + i)
                            {
                                self.add_edge(Ptr::Local(a, caller_ctx), Ptr::Local(p, callee_ctx));
                            }
                        }
                    }
                    erek_ir::Dialect::DynamicEcma => {
                        let callee_variadics = self
                            .variadic_sinks
                            .get(&callee)
                            .cloned()
                            .unwrap_or_default();
                        match crate::dataflow::param_binding(self.module, callee) {
                            crate::dataflow::ParamBinding::Precise {
                                this_slot,
                                formal_base,
                            } => {
                                if let Some(t_idx) = this_slot
                                    && !is_static_scalar_val(self.module, recv_val)
                                    && let Some(&this_p) = callee_params.get(t_idx)
                                {
                                    self.add_edge(
                                        Ptr::Local(recv_val, caller_ctx),
                                        Ptr::Local(this_p, callee_ctx),
                                    );
                                }
                                for (i, a) in args_vec.into_iter().enumerate() {
                                    if is_static_scalar_val(self.module, a) {
                                        continue;
                                    }
                                    if let Some(&p) = callee_params.get(formal_base + i) {
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Local(p, callee_ctx),
                                        );
                                    }
                                    for &(var_iid, skip) in &callee_variadics {
                                        if i >= skip {
                                            let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                            self.note_bucket_deferred(var_loc, Slot::Index);
                                            self.add_edge(
                                                Ptr::Local(a, caller_ctx),
                                                Ptr::Field(var_loc, Slot::Index),
                                            );
                                        }
                                    }
                                }
                            }
                            crate::dataflow::ParamBinding::OverApproxAll => {
                                for a in std::iter::once(recv_val).chain(args_vec) {
                                    if is_static_scalar_val(self.module, a) {
                                        continue;
                                    }
                                    for &p in &callee_params {
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Local(p, callee_ctx),
                                        );
                                    }
                                    for &(var_iid, _) in &callee_variadics {
                                        let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                        self.note_bucket_deferred(var_loc, Slot::Index);
                                        self.add_edge(
                                            Ptr::Local(a, caller_ctx),
                                            Ptr::Field(var_loc, Slot::Index),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(result) = opt_res
                    && !is_static_scalar_val(self.module, result)
                {
                    let returns = self.returns_of_func(callee);
                    for v in returns {
                        self.add_edge(Ptr::Local(v, callee_ctx), Ptr::Local(result, caller_ctx));
                    }
                }
                return;
            }
            _ => {}
        }
        let Some(Op::Call {
            callee: callee_val,
            this,
            args,
            kind,
        }) = self.module.inst(call).map(|i| &i.op)
        else {
            return;
        };
        let (callee_val, this, args, kind) = (*callee_val, *this, args.clone(), *kind);
        let local = |v: ValueId| Ptr::Local(v, caller_ctx);
        let is_new_call = matches!(kind, CallKind::New | CallKind::NewSpread);
        let is_super_call = is_super_call_kind(kind);
        let constructed_instance = is_new_call.then_some(Obj::Site {
            site: call,
            ctx: caller_ctx,
            callable: PackedFunc::NONE,
            keyed: true,
        });
        let caller_fn = self
            .base
            .edge_at(call)
            .map(|e| e.caller)
            .or_else(|| self.links.inst_func(self.module, call));
        let inherited_this = (this.is_none() && is_super_call)
            .then(|| {
                if kind == CallKind::SuperForwardAllArgs
                    && let Some(&explicit_this) = args.first()
                {
                    return Some(explicit_this);
                }
                let caller = caller_fn?;
                let c_slots = frame_slots_of(self.module, caller)?;
                let c_this_idx = c_slots.this_index()?;
                self.module.func(caller)?.params.get(c_this_idx).copied()
            })
            .flatten();
        let callee_variadics = self
            .variadic_sinks
            .get(&callee)
            .cloned()
            .unwrap_or_default();

        if is_new_call && self.ctor_is_view_class(callee) {
            if let Some(&pl_val) = args.get(4) {
                self.materialize_const_callable(pl_val, call, caller_ctx);
                self.register_deferred(
                    local(pl_val),
                    Handler::ReactiveCall(ReactiveCallHandler::InvokeViewParamsLambda {
                        call_site: call,
                        caller_ctx,
                    }),
                );
            }
            if caller_fn != self.config.harness_func
                && let Some(inst_obj) = constructed_instance
            {
                self.wire_new_view_lifecycle_methods(
                    call,
                    caller_ctx,
                    callee,
                    inst_obj,
                    args.get(1).copied(),
                );
            }
        }

        match frame_slots_of(self.module, callee) {
            Some(slots) if callee_params.len() >= slots.implicit_count() => {
                if slots.func {
                    if is_super_call {
                        self.add_fact(
                            Ptr::Local(callee_params[0], callee_ctx),
                            Obj::Site {
                                site: call,
                                ctx: caller_ctx,
                                callable: PackedFunc::some(callee),
                                keyed: false,
                            },
                        );
                    } else {
                        self.add_edge(local(callee_val), Ptr::Local(callee_params[0], callee_ctx));
                    }
                }
                if let Some(this_idx) = slots.this_index() {
                    if let Some(t) = this.or(inherited_this) {
                        let dst_this = Ptr::Local(callee_params[this_idx], callee_ctx);
                        if this.is_some()
                            && let Some(prop_sym) =
                                extract_instance_method_call_prop(self.module, callee_val, t, kind)
                            && self.this_filter.should_install_filter(prop_sym)
                        {
                            self.register_deferred(
                                local(t),
                                Handler::FilterThis {
                                    dst: dst_this,
                                    prop: prop_sym,
                                    callee,
                                },
                            );
                        } else {
                            self.add_edge(local(t), dst_this);
                        }
                    } else if let Some(inst_obj) = constructed_instance {
                        self.add_fact(Ptr::Local(callee_params[this_idx], callee_ctx), inst_obj);
                    }
                }
                let formal_base = slots.implicit_count();
                if is_new_call && self.ctor_has_escaped_view_class(callee) {
                    for &p in callee_params.iter().skip(formal_base) {
                        self.add_fact(Ptr::Local(p, callee_ctx), Obj::Unknown);
                    }
                }
                match kind {
                    CallKind::Apply | CallKind::SuperSpread | CallKind::NewSpread => {
                        if !args.is_empty() {
                            let spread_ptr = Ptr::SpreadElem(call, caller_ctx);
                            for &p in callee_params.iter().skip(formal_base) {
                                self.add_edge(spread_ptr, Ptr::Local(p, callee_ctx));
                            }
                            for &(var_iid, _) in &callee_variadics {
                                let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                self.note_bucket_deferred(var_loc, Slot::Index);
                                self.add_edge(spread_ptr, Ptr::Field(var_loc, Slot::Index));
                            }
                        }
                    }
                    CallKind::SuperForwardAllArgs => {
                        let caller_formals: Vec<ValueId> = caller_fn
                            .and_then(|cf| {
                                let cfd = self.module.func(cf)?;
                                let c_base = frame_slots_of(self.module, cf)
                                    .map_or(0, |cs| cs.implicit_count());
                                Some(cfd.params.iter().skip(c_base).copied().collect())
                            })
                            .unwrap_or_default();
                        for (i, &callee_p) in callee_params.iter().skip(formal_base).enumerate() {
                            if let Some(&caller_p) = caller_formals.get(i) {
                                self.add_edge(local(caller_p), Ptr::Local(callee_p, callee_ctx));
                            } else if caller_ctx.is_none() {
                                self.add_fact(Ptr::Local(callee_p, callee_ctx), Obj::Unknown);
                            }
                        }
                        for &(var_iid, skip) in &callee_variadics {
                            let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                            let elem_ptr = Ptr::Field(var_loc, Slot::Index);
                            self.note_bucket_deferred(var_loc, Slot::Index);
                            for &caller_p in caller_formals.iter().skip(skip) {
                                self.add_edge(local(caller_p), elem_ptr);
                            }
                            if caller_ctx.is_none() {
                                self.add_fact(elem_ptr, Obj::Unknown);
                            } else if let Some(cf) = caller_fn
                                && let Some(c_vars) = self.variadic_sinks.get(&cf).cloned()
                            {
                                for (c_var_iid, _) in c_vars {
                                    self.add_edge(
                                        Ptr::Field(
                                            ObjLoc::Site(c_var_iid, caller_ctx),
                                            Slot::Index,
                                        ),
                                        elem_ptr,
                                    );
                                }
                            }
                        }
                    }
                    _ => {
                        for (i, a) in args.iter().enumerate() {
                            if let Some(&p) = callee_params.get(formal_base + i) {
                                self.add_edge(local(*a), Ptr::Local(p, callee_ctx));
                            }
                            for &(var_iid, skip) in &callee_variadics {
                                if i >= skip {
                                    let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                                    self.note_bucket_deferred(var_loc, Slot::Index);
                                    self.add_edge(local(*a), Ptr::Field(var_loc, Slot::Index));
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                if matches!(
                    kind,
                    CallKind::Apply | CallKind::SuperSpread | CallKind::NewSpread
                ) && !args.is_empty()
                {
                    let spread_ptr = Ptr::SpreadElem(call, caller_ctx);
                    for &p in &callee_params {
                        self.add_edge(spread_ptr, Ptr::Local(p, callee_ctx));
                    }
                    for &(var_iid, _) in &callee_variadics {
                        let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                        self.note_bucket_deferred(var_loc, Slot::Index);
                        self.add_edge(spread_ptr, Ptr::Field(var_loc, Slot::Index));
                    }
                }
                let mut operands = args.clone();
                if let Some(t) = this.or(inherited_this) {
                    operands.push(t);
                }
                for a in operands {
                    for &p in &callee_params {
                        self.add_edge(local(a), Ptr::Local(p, callee_ctx));
                    }
                    for &(var_iid, _) in &callee_variadics {
                        let var_loc = ObjLoc::Site(var_iid, callee_ctx);
                        self.note_bucket_deferred(var_loc, Slot::Index);
                        self.add_edge(local(a), Ptr::Field(var_loc, Slot::Index));
                    }
                }
            }
        }

        if is_super_call {
            self.add_edge(
                Ptr::CtorCustomRet(callee, callee_ctx),
                Ptr::SuperCustomRet(call, caller_ctx),
            );
        }
        if let Some(result) = self.module.inst(call).and_then(|i| i.result) {
            if let Some(inst_obj) = constructed_instance {
                self.add_fact(Ptr::Local(result, caller_ctx), inst_obj);
            }
            if is_super_call && let Some(inh_t) = this.or(inherited_this) {
                self.add_edge(local(inh_t), Ptr::Local(result, caller_ctx));
            }
            if is_new_call || is_super_call {
                self.add_edge(
                    Ptr::CtorCustomRet(callee, callee_ctx),
                    Ptr::Local(result, caller_ctx),
                );
            } else {
                let returns = self.returns_of_func(callee);
                for v in returns {
                    self.add_edge(Ptr::Local(v, callee_ctx), Ptr::Local(result, caller_ctx));
                }
            }
        }
    }

    /// Whether a scanned call activation `(call, caller_ctx)` is unresolved,
    /// partial (`resolution_complete == false`), external, or excluded by
    /// root-slicing.
    pub(super) fn is_call_incomplete(&self, call: InstId, caller_ctx: PackedCtx) -> bool {
        if self.call_unknown.contains(&(call, caller_ctx)) || self.hop_cut_calls.contains(&call) {
            return true;
        }
        let caller_fn = self
            .base
            .edge_at(call)
            .map(|e| e.caller)
            .or_else(|| self.links.inst_func(self.module, call));
        match self.module.inst(call).map(|i| &i.op) {
            Some(Op::CallStatic { callee, args }) => {
                if self.wired.contains(&(call, caller_ctx, *callee)) {
                    return false;
                }
                if caller_fn.is_some_and(|cf| {
                    let tables = self.shared_static_tables();
                    crate::callgraph::is_clean_external_static_super_ctor_call(
                        self.module,
                        cf,
                        *callee,
                        args,
                        &tables.static_types,
                        &tables.canonical_static_record,
                    )
                }) {
                    return false;
                }
                return true;
            }
            Some(Op::CallVirt { .. } | Op::EtsCallByName { .. }) => {
                let Some(pset) = self.call_targets.get(&(call, caller_ctx)) else {
                    return true;
                };
                if pset.is_empty() {
                    return true;
                }
                return pset
                    .iter()
                    .any(|&callee| !self.wired.contains(&(call, caller_ctx, callee)));
            }
            _ => {}
        }
        let is_super = matches!(
            self.module.inst(call).map(|i| &i.op),
            Some(Op::Call { kind, .. }) if is_super_call_kind(*kind)
        );
        let include_base_targets = self.slice_allow.is_some()
            || is_super
            || caller_fn == self.config.harness_func
            || self
                .base
                .edge_at(call)
                .is_some_and(|e| e.resolution_complete);
        let pta_set = self.call_targets.get(&(call, caller_ctx));
        let mut all_targets: BTreeSet<FuncId> = pta_set.cloned().unwrap_or_default();
        if include_base_targets || all_targets.is_empty() {
            for &bc in self.base.callees_of_call_at(call) {
                if !(is_super && Some(bc) == caller_fn) {
                    all_targets.insert(bc);
                }
            }
        }
        if all_targets.is_empty() {
            if self.is_clean_external_super_call(call)
                || self.is_handled_wrapper_call(call, caller_ctx)
            {
                return false;
            }
            return true;
        }
        if pta_set.is_none_or(BTreeSet::is_empty)
            && self
                .base
                .edge_at(call)
                .is_none_or(|e| !e.resolution_complete)
        {
            return true;
        }
        all_targets
            .iter()
            .any(|&callee| !self.wired.contains(&(call, caller_ctx, callee)))
    }

    /// Detect an inherited non-callback `Array.prototype` method call on a
    /// proven `AllocArray` receiver with no own/dynamic shadow on that method,
    /// returning `(recv, stores_args)`.
    pub(super) fn inherited_array_proto_call(
        &self,
        callee: ValueId,
        this: Option<ValueId>,
        kind: CallKind,
        caller_ctx: PackedCtx,
    ) -> Option<(ValueId, bool)> {
        if !matches!(kind, CallKind::Direct | CallKind::Dynamic | CallKind::Apply) {
            return None;
        }
        let callee_root = peel_movs(self.module, callee);
        let ValueDef::Inst(load_iid) = self.module.value(callee_root)?.def else {
            return None;
        };
        let Op::LoadProp {
            object: recv,
            name: method_sym,
        } = &self.module.inst(load_iid)?.op
        else {
            return None;
        };
        if this.is_none_or(|t| peel_movs(self.module, t) != peel_movs(self.module, *recv)) {
            return None;
        }
        let stores_args = matches!(
            crate::builtins::classify_array_proto_method(self.module.sym.resolve(*method_sym)?)?,
            crate::builtins::ArrayProtoMethodKind::MutatesElements
        );
        self.graph
            .pts_nonempty_all(Ptr::Local(*recv, caller_ctx), |o| {
                matches!(
                    o,
                    Obj::Site { site, ctx, .. }
                        if matches!(
                            self.module.inst(site).map(|i| &i.op),
                            Some(Op::AllocArray { .. })
                        ) && !self
                            .buckets
                            .get(&ObjLoc::Site(site, ctx))
                            .is_some_and(|b| {
                                b.contains(&Slot::Named(*method_sym)) || b.contains(&Slot::Dynamic)
                            })
                )
            })
            .then_some((*recv, stores_args))
    }
}
