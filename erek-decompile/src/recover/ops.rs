//! Instruction-to-statement lowering and iterative `RecStep` expression recovery.

use super::*;

impl<'a> Recover<'a> {
    /// One instruction → statement(s) (or nothing, when inlined/dead).
    pub(super) fn step_inst(
        &mut self,
        iid: InstId,
        op: &Op,
        loc: Option<Loc>,
        block: BlockId,
        out: &mut Vec<Stmt>,
        phi_tail: &mut Vec<PendingPhiAssign>,
    ) {
        let out_mark = out.len();
        self.active_prov_block = Some(block);
        self.active_inst_precision = crate::anchor::AnchorPrecision::Exact;
        if let Some(prov) = self.provenance.as_mut() {
            match op {
                Op::GetIterator { .. } | Op::GetAsyncIterator { .. } => {
                    prov.iter_insts.push(iid);
                }
                Op::GetPropIterator { .. } => {
                    prov.prop_iter_insts.push(iid);
                }
                Op::CreateObjectWithExcludedKeys { .. } => {
                    prov.rest_obj_insts.push(iid);
                }
                _ => {}
            }
        }

        self.step_inst_inner(iid, op, loc, block, out, phi_tail);

        if let Some(prov) = self.provenance.as_mut() {
            let orig = crate::anchor::TrackedOrigin {
                inst: iid,
                precision: self.active_inst_precision,
            };
            if let Some(res) = self.module.inst(iid).and_then(|i| i.result) {
                prov.val_origins.entry(res).or_insert(orig);
            }
            for st in &out[out_mark..] {
                match st {
                    Stmt::PhiDecl { name, value_id } => {
                        prov.val_origins
                            .insert(*value_id, crate::anchor::TrackedOrigin::folded(iid));
                        prov.phi_targets.insert(name.clone(), iid);
                    }
                    Stmt::LexStore { name, .. } => {
                        prov.lex_store_insts
                            .entry(sanitize(name))
                            .or_default()
                            .push(iid);
                    }
                    Stmt::GlobalStore { name, .. } => {
                        prov.global_store_insts
                            .entry(name.clone())
                            .or_default()
                            .push(iid);
                    }
                    _ => {}
                }
                if let Some(sk) = crate::anchor::StmtProvKind::of_stmt(st) {
                    prov.per_block
                        .entry(block)
                        .or_default()
                        .stmts
                        .push((sk, orig));
                }
            }
        }
    }

    fn note_synthetic_error_call(&mut self, block: BlockId, iid: InstId, err_kind: &str) {
        self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
        if let Some(prov) = self.provenance.as_mut() {
            let bp = prov.per_block.entry(block).or_default();
            bp.exprs.push((
                crate::anchor::ExprProvKind::Call,
                Some(crate::anchor::TrackedOrigin::folded(iid)),
            ));
            bp.ident_exprs.push((err_kind.to_string(), None));
        }
    }

    fn step_inst_inner(
        &mut self,
        iid: InstId,
        op: &Op,
        loc: Option<Loc>,
        block: BlockId,
        out: &mut Vec<Stmt>,
        phi_tail: &mut Vec<PendingPhiAssign>,
    ) {
        // 0. Guards that must stay EXECUTABLE (N74-W4): the blanket
        //    elision below is only sound when the emitted source
        //    reproduces the guard's semantics, which fails for:
        //    - `ThrowConstAssignment`: es2abc emits it at a const-store
        //      site; it fires unconditionally when reached. The elision
        //      reason claims "the const binding is reconstructed", but
        //      d-P8 reconstructs lexical bindings as `let`, so the store
        //      would silently succeed (test262 class/name-binding/const).
        //    - `ThrowUndefinedIfHole{,WithName}` whose checked value is
        //      PROVABLY the hole constant: the read IS the TDZ
        //      violation, firing unconditionally (test262 let/const
        //      *-before-initialization rows). A guard whose value is not
        //      provably the hole keeps the §5 elision (the common case:
        //      reads es2abc could not prove post-init statically).
        match op {
            Op::ThrowConstAssignment { name } => {
                self.record(op, Outcome::Expressed);
                let msg = match &self.expr_of(*name) {
                    Expr::Lit(Lit::String(s)) if !s.is_empty() => {
                        format!("Assignment to const variable {s}")
                    }
                    _ => "Assignment to constant variable.".to_string(),
                };
                self.note_synthetic_error_call(block, iid, "TypeError");
                out.push(Stmt::Throw(new_error("TypeError", msg)));
                return;
            }
            Op::ThrowUndefinedIfHoleWithName { name, value }
                if provably_hole_in_func(self.module, self.func, *value) =>
            {
                self.record(op, Outcome::Expressed);
                let n = sym_str(self.module, *name);
                self.note_synthetic_error_call(block, iid, "ReferenceError");
                out.push(Stmt::Throw(new_error(
                    "ReferenceError",
                    format!("Cannot access '{n}' before initialization"),
                )));
                return;
            }
            Op::ThrowUndefinedIfHole { name, value }
                if provably_hole_in_func(self.module, self.func, *value) =>
            {
                self.record(op, Outcome::Expressed);
                let label = match &self.expr_of(*name) {
                    Expr::Lit(Lit::String(s)) => s.clone(),
                    _ => "binding".to_string(),
                };
                self.note_synthetic_error_call(block, iid, "ReferenceError");
                out.push(Stmt::Throw(new_error(
                    "ReferenceError",
                    format!("Cannot access '{label}' before initialization"),
                )));
                return;
            }
            Op::ThrowIfNotObject { value } => {
                self.record(op, Outcome::Plumbing);
                out.push(Stmt::ThrowIfNotObject {
                    value: self.expr_of(*value),
                    loc,
                });
                return;
            }
            Op::ThrowNotExists => {
                self.record(op, Outcome::Expressed);
                self.note_synthetic_error_call(block, iid, "ReferenceError");
                out.push(Stmt::Throw(new_error(
                    "ReferenceError",
                    "Variable does not exist".to_string(),
                )));
                return;
            }
            Op::ThrowPatternNonCoercible => {
                self.record(op, Outcome::Expressed);
                self.note_synthetic_error_call(block, iid, "TypeError");
                out.push(Stmt::Throw(new_error(
                    "TypeError",
                    "Cannot destructure undefined or null".to_string(),
                )));
                return;
            }
            _ => {}
        }

        // 1. Deliberately elided ops (guards, async entry).
        if let Some(reason) = elision_reason(op) {
            self.record(op, Outcome::Elided);
            out.push(Stmt::Elided {
                op: op_name(op),
                reason,
                loc,
            });
            // AsyncFunctionEnter has a result; if something unexpectedly
            // uses it, bind a loud fallback temp.
            if let Some(result) = self.inst_result(iid)
                && !self.chains.all_users(result).is_empty()
            {
                let name = self.mint_temp(result);
                let op_s = op_name(op);
                if let Some(prov) = self.provenance.as_mut() {
                    prov.per_block.entry(block).or_default().exprs.push((
                        crate::anchor::ExprProvKind::Fallback(op_s),
                        Some(crate::anchor::TrackedOrigin::exact(iid)),
                    ));
                }
                out.push(Stmt::Declare {
                    name,
                    mutable: false,
                    value: Expr::Fallback {
                        op: op_s,
                        note: "async-context value used after elided AsyncFunctionEnter",
                        operands: vec![],
                    },
                    value_id: result,
                });
            }
            return;
        }

        // 1b. B2 class-field fold: the ctor's instance-initializer call
        // is elided when the fold moved its constant private-field
        // definitions into class-field declarations (emit prints
        // `#name = <const>;` — JS class fields initialize at
        // construction, when the ctor ran the initializer).
        if matches!(op, Op::Call { .. }) && self.folded_init_call(iid) {
            self.record(op, Outcome::Elided);
            out.push(Stmt::Elided {
                op: op_name(op),
                reason: "instance-initializer call — es2abc class-field lowering reversed (constant #field definitions are class-field declarations)",
                loc,
            });
            return;
        }

        // 2. Phi → temporary + per-predecessor assignments.
        if let Op::Phi { entries } = op {
            let Some(result) = self.inst_result(iid) else {
                self.record(op, Outcome::Expressed);
                return;
            };
            if self.is_env_only_value(result) {
                self.record(op, Outcome::Plumbing);
                return;
            }
            self.record(op, Outcome::Expressed);
            let name = self.mint_temp(result);
            let phi_ty = self.effective_static_val_ty(result);
            out.push(Stmt::PhiDecl {
                name: name.clone(),
                value_id: result,
            });
            for entry in entries {
                let edge = entry.edge;
                let v = entry.value;
                let prev_blk = self.active_prov_block;
                self.active_prov_block = Some(edge.from);
                let value = if edge.kind == EdgeKind::Exceptional
                    && self.is_derived_ctor
                    && matches!(
                        self.module.value(self.mov_root(v)),
                        Some(Value {
                            def: ValueDef::Param(i),
                            ..
                        }) if self.param_names.get(*i as usize).is_some_and(|n| n == "this")
                    ) {
                    Expr::Lit(Lit::Undefined)
                } else {
                    self.expr_of_expected_ty(v, phi_ty.as_ref())
                };
                self.active_prov_block = prev_blk;
                phi_tail.push(PendingPhiAssign {
                    pred: edge.from,
                    to: block,
                    exceptional: edge.kind == EdgeKind::Exceptional,
                    target: name.clone(),
                    value,
                });
            }
            return;
        }

        // 3. Statement-level ops (scope markers, control, throws,
        //    stores).
        if is_statement_op(op) {
            self.step_statement_op(iid, op, loc, out);
            return;
        }

        // 3b. `Dialect::StaticArkTS` paired `NewObject + <ctor>`, constructor
        //     `super(...)` / `this(...)` delegation, and statement-level `%%set-*`
        //     accessor stores (`#68`).
        if self.try_step_static_inst(iid, op, out) {
            return;
        }

        // 4. Result-producing ops: inline / temporary /
        //    expression-statement / dead-pure.
        let Some(result) = self.inst_result(iid) else {
            // A result-less op that escaped the statement classification
            // (defensive — the classification is total): loud fallback.
            self.record(op, Outcome::Fallback);
            out.push(Stmt::Fallback {
                op: op_name(op),
                note: "result-less op outside statement classification",
                loc,
            });
            return;
        };
        if matches!(op, Op::GetEnv { .. } | Op::Mov { .. }) && self.is_env_only_value(result) {
            self.record(
                op,
                if matches!(op, Op::GetEnv { .. }) {
                    Outcome::Plumbing
                } else {
                    Outcome::Expressed
                },
            );
            return;
        }
        if self.is_static_dialect && self.static_const_expr_of_val(result).is_some() {
            if self.has_live_users(result) {
                self.record(op, base_outcome(op));
            } else {
                self.record(op, Outcome::DeadPure);
            }
            return;
        }
        if self.inline.contains(&result) || self.alias.contains_key(&result) {
            self.record(op, base_outcome(op));
            return;
        }
        if !self.has_live_users(result) {
            if self.is_static_dialect
                && let Op::CheckCast {
                    val,
                    target,
                    non_null,
                } = op
            {
                let mut root_val = *val;
                let mut hops = 0usize;
                while let Some(&aliased) = self.alias.get(&root_val) {
                    root_val = aliased;
                    hops += 1;
                    if hops > self.alias.len() {
                        break;
                    }
                }
                if !self.inline.contains(&root_val)
                    && self.can_elide_check_cast_op(iid, *val, *target, *non_null)
                {
                    self.record(op, Outcome::Expressed);
                    return;
                }
            }
            // `CopyRestArgs` is never dead: it carries the rest-param
            // evidence (`...rest` reconstruction, N74-W4) even when the
            // rest array itself is unused (`function(...args) {}` —
            // `.length` still observes it).
            if !op.effects().is_removable_if_unused()
                || matches!(op, Op::CopyRestArgs { .. })
                || self.is_unused_consumed_closure_or_class(op)
            {
                self.record(op, base_outcome(op));
                let value = self.expr_for(iid, op);
                out.push(Stmt::Expr(value));
            } else {
                self.record(op, Outcome::DeadPure);
            }
            return;
        }
        self.record(op, base_outcome(op));
        let name = self.mint_temp(result);
        let value = self.expr_for(iid, op);
        out.push(Stmt::Declare {
            name,
            mutable: false,
            value,
            value_id: result,
        });
    }

    fn inst_result(&self, iid: InstId) -> Option<ValueId> {
        self.module.inst(iid).and_then(|i| i.result)
    }

    /// B2: `iid` is the ctor's instance-initializer call, folded into
    /// class-field declarations (lazy [`crate::classfold::plan`]).
    fn folded_init_call(&mut self, iid: InstId) -> bool {
        self.class_fold
            .get_or_insert_with(|| {
                crate::classfold::plan_with_index_and_overlay(
                    self.module,
                    self.func,
                    self.index,
                    self.overlay,
                )
            })
            .as_ref()
            .is_some_and(|fold| fold.call_insts.contains(&iid))
    }

    /// Statement-level ops (scope markers, control, throws, stores).
    fn step_statement_op(&mut self, iid: InstId, op: &Op, loc: Option<Loc>, out: &mut Vec<Stmt>) {
        match op {
            Op::NewLexEnv { num_vars, .. } => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::ScopePush {
                    names: vec![None; *num_vars as usize],
                });
                self.emit_env_result_if_used(iid, op, out);
            }
            Op::NewLexEnvWithName {
                num_vars,
                scope_names,
                ..
            } => {
                self.record(op, Outcome::Expressed);
                let mut names: Vec<Option<String>> = lit_of(self.module, *scope_names)
                    .and_then(Lit::into_array)
                    .map(|items| items.into_iter().map(Lit::into_string).collect())
                    .unwrap_or_default();
                names.resize(*num_vars as usize, None);
                out.push(Stmt::ScopePush { names });
                self.emit_env_result_if_used(iid, op, out);
            }
            Op::PopLexEnv => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::ScopePop);
            }
            Op::CreatePrivateNames { count, names } => {
                self.record(op, Outcome::Expressed);
                let method_entries: Vec<(FuncId, erek_ir::consts::LitMethodKind)> = self
                    .module
                    .consts
                    .get(*names)
                    .and_then(|c| match c {
                        erek_ir::ConstView::ArrayLiteral(elems) => Some(
                            elems
                                .iter()
                                .filter_map(|&ecid| match self.module.consts.get(ecid) {
                                    Some(erek_ir::ConstView::MethodRef { func, kind }) => {
                                        Some((func, kind))
                                    }
                                    _ => None,
                                })
                                .collect::<Vec<_>>(),
                        ),
                        _ => None,
                    })
                    .unwrap_or_default();
                if !method_entries.is_empty() {
                    let mut cur_slot = *count;
                    for (func, kind) in method_entries {
                        let slot = cur_slot;
                        cur_slot = cur_slot.saturating_add(1);
                        if matches!(
                            kind,
                            erek_ir::consts::LitMethodKind::Method
                                | erek_ir::consts::LitMethodKind::GeneratorMethod
                                | erek_ir::consts::LitMethodKind::AsyncGeneratorMethod
                        ) {
                            let (var_name, eff_level, own) = self
                                .scopes
                                .create_private_slot(iid, slot)
                                .cloned()
                                .unwrap_or_else(|| (format!("v0_{slot}"), 0, false));
                            let fn_kind = match kind {
                                erek_ir::consts::LitMethodKind::GeneratorMethod => {
                                    FunctionKind::Generator
                                }
                                erek_ir::consts::LitMethodKind::AsyncGeneratorMethod => {
                                    FunctionKind::AsyncGenerator
                                }
                                _ => crate::recover::effective_kind(self.module, func),
                            };
                            let fn_name = crate::names::overlay_func_leaf_name(self.overlay, func)
                                .unwrap_or_else(|| {
                                    self.module
                                        .func(func)
                                        .map(|fd| sym_str(self.module, fd.name))
                                        .unwrap_or_default()
                                });
                            let active_blk = self.active_prov_block;
                            if let Some(prov) = self.provenance.as_mut() {
                                prov.record_closure_origin(
                                    active_blk,
                                    func,
                                    crate::anchor::TrackedOrigin::folded(iid),
                                );
                            }
                            out.push(Stmt::LexStore {
                                level: eff_level,
                                slot,
                                own,
                                name: var_name,
                                value: Expr::Closure {
                                    kind: fn_kind,
                                    name: fn_name,
                                    body: func,
                                    captures: Vec::new(),
                                },
                            });
                        }
                    }
                    out.push(Stmt::PrivateNames { names: Vec::new() });
                } else {
                    let names = lit_of(self.module, *names)
                        .and_then(Lit::into_array)
                        .map(|items| items.into_iter().filter_map(Lit::into_string).collect())
                        .unwrap_or_default();
                    out.push(Stmt::PrivateNames { names });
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
                self.record(op, Outcome::Expressed);
                let own = matches!(op, Op::StoreOwnPropName { .. });
                if let Some(s) = crate::names::resolve_prop_sym_lossless(
                    self.module,
                    self.overlay,
                    self.class_id,
                    *name,
                ) {
                    let raw = s.to_string();
                    out.push(Stmt::StoreProp {
                        object: self.expr_of(*object),
                        dot_legal: is_legal_ident(&raw),
                        name: raw,
                        value: self.expr_of(*value),
                        own,
                    });
                } else {
                    out.push(Stmt::StoreDyn {
                        object: self.expr_of(*object),
                        key: Expr::Lit(lit_of_sym(self.module, *name)),
                        value: self.expr_of(*value),
                        own,
                    });
                }
            }
            Op::StorePropIdx {
                object,
                index,
                value,
            }
            | Op::StoreOwnPropIdx {
                object,
                index,
                value,
                ..
            } => {
                self.record(op, Outcome::Expressed);
                let own = matches!(op, Op::StoreOwnPropIdx { .. });
                out.push(Stmt::StoreIndex {
                    object: self.expr_of(*object),
                    index: self.expr_of(*index),
                    value: self.expr_of(*value),
                    own,
                });
            }
            Op::StorePropDyn { object, key, value }
            | Op::StoreOwnPropDyn {
                object, key, value, ..
            } => {
                self.record(op, Outcome::Expressed);
                let own = matches!(op, Op::StoreOwnPropDyn { .. });
                out.push(Stmt::StoreDyn {
                    object: self.expr_of(*object),
                    key: self.expr_of(*key),
                    value: self.expr_of(*value),
                    own,
                });
            }
            Op::DefineMethod {
                object,
                name,
                func,
                length,
            } => {
                self.record(op, Outcome::Plumbing);
                if !self
                    .inst_result(iid)
                    .is_some_and(|r| self.has_live_users(r))
                {
                    out.push(Stmt::DefineMethod {
                        object: self.expr_of(*object),
                        name: crate::names::resolve_prop_sym(
                            self.module,
                            self.overlay,
                            self.class_id,
                            *name,
                        ),
                        func: self.expr_of(*func),
                        length: *length,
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
                self.record(op, Outcome::Plumbing);
                // Resolve an `undefined` constant THROUGH the temp
                // indirection: the emitter must see the absence
                // literally, or `get: undefined` clobbers an existing
                // accessor (dream gate: local/class-accessors).
                let undef_through = |v: &ValueId| -> Option<Expr> {
                    let ValueDef::Inst(iid) = self.module.value(*v)?.def else {
                        return None;
                    };
                    let Op::LoadConst(cid) = self.module.inst(iid)?.op else {
                        return None;
                    };
                    match self.module.consts.get(cid)? {
                        erek_ir::ConstView::Undefined => Some(Expr::Lit(Lit::Undefined)),
                        _ => None,
                    }
                };
                let getter = undef_through(getter).unwrap_or_else(|| self.expr_of(*getter));
                let setter = undef_through(setter).unwrap_or_else(|| self.expr_of(*setter));
                if let Some(prov) = self.provenance.as_mut()
                    && let Some(blk) = self.active_prov_block
                {
                    prov.per_block.entry(blk).or_default().exprs.push((
                        crate::anchor::ExprProvKind::DefineGetterSetter,
                        Some(crate::anchor::TrackedOrigin::exact(iid)),
                    ));
                }
                out.push(Stmt::Expr(Expr::DefineGetterSetter {
                    obj: Box::new(self.expr_of(*obj)),
                    key: Box::new(self.expr_of(*key)),
                    getter: Box::new(getter),
                    setter: Box::new(setter),
                }));
            }
            Op::CopyDataProps { dst, src } => {
                self.record(op, Outcome::Plumbing);
                if let Some(prov) = self.provenance.as_mut()
                    && let Some(blk) = self.active_prov_block
                {
                    prov.per_block.entry(blk).or_default().exprs.push((
                        crate::anchor::ExprProvKind::CopyDataProps,
                        Some(crate::anchor::TrackedOrigin::exact(iid)),
                    ));
                }
                out.push(Stmt::Expr(Expr::CopyDataProps {
                    dst: Box::new(self.expr_of(*dst)),
                    src: Box::new(self.expr_of(*src)),
                }));
            }
            Op::SetObjectWithProto { proto, obj } => {
                self.record(op, Outcome::Plumbing);
                if let Some(prov) = self.provenance.as_mut()
                    && let Some(blk) = self.active_prov_block
                {
                    prov.per_block.entry(blk).or_default().exprs.push((
                        crate::anchor::ExprProvKind::SetObjectWithProto,
                        Some(crate::anchor::TrackedOrigin::exact(iid)),
                    ));
                }
                out.push(Stmt::Expr(Expr::SetObjectWithProto {
                    obj: Box::new(self.expr_of(*obj)),
                    proto: Box::new(self.expr_of(*proto)),
                }));
            }
            Op::StorePrivate { obj, value, .. } | Op::DefinePrivate { obj, value, .. } => {
                self.record(op, Outcome::Expressed);
                let define = matches!(op, Op::DefinePrivate { .. });
                let name = self
                    .scopes
                    .name_of(iid)
                    .map(str::to_string)
                    .unwrap_or_else(|| "p?".to_string());
                out.push(Stmt::StorePrivate {
                    object: self.expr_of(*obj),
                    name,
                    value: self.expr_of(*value),
                    define,
                });
            }
            Op::StoreSuper { key, value, .. } => {
                self.record(op, Outcome::Expressed);
                let (name, key) = match key {
                    SuperKey::Name(s) => (
                        Some(crate::names::resolve_prop_sym(
                            self.module,
                            self.overlay,
                            self.class_id,
                            *s,
                        )),
                        None,
                    ),
                    SuperKey::Dynamic(k) => (None, Some(self.expr_of(*k))),
                };
                out.push(Stmt::StoreSuper {
                    name,
                    key,
                    value: self.expr_of(*value),
                });
            }
            Op::PutLexVar {
                env: _,
                level,
                slot,
                value,
                kind,
            } => {
                self.record(op, Outcome::Expressed);
                let resolved_level = self.scopes.effective_level_of(iid).unwrap_or(*level);
                let name =
                    self.scopes
                        .name_of(iid)
                        .map(str::to_string)
                        .unwrap_or_else(|| match kind {
                            erek_ir::LexEnvKind::Patch => format!("v999999_{slot}"),
                            erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable => {
                                format!("v{resolved_level}_{slot}")
                            }
                        });
                let (eff_level, own) = match kind {
                    erek_ir::LexEnvKind::Patch => (u16::MAX, false),
                    erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable => {
                        (resolved_level, self.scopes.is_own_lex(iid))
                    }
                };
                out.push(Stmt::LexStore {
                    level: eff_level,
                    slot: *slot,
                    own,
                    name,
                    value: self.expr_of(*value),
                });
            }
            Op::StoreGlobal { name, value }
            | Op::StoreGlobalRecord { name, value, .. }
            | Op::TryStoreGlobal { name, value } => {
                self.record(op, Outcome::Expressed);
                let tolerant = matches!(op, Op::TryStoreGlobal { .. });
                let lexical_record = matches!(op, Op::StoreGlobalRecord { .. });
                let is_const = matches!(op, Op::StoreGlobalRecord { is_const: true, .. });
                out.push(Stmt::GlobalStore {
                    name: sym_str(self.module, *name),
                    value: self.expr_of(*value),
                    tolerant,
                    lexical_record,
                    is_const,
                });
            }
            Op::StoreModuleVar { index, value } => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::ModuleStore {
                    index: *index,
                    name: self.module_slot_name(*index),
                    value: self.expr_of(*value),
                });
            }
            Op::Throw { value } => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::Throw(self.expr_of(*value)));
            }
            Op::StoreField {
                obj,
                class,
                field,
                val,
            } => {
                self.record(op, Outcome::Expressed);
                let raw = crate::static_folds::static_field_raw_name(self.module, *class, *field);
                let fld_ty = self
                    .module
                    .class(*class)
                    .and_then(|c| c.fields.get(field.index()))
                    .map(|f| f.ty.clone());
                let object = self.expr_of(*obj);
                let value = self.expr_of_expected_ty(*val, fld_ty.as_ref());
                if let Some(tuple_idx) = self.static_tuple_field_index(*class, &raw) {
                    out.push(Stmt::StoreIndex {
                        object,
                        index: Expr::Lit(Lit::Int64(tuple_idx as i64)),
                        value,
                        own: false,
                    });
                } else {
                    let fname = self.static_field_ident(*class, *field);
                    out.push(Stmt::StoreProp {
                        object,
                        dot_legal: is_legal_ident(&fname),
                        name: fname,
                        value,
                        own: false,
                    });
                }
            }
            Op::StoreStaticField { class, field, val } => {
                self.record(op, Outcome::Expressed);
                let fname = self.static_field_ident(*class, *field);
                let fld_ty = self
                    .module
                    .class(*class)
                    .and_then(|c| c.fields.get(field.index()))
                    .map(|f| f.ty.clone());
                let value = self.expr_of_expected_ty(*val, fld_ty.as_ref());
                if crate::static_folds::is_static_global_class(self.module, *class) {
                    out.push(Stmt::GlobalStore {
                        name: fname,
                        value,
                        tolerant: false,
                        lexical_record: false,
                        is_const: false,
                    });
                } else {
                    let owner = self.static_member_owner_ident(*class);
                    if let Some(prov) = self.provenance.as_mut()
                        && let Some(blk) = self.active_prov_block
                    {
                        prov.per_block
                            .entry(blk)
                            .or_default()
                            .ident_exprs
                            .push((owner.clone(), None));
                    }
                    out.push(Stmt::StoreProp {
                        object: Expr::Ident(owner),
                        dot_legal: is_legal_ident(&fname),
                        name: fname,
                        value,
                        own: false,
                    });
                }
            }
            Op::StoreElem {
                elem_ty,
                arr,
                idx,
                val,
            } => {
                self.record(op, Outcome::Expressed);
                let object = self.expr_of(*arr);
                let index = self.expr_of(*idx);
                let expected = match elem_ty {
                    erek_ir::StaticElemTy::U1 => Some(erek_ir::Ty::Static(erek_ir::StaticTy::U1)),
                    erek_ir::StaticElemTy::I8 => Some(erek_ir::Ty::Static(erek_ir::StaticTy::I8)),
                    erek_ir::StaticElemTy::U8 => Some(erek_ir::Ty::Static(erek_ir::StaticTy::U8)),
                    erek_ir::StaticElemTy::I16 => Some(erek_ir::Ty::Static(erek_ir::StaticTy::I16)),
                    erek_ir::StaticElemTy::U16 => Some(erek_ir::Ty::Static(erek_ir::StaticTy::U16)),
                    _ => None,
                };
                let value = self.expr_of_expected_ty(*val, expected.as_ref());
                out.push(Stmt::StoreIndex {
                    object,
                    index,
                    value,
                    own: false,
                });
            }
            Op::EtsStoreByName { obj, field, val } => {
                self.record(op, Outcome::Expressed);
                let sym_s = sym_str(self.module, *field);
                let peeled = sym_s.strip_prefix("%%property-").unwrap_or(&sym_s);
                let sym_raw = crate::names::resolve_prop_str(self.overlay, self.class_id, peeled);
                let fname = crate::static_folds::sanitize_static_field_name(&sym_raw);
                let object = self.expr_of(*obj);
                let value = self.expr_of(*val);
                out.push(Stmt::StoreProp {
                    object,
                    dot_legal: is_legal_ident(&fname),
                    name: fname,
                    value,
                    own: false,
                });
            }
            Op::EtsNullCheck { val } => {
                if self.is_static_dialect {
                    if self
                        .module
                        .inst(iid)
                        .is_some_and(|inst| self.is_elided_redundant_static_null_check(iid, inst))
                    {
                        self.record(op, Outcome::Expressed);
                        return;
                    }
                    self.record(op, Outcome::Expressed);
                    if let Some(prov) = self.provenance.as_mut()
                        && let Some(blk) = self.active_prov_block
                    {
                        prov.per_block.entry(blk).or_default().exprs.push((
                            crate::anchor::ExprProvKind::NonNull,
                            Some(crate::anchor::TrackedOrigin::exact(iid)),
                        ));
                    }
                    let expr = self.expr_of(*val);
                    out.push(Stmt::Expr(Expr::NonNull {
                        expr: Box::new(expr),
                    }));
                } else {
                    self.record(op, Outcome::Fallback);
                    out.push(Stmt::Fallback {
                        op: op_name(op),
                        note: fallback_note(op),
                        loc,
                    });
                }
            }
            Op::ThrowDeleteSuperProperty => {
                self.record(op, Outcome::Fallback);
                out.push(Stmt::Fallback {
                    op: op_name(op),
                    note: fallback_note(op),
                    loc,
                });
            }
            Op::Branch { dest } => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::Branch { dest: *dest });
            }
            Op::CondBranch {
                cond,
                true_dest,
                false_dest,
            } => {
                self.record(op, Outcome::Expressed);
                let bool_ty = self
                    .is_static_dialect
                    .then_some(erek_ir::Ty::Static(erek_ir::StaticTy::U1));
                out.push(Stmt::CondBranch {
                    cond: self.expr_of_expected_ty(*cond, bool_ty.as_ref()),
                    true_dest: *true_dest,
                    false_dest: *false_dest,
                });
            }
            Op::Switch(data) => {
                self.record(op, Outcome::Expressed);
                let disc = self.expr_of(data.discriminant);
                let cases = data
                    .cases
                    .iter()
                    .map(|case| {
                        let case_expr = match self.expr_of_const_dialect(case.value) {
                            Some(expr) => expr,
                            None => {
                                if let Some(prov) = self.provenance.as_mut()
                                    && let Some(blk) = self.active_prov_block
                                {
                                    prov.per_block.entry(blk).or_default().exprs.push((
                                        crate::anchor::ExprProvKind::Fallback("Switch"),
                                        Some(crate::anchor::TrackedOrigin::exact(iid)),
                                    ));
                                }
                                Expr::Fallback {
                                    op: "Switch",
                                    note: "unknown case ConstId",
                                    operands: vec![],
                                }
                            }
                        };
                        (case_expr, case.target)
                    })
                    .collect();
                out.push(Stmt::Switch {
                    disc,
                    cases,
                    default_dest: data.default_dest,
                });
            }
            Op::Return { value } => {
                self.record(op, Outcome::Expressed);
                let ret_ty = self
                    .module
                    .func(self.func)
                    .and_then(|fd| fd.sig.as_ref())
                    .and_then(|s| s.return_ty.clone());
                out.push(Stmt::Return(
                    value.map(|v| self.expr_of_expected_ty(v, ret_ty.as_ref())),
                ));
            }
            Op::Unreachable => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::Unreachable);
            }
            Op::Debugger => {
                self.record(op, Outcome::Expressed);
                out.push(Stmt::Debugger);
            }
            other => {
                // A statement-op classification miss: loud fallback,
                // never silent (the classification is total, so this arm
                // is defensive).
                self.record(other, Outcome::Fallback);
                out.push(Stmt::Fallback {
                    op: op_name(other),
                    note: "statement-op classification miss",
                    loc,
                });
            }
        }
    }

    /// `NewLexEnv*` yields the SSA lexical-environment handle (`#107`).
    /// When the handle is unused or consumed exclusively by [`erek_ir::EnvBase::Value`]
    /// operands, no JS temporary is needed; if it genuinely escapes as a JS
    /// runtime value, bind an explicit fallback placeholder rather than a
    /// silent `undefined`.
    fn emit_env_result_if_used(&mut self, iid: InstId, op: &Op, out: &mut Vec<Stmt>) {
        if let Some(result) = self.inst_result(iid)
            && !self.chains.all_users(result).is_empty()
            && !self.is_env_only_value(result)
        {
            let name = self.mint_temp(result);
            let op_s = op_name(op);
            if let Some(prov) = self.provenance.as_mut()
                && let Some(blk) = self.active_prov_block
            {
                prov.per_block.entry(blk).or_default().exprs.push((
                    crate::anchor::ExprProvKind::Fallback(op_s),
                    Some(crate::anchor::TrackedOrigin::exact(iid)),
                ));
            }
            out.push(Stmt::Declare {
                name,
                mutable: false,
                value: Expr::Fallback {
                    op: op_s,
                    note: "escaped lexical environment handle has no JS source value",
                    operands: Vec::new(),
                },
                value_id: result,
            });
        }
    }

    /// Precompute `self.env_only_values` once in `O(|V| + |E|)` across the
    /// function's `(Mov, Phi)` copy components so [`Self::is_env_only_value`]
    /// answers in `O(1)` time.
    pub(super) fn precompute_env_only_values(&mut self) {
        let Some(f) = self.module.func(self.func) else {
            return;
        };
        let mut cand_list: Vec<ValueId> = Vec::new();
        let mut cand_set: HashSet<ValueId> = HashSet::new();
        let mut env_defs: HashSet<ValueId> = HashSet::new();
        let mut copy_inputs: Vec<(ValueId, Vec<ValueId>)> = Vec::new();

        for &b in &f.blocks {
            let Some(block) = self.module.block(b) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = self.module.inst(iid) else {
                    continue;
                };
                let Some(res) = inst.result else {
                    continue;
                };
                match &inst.op {
                    Op::NewLexEnv { .. } | Op::NewLexEnvWithName { .. } | Op::GetEnv { .. } => {
                        if cand_set.insert(res) {
                            cand_list.push(res);
                        }
                        env_defs.insert(res);
                    }
                    Op::Mov { src } => {
                        if cand_set.insert(res) {
                            cand_list.push(res);
                        }
                        copy_inputs.push((res, vec![*src]));
                    }
                    Op::Phi { entries } if !entries.is_empty() => {
                        if cand_set.insert(res) {
                            cand_list.push(res);
                        }
                        copy_inputs.push((res, entries.iter().map(|e| e.value).collect()));
                    }
                    _ => {}
                }
            }
        }

        if cand_list.is_empty() {
            return;
        }

        let mut adj: HashMap<ValueId, Vec<ValueId>> = HashMap::with_capacity(cand_list.len());
        let mut poisoned: HashSet<ValueId> = HashSet::new();
        let mut env_consumers: HashSet<ValueId> = HashSet::new();

        for (res, inputs) in copy_inputs {
            for inp in inputs {
                if !cand_set.contains(&inp) {
                    poisoned.insert(res);
                } else {
                    adj.entry(res).or_default().push(inp);
                    adj.entry(inp).or_default().push(res);
                }
            }
        }

        for &cur in &cand_list {
            for &(phi_iid, _) in self.chains.phi_users(cur) {
                match self.inst_result(phi_iid) {
                    Some(phi_res) if cand_set.contains(&phi_res) => {}
                    _ => {
                        poisoned.insert(cur);
                    }
                }
            }
            for &user_iid in self.chains.users_of(cur) {
                let Some(uinst) = self.module.inst(user_iid) else {
                    poisoned.insert(cur);
                    continue;
                };
                match &uinst.op {
                    Op::Mov { src } if *src == cur => match uinst.result {
                        Some(mv_res) if cand_set.contains(&mv_res) => {}
                        _ => {
                            poisoned.insert(cur);
                        }
                    },
                    Op::GetEnv { env, .. }
                    | Op::NewLexEnv { parent: env, .. }
                    | Op::NewLexEnvWithName { parent: env, .. }
                    | Op::GetLexVar { env, .. }
                        if env.as_value() == Some(cur) =>
                    {
                        env_consumers.insert(cur);
                    }
                    Op::PutLexVar { env, value, .. }
                        if *value != cur && env.as_value() == Some(cur) =>
                    {
                        env_consumers.insert(cur);
                    }
                    Op::DefineFunc { env, captures, .. }
                        if env.as_value() == Some(cur)
                            && !captures.iter().any(|c| c.value == cur) =>
                    {
                        env_consumers.insert(cur);
                    }
                    _ => {
                        poisoned.insert(cur);
                    }
                }
            }
        }

        let mut visited: HashSet<ValueId> = HashSet::with_capacity(cand_list.len());
        let mut stack: Vec<ValueId> = Vec::new();
        let mut comp: Vec<ValueId> = Vec::new();
        for start in cand_list {
            if !visited.insert(start) {
                continue;
            }
            comp.clear();
            stack.push(start);
            let mut any_poisoned = false;
            let mut any_env_def = false;
            let mut any_env_consumer = false;
            while let Some(u) = stack.pop() {
                comp.push(u);
                any_poisoned |= poisoned.contains(&u);
                any_env_def |= env_defs.contains(&u);
                any_env_consumer |= env_consumers.contains(&u);
                if let Some(nbrs) = adj.get(&u) {
                    for &w in nbrs {
                        if visited.insert(w) {
                            stack.push(w);
                        }
                    }
                }
            }
            if !any_poisoned && any_env_def && any_env_consumer {
                self.env_only_values.extend(comp.iter().copied());
            }
        }
    }

    /// `O(1)` lookup in [`Self::env_only_values`]: whether `root` belongs to an
    /// SSA lexical-environment handle closure consumed exclusively via
    /// [`erek_ir::EnvBase::Value`].
    #[inline]
    pub(super) fn is_env_only_value(&self, root: ValueId) -> bool {
        self.env_only_values.contains(&root)
    }

    /// The expression for an SSA value: alias/inline/temp resolution.
    pub(super) fn expr_of(&mut self, v: ValueId) -> Expr {
        self.run_expr_steps(RecStep::Val(v))
    }

    /// Recover `v` for call site `(callee, slot_idx)`, applying narrow scalar
    /// coercions and `Any` -> non-`Any` target casts (`ESE0046`).
    pub(super) fn expr_of_callee_arg(
        &mut self,
        v: ValueId,
        callee: FuncId,
        slot_idx: usize,
    ) -> Expr {
        if self.is_static_dialect
            && self.val_has_static_any_ty(v)
            && let Some(cast_ty) = self.callee_expected_non_any_cast_ty(callee, slot_idx)
        {
            let collapse_same_ty = !crate::static_folds::is_ambiguous_fixed_array_cast_ty(&cast_ty);
            return self.run_expr_steps_vec(vec![
                RecStep::BuildTypeAs {
                    ty: cast_ty,
                    collapse_same_ty,
                },
                RecStep::Val(v),
            ]);
        }
        let expected = self.callee_param_ty(callee, slot_idx);
        self.expr_of_expected_ty(v, expected.as_ref())
    }

    /// Recover `v` with narrow ArkTS 1.2 scalar coercions (`boolean`, `char`, `byte`, `short`).
    pub(super) fn expr_of_expected_ty(
        &mut self,
        v: ValueId,
        expected_ty: Option<&erek_ir::Ty>,
    ) -> Expr {
        if self.is_static_dialect
            && let Some(scalar) = expected_narrow_static_scalar(expected_ty)
        {
            let mut steps = Vec::new();
            self.push_val_expected_scalar(v, scalar, &mut steps);
            if let Some(root) = steps.pop() {
                if steps.is_empty() {
                    return self.run_expr_steps(root);
                }
                steps.push(root);
                return self.run_expr_steps_vec(steps);
            }
        }
        self.expr_of(v)
    }

    fn is_unused_consumed_closure_or_class(&self, op: &Op) -> bool {
        if self.is_static_dialect {
            return false;
        }
        let has_shape_methods = |shape: erek_ir::ConstId| -> bool {
            let cache = match self.index {
                Some(idx) => &idx.const_method_refs,
                None => self
                    .local_method_refs
                    .get_or_init(|| crate::consts::ConstMethodRefCache::build(self.module)),
            };
            !cache.get(shape).is_empty()
        };
        match op {
            Op::DefineFunc { .. } | Op::DefineClass(_) | Op::DefineSendableClass(_) => true,
            Op::AllocObject { shape } => has_shape_methods(*shape),
            Op::AllocClosure { func: start } | Op::Mov { src: start } => {
                let mut cur = *start;
                for _ in 0..=self.module.values.len() {
                    if !self.inline.contains(&cur) {
                        return false;
                    }
                    let Some(ValueDef::Inst(diid)) = self.module.value(cur).map(|v| v.def) else {
                        return false;
                    };
                    let Some(dinst) = self.module.inst(diid) else {
                        return false;
                    };
                    match &dinst.op {
                        Op::DefineFunc { .. } | Op::DefineClass(_) | Op::DefineSendableClass(_) => {
                            return true;
                        }
                        Op::AllocObject { shape } => return has_shape_methods(*shape),
                        Op::AllocClosure { func: next } | Op::Mov { src: next } => cur = *next,
                        _ => return false,
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn static_is_boolean_ty(&self, ty: &erek_ir::Ty) -> bool {
        match ty {
            erek_ir::Ty::Static(erek_ir::StaticTy::U1)
            | erek_ir::Ty::DynPrim(erek_ir::DynPrim::Bool) => true,
            erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid)) => {
                if let Some(reg) = self.static_lambdas() {
                    reg.type_index.unboxed_primitive_of(*cid) == Some(erek_ir::StaticTy::U1)
                } else {
                    self.module
                        .class(*cid)
                        .is_some_and(|c| sym_str(self.module, c.descriptor) == "Lstd/core/Boolean;")
                }
            }
            _ => false,
        }
    }

    #[inline]
    fn is_fixed_array_class(&self, cid: erek_ir::ClassId) -> bool {
        if let Some(reg) = self.static_lambdas() {
            reg.type_index.fixed_array_elem(cid).is_some()
        } else {
            self.module
                .class(cid)
                .is_some_and(|c| sym_str(self.module, c.descriptor).starts_with('['))
        }
    }

    fn static_array_class_of(&self, arr: ValueId) -> Option<erek_ir::ClassId> {
        let ca = self.chase_mov_memo(arr);
        let aval = self.module.value(ca)?;
        if let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(acid)) = aval.ty
            && self.is_fixed_array_class(acid)
        {
            return Some(acid);
        }
        if let ValueDef::Inst(aiid) = aval.def
            && let Some(ainst) = self.module.inst(aiid)
        {
            match &ainst.op {
                Op::NewArray { array_class, .. } => return Some(*array_class),
                Op::CheckCast { target, .. } => {
                    if self.is_fixed_array_class(*target) {
                        return Some(*target);
                    }
                }
                Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } => {
                    if let Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(acid))) = self
                        .module
                        .class(*class)
                        .and_then(|c| c.fields.get(field.index()))
                        .map(|f| &f.ty)
                        && self.is_fixed_array_class(*acid)
                    {
                        return Some(*acid);
                    }
                }
                Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => {
                    if let Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(acid))) = self
                        .module
                        .func(*callee)
                        .and_then(|fd| fd.sig.as_ref())
                        .and_then(|s| s.return_ty.as_ref())
                        && self.is_fixed_array_class(*acid)
                    {
                        return Some(*acid);
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn static_array_elem_narrow(&self, root_arr: ValueId) -> Option<erek_ir::StaticTy> {
        use erek_ir::consts::{ConstView, TypedArrayTag};
        let mut pending = vec![root_arr];
        let mut visited: HashSet<ValueId> = HashSet::new();
        let mut common: Option<erek_ir::StaticTy> = None;
        while let Some(raw) = pending.pop() {
            let ca = self.chase_mov_memo(raw);
            if !visited.insert(ca) {
                continue;
            }
            let single = if let Some(acid) = self.static_array_class_of(ca) {
                if let Some(reg) = self.static_lambdas() {
                    match reg.type_index.fixed_array_elem(acid) {
                        Some(erek_ir::Ty::Static(
                            st @ (erek_ir::StaticTy::U1
                            | erek_ir::StaticTy::U16
                            | erek_ir::StaticTy::I8
                            | erek_ir::StaticTy::U8
                            | erek_ir::StaticTy::I16),
                        )) => Some(*st),
                        Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(bcid))) => {
                            reg.type_index.unboxed_primitive_of(*bcid).filter(|st| {
                                matches!(
                                    st,
                                    erek_ir::StaticTy::U1
                                        | erek_ir::StaticTy::U16
                                        | erek_ir::StaticTy::I8
                                        | erek_ir::StaticTy::I16
                                )
                            })
                        }
                        _ => None,
                    }
                } else if let Some(cls) = self.module.class(acid) {
                    match sym_str(self.module, cls.descriptor).as_str() {
                        "[Z" | "[Lstd/core/Boolean;" => Some(erek_ir::StaticTy::U1),
                        "[C" | "[Lstd/core/Char;" => Some(erek_ir::StaticTy::U16),
                        "[B" | "[Lstd/core/Byte;" => Some(erek_ir::StaticTy::I8),
                        "[H" => Some(erek_ir::StaticTy::U8),
                        "[S" | "[Lstd/core/Short;" => Some(erek_ir::StaticTy::I16),
                        _ => None,
                    }
                } else {
                    None
                }
            } else if let Some(ValueDef::Inst(aiid)) = self.module.value(ca).map(|v| v.def)
                && let Some(ainst) = self.module.inst(aiid)
            {
                match &ainst.op {
                    Op::AllocArray { shape: Some(cid) } => {
                        let tag = match self.module.consts.get(*cid) {
                            Some(ConstView::TypedArrayLiteral { tag, .. }) => Some(tag),
                            Some(ConstView::ArrayLiteral(outer)) if outer.len() == 1 => {
                                match self.module.consts.get(outer[0]) {
                                    Some(ConstView::TypedArrayLiteral { tag, .. }) => Some(tag),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        match tag {
                            Some(TypedArrayTag::U1) => Some(erek_ir::StaticTy::U1),
                            Some(TypedArrayTag::U16) => Some(erek_ir::StaticTy::U16),
                            Some(TypedArrayTag::I8) => Some(erek_ir::StaticTy::I8),
                            Some(TypedArrayTag::U8) => Some(erek_ir::StaticTy::U8),
                            Some(TypedArrayTag::I16) => Some(erek_ir::StaticTy::I16),
                            _ => match self.module.consts.get(*cid) {
                                Some(ConstView::ArrayLiteral(items))
                                    if !items.is_empty()
                                        && items.iter().all(|&ec| {
                                            matches!(
                                                self.module.consts.get(ec),
                                                Some(ConstView::Bool(_))
                                            )
                                        }) =>
                                {
                                    Some(erek_ir::StaticTy::U1)
                                }
                                _ => None,
                            },
                        }
                    }
                    Op::Phi { entries } if !entries.is_empty() => {
                        for entry in entries {
                            pending.push(entry.value);
                        }
                        continue;
                    }
                    _ => None,
                }
            } else {
                None
            };
            let ty = single?;
            if let Some(prev) = common {
                if prev != ty {
                    return None;
                }
            } else {
                common = Some(ty);
            }
        }
        common
    }

    fn static_ref_class_of(&self, root: ValueId) -> Option<erek_ir::ClassId> {
        let mut pending = vec![root];
        let mut visited: HashSet<ValueId> = HashSet::new();
        let mut common: Option<erek_ir::ClassId> = None;
        while let Some(raw) = pending.pop() {
            let cv = self.chase_mov_memo(raw);
            if !visited.insert(cv) {
                continue;
            }
            if self.is_raw_null_undef_const(cv) {
                continue;
            }
            let val = self.module.value(cv)?;
            if let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid)) = val.ty {
                if let Some(prev) = common {
                    if prev != cid {
                        return None;
                    }
                } else {
                    common = Some(cid);
                }
                continue;
            }
            let ValueDef::Inst(diid) = val.def else {
                return None;
            };
            let dinst = self.module.inst(diid)?;
            let resolved = match &dinst.op {
                Op::NewObject { class } | Op::CheckCast { target: class, .. } => Some(*class),
                Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } => self
                    .module
                    .class(*class)
                    .and_then(|c| c.fields.get(field.index()))
                    .and_then(|f| match f.ty {
                        erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid)) => Some(cid),
                        _ => None,
                    }),
                Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => self
                    .module
                    .func(*callee)
                    .and_then(|fd| fd.sig.as_ref())
                    .and_then(|s| s.return_ty.as_ref())
                    .and_then(|rt| match rt {
                        erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid)) => Some(*cid),
                        _ => None,
                    }),
                Op::Phi { entries } if !entries.is_empty() => {
                    for entry in entries {
                        pending.push(entry.value);
                    }
                    continue;
                }
                _ => None,
            };
            let cid = resolved?;
            if let Some(prev) = common {
                if prev != cid {
                    return None;
                }
            } else {
                common = Some(cid);
            }
        }
        common
    }

    fn static_ets_load_by_name_is_bool(&self, obj: ValueId, field: erek_ir::Sym) -> bool {
        let raw_f = sym_str(self.module, field);
        let prop = raw_f.strip_prefix("%%property-").unwrap_or(&raw_f);
        let prop_field = format!("%%property-{prop}");
        let getter_name = format!("%%get-{prop}");
        let class_matches_bool = |cls: &erek_ir::module::ClassData| -> Option<bool> {
            for fld in &cls.fields {
                let fnm = sym_str(self.module, fld.name);
                if fnm == raw_f || fnm == prop || fnm == prop_field {
                    return Some(self.static_is_boolean_ty(&fld.ty));
                }
            }
            for &mfid in &cls.methods {
                if let Some(fd) = self.module.func(mfid)
                    && sym_str(self.module, fd.name) == getter_name
                    && let Some(ret_ty) = fd.sig.as_ref().and_then(|s| s.return_ty.as_ref())
                {
                    return Some(self.static_is_boolean_ty(ret_ty));
                }
            }
            None
        };
        if let Some(ocid) = self.static_ref_class_of(obj)
            && let Some(ocls) = self.module.class(ocid)
        {
            let odesc = sym_str(self.module, ocls.descriptor);
            if odesc != "Lstd/core/Object;" && !odesc.starts_with("{U") {
                let mut work = vec![ocid];
                let mut visited: HashSet<erek_ir::ClassId> = HashSet::new();
                let mut saw_hier_bool = false;
                while let Some(cur_cid) = work.pop() {
                    if !visited.insert(cur_cid) {
                        continue;
                    }
                    let Some(cur_cls) = self.module.class(cur_cid) else {
                        continue;
                    };
                    if let Some(is_b) = class_matches_bool(cur_cls) {
                        if !is_b {
                            return false;
                        }
                        saw_hier_bool = true;
                        continue;
                    }
                    if let Some(scid) = cur_cls.super_class {
                        work.push(scid);
                    }
                    for &icid in &cur_cls.interfaces {
                        work.push(icid);
                    }
                }
                return saw_hier_bool;
            }
        }
        let mut saw_bool = false;
        for cls in &self.module.classes {
            if cls.is_external() {
                continue;
            }
            if let Some(is_b) = class_matches_bool(cls) {
                if !is_b {
                    return false;
                }
                saw_bool = true;
            }
        }
        saw_bool
    }

    pub(super) fn effective_static_val_ty(&self, v: ValueId) -> Option<erek_ir::Ty> {
        let cv = self.chase_mov_memo(v);
        let val = self.module.value(cv)?;
        if !self.is_static_dialect {
            return Some(val.ty.clone());
        }
        if let ValueDef::Inst(diid) = val.def
            && let Some(Op::LoadElem { arr, elem_ty, .. }) = self.module.inst(diid).map(|i| &i.op)
        {
            if *elem_ty == erek_ir::StaticElemTy::U1 {
                return Some(erek_ir::Ty::Static(erek_ir::StaticTy::U1));
            }
            if let Some(elem_s) = self.static_array_elem_narrow(*arr) {
                return Some(erek_ir::Ty::Static(elem_s));
            }
        }
        if !matches!(
            val.ty,
            erek_ir::Ty::Static(erek_ir::StaticTy::I32)
                | erek_ir::Ty::Any
                | erek_ir::Ty::Unknown
                | erek_ir::Ty::Union(_)
        ) {
            return Some(val.ty.clone());
        }
        let direct_narrow = |vid: ValueId| -> Option<erek_ir::StaticTy> {
            let v2 = self.chase_mov_memo(vid);
            let val2 = self.module.value(v2)?;
            if let ValueDef::Inst(diid) = val2.def
                && let Some(Op::LoadElem { arr, elem_ty, .. }) =
                    self.module.inst(diid).map(|i| &i.op)
            {
                if *elem_ty == erek_ir::StaticElemTy::U1 {
                    return Some(erek_ir::StaticTy::U1);
                }
                if let Some(elem_s) = self.static_array_elem_narrow(*arr) {
                    return Some(elem_s);
                }
            }
            if let erek_ir::Ty::Static(
                s @ (erek_ir::StaticTy::U1
                | erek_ir::StaticTy::U16
                | erek_ir::StaticTy::I8
                | erek_ir::StaticTy::U8
                | erek_ir::StaticTy::I16),
            ) = val2.ty
            {
                return Some(s);
            }
            if self.static_is_boolean_ty(&val2.ty) {
                return Some(erek_ir::StaticTy::U1);
            }
            if let ValueDef::Inst(diid) = val2.def
                && let Some(dinst) = self.module.inst(diid)
            {
                match &dinst.op {
                    Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. } => {
                        if let Some(fd) = self.module.func(*callee) {
                            if let Some(ret_ty) =
                                fd.sig.as_ref().and_then(|sig| sig.return_ty.as_ref())
                            {
                                if self.static_is_boolean_ty(ret_ty) {
                                    return Some(erek_ir::StaticTy::U1);
                                }
                                if let erek_ir::Ty::Static(
                                    s @ (erek_ir::StaticTy::U16
                                    | erek_ir::StaticTy::I8
                                    | erek_ir::StaticTy::U8
                                    | erek_ir::StaticTy::I16),
                                ) = ret_ty
                                {
                                    return Some(*s);
                                }
                            }
                            let mn = sym_str(self.module, fd.name);
                            match mn.as_str() {
                                "toBoolean" | "equals" => return Some(erek_ir::StaticTy::U1),
                                "toChar" => return Some(erek_ir::StaticTy::U16),
                                "toByte" => return Some(erek_ir::StaticTy::I8),
                                "toShort" => return Some(erek_ir::StaticTy::I16),
                                _ => {}
                            }
                        }
                    }
                    Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } => {
                        if let Some(fty) = self
                            .module
                            .class(*class)
                            .and_then(|c| c.fields.get(field.index()))
                            .map(|f| &f.ty)
                        {
                            if self.static_is_boolean_ty(fty) {
                                return Some(erek_ir::StaticTy::U1);
                            }
                            if let erek_ir::Ty::Static(
                                s @ (erek_ir::StaticTy::U16
                                | erek_ir::StaticTy::I8
                                | erek_ir::StaticTy::U8
                                | erek_ir::StaticTy::I16),
                            ) = fty
                            {
                                return Some(*s);
                            }
                        }
                    }
                    Op::EtsLoadByName { obj, field }
                        if self.static_ets_load_by_name_is_bool(*obj, *field) =>
                    {
                        return Some(erek_ir::StaticTy::U1);
                    }
                    Op::StaticCompare { .. }
                    | Op::Compare { .. }
                    | Op::EtsEquals { .. }
                    | Op::EtsIsTrue { .. }
                    | Op::EtsIsNullValue { .. }
                    | Op::StaticInstanceOf { .. } => return Some(erek_ir::StaticTy::U1),
                    _ => {}
                }
            }
            None
        };
        if let Some(s) = direct_narrow(cv) {
            return Some(erek_ir::Ty::Static(s));
        }
        if let ValueDef::Inst(iid) = val.def
            && let Some(Op::Phi { entries }) = self.module.inst(iid).map(|i| &i.op)
        {
            if entries
                .iter()
                .any(|e| direct_narrow(e.value) == Some(erek_ir::StaticTy::U16))
            {
                return Some(erek_ir::Ty::Static(erek_ir::StaticTy::U16));
            }
            if entries
                .iter()
                .any(|e| direct_narrow(e.value) == Some(erek_ir::StaticTy::U1))
                && entries.iter().all(|e| {
                    direct_narrow(e.value) == Some(erek_ir::StaticTy::U1)
                        || matches!(self.const_int64_of(e.value), Some(0 | 1))
                })
            {
                return Some(erek_ir::Ty::Static(erek_ir::StaticTy::U1));
            }
            if let Some(fd) = self.module.func(self.func)
                && let Some(erek_ir::Ty::Static(
                    ret_s @ (erek_ir::StaticTy::U1 | erek_ir::StaticTy::U16),
                )) = fd.sig.as_ref().and_then(|s| s.return_ty.as_ref())
            {
                let is_directly_returned = fd.blocks.iter().any(|&bid| {
                    self.module.block(bid).is_some_and(|bl| {
                        bl.insts.iter().any(|&riid| {
                            self.module.inst(riid).is_some_and(|rinst| {
                                matches!(rinst.op, Op::Return { value: Some(rv) } if self.mov_root(rv) == cv)
                            })
                        })
                    })
                });
                if is_directly_returned
                    && (*ret_s == erek_ir::StaticTy::U16
                        || entries.iter().all(|e| {
                            direct_narrow(e.value) == Some(erek_ir::StaticTy::U1)
                                || matches!(self.const_int64_of(e.value), Some(0 | 1))
                        }))
                {
                    return Some(erek_ir::Ty::Static(*ret_s));
                }
            }
        }
        Some(val.ty.clone())
    }

    fn static_tuple_arity(&self, cid: erek_ir::ClassId) -> Option<usize> {
        let cls = self.module.class(cid)?;
        let desc = sym_str(self.module, cls.descriptor);
        let stripped = desc
            .strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(&desc);
        let arity_s = stripped.strip_prefix("std/core/Tuple")?;
        arity_s.parse::<usize>().ok().filter(|&n| n <= 16)
    }

    fn static_tuple_field_index(&self, cid: erek_ir::ClassId, raw_field: &str) -> Option<usize> {
        let arity = self.static_tuple_arity(cid)?;
        let idx_s = raw_field.strip_prefix('$')?;
        idx_s.parse::<usize>().ok().filter(|&i| i < arity)
    }

    pub(super) fn lit_of_dialect(&self, cid: ConstId) -> Option<Lit> {
        if self.is_static_dialect {
            lit_of_static(self.module, cid)
        } else {
            lit_of(self.module, cid)
        }
    }

    pub(super) fn expr_of_const_dialect(&self, cid: ConstId) -> Option<Expr> {
        if self.is_static_dialect
            && let Some(erek_ir::ConstView::Float32(bits)) = self.module.consts.get(cid)
        {
            return Some(static_float32_expr(bits));
        }
        self.lit_of_dialect(cid).map(Expr::Lit)
    }

    fn expr_of_static_array_elem_const(&self, cid: ConstId) -> Option<Expr> {
        if let Some(erek_ir::ConstView::Float32(bits)) = self.module.consts.get(cid) {
            return Some(static_float32_expr(bits));
        }
        crate::consts::lit_of_static_child(self.module, cid).map(Expr::Lit)
    }

    fn is_inline_scalar_static_lit(lit: &Lit) -> bool {
        matches!(
            lit,
            Lit::Undefined
                | Lit::Hole
                | Lit::AccessorPlaceholder
                | Lit::Null
                | Lit::Bool(_)
                | Lit::Number(_)
                | Lit::Int64(_)
                | Lit::UInt64(_)
                | Lit::String(_)
                | Lit::Utf16(_)
                | Lit::BigInt(_)
        )
    }

    pub(super) fn static_const_expr_of_val(&self, v: ValueId) -> Option<Expr> {
        if !self.is_static_dialect {
            return None;
        }
        let cv = self.chase_mov_memo(v);
        match self.module.value(cv)?.def {
            ValueDef::Const(cid) => {
                if let Some(erek_ir::ConstView::Float32(bits)) = self.module.consts.get(cid) {
                    return Some(static_float32_expr(bits));
                }
                lit_of_static(self.module, cid)
                    .filter(Self::is_inline_scalar_static_lit)
                    .map(Expr::Lit)
            }
            ValueDef::Inst(iid) => match &self.module.inst(iid)?.op {
                Op::EtsNullValue => Some(Expr::Lit(Lit::Null)),
                Op::LoadConst(cid) => {
                    if let Some(erek_ir::ConstView::Float32(bits)) = self.module.consts.get(*cid) {
                        return Some(static_float32_expr(bits));
                    }
                    lit_of_static(self.module, *cid)
                        .filter(Self::is_inline_scalar_static_lit)
                        .map(Expr::Lit)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn static_member_owner_ident(&self, owner_cid: erek_ir::ClassId) -> String {
        let owner_desc = self
            .module
            .class(owner_cid)
            .map(|c| sym_str(self.module, c.descriptor))
            .unwrap_or_default();
        static_call_owner_name_with_table(
            self.module,
            self.active_static_names(),
            self.static_lambdas(),
            owner_cid,
            &owner_desc,
        )
    }

    fn format_static_ty_in_recover(&self, ty: &erek_ir::Ty) -> String {
        match self.active_static_names() {
            Some(t) => t.format_ty(self.module, ty),
            None => crate::static_folds::format_static_ty_for_reg(
                self.module,
                self.static_lambdas(),
                ty,
            ),
        }
    }

    fn is_func_erased_arrow_carrier(&self, func: FuncId) -> bool {
        self.module
            .func(func)
            .is_some_and(|fd| matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow))
            || self.static_lambdas().is_some_and(|r| {
                self.module
                    .func(func)
                    .is_some_and(|fd| r.suppressed_classes.contains(&fd.class_id))
                    || r.plan_body_funcs.contains(&func)
            })
    }

    fn is_proven_non_null_lambda_val(&self, raw_val: ValueId, target: erek_ir::ClassId) -> bool {
        let cv = self.chase_mov_memo(raw_val);
        if self.class_id == target && self.is_this_value(cv) {
            return true;
        }
        matches!(
            self.module.value(cv).map(|v| v.def),
            Some(ValueDef::Inst(diid))
                if self.module.inst(diid).is_some_and(|i| {
                    matches!(i.op, Op::NewObject { class } if class == target)
                })
        )
    }

    fn can_elide_suppressed_lambda_check_cast(
        &self,
        val: ValueId,
        target: erek_ir::ClassId,
        non_null: bool,
    ) -> bool {
        if !self
            .static_lambdas()
            .is_some_and(|r| r.suppressed_classes.contains(&target))
        {
            return false;
        }
        let cv = self.chase_mov_memo(val);
        let exact_ref = matches!(
            self.module.value(val).map(|v| &v.ty),
            Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(c))) if *c == target
        ) && matches!(
            self.module.value(cv).map(|v| &v.ty),
            Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(c))) if *c == target
        );
        exact_ref && (!non_null || self.is_proven_non_null_lambda_val(cv, target))
    }

    fn peel_elided_lambda_check_casts_memo(&self, v: ValueId) -> ValueId {
        if let Some(&root) = self
            .static_val_cache
            .borrow()
            .elided_lambda_cast_roots
            .get(&v)
        {
            return root;
        }
        let mut path = std::mem::take(&mut self.static_val_cache.borrow_mut().scratch_path);
        path.clear();
        let mut cv = self.chase_mov_memo(v);
        for _ in 0..=self.module.values.len() {
            if let Some(&cached) = self
                .static_val_cache
                .borrow()
                .elided_lambda_cast_roots
                .get(&cv)
            {
                cv = cached;
                break;
            }
            if let Some(val) = self.module.value(cv)
                && let ValueDef::Inst(ciid) = val.def
                && let Some(cinst) = self.module.inst(ciid)
                && let Op::CheckCast {
                    val: inner,
                    target,
                    non_null,
                } = cinst.op
                && self.can_elide_suppressed_lambda_check_cast(inner, target, non_null)
            {
                self.static_val_cache
                    .borrow_mut()
                    .elided_lambda_cast_roots
                    .insert(cv, cv);
                path.push(cv);
                cv = self.chase_mov_memo(inner);
                continue;
            }
            break;
        }
        let mut cache = self.static_val_cache.borrow_mut();
        cache.elided_lambda_cast_roots.insert(cv, cv);
        for &p in &path {
            cache.elided_lambda_cast_roots.insert(p, cv);
        }
        cache.elided_lambda_cast_roots.insert(v, cv);
        path.clear();
        cache.scratch_path = path;
        cv
    }

    fn val_has_static_any_ty(&self, v: ValueId) -> bool {
        if !self.is_static_dialect {
            return false;
        }
        let cv = self.peel_elided_lambda_check_casts_memo(v);
        if self.is_raw_null_undef_const(cv) || self.static_const_expr_of_val(cv).is_some() {
            return false;
        }
        let Some(val) = self.module.value(cv) else {
            return false;
        };
        match val.def {
            ValueDef::Param(p) => {
                let p_idx = p as usize;
                if self.is_this_value(cv)
                    || self.static_lambdas().is_some_and(|r| {
                        r.refined_func_param_arrows
                            .contains_key(&(self.func, p_idx))
                    })
                {
                    return false;
                }
                let pty = self
                    .module
                    .func(self.func)
                    .and_then(|fd| fd.sig.as_ref())
                    .and_then(|s| s.param_tys.get(p_idx))
                    .unwrap_or(&val.ty);
                let ty_s = self.format_static_ty_in_recover(pty);
                if ty_s == "Any" {
                    return true;
                }
                self.is_func_erased_arrow_carrier(self.func)
                    && crate::static_folds::is_object_root_static_ty_str(&ty_s)
            }
            ValueDef::Inst(diid) => {
                let Some(dinst) = self.module.inst(diid) else {
                    return false;
                };
                match &dinst.op {
                    Op::CheckCast { target, .. } => self.static_class_ty(*target) == "Any",
                    Op::LoadElem { arr, .. } => self
                        .static_array_class_of(*arr)
                        .is_some_and(|acid| self.static_array_ty(acid) == ("Any".to_string(), 0)),
                    _ => matches!(
                        val.ty,
                        erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid))
                            if self.static_class_ty(cid) == "Any"
                    ),
                }
            }
            _ => false,
        }
    }

    fn is_optional_arity_param_slot(&self, func: FuncId, slot_idx: usize) -> bool {
        if crate::static_folds::is_static_rest_param_slot_with_reg(
            self.module,
            self.static_lambdas(),
            func,
            slot_idx,
        ) {
            return false;
        }
        let Some(min_k) = self
            .static_lambdas()
            .and_then(|r| r.body_min_formal_arity.get(&func))
            .copied()
        else {
            return false;
        };
        let implicit = self.module.func(func).map_or(0, |fd| {
            erek_ir::frame::FrameSlots::of(self.module, fd).implicit_count()
        });
        let leading_cap = self
            .static_lambdas()
            .and_then(|r| r.leading_captured_params.get(&func))
            .copied()
            .unwrap_or(0);
        let start = implicit + leading_cap;
        slot_idx >= start && (slot_idx - start) >= min_k
    }

    fn callee_expected_non_any_cast_ty(&self, callee: FuncId, slot_idx: usize) -> Option<String> {
        if !self.is_static_dialect {
            return None;
        }
        let cfd = self.module.func(callee)?;
        let pty = self.callee_param_ty(callee, slot_idx)?;
        if cfd.is_external()
            && let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(pcid)) = &pty
            && self
                .module
                .class(*pcid)
                .is_some_and(|c| sym_str(self.module, c.descriptor) == "Lstd/core/Object;")
        {
            let owner_desc = self
                .module
                .class(cfd.class_id)
                .map(|c| sym_str(self.module, c.descriptor))
                .unwrap_or_default();
            let requires_strict_object = matches!(
                owner_desc.as_str(),
                "Lstd/core/WeakSet;" | "Lescompat/WeakSet;"
            ) || (matches!(
                owner_desc.as_str(),
                "Lstd/core/WeakMap;" | "Lescompat/WeakMap;"
            ) && slot_idx == 1);
            if !requires_strict_object {
                return None;
            }
        }
        let base_s = self.format_static_ty_in_recover(&pty);
        let is_ref = matches!(pty, erek_ir::Ty::Static(erek_ir::StaticTy::Reference(_)));
        let is_rest = crate::static_folds::is_static_rest_param_slot_with_reg(
            self.module,
            self.static_lambdas(),
            callee,
            slot_idx,
        );
        let add_undef = !is_rest
            && (self
                .static_lambdas()
                .is_some_and(|r| r.optional_undef_params.contains(&(callee, slot_idx)))
                || self.is_optional_arity_param_slot(callee, slot_idx));
        let add_null = !is_rest
            && self
                .static_lambdas()
                .is_some_and(|r| r.nullable_params.contains(&(callee, slot_idx)));
        let mut arms = vec![base_s];
        if is_ref && add_null {
            arms.push("null".to_string());
        }
        if is_ref && add_undef {
            arms.push("undefined".to_string());
        }
        let ty_s = crate::static_folds::join_canonical_static_union(arms);
        if self.is_func_erased_arrow_carrier(callee)
            && crate::static_folds::is_object_root_static_ty_str(&ty_s)
        {
            return None;
        }
        if ty_s.is_empty() || matches!(ty_s.as_str(), "Any" | "void" | "never") {
            return None;
        }
        Some(ty_s)
    }

    fn push_val_callee_arg(
        &self,
        v: ValueId,
        callee: FuncId,
        slot_idx: usize,
        steps: &mut Vec<RecStep>,
    ) {
        if self.is_static_dialect
            && self.val_has_static_any_ty(v)
            && let Some(cast_ty) = self.callee_expected_non_any_cast_ty(callee, slot_idx)
        {
            let collapse_same_ty = !crate::static_folds::is_ambiguous_fixed_array_cast_ty(&cast_ty);
            steps.push(RecStep::BuildTypeAs {
                ty: cast_ty,
                collapse_same_ty,
            });
            steps.push(RecStep::Val(v));
            return;
        }
        let expected = self.callee_param_ty(callee, slot_idx);
        self.push_val_expected_ty(v, expected.as_ref(), steps);
    }

    fn resolve_promise_cb_lambda_cid_memo(
        &self,
        on_fulfilled: ValueId,
        reg: &crate::static_folds::StaticLambdaRegistry,
    ) -> Option<erek_ir::ClassId> {
        if let Some(&cached) = self
            .static_val_cache
            .borrow()
            .promise_cb_lambda_cid
            .get(&on_fulfilled)
        {
            return cached;
        }
        let mut path = std::mem::take(&mut self.static_val_cache.borrow_mut().scratch_path);
        path.clear();
        let mut cb_cv = self.mov_root(on_fulfilled);
        let mut lambda_cid: Option<erek_ir::ClassId> = None;
        for _ in 0..=self.module.values.len() {
            if let Some(&cached) = self
                .static_val_cache
                .borrow()
                .promise_cb_lambda_cid
                .get(&cb_cv)
            {
                lambda_cid = cached;
                break;
            }
            let Some(cb_val) = self.module.value(cb_cv) else {
                break;
            };
            if let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(cid)) = &cb_val.ty
                && reg.plan_of(*cid).is_some()
            {
                lambda_cid = Some(*cid);
                break;
            }
            if let ValueDef::Inst(iid) = cb_val.def
                && let Some(inst) = self.module.inst(iid)
            {
                match &inst.op {
                    Op::NewObject { class } if reg.plan_of(*class).is_some() => {
                        lambda_cid = Some(*class);
                        break;
                    }
                    Op::CheckCast { val: inner, .. } => {
                        self.static_val_cache
                            .borrow_mut()
                            .promise_cb_lambda_cid
                            .insert(cb_cv, None);
                        path.push(cb_cv);
                        cb_cv = self.mov_root(*inner);
                        continue;
                    }
                    _ => {}
                }
            }
            break;
        }
        let mut cache = self.static_val_cache.borrow_mut();
        cache.promise_cb_lambda_cid.insert(cb_cv, lambda_cid);
        for &p in &path {
            cache.promise_cb_lambda_cid.insert(p, lambda_cid);
        }
        cache.promise_cb_lambda_cid.insert(on_fulfilled, lambda_cid);
        path.clear();
        cache.scratch_path = path;
        lambda_cid
    }

    fn peel_inline_promise_recv_casts_memo(&self, receiver: ValueId) -> ValueId {
        if let Some(&cached) = self
            .static_val_cache
            .borrow()
            .promise_recv_cast_roots
            .get(&receiver)
        {
            return cached;
        }
        let mut path = std::mem::take(&mut self.static_val_cache.borrow_mut().scratch_path);
        path.clear();
        let mut unwrapped_recv = receiver;
        for _ in 0..=self.module.values.len() {
            if let Some(&cached) = self
                .static_val_cache
                .borrow()
                .promise_recv_cast_roots
                .get(&unwrapped_recv)
            {
                unwrapped_recv = cached;
                break;
            }
            let recv_cv = self.mov_root(unwrapped_recv);
            if self.inline.contains(&recv_cv)
                && let Some(rval) = self.module.value(recv_cv)
                && let ValueDef::Inst(riid) = rval.def
                && let Some(rinst) = self.module.inst(riid)
                && let Op::CheckCast {
                    val: inner, target, ..
                } = rinst.op
                && self.module.class(target).is_some_and(|c| {
                    matches!(
                        sym_str(self.module, c.descriptor).as_str(),
                        "Lstd/core/Promise;" | "Lescompat/Promise;" | "Lstd/core/Object;"
                    )
                })
            {
                self.static_val_cache
                    .borrow_mut()
                    .promise_recv_cast_roots
                    .insert(unwrapped_recv, unwrapped_recv);
                path.push(unwrapped_recv);
                unwrapped_recv = inner;
                continue;
            }
            break;
        }
        let mut cache = self.static_val_cache.borrow_mut();
        cache
            .promise_recv_cast_roots
            .insert(unwrapped_recv, unwrapped_recv);
        for &p in &path {
            cache.promise_recv_cast_roots.insert(p, unwrapped_recv);
        }
        cache
            .promise_recv_cast_roots
            .insert(receiver, unwrapped_recv);
        path.clear();
        cache.scratch_path = path;
        unwrapped_recv
    }

    fn promise_then_concrete_receiver_cast(
        &self,
        receiver: ValueId,
        on_fulfilled: ValueId,
    ) -> Option<(ValueId, String)> {
        let reg = self.static_lambdas()?;
        if reg.module_declares_local_promise_class {
            return None;
        }
        let lambda_cid = self.resolve_promise_cb_lambda_cid_memo(on_fulfilled, reg)?;
        let param_ty = reg.first_concrete_param_ty_of_lambda(
            self.module,
            self.active_static_names(),
            lambda_cid,
        )?;
        let unwrapped_recv = self.peel_inline_promise_recv_casts_memo(receiver);
        Some((unwrapped_recv, format!("Promise<{param_ty}>")))
    }

    fn callee_param_ty(&self, callee: FuncId, slot_idx: usize) -> Option<erek_ir::Ty> {
        let fd = self.module.func(callee)?;
        fd.sig
            .as_ref()
            .and_then(|s| s.param_tys.get(slot_idx))
            .cloned()
            .or_else(|| {
                fd.params
                    .get(slot_idx)
                    .and_then(|&vid| self.module.value(vid))
                    .map(|v| v.ty.clone())
            })
    }

    fn push_val_expected_ty(
        &self,
        v: ValueId,
        expected_ty: Option<&erek_ir::Ty>,
        steps: &mut Vec<RecStep>,
    ) {
        if self.is_static_dialect
            && let Some(scalar) = expected_narrow_static_scalar(expected_ty)
        {
            self.push_val_expected_scalar(v, scalar, steps);
        } else {
            steps.push(RecStep::Val(v));
        }
    }

    fn push_val_expected_scalar(
        &self,
        v: ValueId,
        target: erek_ir::StaticScalarTy,
        steps: &mut Vec<RecStep>,
    ) {
        use erek_ir::StaticScalarTy::*;
        let eff_ty = self.effective_static_val_ty(v);
        match target {
            U1 => {
                if eff_ty
                    .as_ref()
                    .is_some_and(|t| self.static_is_boolean_ty(t))
                    || self.is_u1_bool_value(v)
                {
                    steps.push(RecStep::Val(v));
                    return;
                }
                if let Some(0 | 1) = self.const_int64_of(v) {
                    steps.push(RecStep::ValCoerceBool(v));
                    return;
                }
                steps.push(RecStep::CoerceTopToBool);
                steps.push(RecStep::Val(v));
            }
            U16 => {
                if matches!(eff_ty, Some(erek_ir::Ty::Static(erek_ir::StaticTy::U16))) {
                    steps.push(RecStep::Val(v));
                } else {
                    steps.push(RecStep::BuildStaticCast { from: I32, to: U16 });
                    steps.push(RecStep::Val(v));
                }
            }
            I8 | U8 => {
                if matches!(
                    eff_ty,
                    Some(erek_ir::Ty::Static(
                        erek_ir::StaticTy::I8 | erek_ir::StaticTy::U8
                    ))
                ) || self
                    .const_int64_of(v)
                    .is_some_and(|n| (-128..=127).contains(&n))
                {
                    steps.push(RecStep::Val(v));
                } else {
                    steps.push(RecStep::BuildStaticCast { from: I32, to: I8 });
                    steps.push(RecStep::Val(v));
                }
            }
            I16 => {
                if matches!(
                    eff_ty,
                    Some(erek_ir::Ty::Static(
                        erek_ir::StaticTy::I8 | erek_ir::StaticTy::U8 | erek_ir::StaticTy::I16
                    ))
                ) || self
                    .const_int64_of(v)
                    .is_some_and(|n| (-32768..=32767).contains(&n))
                {
                    steps.push(RecStep::Val(v));
                } else {
                    steps.push(RecStep::BuildStaticCast { from: I32, to: I16 });
                    steps.push(RecStep::Val(v));
                }
            }
            _ => steps.push(RecStep::Val(v)),
        }
    }

    /// Build the expression tree of one instruction's op.
    fn expr_for(&mut self, iid: InstId, op: &Op) -> Expr {
        self.run_expr_steps(RecStep::Inst(iid, op.clone()))
    }

    fn run_expr_steps(&mut self, root: RecStep) -> Expr {
        self.run_expr_steps_vec(vec![root])
    }

    #[allow(
        clippy::too_many_lines,
        reason = "iterative Stage-A expression tree builder dispatches across all IR Op variants on an explicit heap workstack"
    )]
    fn run_expr_steps_vec(&mut self, mut steps: Vec<RecStep>) -> Expr {
        let mut vals: Vec<Expr> = Vec::new();
        let mut active_inlines: HashSet<InstId> = HashSet::new();
        let max_aliases = self.module.values.len().max(1);
        let capture_prov = self.provenance.is_some();
        if let Some(prov) = self.provenance.as_mut() {
            prov.prov_arena.reset();
        }
        let mut active_iids: Vec<crate::anchor::TrackedOrigin> = Vec::new();
        let mut prov_stack: Vec<crate::anchor::ProvNodeId> = Vec::new();

        while let Some(step) = steps.pop() {
            let is_val_step = matches!(step, RecStep::Val(_) | RecStep::ValCoerceBool(_));
            let mut min_vals_len = vals.len();
            let mut prov_shape = StepProvShape::LeafExpr;
            macro_rules! pop_one {
                () => {{
                    let e = vals.pop().unwrap_or(Expr::SuperMarker);
                    if vals.len() < min_vals_len {
                        min_vals_len = vals.len();
                    }
                    e
                }};
            }
            macro_rules! split_vals {
                ($start:expr) => {{
                    let st = $start;
                    let part = vals.split_off(st);
                    if vals.len() < min_vals_len {
                        min_vals_len = vals.len();
                    }
                    part
                }};
            }
            'step: {
                match step {
                    RecStep::PopInline(iid) => {
                        active_inlines.remove(&iid);
                        if capture_prov {
                            let _ = active_iids.pop();
                        }
                    }
                    RecStep::ValCoerceBool(v) => {
                        if self.is_static_dialect {
                            match self.const_int64_of(v) {
                                Some(0) => {
                                    vals.push(Expr::Lit(Lit::Bool(false)));
                                    break 'step;
                                }
                                Some(1) => {
                                    vals.push(Expr::Lit(Lit::Bool(true)));
                                    break 'step;
                                }
                                _ => {}
                            }
                        }
                        steps.push(RecStep::Val(v));
                    }
                    RecStep::Val(mut v) => {
                        for _ in 0..max_aliases {
                            if let Some(&target) = self.alias.get(&v)
                                && target != v
                            {
                                v = target;
                            } else {
                                break;
                            }
                        }
                        let Some(value) = self.module.value(v) else {
                            vals.push(Expr::Fallback {
                                op: "<value>",
                                note: "unknown ValueId (data, not a panic)",
                                operands: vec![],
                            });
                            break 'step;
                        };
                        match value.def {
                            ValueDef::Param(i) => {
                                let i = i as usize;
                                // Hidden ABI slots read directly: map `new.target` and `funcobj`
                                // under the active `FrameSlots` layout (`#87.4`).
                                if let Some(slots) = self.frame_slots
                                    && i < self.hidden_params
                                {
                                    let func_idx = slots.func.then_some(0usize);
                                    let new_target_idx =
                                        slots.new_target.then_some(slots.func as usize);
                                    if new_target_idx == Some(i) {
                                        vals.push(Expr::NewTarget);
                                        break 'step;
                                    }
                                    if func_idx == Some(i) {
                                        if let Some(self_ident) = self.resolvable_funcobj_ident() {
                                            vals.push(Expr::SelfFunction(self_ident));
                                        } else {
                                            vals.push(Expr::Fallback {
                                                op: "Param(funcobj)",
                                                note: "the hidden function-object slot has no JS surface form",
                                                operands: vec![],
                                            });
                                        }
                                        break 'step;
                                    }
                                }
                                vals.push(Expr::Ident(
                                    self.param_names
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| format!("p{i}")),
                                ));
                            }
                            ValueDef::Const(cid) => match self.expr_of_const_dialect(cid) {
                                Some(expr) => vals.push(expr),
                                None => vals.push(Expr::Fallback {
                                    op: "<const>",
                                    note: "unknown ConstId (data, not a panic)",
                                    operands: vec![],
                                }),
                            },
                            ValueDef::ExceptionParam(_) => {
                                let name = match self.catch_names.get(&v) {
                                    Some(n) => n.clone(),
                                    None => {
                                        let n = self
                                            .legal
                                            .mint_avoiding("e", &self.referenced_bare_names);
                                        self.catch_names.insert(v, n.clone());
                                        n
                                    }
                                };
                                vals.push(Expr::Ident(name));
                            }
                            ValueDef::Inst(iid) => {
                                if let Some(expr) = self.static_const_expr_of_val(v) {
                                    vals.push(expr);
                                    break 'step;
                                }
                                if self.inline.contains(&v) && active_inlines.insert(iid) {
                                    match self.module.inst(iid).map(|i| i.op.clone()) {
                                        Some(op) => {
                                            steps.push(RecStep::PopInline(iid));
                                            steps.push(RecStep::Inst(iid, op));
                                        }
                                        None => {
                                            active_inlines.remove(&iid);
                                            vals.push(Expr::Fallback {
                                                op: "<inst>",
                                                note: "unknown InstId (data, not a panic)",
                                                operands: vec![],
                                            });
                                        }
                                    }
                                } else {
                                    vals.push(Expr::Temp {
                                        value: v,
                                        name: self.mint_temp(v),
                                    });
                                }
                            }
                        }
                    }
                    RecStep::Inst(iid, op) => {
                        let static_lambda_body = if self.provenance.is_some()
                            && let Op::NewObject { class } = &op
                        {
                            self.static_lambdas().and_then(|r| {
                                let plan = r.plan_of(*class)?;
                                (r.suppressed_classes.contains(class)
                                    && plan.ctor_func.is_none()
                                    && plan.capture_arity == 0)
                                    .then_some(plan.body_func)
                            })
                        } else {
                            None
                        };
                        let active_blk = self.active_prov_block;
                        let alloc_closure_root = match &op {
                            Op::AllocClosure { func } => Some(self.mov_root(*func)),
                            _ => None,
                        };
                        if let Some(prov) = self.provenance.as_mut() {
                            active_iids.push(crate::anchor::TrackedOrigin::exact(iid));
                            match &op {
                                Op::DefineFunc { body, .. } => {
                                    prov.record_closure_origin(
                                        active_blk,
                                        *body,
                                        crate::anchor::TrackedOrigin::exact(iid),
                                    );
                                }
                                Op::AllocClosure { .. } => {
                                    if let Some(root) = alloc_closure_root
                                        && let Some(val) = self.module.value(root)
                                        && let ValueDef::Inst(df_iid) = val.def
                                        && let Some(df_inst) = self.module.inst(df_iid)
                                        && let Op::DefineFunc { body, .. } = &df_inst.op
                                    {
                                        prov.upgrade_closure_origin(
                                            active_blk,
                                            *body,
                                            df_iid,
                                            crate::anchor::TrackedOrigin::folded(iid),
                                        );
                                    }
                                }
                                Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                                    prov.class_origins
                                        .insert(cls.ctor, crate::anchor::TrackedOrigin::exact(iid));
                                }
                                Op::NewObject { .. } => {
                                    if let Some(body_func) = static_lambda_body {
                                        prov.record_closure_origin(
                                            active_blk,
                                            body_func,
                                            crate::anchor::TrackedOrigin::folded(iid),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                        match &op {
                            Op::BinaryOp { op, lhs, rhs } => {
                                // Left-to-right JS evaluation: push `rhs` first, `lhs` last (LIFO),
                                // so `lhs` evaluates first into `vals[0]` and `rhs` into `vals[1]`,
                                // then `BuildBinary` pops `right` (`vals[1]`) then `left` (`vals[0]`).
                                steps.push(RecStep::BuildBinary(*op));
                                steps.push(RecStep::Val(*rhs));
                                steps.push(RecStep::Val(*lhs));
                            }
                            Op::UnaryOp { op, operand } => {
                                steps.push(RecStep::BuildUnary(*op));
                                steps.push(RecStep::Val(*operand));
                            }
                            Op::Compare { op, lhs, rhs } => {
                                steps.push(RecStep::BuildCompare(*op));
                                steps.push(RecStep::Val(*rhs));
                                steps.push(RecStep::Val(*lhs));
                            }
                            Op::Mov { src } => steps.push(RecStep::Val(*src)),
                            Op::LoadConst(cid) => {
                                vals.push(match self.expr_of_const_dialect(*cid) {
                                    Some(expr) => expr,
                                    None => Expr::Fallback {
                                        op: "LoadConst",
                                        note: "unknown ConstId",
                                        operands: vec![],
                                    },
                                })
                            }
                            Op::AllocObject { shape } => {
                                let raw_cids = match self.module.consts.get(*shape) {
                                    Some(erek_ir::ConstView::ArrayLiteral(cids)) => Some(cids),
                                    _ => None,
                                };
                                let expr = match lit_of(self.module, *shape) {
                                    Some(mut lit) => match &mut lit {
                                        Lit::Object(entries) => {
                                            let mut mapped = std::mem::take(entries);
                                            if self.overlay.is_some() {
                                                for (k, _) in &mut mapped {
                                                    if let Lit::String(ks) = k {
                                                        *ks = crate::names::resolve_prop_str(
                                                            self.overlay,
                                                            self.class_id,
                                                            ks,
                                                        );
                                                    }
                                                }
                                            }
                                            Expr::ObjectLit { entries: mapped }
                                        }
                                        Lit::Array(items) => {
                                            match self.parse_shape_buffer(items, raw_cids) {
                                                Some(expr) => expr,
                                                None => Expr::Fallback {
                                                    op: "AllocObject",
                                                    note: "shape buffer is not a flat key/value array",
                                                    operands: vec![],
                                                },
                                            }
                                        }
                                        _ => Expr::Fallback {
                                            op: "AllocObject",
                                            note: "shape constant is not an ObjectLiteral",
                                            operands: vec![],
                                        },
                                    },
                                    None => Expr::Fallback {
                                        op: "AllocObject",
                                        note: "shape constant is not an ObjectLiteral",
                                        operands: vec![],
                                    },
                                };
                                vals.push(expr);
                            }
                            Op::AllocArray { shape } => {
                                let expr = match shape {
                                    None => Expr::ArrayLit { elements: vec![] },
                                    Some(cid) if self.is_static_dialect => {
                                        self.recover_static_alloc_array(*cid)
                                    }
                                    Some(cid) => {
                                        match lit_of(self.module, *cid).and_then(Lit::into_array) {
                                            Some(elements) => Expr::ArrayLit { elements },
                                            None => Expr::Fallback {
                                                op: "AllocArray",
                                                note: "shape constant is not an ArrayLiteral",
                                                operands: vec![],
                                            },
                                        }
                                    }
                                };
                                vals.push(expr);
                            }
                            Op::AllocRegExp { pattern, flags } => vals.push(Expr::RegExp {
                                pattern: sym_regexp_pattern(self.module, *pattern),
                                flags: render_regexp_flags(*flags),
                            }),
                            Op::AllocClosure { func } => {
                                self.push_closure_of_steps(*func, &mut steps, &mut vals)
                            }
                            Op::LoadProp { object, name } => {
                                if let Some(s) = crate::names::resolve_prop_sym_lossless(
                                    self.module,
                                    self.overlay,
                                    self.class_id,
                                    *name,
                                ) {
                                    let raw = s.to_string();
                                    let dot_legal = is_legal_ident(&raw);
                                    steps.push(RecStep::BuildPropName {
                                        name: raw,
                                        dot_legal,
                                    });
                                    steps.push(RecStep::Val(*object));
                                } else {
                                    let key = Expr::Lit(lit_of_sym(self.module, *name));
                                    steps.push(RecStep::BuildPropDynConstKey(Box::new(key)));
                                    steps.push(RecStep::Val(*object));
                                }
                            }
                            Op::LoadPropIdx { object, index } => {
                                steps.push(RecStep::BuildPropIndex);
                                steps.push(RecStep::Val(*index));
                                steps.push(RecStep::Val(*object));
                            }
                            Op::LoadPropDyn { object, key } => {
                                steps.push(RecStep::BuildPropDyn);
                                steps.push(RecStep::Val(*key));
                                steps.push(RecStep::Val(*object));
                            }
                            Op::DeleteProp { object, key } => {
                                steps.push(RecStep::BuildDeletePropDyn);
                                steps.push(RecStep::Val(*key));
                                steps.push(RecStep::Val(*object));
                            }
                            Op::TestProp { object, key } => match key {
                                PropKey::Name(s) => {
                                    let key_lit = if let Some(restored) =
                                        crate::names::resolve_prop_sym_lossless(
                                            self.module,
                                            self.overlay,
                                            self.class_id,
                                            *s,
                                        ) {
                                        Lit::String(restored.to_string())
                                    } else {
                                        lit_of_sym(self.module, *s)
                                    };
                                    let key_expr = Expr::Lit(key_lit);
                                    steps.push(RecStep::BuildTestPropNamed(Box::new(key_expr)));
                                    steps.push(RecStep::Val(*object));
                                }
                                PropKey::Index(k) | PropKey::Dynamic(k) => {
                                    steps.push(RecStep::BuildCompare(CmpOp::In));
                                    steps.push(RecStep::Val(*object));
                                    steps.push(RecStep::Val(*k));
                                }
                            },
                            Op::GetTemplateObject { literal } => {
                                let (raw, cooked) = self.template_strings_of(*literal);
                                vals.push(Expr::TemplateObject { raw, cooked });
                            }
                            Op::CreateIterResultObj { value, done } => {
                                steps.push(RecStep::BuildIterResultObj);
                                steps.push(RecStep::Val(*done));
                                steps.push(RecStep::Val(*value));
                            }
                            Op::GetIterator { obj } => {
                                self.push_iter_step(IterOp::GetIterator, *obj, &mut steps)
                            }
                            Op::GetAsyncIterator { obj } => {
                                self.push_iter_step(IterOp::GetAsyncIterator, *obj, &mut steps)
                            }
                            Op::IteratorNext { iterator } => {
                                self.push_iter_step(IterOp::Next, *iterator, &mut steps)
                            }
                            Op::IteratorReturn { iterator } => {
                                self.push_iter_step(IterOp::Return, *iterator, &mut steps)
                            }
                            Op::IteratorThrow { iterator } => {
                                self.push_iter_step(IterOp::Throw, *iterator, &mut steps)
                            }
                            Op::GetPropIterator { obj } => {
                                self.push_iter_step(IterOp::GetPropIterator, *obj, &mut steps)
                            }
                            Op::NextPropName { iterator } => {
                                self.push_iter_step(IterOp::NextPropName, *iterator, &mut steps)
                            }
                            Op::GetEnv { env, .. } => {
                                let parent_val =
                                    env.as_value().filter(|&v| !self.is_env_only_value(v));
                                steps.push(RecStep::BuildFallback {
                            op: "GetEnv",
                            note: "escaped lexical environment handle has no JS source value",
                            count: usize::from(parent_val.is_some()),
                        });
                                if let Some(v) = parent_val {
                                    steps.push(RecStep::Val(v));
                                }
                            }
                            Op::GetLexVar { .. } => {
                                let name = self
                                    .scopes
                                    .name_of(iid)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| "v?".to_string());
                                vals.push(Expr::Ident(sanitize(&name)));
                            }
                            Op::TryGetGlobal { name, .. } => {
                                let expr = if let Some(s) = self.module.sym.as_str(*name) {
                                    let raw = s.to_string();
                                    if is_legal_ident(&raw) {
                                        Expr::Ident(raw)
                                    } else {
                                        Expr::PropIndex {
                                            object: Box::new(Expr::GlobalThis),
                                            index: Box::new(Expr::Lit(Lit::String(raw))),
                                        }
                                    }
                                } else {
                                    Expr::PropIndex {
                                        object: Box::new(Expr::GlobalThis),
                                        index: Box::new(Expr::Lit(lit_of_sym(self.module, *name))),
                                    }
                                };
                                vals.push(expr);
                            }
                            Op::LoadModuleVar { index, kind } => {
                                vals.push(Expr::Ident(self.load_module_var_name(*index, *kind)));
                            }
                            Op::GetModuleNamespace { index } => {
                                let expr = if let Some(env) = self.record_env()
                                    && let Some(ns) = env.namespace_slots.get(index)
                                {
                                    Expr::Ident(ns.clone())
                                } else {
                                    Expr::ModuleNamespace { index: *index }
                                };
                                vals.push(expr);
                            }
                            Op::DynamicImport { specifier } => {
                                steps.push(RecStep::BuildDynamicImport);
                                steps.push(RecStep::Val(*specifier));
                            }
                            Op::RequireModule { specifier } => {
                                steps.push(RecStep::BuildRequireModule);
                                steps.push(RecStep::Val(*specifier));
                            }
                            Op::Call {
                                callee,
                                this,
                                args,
                                kind,
                            } => {
                                let super_callee = matches!(
                                    kind,
                                    CallKind::Super
                                        | CallKind::SuperArrow
                                        | CallKind::SuperSpread
                                        | CallKind::SuperForwardAllArgs
                                );
                                steps.push(RecStep::BuildCall {
                                    has_this: this.is_some(),
                                    arg_count: args.len(),
                                    kind: *kind,
                                    super_callee,
                                });
                                for a in args.iter().rev() {
                                    steps.push(RecStep::Val(*a));
                                }
                                if let Some(t) = this {
                                    steps.push(RecStep::Val(*t));
                                }
                                if !super_callee {
                                    steps.push(RecStep::Val(*callee));
                                }
                            }
                            Op::DefineFunc { body, captures, .. } => {
                                self.push_closure_node_steps(
                                    *body, captures, &mut steps, &mut vals,
                                );
                            }
                            Op::DefineClass(cls) => {
                                self.push_class_node_steps(
                                    cls.ctor,
                                    cls.heritage,
                                    cls.members,
                                    cls.member_attrs.clone(),
                                    false,
                                    &mut steps,
                                    &mut vals,
                                );
                            }
                            Op::DefineSendableClass(cls) => {
                                self.push_class_node_steps(
                                    cls.ctor,
                                    cls.heritage,
                                    cls.members,
                                    cls.member_attrs.clone(),
                                    true,
                                    &mut steps,
                                    &mut vals,
                                );
                            }
                            Op::LoadPrivate { obj, .. } => {
                                let name = self
                                    .scopes
                                    .name_of(iid)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| "p?".to_string());
                                steps.push(RecStep::BuildPrivate { name, test: false });
                                steps.push(RecStep::Val(*obj));
                            }
                            Op::TestPrivate { obj, .. } => {
                                let name = self
                                    .scopes
                                    .name_of(iid)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| "p?".to_string());
                                steps.push(RecStep::BuildPrivate { name, test: true });
                                steps.push(RecStep::Val(*obj));
                            }
                            Op::CreateGenerator { func } | Op::CreateAsyncGenerator { func } => {
                                steps.push(RecStep::BuildCreateGenerator);
                                steps.push(RecStep::Val(*func));
                            }
                            Op::SuspendGenerator { value, .. } => {
                                steps.push(RecStep::BuildYield);
                                steps.push(RecStep::Val(*value));
                            }
                            Op::ResumeGenerator { genobj } => {
                                steps.push(RecStep::BuildGenDriver(true));
                                steps.push(RecStep::Val(*genobj));
                            }
                            Op::GetResumeMode { genobj } => {
                                steps.push(RecStep::BuildGenDriver(false));
                                steps.push(RecStep::Val(*genobj));
                            }
                            Op::Await { value } => {
                                steps.push(RecStep::BuildAwait(false));
                                steps.push(RecStep::Val(*value));
                            }
                            Op::AwaitUncaught { value, .. } => {
                                steps.push(RecStep::BuildAwait(true));
                                steps.push(RecStep::Val(*value));
                            }
                            Op::AsyncResolve { value, .. } => {
                                steps.push(RecStep::BuildAsyncDriver(true));
                                steps.push(RecStep::Val(*value));
                            }
                            Op::AsyncReject { value, .. }
                            | Op::AsyncGeneratorReject { value, .. } => {
                                steps.push(RecStep::BuildAsyncDriver(false));
                                steps.push(RecStep::Val(*value));
                            }
                            Op::AsyncGeneratorResolve {
                                genobj,
                                value,
                                done,
                            } => {
                                steps.push(RecStep::BuildAsyncGenResolve);
                                steps.push(RecStep::Val(*done));
                                steps.push(RecStep::Val(*value));
                                steps.push(RecStep::Val(*genobj));
                            }
                            Op::LoadSymbol => vals.push(Expr::Ident("Symbol".to_string())),
                            Op::LoadNewTarget => vals.push(Expr::NewTarget),
                            Op::LoadGlobalObject => vals.push(Expr::GlobalThis),
                            Op::LoadFunction => {
                                let raw =
                                    crate::names::overlay_func_leaf_name(self.overlay, self.func)
                                        .unwrap_or_else(|| {
                                            self.module
                                                .func(self.func)
                                                .map(|f| sym_str(self.module, f.name))
                                                .unwrap_or_default()
                                        });
                                let name = match crate::legalize::unmangle_es2abc_name(&raw) {
                                    Some(s) if !s.is_empty() => s.to_string(),
                                    _ => raw,
                                };
                                vals.push(Expr::SelfFunction(name));
                            }
                            Op::GetUnmappedArgs => vals.push(Expr::Arguments),
                            Op::CopyRestArgs { start_index } => vals.push(Expr::RestArgs {
                                start_index: *start_index,
                            }),
                            Op::LoadSuper { key, .. } => match key {
                                SuperKey::Name(s) => vals.push(Expr::SuperProp {
                                    name: Some(crate::names::resolve_prop_sym(
                                        self.module,
                                        self.overlay,
                                        self.class_id,
                                        *s,
                                    )),
                                    key: None,
                                }),
                                SuperKey::Dynamic(k) => {
                                    steps.push(RecStep::BuildSuperDyn);
                                    steps.push(RecStep::Val(*k));
                                }
                            },
                            Op::ArraySpread { dst, index, src } => {
                                steps.push(RecStep::BuildArraySpread);
                                steps.push(RecStep::Val(*src));
                                steps.push(RecStep::Val(*index));
                                steps.push(RecStep::Val(*dst));
                            }
                            Op::CreateObjectWithExcludedKeys { obj, keys } => {
                                steps.push(RecStep::BuildRestObject(keys.len()));
                                for k in keys.iter().rev() {
                                    steps.push(RecStep::Val(*k));
                                }
                                steps.push(RecStep::Val(*obj));
                            }
                            Op::StaticUnary { op: uop, src, .. } => {
                                let mapped = match uop {
                                    erek_ir::StaticUnOp::Neg | erek_ir::StaticUnOp::FNeg => {
                                        erek_ir::op::UnOp::Minus
                                    }
                                    erek_ir::StaticUnOp::BitNot => erek_ir::op::UnOp::BitNot,
                                };
                                steps.push(RecStep::BuildUnary(mapped));
                                steps.push(RecStep::Val(*src));
                            }
                            Op::StaticBinary {
                                op: bop, lhs, rhs, ..
                            } => {
                                if *bop == erek_ir::StaticBinOp::BitXor {
                                    if self.is_u1_bool_value(*lhs)
                                        && self.const_int64_of(*rhs) == Some(1)
                                    {
                                        steps.push(RecStep::BuildUnary(
                                            erek_ir::op::UnOp::LogicalNot,
                                        ));
                                        steps.push(RecStep::Val(*lhs));
                                        break 'step;
                                    }
                                    if self.is_u1_bool_value(*rhs)
                                        && self.const_int64_of(*lhs) == Some(1)
                                    {
                                        steps.push(RecStep::BuildUnary(
                                            erek_ir::op::UnOp::LogicalNot,
                                        ));
                                        steps.push(RecStep::Val(*rhs));
                                        break 'step;
                                    }
                                    if self.is_u1_bool_value(*lhs) && self.is_u1_bool_value(*rhs) {
                                        steps.push(RecStep::BuildCompare(CmpOp::NotEq));
                                        steps.push(RecStep::Val(*rhs));
                                        steps.push(RecStep::Val(*lhs));
                                        break 'step;
                                    }
                                }
                                if let Some(mapped) = map_static_bin_op(*bop) {
                                    steps.push(RecStep::BuildBinary(mapped));
                                    steps.push(RecStep::Val(*rhs));
                                    steps.push(RecStep::Val(*lhs));
                                } else if *bop == erek_ir::StaticBinOp::UCmp {
                                    let bw = match &op {
                                        Op::StaticBinary { ty, .. } => ty.bit_width(),
                                        _ => 32,
                                    };
                                    steps.push(RecStep::BuildStaticThreeWayCmp(*bop));
                                    self.push_unsigned_cmp_val_steps(*rhs, *lhs, bw, &mut steps);
                                    self.push_unsigned_cmp_val_steps(*lhs, *rhs, bw, &mut steps);
                                } else {
                                    // Standalone 3-way `Cmp` / `FCmpg` / `FCmpl`.
                                    steps.push(RecStep::BuildStaticThreeWayCmp(*bop));
                                    steps.push(RecStep::Val(*rhs));
                                    steps.push(RecStep::Val(*lhs));
                                }
                            }
                            Op::StaticCompare {
                                op: cop,
                                ty,
                                lhs,
                                rhs,
                            } => {
                                if let Some(paired) =
                                    self.match_paired_three_way_cmp(*cop, *lhs, *rhs)
                                {
                                    if paired.negate_outer {
                                        steps.push(RecStep::BuildUnary(
                                            erek_ir::op::UnOp::LogicalNot,
                                        ));
                                    }
                                    steps.push(RecStep::BuildCompare(paired.cmp_op));
                                    if let Some(bw) = paired.unsigned_bit_width {
                                        self.push_unsigned_cmp_val_steps(
                                            paired.rhs, paired.lhs, bw, &mut steps,
                                        );
                                        self.push_unsigned_cmp_val_steps(
                                            paired.lhs, paired.rhs, bw, &mut steps,
                                        );
                                    } else {
                                        steps.push(RecStep::Val(paired.rhs));
                                        steps.push(RecStep::Val(paired.lhs));
                                    }
                                } else if let Some((bool_v, negate)) =
                                    self.match_u1_bool_zero_cmp(*cop, *ty, *lhs, *rhs)
                                {
                                    if negate {
                                        steps.push(RecStep::BuildUnary(
                                            erek_ir::op::UnOp::LogicalNot,
                                        ));
                                    }
                                    steps.push(RecStep::Val(bool_v));
                                } else {
                                    let unsigned_bw = match (cop, ty) {
                                        (
                                            erek_ir::StaticCmpOp::Lt
                                            | erek_ir::StaticCmpOp::Le
                                            | erek_ir::StaticCmpOp::Gt
                                            | erek_ir::StaticCmpOp::Ge,
                                            erek_ir::StaticCmpTy::U32,
                                        ) => Some(32u8),
                                        (
                                            erek_ir::StaticCmpOp::Lt
                                            | erek_ir::StaticCmpOp::Le
                                            | erek_ir::StaticCmpOp::Gt
                                            | erek_ir::StaticCmpOp::Ge,
                                            erek_ir::StaticCmpTy::U64,
                                        ) => Some(64u8),
                                        _ => None,
                                    };
                                    let mapped_cmp = match (*cop, *ty) {
                                        (erek_ir::StaticCmpOp::Eq, erek_ir::StaticCmpTy::Ref) => {
                                            CmpOp::StrictEq
                                        }
                                        (erek_ir::StaticCmpOp::Ne, erek_ir::StaticCmpTy::Ref) => {
                                            CmpOp::StrictNotEq
                                        }
                                        _ => map_static_cmp_op(*cop),
                                    };
                                    steps.push(RecStep::BuildCompare(mapped_cmp));
                                    if let Some(bw) = unsigned_bw {
                                        self.push_unsigned_cmp_val_steps(
                                            *rhs, *lhs, bw, &mut steps,
                                        );
                                        self.push_unsigned_cmp_val_steps(
                                            *lhs, *rhs, bw, &mut steps,
                                        );
                                    } else {
                                        let (eff_l, eff_r) = if matches!(
                                            cop,
                                            erek_ir::StaticCmpOp::Eq | erek_ir::StaticCmpOp::Ne
                                        ) {
                                            self.peel_nullable_checkcast_for_undef_pair(*lhs, *rhs)
                                        } else {
                                            (*lhs, *rhs)
                                        };
                                        steps.push(RecStep::Val(eff_r));
                                        steps.push(RecStep::Val(eff_l));
                                    }
                                }
                            }
                            Op::StaticCast { from, to, src } => {
                                if from == to {
                                    steps.push(RecStep::Val(*src));
                                } else {
                                    steps.push(RecStep::BuildStaticCast {
                                        from: *from,
                                        to: *to,
                                    });
                                    steps.push(RecStep::Val(*src));
                                }
                            }
                            Op::CheckCast {
                                val,
                                target,
                                non_null,
                            } => {
                                self.push_check_cast_steps(
                                    iid, *val, *target, *non_null, &mut steps,
                                );
                            }
                            Op::StaticInstanceOf { val, target } => {
                                let raw_ty = self.static_class_ty(*target);
                                let ty_s = crate::static_folds::format_static_instanceof_target_ty(
                                    &raw_ty,
                                );
                                steps.push(RecStep::BuildStaticInstanceOf(ty_s));
                                steps.push(RecStep::Val(*val));
                            }
                            Op::LoadType { class } => {
                                let ty_s = self.static_class_ty(*class);
                                if matches!(
                                    ty_s.as_str(),
                                    "null" | "undefined" | "Any" | "void" | "never"
                                ) {
                                    vals.push(Expr::Lit(Lit::Undefined));
                                } else {
                                    vals.push(Expr::Ident(format!("Class.from<{ty_s}>()")));
                                }
                            }
                            Op::NewObject { class } => {
                                if let Some(plan) =
                                    self.static_lambdas().and_then(|r| r.plan_of(*class))
                                    && self
                                        .static_lambdas()
                                        .is_some_and(|r| r.suppressed_classes.contains(class))
                                    && plan.ctor_func.is_none()
                                    && plan.capture_arity == 0
                                {
                                    vals.push(Expr::Closure {
                                        body: plan.body_func,
                                        name: String::new(),
                                        kind: plan.arrow_kind,
                                        captures: Vec::new(),
                                    });
                                } else {
                                    let cname = self.static_class_ty(*class);
                                    vals.push(Expr::Call {
                                        callee: Box::new(Expr::Ident(cname)),
                                        this: None,
                                        args: Vec::new(),
                                        kind: CallKind::New,
                                    });
                                }
                            }
                            Op::NewArray { array_class, len } => {
                                let (elem_ty, extra_dims) = self.static_array_ty(*array_class);
                                steps.push(RecStep::BuildStaticNewArray {
                                    elem_ty,
                                    extra_dims,
                                });
                                steps.push(RecStep::Val(*len));
                            }
                            Op::ArrayLen { arr } => {
                                steps.push(RecStep::BuildPropName {
                                    name: "length".to_string(),
                                    dot_legal: true,
                                });
                                steps.push(RecStep::Val(*arr));
                            }
                            Op::LoadField { obj, class, field } => {
                                let raw = crate::static_folds::static_field_raw_name(
                                    self.module,
                                    *class,
                                    *field,
                                );
                                if let Some(tuple_idx) = self.static_tuple_field_index(*class, &raw)
                                {
                                    steps.push(RecStep::BuildPropIndex);
                                    steps.push(RecStep::PushExpr(Expr::Lit(Lit::Int64(
                                        tuple_idx as i64,
                                    ))));
                                    steps.push(RecStep::Val(*obj));
                                } else {
                                    let fname = self.static_field_ident(*class, *field);
                                    steps.push(RecStep::BuildPropName {
                                        dot_legal: is_legal_ident(&fname),
                                        name: fname,
                                    });
                                    steps.push(RecStep::Val(*obj));
                                }
                            }
                            Op::LoadStaticField { class, field } => {
                                let fname = self.static_field_ident(*class, *field);
                                if crate::static_folds::is_static_global_class(self.module, *class)
                                {
                                    vals.push(Expr::Ident(fname));
                                } else {
                                    let owner = self.static_member_owner_ident(*class);
                                    vals.push(Expr::PropName {
                                        object: Box::new(Expr::Ident(owner)),
                                        dot_legal: is_legal_ident(&fname),
                                        name: fname,
                                    });
                                }
                            }
                            Op::LoadElem { arr, idx, .. } => {
                                steps.push(RecStep::BuildPropIndex);
                                steps.push(RecStep::Val(*idx));
                                steps.push(RecStep::Val(*arr));
                            }
                            Op::CallStatic { callee, args } => {
                                self.push_call_static_steps(*callee, args, &mut steps, &mut vals);
                            }
                            Op::CallVirt {
                                callee,
                                receiver,
                                args,
                            } => {
                                self.push_call_virt_steps(*callee, *receiver, args, &mut steps);
                            }
                            Op::EtsLoadByName { obj, field } => {
                                let sym_s = sym_str(self.module, *field);
                                let peeled = sym_s.strip_prefix("%%property-").unwrap_or(&sym_s);
                                let sym_raw = crate::names::resolve_prop_str(
                                    self.overlay,
                                    self.class_id,
                                    peeled,
                                );
                                let fname =
                                    crate::static_folds::sanitize_static_field_name(&sym_raw);
                                steps.push(RecStep::BuildPropName {
                                    dot_legal: is_legal_ident(&fname),
                                    name: fname,
                                });
                                steps.push(RecStep::Val(*obj));
                            }
                            Op::EtsCallByName {
                                receiver,
                                method,
                                args,
                            } => {
                                let raw_mname = sym_str(self.module, *method);
                                let (role, emitted_mname) = if raw_mname == "$_get" {
                                    (
                                        Some(crate::static_folds::StaticMethodRole::Operator {
                                            raw_name: raw_mname.clone(),
                                        }),
                                        raw_mname,
                                    )
                                } else if let Some(raw_prop) =
                                    raw_mname.strip_prefix("%%get-").filter(|p| !p.is_empty())
                                {
                                    let resolved = crate::names::resolve_prop_str(
                                        self.overlay,
                                        self.class_id,
                                        raw_prop,
                                    );
                                    (
                                        Some(crate::static_folds::StaticMethodRole::Getter {
                                            raw_prop: raw_prop.to_string(),
                                        }),
                                        crate::static_folds::sanitize_static_field_name(&resolved),
                                    )
                                } else {
                                    let resolved = crate::names::resolve_prop_sym(
                                        self.module,
                                        self.overlay,
                                        self.class_id,
                                        *method,
                                    );
                                    let clean = if self.overlay.is_some() && resolved != raw_mname {
                                        crate::static_folds::sanitize_overlay_regular_static_callable(
                                            &resolved,
                                        )
                                    } else {
                                        sanitize(&resolved)
                                    };
                                    (
                                        Some(crate::static_folds::StaticMethodRole::Regular {
                                            raw_name: raw_mname.clone(),
                                            raw_base: raw_mname,
                                            has_async_prefix: false,
                                        }),
                                        clean,
                                    )
                                };
                                self.push_member_or_invoke_call_steps(
                                    None,
                                    "",
                                    role.as_ref(),
                                    &emitted_mname,
                                    false,
                                    *receiver,
                                    args,
                                    &mut steps,
                                );
                            }
                            Op::EtsEquals { strict, lhs, rhs } => {
                                let cmp = if *strict { CmpOp::StrictEq } else { CmpOp::Eq };
                                let (eff_l, eff_r) =
                                    self.peel_nullable_checkcast_for_undef_pair(*lhs, *rhs);
                                steps.push(RecStep::BuildCompare(cmp));
                                steps.push(RecStep::Val(eff_r));
                                steps.push(RecStep::Val(eff_l));
                            }
                            Op::EtsTypeOf { val } => {
                                steps.push(RecStep::BuildUnary(erek_ir::op::UnOp::TypeOf));
                                steps.push(RecStep::Val(*val));
                            }
                            Op::EtsIsTrue { val } => {
                                steps.push(RecStep::BuildEtsIsTrue);
                                steps.push(RecStep::Val(*val));
                            }
                            Op::EtsNullValue => {
                                vals.push(Expr::Lit(Lit::Null));
                            }
                            Op::EtsIsNullValue { val } => {
                                steps.push(RecStep::BuildEtsIsNullValue);
                                steps.push(RecStep::Val(*val));
                            }
                            Op::EtsNullCheck { val } if self.is_static_dialect => {
                                steps.push(RecStep::BuildNonNull);
                                steps.push(RecStep::Val(*val));
                            }
                            Op::EtsAsyncOp { kind, arg } => match arg {
                                Some(v) => {
                                    let is_null_sentinel =
                                        crate::static_folds::is_pooled_undefined_sentinel_value(
                                            self.module,
                                            self.chase_mov_memo(*v),
                                        );
                                    steps.push(RecStep::BuildEtsAsync {
                                        kind: *kind,
                                        is_null_sentinel,
                                    });
                                    steps.push(RecStep::Val(*v));
                                }
                                None => {
                                    vals.push(Expr::EtsAsync {
                                        kind: *kind,
                                        arg: Box::new(Expr::Lit(Lit::Undefined)),
                                        is_null_sentinel: true,
                                    });
                                }
                            },
                            other => {
                                let op_s = op_name(other);
                                let note_s = fallback_note(other);
                                let ops = other.operands();
                                steps.push(RecStep::BuildFallback {
                                    op: op_s,
                                    note: note_s,
                                    count: ops.len(),
                                });
                                for v in ops.iter().rev() {
                                    steps.push(RecStep::Val(*v));
                                }
                            }
                        }
                    }
                    RecStep::BuildBinary(op) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Binary(op));
                        let right = Box::new(pop_one!());
                        let left = Box::new(pop_one!());
                        vals.push(Expr::Binary { op, left, right });
                    }
                    RecStep::BuildUnary(op) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Unary(op));
                        let operand = Box::new(pop_one!());
                        vals.push(Expr::Unary { op, operand });
                    }
                    RecStep::BuildCompare(op) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Compare(op));
                        let right = Box::new(pop_one!());
                        let left = Box::new(pop_one!());
                        vals.push(Expr::Compare { op, left, right });
                    }
                    RecStep::BuildPropName { name, dot_legal } => {
                        if capture_prov {
                            prov_shape = StepProvShape::Wrap(
                                crate::anchor::ExprProvKind::PropName(name.clone()),
                            );
                        }
                        let object = Box::new(pop_one!());
                        vals.push(Expr::PropName {
                            object,
                            name,
                            dot_legal,
                        });
                    }
                    RecStep::BuildPropDynConstKey(key) => {
                        let key_prov = if let Some(prov) = self.provenance.as_mut() {
                            let folded = active_iids
                                .last()
                                .copied()
                                .map(crate::anchor::TrackedOrigin::as_folded);
                            prov.prov_arena.push_leaf_expr(&key, folded)
                        } else {
                            crate::anchor::ProvNodeId::EMPTY
                        };
                        prov_shape = StepProvShape::PropDynConstKey(key_prov);
                        let object = Box::new(pop_one!());
                        vals.push(Expr::PropDyn { object, key });
                    }
                    RecStep::BuildPropIndex => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::PropIndex);
                        let index = Box::new(pop_one!());
                        let object = Box::new(pop_one!());
                        vals.push(Expr::PropIndex { object, index });
                    }
                    RecStep::BuildPropDyn => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::PropDyn);
                        let key = Box::new(pop_one!());
                        let object = Box::new(pop_one!());
                        vals.push(Expr::PropDyn { object, key });
                    }
                    RecStep::BuildDeletePropDyn => {
                        prov_shape = StepProvShape::Wrap2(
                            crate::anchor::ExprProvKind::Delete,
                            crate::anchor::ExprProvKind::PropDyn,
                        );
                        let key = Box::new(pop_one!());
                        let object = Box::new(pop_one!());
                        vals.push(Expr::Delete {
                            target: Box::new(Expr::PropDyn { object, key }),
                        });
                    }
                    RecStep::BuildTestPropNamed(left) => {
                        let left_prov = if let Some(prov) = self.provenance.as_mut() {
                            let folded = active_iids
                                .last()
                                .copied()
                                .map(crate::anchor::TrackedOrigin::as_folded);
                            prov.prov_arena.push_leaf_expr(&left, folded)
                        } else {
                            crate::anchor::ProvNodeId::EMPTY
                        };
                        prov_shape = StepProvShape::TestPropNamed(left_prov);
                        let right = Box::new(pop_one!());
                        vals.push(Expr::Compare {
                            op: CmpOp::In,
                            left,
                            right,
                        });
                    }
                    RecStep::BuildIterResultObj => {
                        prov_shape = StepProvShape::ConcatChildren;
                        let done = Box::new(pop_one!());
                        let value = Box::new(pop_one!());
                        vals.push(Expr::IterResultObj { value, done });
                    }
                    RecStep::BuildIter { op, status } => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Iter(op));
                        let obj = Box::new(pop_one!());
                        vals.push(Expr::Iter { op, obj, status });
                    }
                    RecStep::BuildDynamicImport => {
                        prov_shape =
                            StepProvShape::Wrap(crate::anchor::ExprProvKind::DynamicImport);
                        let specifier = Box::new(pop_one!());
                        vals.push(Expr::DynamicImport { specifier });
                    }
                    RecStep::BuildRequireModule => {
                        prov_shape = StepProvShape::CallIdentCallee("require");
                        let specifier = pop_one!();
                        vals.push(Expr::Call {
                            callee: Box::new(Expr::Ident("require".to_string())),
                            this: None,
                            args: vec![specifier],
                            kind: CallKind::Dynamic,
                        });
                    }
                    RecStep::BuildCall {
                        has_this,
                        arg_count,
                        kind,
                        super_callee,
                    } => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Call);
                        let start = vals.len().saturating_sub(arg_count);
                        let args = split_vals!(start);
                        let this = has_this.then(|| Box::new(pop_one!()));
                        let callee = if super_callee {
                            Box::new(Expr::SuperMarker)
                        } else {
                            Box::new(pop_one!())
                        };
                        vals.push(Expr::Call {
                            callee,
                            this,
                            args,
                            kind,
                        });
                    }
                    RecStep::BuildSplitRecordStub(count) => {
                        prov_shape = StepProvShape::DropChildrenEmpty;
                        let start = vals.len().saturating_sub(count);
                        vals.truncate(start);
                        if vals.len() < min_vals_len {
                            min_vals_len = vals.len();
                        }
                        vals.push(Expr::Lit(Lit::Undefined));
                    }
                    RecStep::BuildClosure {
                        body,
                        name,
                        kind,
                        cap_names,
                    } => {
                        prov_shape = StepProvShape::DropChildrenEmpty;
                        let start = vals.len().saturating_sub(cap_names.len());
                        let drained = split_vals!(start);
                        let mut drain = drained.into_iter();
                        let mut captures = Vec::with_capacity(cap_names.len());
                        for cname in cap_names {
                            captures.push((cname, drain.next().unwrap_or(Expr::SuperMarker)));
                        }
                        vals.push(Expr::Closure {
                            body,
                            name,
                            kind,
                            captures,
                        });
                    }
                    RecStep::BuildClassWithHeritage {
                        ctor,
                        name,
                        member_buffer,
                        members,
                        sendable,
                    } => {
                        prov_shape = StepProvShape::ConcatChildren;
                        let heritage = Some(Box::new(pop_one!()));
                        vals.push(Expr::Class {
                            ctor,
                            name,
                            heritage,
                            member_buffer,
                            members,
                            sendable,
                        });
                    }
                    RecStep::BuildPrivate { name, test } => {
                        if capture_prov {
                            prov_shape = StepProvShape::Wrap(if test {
                                crate::anchor::ExprProvKind::PrivateTest(name.clone())
                            } else {
                                crate::anchor::ExprProvKind::PrivateLoad(name.clone())
                            });
                        }
                        let object = Box::new(pop_one!());
                        vals.push(if test {
                            Expr::PrivateTest { object, name }
                        } else {
                            Expr::PrivateLoad { object, name }
                        });
                    }
                    RecStep::BuildCreateGenerator => {
                        prov_shape =
                            StepProvShape::Wrap(crate::anchor::ExprProvKind::CreateGenerator);
                        let func = Box::new(pop_one!());
                        vals.push(Expr::CreateGenerator { func });
                    }
                    RecStep::BuildYield => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Yield);
                        let value = Box::new(pop_one!());
                        vals.push(Expr::Yield { value });
                    }
                    RecStep::BuildGenDriver(resume) => {
                        prov_shape =
                            StepProvShape::Wrap(crate::anchor::ExprProvKind::GeneratorDriver);
                        let genobj = Box::new(pop_one!());
                        vals.push(Expr::GeneratorDriver { resume, genobj });
                    }
                    RecStep::BuildAwait(uncaught) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Await);
                        let value = Box::new(pop_one!());
                        vals.push(Expr::Await { value, uncaught });
                    }
                    RecStep::BuildAsyncDriver(resolve) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::AsyncDriver);
                        let value = Box::new(pop_one!());
                        vals.push(Expr::AsyncDriver { resolve, value });
                    }
                    RecStep::BuildAsyncGenResolve => {
                        prov_shape = StepProvShape::AsyncGenResolve;
                        let done = Box::new(pop_one!());
                        let value = Box::new(pop_one!());
                        let genobj = Box::new(pop_one!());
                        vals.push(Expr::AsyncGeneratorResolve {
                            genobj,
                            value,
                            done,
                        });
                    }
                    RecStep::BuildSuperDyn => {
                        prov_shape =
                            StepProvShape::Wrap(crate::anchor::ExprProvKind::SuperProp(None));
                        let key = Some(Box::new(pop_one!()));
                        vals.push(Expr::SuperProp { name: None, key });
                    }
                    RecStep::BuildArraySpread => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::ArraySpread);
                        let src = Box::new(pop_one!());
                        let index = Box::new(pop_one!());
                        let dst = Box::new(pop_one!());
                        vals.push(Expr::ArraySpread { dst, index, src });
                    }
                    RecStep::BuildRestObject(count) => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::RestObject);
                        let start = vals.len().saturating_sub(count);
                        let excluded = split_vals!(start);
                        let obj = Box::new(pop_one!());
                        vals.push(Expr::RestObject { obj, excluded });
                    }
                    RecStep::BuildStaticThreeWayCmp(bop) => {
                        let right = pop_one!();
                        let left = pop_one!();
                        if let Some(prov) = self.provenance.as_mut() {
                            let folded = active_iids
                                .last()
                                .copied()
                                .map(crate::anchor::TrackedOrigin::as_folded);
                            let dup_l = prov.prov_arena.push_leaf_expr_all_folded(&left, folded);
                            let dup_r = prov.prov_arena.push_leaf_expr_all_folded(&right, folded);
                            let tpl = build_static_three_way_cmp_expr(
                                bop,
                                template_placeholder_expr(0),
                                template_placeholder_expr(1),
                            );
                            prov_shape =
                                StepProvShape::ShallowTemplate(Box::new((tpl, vec![dup_l, dup_r])));
                        }
                        vals.push(build_static_three_way_cmp_expr(bop, left, right));
                    }
                    RecStep::PushExpr(e) => {
                        vals.push(e);
                    }
                    RecStep::WrapTopAsSpread => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::ArraySpread);
                        let e = pop_one!();
                        vals.push(static_spread_arg(e));
                    }
                    RecStep::CoerceTopToBool => {
                        let e = pop_one!();
                        let (coerced, shape) = coerce_expr_to_static_bool_with_prov(e);
                        prov_shape = shape;
                        vals.push(coerced);
                    }
                    RecStep::BuildStaticCast { from, to } => {
                        let src_expr = pop_one!();
                        let widen_i32_lit = is_i32_range_int_lit_for_u64_cast(&src_expr);
                        if let Some(prov) = self.provenance.as_mut() {
                            let dup = if is_multi_ref_static_cast(from, to) {
                                let folded = active_iids
                                    .last()
                                    .copied()
                                    .map(crate::anchor::TrackedOrigin::as_folded);
                                prov.prov_arena.push_leaf_expr_all_folded(&src_expr, folded)
                            } else {
                                crate::anchor::ProvNodeId::EMPTY
                            };
                            let tpl = build_static_cast_expr_ex(
                                from,
                                to,
                                template_placeholder_expr(0),
                                widen_i32_lit,
                            );
                            prov_shape = StepProvShape::ShallowTemplate(Box::new((tpl, vec![dup])));
                        }
                        vals.push(build_static_cast_expr_ex(from, to, src_expr, widen_i32_lit));
                    }
                    RecStep::BuildUnsignedCmpOperand {
                        bit_width,
                        src_is_64,
                    } => {
                        let src_expr = pop_one!();
                        if capture_prov {
                            let tpl = build_unsigned_cmp_operand_expr(
                                bit_width,
                                src_is_64,
                                template_placeholder_expr(0),
                            );
                            prov_shape = StepProvShape::ShallowTemplate(Box::new((
                                tpl,
                                vec![crate::anchor::ProvNodeId::EMPTY],
                            )));
                        }
                        vals.push(build_unsigned_cmp_operand_expr(
                            bit_width, src_is_64, src_expr,
                        ));
                    }
                    RecStep::BuildTypeAs {
                        ty,
                        collapse_same_ty,
                    } => {
                        let inner = pop_one!();
                        if collapse_same_ty
                            && matches!(&inner, Expr::TypeAs { ty: inner_ty, .. } if inner_ty == &ty)
                        {
                            prov_shape = StepProvShape::ConcatChildren;
                            vals.push(inner);
                        } else {
                            prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::TypeAs);
                            vals.push(Expr::TypeAs {
                                expr: Box::new(inner),
                                ty,
                            });
                        }
                    }
                    RecStep::BuildNonNull => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::NonNull);
                        let expr = Box::new(pop_one!());
                        vals.push(Expr::NonNull { expr });
                    }
                    RecStep::BuildStaticInstanceOf(ty) => {
                        if capture_prov {
                            prov_shape =
                                StepProvShape::CompareTrailingIdent(CmpOp::InstanceOf, ty.clone());
                        }
                        let left = Box::new(pop_one!());
                        vals.push(Expr::Compare {
                            op: CmpOp::InstanceOf,
                            left,
                            right: Box::new(Expr::Ident(ty)),
                        });
                    }
                    RecStep::BuildStaticNewArray {
                        elem_ty,
                        extra_dims,
                    } => {
                        prov_shape =
                            StepProvShape::Wrap(crate::anchor::ExprProvKind::StaticNewArray);
                        let len = Box::new(pop_one!());
                        vals.push(Expr::StaticNewArray {
                            elem_ty,
                            extra_dims,
                            len,
                        });
                    }
                    RecStep::BuildStaticMemberCall {
                        name,
                        dot_legal,
                        arg_count,
                    } => {
                        if capture_prov {
                            prov_shape = StepProvShape::Wrap2(
                                crate::anchor::ExprProvKind::Call,
                                crate::anchor::ExprProvKind::PropName(name.clone()),
                            );
                        }
                        let start = vals.len().saturating_sub(arg_count);
                        let args = split_vals!(start);
                        let receiver = Box::new(pop_one!());
                        vals.push(Expr::Call {
                            callee: Box::new(Expr::PropName {
                                object: receiver,
                                name,
                                dot_legal,
                            }),
                            this: None,
                            args,
                            kind: CallKind::Direct,
                        });
                    }
                    RecStep::BuildStaticNamedCall { callee, arg_count } => {
                        let callee_prov = if let Some(prov) = self.provenance.as_mut() {
                            let folded = active_iids
                                .last()
                                .copied()
                                .map(crate::anchor::TrackedOrigin::as_folded);
                            prov.prov_arena.push_leaf_expr(&callee, folded)
                        } else {
                            crate::anchor::ProvNodeId::EMPTY
                        };
                        prov_shape = StepProvShape::StaticNamedCall(callee_prov);
                        let start = vals.len().saturating_sub(arg_count);
                        let args = split_vals!(start);
                        vals.push(Expr::Call {
                            callee,
                            this: None,
                            args,
                            kind: CallKind::Direct,
                        });
                    }
                    RecStep::BuildStaticInvokeReceiverCall { arg_count } => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Call);
                        let start = vals.len().saturating_sub(arg_count);
                        let args = split_vals!(start);
                        let receiver = Box::new(pop_one!());
                        vals.push(Expr::Call {
                            callee: receiver,
                            this: None,
                            args,
                            kind: CallKind::Direct,
                        });
                    }
                    RecStep::BuildEtsIsTrue => {
                        prov_shape = StepProvShape::CallIdentCallee("Boolean");
                        let v = pop_one!();
                        vals.push(Expr::Call {
                            callee: Box::new(Expr::Ident("Boolean".to_string())),
                            this: None,
                            args: vec![v],
                            kind: CallKind::Direct,
                        });
                    }
                    RecStep::BuildEtsIsNullValue => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Compare(
                            CmpOp::StrictEq,
                        ));
                        let left = Box::new(pop_one!());
                        vals.push(Expr::Compare {
                            op: CmpOp::StrictEq,
                            left,
                            right: Box::new(Expr::Lit(Lit::Null)),
                        });
                    }
                    RecStep::BuildEtsAsync {
                        kind,
                        is_null_sentinel,
                    } => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::EtsAsync);
                        let arg = Box::new(pop_one!());
                        vals.push(Expr::EtsAsync {
                            kind,
                            arg,
                            is_null_sentinel,
                        });
                    }
                    RecStep::BuildFallback { op, note, count } => {
                        prov_shape = StepProvShape::Wrap(crate::anchor::ExprProvKind::Fallback(op));
                        let start = vals.len().saturating_sub(count);
                        let operands = split_vals!(start);
                        vals.push(Expr::Fallback { op, note, operands });
                    }
                }
            } // end 'step

            if let Some(prov) = self.provenance.as_mut() {
                let min_idx = min_vals_len.min(prov_stack.len());
                let popped_children = prov_stack.split_off(min_idx);
                let step_origin = if is_val_step {
                    None
                } else {
                    active_iids.last().copied()
                };
                let mut idx = min_idx;
                if idx < vals.len() {
                    let nid = combine_step_prov_node(
                        &mut prov.prov_arena,
                        &vals[idx],
                        step_origin,
                        prov_shape,
                        &popped_children,
                    );
                    prov_stack.push(nid);
                    idx += 1;
                }
                while idx < vals.len() {
                    let nid = prov.prov_arena.push_leaf_expr(&vals[idx], step_origin);
                    prov_stack.push(nid);
                    idx += 1;
                }
            }
        }

        if let Some(prov) = self.provenance.as_mut()
            && let Some(blk) = self.active_prov_block
            && let Some(root_nid) = prov_stack.pop()
        {
            let bp = prov.per_block.entry(blk).or_default();
            prov.prov_arena.flatten_into(root_nid, bp);
            prov.prov_arena.reset();
        }

        vals.pop().unwrap_or(Expr::SuperMarker)
    }

    /// Mint (once) the temporary name of an SSA value:
    /// `DebugData.local_names` scope hit → defining-op `Sym` hint →
    /// module/namespace slot fallback → `v{n}`.
    fn mint_temp(&mut self, v: ValueId) -> String {
        if let Some(n) = self.temp_names.get(&v) {
            return n.clone();
        }
        let mut raw: Option<String> = None;
        if let Some(Value {
            def: ValueDef::Inst(iid),
            ..
        }) = self.module.value(v)
        {
            if let Some(d) = self.module.func(self.func).and_then(|f| f.debug.as_ref()) {
                raw = local_name_in(self.module, d, *iid);
            }
            if raw.is_none()
                && let Some(inst) = self.module.inst(*iid)
            {
                raw = match &inst.op {
                    Op::LoadModuleVar { index, kind } => {
                        Some(self.load_module_var_name(*index, *kind))
                    }
                    Op::GetModuleNamespace { index } => Some(self.module_namespace_name(*index)),
                    Op::GetLexVar { .. } => self.scopes.name_of(*iid).map(str::to_string),
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        match crate::names::op_name_hint_with_overlay(
                            self.module,
                            &inst.op,
                            self.class_id,
                            self.overlay,
                        ) {
                            Some(unmangled)
                                if self.legal.is_taken(&sanitize(&unmangled))
                                    && crate::names::overlay_func_leaf_name(
                                        self.overlay,
                                        cls.ctor,
                                    )
                                    .is_none()
                                    && self.module.func(cls.ctor).is_some_and(|fd| {
                                        sym_str(self.module, fd.name).starts_with("#~@")
                                    }) =>
                            {
                                self.module
                                    .func(cls.ctor)
                                    .map(|fd| sym_str(self.module, fd.name))
                            }
                            other => other,
                        }
                    }
                    other => crate::names::op_name_hint_with_overlay(
                        self.module,
                        other,
                        self.class_id,
                        self.overlay,
                    ),
                };
            }
        }
        let fallback = format!("v{}", v.index());
        let name = self.legal.mint(raw.as_deref().unwrap_or(&fallback));
        self.temp_names.insert(v, name.clone());
        name
    }

    /// Parse a `createobjectwithbuffer` flat shape buffer: plain
    /// `[key, value]` pairs, plus `[name, MethodRef]` or
    /// `[name, MethodRef, MethodAffiliate]` method entries (affiliate
    /// dropped — runtime `.length` metadata). Pure key/value buffers stay
    /// [`Expr::ObjectLit`]; method-bearing buffers become
    /// [`Expr::ObjectBuild`] directly. `None` when the shape is
    /// unrecognizable (the caller falls back loudly).
    fn parse_shape_buffer(&mut self, items: &[Lit], raw_cids: Option<&[ConstId]>) -> Option<Expr> {
        let is_raw_affiliate = |idx: usize| -> bool {
            raw_cids
                .and_then(|cids| cids.get(idx))
                .and_then(|&cid| self.module.consts.get(cid))
                .is_some_and(|c| matches!(c, erek_ir::ConstView::MethodAffiliate(_)))
        };
        let mut plain: Vec<(Lit, Lit)> = Vec::new();
        let mut build: Vec<ObjEntry> = Vec::new();
        let mut has_methods = false;
        let mut i = 0;
        while i < items.len() {
            let key = match &items[i] {
                Lit::String(s) => crate::names::resolve_prop_str(self.overlay, self.class_id, s),
                Lit::Number(_) | Lit::Int64(_) | Lit::UInt64(_) if !is_raw_affiliate(i) => {
                    // Numeric key of a plain pair.
                    if i + 1 < items.len() && !matches!(items[i + 1], Lit::MethodRef(_)) {
                        plain.push((items[i].clone(), items[i + 1].clone()));
                        build.push(ObjEntry::KeyValue(
                            items[i].clone(),
                            Expr::Lit(items[i + 1].clone()),
                        ));
                        i += 2;
                        continue;
                    }
                    return None;
                }
                _ => return None,
            };
            match items.get(i + 1) {
                Some(Lit::MethodRef(fid)) => {
                    has_methods = true;
                    let name = crate::names::overlay_func_leaf_name(self.overlay, *fid)
                        .or_else(|| {
                            self.module.func(*fid).map(|f| {
                                let raw = sym_str(self.module, f.name);
                                crate::legalize::unmangle_es2abc_name(&raw)
                                    .map(str::to_string)
                                    .unwrap_or(raw)
                            })
                        })
                        .unwrap_or_else(|| format!("m${}", fid.index()));
                    // Bug A: body evidence over the metadata gap.
                    let kind = effective_kind(self.module, *fid);
                    build.push(ObjEntry::Method(
                        key,
                        Expr::Closure {
                            body: *fid,
                            name,
                            kind,
                            captures: Vec::new(),
                        },
                    ));
                    // Skip the trailing `ConstView::MethodAffiliate` payload if and only if
                    // `raw_cids[i + 2]` is explicitly tagged `MethodAffiliate`.
                    i += if is_raw_affiliate(i + 2) { 3 } else { 2 };
                }
                Some(v) => {
                    let key_lit = Lit::String(key);
                    plain.push((key_lit.clone(), v.clone()));
                    build.push(ObjEntry::KeyValue(key_lit, Expr::Lit(v.clone())));
                    i += 2;
                }
                None => return None,
            }
        }
        if has_methods {
            Some(Expr::ObjectBuild { entries: build })
        } else {
            Some(Expr::ObjectLit { entries: plain })
        }
    }

    /// Push iteration-plumbing steps onto `steps` (hard-7 members flagged Fallback).
    fn push_iter_step(&self, op: IterOp, obj: ValueId, steps: &mut Vec<RecStep>) {
        let status = match op {
            IterOp::Return | IterOp::Throw => NodeStatus::Fallback,
            _ => NodeStatus::Plumbing,
        };
        steps.push(RecStep::BuildIter { op, status });
        steps.push(RecStep::Val(obj));
    }

    /// Whether `body` is a foreign [`erek_ir::ClassRole::ModuleRecord`] entry
    /// function promoted to its own file in `--split-modules` mode.
    fn is_foreign_split_record_entry(&self, body: FuncId) -> bool {
        let Some(idx) = self.index else {
            return false;
        };
        let is_split = self
            .split_mode_override
            .unwrap_or(!idx.is_single_file_build);
        if !is_split || idx.per_class_env.is_none() {
            return false;
        }
        let Some(my_cid) = self.module.func(self.func).map(|fd| fd.class_id) else {
            return false;
        };
        let Some(body_fd) = self.module.func(body) else {
            return false;
        };
        let body_cid = body_fd.class_id;
        if body_cid == my_cid || body_fd.is_external {
            return false;
        }
        if let Some(entries) = &idx.split_record_entries {
            return entries.contains(&body);
        }
        self.module
            .class(body_cid)
            .is_some_and(|c| c.role == erek_ir::ClassRole::ModuleRecord)
            && self
                .module
                .module_records
                .iter()
                .any(|r| r.owner_class == Some(body_cid) && r.entry_func == Some(body))
    }

    /// `AllocClosure`: pair with the `DefineFunc` def (through `Mov`s).
    fn push_closure_of_steps(&self, func: ValueId, steps: &mut Vec<RecStep>, vals: &mut Vec<Expr>) {
        let root = erek_ir::peel_movs(self.module, func);
        if let Some(value) = self.module.value(root)
            && let ValueDef::Inst(iid) = value.def
            && let Some(inst) = self.module.inst(iid)
            && let Op::DefineFunc { body, captures, .. } = &inst.op
        {
            self.push_closure_node_steps(*body, captures, steps, vals);
            return;
        }
        steps.push(RecStep::BuildFallback {
            op: "AllocClosure",
            note: "func operand is not a DefineFunc def-chain",
            count: 1,
        });
        steps.push(RecStep::Val(func));
    }

    /// Push deferred closure steps onto `steps` (or emit `undefined` when
    /// `body` is a foreign split `ModuleRecord` entry function).
    fn push_closure_node_steps(
        &self,
        body: FuncId,
        captures: &[Capture],
        steps: &mut Vec<RecStep>,
        vals: &mut Vec<Expr>,
    ) {
        if self.is_foreign_split_record_entry(body) {
            if captures.is_empty() {
                vals.push(Expr::Lit(Lit::Undefined));
            } else {
                steps.push(RecStep::BuildSplitRecordStub(captures.len()));
                for cap in captures.iter().rev() {
                    steps.push(RecStep::Val(cap.value));
                }
            }
            return;
        }
        let name = crate::names::overlay_func_leaf_name(self.overlay, body)
            .or_else(|| {
                self.module.func(body).map(|f| {
                    let raw = sym_str(self.module, f.name);
                    crate::legalize::unmangle_es2abc_name(&raw)
                        .map(str::to_string)
                        .unwrap_or(raw)
                })
            })
            .unwrap_or_else(|| format!("<fn#{}>", body.index()));
        let kind = effective_kind(self.module, body);
        let cap_names: Vec<String> = captures
            .iter()
            .map(|cap| sym_str(self.module, cap.name))
            .collect();
        steps.push(RecStep::BuildClosure {
            body,
            name,
            kind,
            cap_names,
        });
        for cap in captures.iter().rev() {
            steps.push(RecStep::Val(cap.value));
        }
    }

    /// Push deferred class steps onto `steps` (or directly onto `vals` when no heritage).
    #[allow(
        clippy::too_many_arguments,
        reason = "class recovery step helper threads ctor, heritage, member buffer, and workstacks"
    )]
    fn push_class_node_steps(
        &self,
        ctor: FuncId,
        heritage: Option<ValueId>,
        member_buffer: ConstId,
        member_attrs: Vec<erek_ir::op::MemberAttrs>,
        sendable: bool,
        steps: &mut Vec<RecStep>,
        vals: &mut Vec<Expr>,
    ) {
        let ctor_cid = self
            .module
            .func(ctor)
            .map_or(self.class_id, |fd| fd.class_id);
        let name = crate::names::overlay_func_leaf_name(self.overlay, ctor)
            .or_else(|| {
                self.module.func(ctor).map(|f| {
                    let raw = sym_str(self.module, f.name);
                    crate::legalize::unmangle_es2abc_name(&raw)
                        .map(str::to_string)
                        .unwrap_or(raw)
                })
            })
            .unwrap_or_else(|| format!("<fn#{}>", ctor.index()));

        let mut members = Vec::new();
        if let Some(items) = lit_of(self.module, member_buffer).and_then(Lit::into_array) {
            let mut pending: Option<String> = None;
            let mut member_idx = 0usize;
            for mut item in items {
                match &mut item {
                    Lit::String(s) => pending = Some(std::mem::take(s)),
                    Lit::MethodRef(f) => {
                        let raw_mname =
                            pending.take().unwrap_or_else(|| format!("m${}", f.index()));
                        let ov_mname = crate::names::overlay_func_leaf_name(self.overlay, *f)
                            .or_else(|| {
                                self.overlay
                                    .and_then(|ov| ov.property_name_in_class(ctor_cid, &raw_mname))
                                    .map(str::to_string)
                            });
                        let mname = match ov_mname {
                            Some(ov) if ov == "constructor" && raw_mname != "constructor" => {
                                "constructor_".to_string()
                            }
                            Some(ov) => ov,
                            None => raw_mname,
                        };
                        let attrs = member_attrs.get(member_idx).cloned();
                        member_idx += 1;
                        members.push(crate::expr::ClassMember {
                            name: mname,
                            func: *f,
                            attrs,
                        });
                    }
                    _ => {}
                }
            }
        }

        let suppress = heritage.is_some_and(|h| provably_hole(self.module, h));
        match heritage {
            Some(h) if !suppress => {
                steps.push(RecStep::BuildClassWithHeritage {
                    ctor,
                    name,
                    member_buffer,
                    members,
                    sendable,
                });
                steps.push(RecStep::Val(h));
            }
            _ => vals.push(Expr::Class {
                ctor,
                name,
                heritage: None,
                member_buffer,
                members,
                sendable,
            }),
        }
    }

    /// Resolve a `gettemplateobject` literal operand to its
    /// `(raw, cooked)` template-string lists (G4, resolved by d-P10).
    ///
    /// Vendor grounding:
    /// - es2panda `compiler/base/literals.cpp`
    ///   `Literals::GetTemplateObject` builds `rawArr` (each quasi's
    ///   `element->Raw()`) and `cookedArr` (`element->Cooked()`), then
    ///   `templateArg = [rawArr, cookedArr]` — raw at index 0, cooked at
    ///   index 1 — via `createemptyarray` + `callruntime.definefieldbyvalue`.
    /// - The runtime `ecmascript/template_string.cpp`
    ///   `TemplateString::GetTemplateObject` reads `templateLiteral[0]`
    ///   as the raw strings and `[1]` as the cooked strings.
    ///
    /// Two IR shapes carry the pair: a const-pool array constant, or
    /// the imperative `AllocArray` + integer-keyed own-store build
    /// sequence (the form es2abc actually emits).
    fn template_strings_of(&self, literal: ValueId) -> (Option<Vec<Lit>>, Option<Vec<Lit>>) {
        let v = self.mov_root(literal);
        // Const-pool form: the whole literal array is one constant.
        if let Some(cid) = const_id_of(self.module, v) {
            return match lit_of(self.module, cid).and_then(Lit::into_array) {
                Some(items) => {
                    // Vendor pair layout [raw, cooked]: both elements are
                    // themselves arrays. Anything else keeps the pre-d-P10
                    // interpretation (the flat list is the cooked list).
                    if items.len() == 2
                        && let (Lit::Array(raw), Lit::Array(cooked)) = (&items[0], &items[1])
                    {
                        return (Some(raw.clone()), Some(cooked.clone()));
                    }
                    (None, Some(items))
                }
                None => (None, None),
            };
        }
        // Imperative form: slots 0 (raw) and 1 (cooked) of the literal
        // array are own-stored element arrays. Lenient about the pair
        // array's other uses (it is read at the `gettemplateobject`
        // point regardless); strict about each element array.
        let mut slots: [Option<ValueId>; 2] = [None, None];
        for &user in self.chains.users_of(v) {
            let Some(inst) = self.module.inst(user) else {
                continue;
            };
            let (object, index, value) = match &inst.op {
                Op::StoreOwnPropDyn {
                    object, key, value, ..
                }
                | Op::StorePropDyn { object, key, value } => {
                    let Some(i) = self.const_index_of(*key) else {
                        continue;
                    };
                    (*object, i, *value)
                }
                Op::StoreOwnPropIdx {
                    object,
                    index,
                    value,
                    ..
                }
                | Op::StorePropIdx {
                    object,
                    index,
                    value,
                } => {
                    let Some(i) = self.const_index_of(*index) else {
                        continue;
                    };
                    (*object, i, *value)
                }
                _ => continue,
            };
            if self.mov_root(object) == v && (index as usize) < 2 {
                slots[index as usize] = Some(value);
            }
        }
        let raw = slots[0].and_then(|a| self.string_elems_of(a));
        let cooked = slots[1].and_then(|a| self.string_elems_of(a));
        (raw, cooked)
    }

    /// Resolve an array value to its element literals — a const-pool
    /// array, or an `AllocArray` whose every use is accounted for by the
    /// es2panda template build: integer-keyed own/prop stores into it,
    /// `Mov` passthroughs, or appearing as a stored VALUE (the literal
    /// pair array's slot store). Any other use → unresolved (honest
    /// bail, the cooked-only fallback emits).
    fn string_elems_of(&self, arr: ValueId) -> Option<Vec<Lit>> {
        let arr = self.mov_root(arr);
        if let Some(cid) = const_id_of(self.module, arr) {
            return lit_of(self.module, cid)?.into_array();
        }
        // The array must be a fresh allocation we can fully account for.
        let is_alloc = matches!(
            self.module.value(arr)?.def,
            ValueDef::Inst(iid)
                if matches!(
                    self.module.inst(iid).map(|i| &i.op),
                    Some(Op::AllocArray { .. })
                )
        );
        if !is_alloc {
            return None;
        }
        let mut elems: BTreeMap<u32, Lit> = BTreeMap::new();
        for &user in self.chains.users_of(arr) {
            let inst = self.module.inst(user)?;
            match &inst.op {
                Op::StoreOwnPropDyn {
                    object, key, value, ..
                }
                | Op::StorePropDyn { object, key, value } => {
                    if self.mov_root(*object) == arr {
                        let i = self.const_index_of(*key)?;
                        let lit = self.lit_value_of(*value)?;
                        elems.insert(i, lit);
                    }
                    // else: arr is the stored value (the pair-array slot
                    // store) — accounted for, nothing to record.
                }
                Op::StoreOwnPropIdx {
                    object,
                    index,
                    value,
                    ..
                }
                | Op::StorePropIdx {
                    object,
                    index,
                    value,
                } => {
                    if self.mov_root(*object) == arr {
                        let i = self.const_index_of(*index)?;
                        let lit = self.lit_value_of(*value)?;
                        elems.insert(i, lit);
                    }
                }
                Op::Mov { .. } => {}
                _ => return None,
            }
        }
        // Contiguity: elements are exactly indices 0..n.
        let n = elems.len() as u32;
        let mut out = Vec::with_capacity(elems.len());
        for i in 0..n {
            out.push(elems.get(&i)?.clone());
        }
        Some(out)
    }

    /// Resolve a value to a constant integer index (`ldai` →
    /// `Const::Number`), through `Mov`s.
    fn const_index_of(&self, v: ValueId) -> Option<u32> {
        let cid = const_id_of(self.module, self.chase_mov_memo(v))?;
        match self.lit_of_dialect(cid)? {
            Lit::Number(bits) => {
                let x = f64::from_bits(bits);
                if x.fract() == 0.0 && x >= 0.0 && x <= u32::MAX as f64 {
                    Some(x as u32)
                } else {
                    None
                }
            }
            Lit::Int64(x) => u32::try_from(x).ok(),
            Lit::UInt64(x) => u32::try_from(x).ok(),
            _ => None,
        }
    }

    /// Resolve a value to a constant literal, through `Mov`s.
    fn lit_value_of(&self, v: ValueId) -> Option<Lit> {
        let cid = const_id_of(self.module, self.chase_mov_memo(v))?;
        self.lit_of_dialect(cid)
    }

    // ── `Dialect::StaticArkTS` Stage-A Helpers (`#68`) ───────────────────────

    #[inline]
    pub(super) fn static_lambdas(&self) -> Option<&crate::static_folds::StaticLambdaRegistry> {
        self.index
            .map(|i| &i.static_lambdas)
            .or(self.owned_static_lambdas.as_ref())
    }

    #[inline]
    pub(super) fn active_static_names(&self) -> Option<&crate::static_folds::StaticNameTable> {
        self.static_names.or(self.owned_static_names.as_ref())
    }

    #[inline]
    pub(super) fn static_class_ty(&self, class: erek_ir::ClassId) -> String {
        match self.active_static_names() {
            Some(t) => t.format_class_ty(self.module, class),
            None => crate::static_folds::format_static_class_ty_for_reg(
                self.module,
                self.static_lambdas(),
                class,
            ),
        }
    }

    #[inline]
    pub(super) fn static_array_ty(&self, array_class: erek_ir::ClassId) -> (String, usize) {
        match self.active_static_names() {
            Some(t) => t.parse_array_ty(self.module, array_class),
            None => crate::static_folds::parse_static_array_ty_for_reg(
                self.module,
                self.static_lambdas(),
                array_class,
            ),
        }
    }

    pub(super) fn static_field_ident(
        &self,
        class: erek_ir::ClassId,
        field: erek_ir::FieldId,
    ) -> String {
        if let Some(ident) = self
            .active_static_names()
            .and_then(|t| t.field_ident(class, field))
        {
            return ident.to_string();
        }
        let raw = crate::static_folds::static_field_raw_name(self.module, class, field);
        let disp = if let Some(raw_prop) = raw.strip_prefix("%%property-").filter(|p| !p.is_empty())
        {
            let resolved = crate::names::resolve_prop_str(self.overlay, class, raw_prop);
            format!("%%property-{resolved}")
        } else {
            crate::names::resolve_prop_str(self.overlay, class, &raw)
        };
        crate::static_folds::sanitize_static_field_name(&disp)
    }

    pub(super) fn static_func_ident(&self, callee: FuncId) -> String {
        if let Some(ident) = self
            .active_static_names()
            .and_then(|t| t.func_ident(callee))
        {
            return ident.to_string();
        }
        let Some(cfd) = self.module.func(callee) else {
            return format!("fn_{}", callee.index());
        };
        let is_global = crate::static_folds::is_static_global_class(self.module, cfd.class_id);
        match crate::static_folds::StaticMethodRole::classify(self.module, cfd, is_global) {
            crate::static_folds::StaticMethodRole::StaticInit => "<cctor>".to_string(),
            crate::static_folds::StaticMethodRole::Constructor => "<ctor>".to_string(),
            crate::static_folds::StaticMethodRole::Getter { raw_prop }
            | crate::static_folds::StaticMethodRole::Setter { raw_prop } => {
                let resolved =
                    crate::names::resolve_prop_str(self.overlay, cfd.class_id, &raw_prop);
                crate::static_folds::sanitize_static_field_name(&resolved)
            }
            crate::static_folds::StaticMethodRole::Operator { raw_name } => raw_name,
            crate::static_folds::StaticMethodRole::Regular { raw_base, .. } => {
                if let Some(ov) = crate::names::overlay_func_leaf_name(self.overlay, callee)
                    .or_else(|| {
                        self.overlay
                            .and_then(|o| o.property_name_in_class(cfd.class_id, &raw_base))
                            .map(str::to_string)
                    })
                {
                    crate::static_folds::sanitize_overlay_regular_static_callable(&ov)
                } else {
                    sanitize(&raw_base)
                }
            }
        }
    }

    /// Precompute same-block `obj = NewObject { class }; ... CallStatic { callee: <ctor>, args: [obj, ...] }`
    /// pairs via [`crate::static_folds::precompute_func_static_new_ctor_pairs`],
    /// skipping 100%-suppressed constructor-less 0-capture lambda carriers so they
    /// fold directly at `NewObject`.
    pub(super) fn precompute_static_new_object_pairs(&mut self) {
        let Some(f) = self.module.func(self.func) else {
            return;
        };
        if self.module.func_dialect(f) != erek_ir::Dialect::StaticArkTS {
            return;
        }
        let pair_info = crate::static_folds::precompute_func_static_new_ctor_pairs(
            self.module,
            self.func,
            f,
            &self.mov_roots,
            |class_id| {
                self.static_lambdas().is_some_and(|r| {
                    r.suppressed_classes.contains(&class_id)
                        && r.plan_of(class_id)
                            .is_some_and(|p| p.ctor_func.is_none() && p.capture_arity == 0)
                })
            },
        );
        self.paired_pre_ctor_mov_aliases = pair_info.pre_ctor_mov_aliases;
        for p in pair_info.pairs {
            self.paired_new_objects.insert(p.new_iid, p.ctor_iid);
            self.paired_ctor_calls
                .insert(p.ctor_iid, (p.new_iid, p.obj_vid, p.class_id));
            if p.has_live_users_outside_ctor {
                self.paired_ctor_has_outside_users.insert(p.ctor_iid);
            }
        }
    }

    /// Whether `iid` is a 3-way `StaticBinary(Cmp|UCmp|FCmpg|FCmpl)` whose sole
    /// live user is a same-block `StaticCompare` comparing it against `0`.
    pub(super) fn is_paired_three_way_static_binary(&self, iid: InstId) -> bool {
        let Some(inst) = self.module.inst(iid) else {
            return false;
        };
        if !matches!(
            inst.op,
            Op::StaticBinary {
                op: erek_ir::StaticBinOp::Cmp
                    | erek_ir::StaticBinOp::UCmp
                    | erek_ir::StaticBinOp::FCmpg
                    | erek_ir::StaticBinOp::FCmpl,
                ..
            }
        ) {
            return false;
        }
        let Some(res) = inst.result else {
            return false;
        };
        if !self.chains.phi_users(res).is_empty() {
            return false;
        }
        let plain = self.live_plain_users_of(res);
        if plain.len() != 1 {
            return false;
        }
        let use_iid = plain[0];
        let Some(&(db, dpos)) = self.inst_pos.get(&iid) else {
            return false;
        };
        let Some(&(ub, upos)) = self.inst_pos.get(&use_iid) else {
            return false;
        };
        if db != ub || upos <= dpos || self.barrier_count(db, dpos, upos) != 0 {
            return false;
        }
        let Some(uinst) = self.module.inst(use_iid) else {
            return false;
        };
        match &uinst.op {
            Op::StaticCompare { lhs, rhs, .. } => {
                (*lhs == res && self.const_int64_of(*rhs) == Some(0))
                    || (*rhs == res && self.const_int64_of(*lhs) == Some(0))
            }
            _ => false,
        }
    }

    fn match_paired_three_way_cmp(
        &self,
        cop: erek_ir::StaticCmpOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<PairedThreeWayCmp> {
        let extract_three_way = |v: ValueId| -> Option<(
            erek_ir::StaticBinOp,
            erek_ir::StaticScalarTy,
            ValueId,
            ValueId,
        )> {
            if !self.inline.contains(&v) {
                return None;
            }
            let ValueDef::Inst(iid) = self.module.value(v)?.def else {
                return None;
            };
            match &self.module.inst(iid)?.op {
                Op::StaticBinary {
                    op:
                        bop @ (erek_ir::StaticBinOp::Cmp
                        | erek_ir::StaticBinOp::UCmp
                        | erek_ir::StaticBinOp::FCmpg
                        | erek_ir::StaticBinOp::FCmpl),
                    ty,
                    lhs: a,
                    rhs: b,
                } => Some((*bop, *ty, *a, *b)),
                _ => None,
            }
        };
        let (eff_cop, bop, bty, a, b) = if self.const_int64_of(rhs) == Some(0)
            && let Some((bop, bty, a, b)) = extract_three_way(lhs)
        {
            (cop, bop, bty, a, b)
        } else if self.const_int64_of(lhs) == Some(0)
            && let Some((bop, bty, a, b)) = extract_three_way(rhs)
        {
            (swap_static_cmp_op(cop), bop, bty, a, b)
        } else {
            return None;
        };

        use erek_ir::StaticCmpOp::*;
        let (cmp_op, negate_outer, unsigned_bit_width) = match bop {
            erek_ir::StaticBinOp::Cmp => (map_static_cmp_op(eff_cop), false, None),
            erek_ir::StaticBinOp::UCmp => {
                let bw = match eff_cop {
                    Eq | Ne => None,
                    Lt | Le | Gt | Ge => Some(bty.bit_width()),
                };
                (map_static_cmp_op(eff_cop), false, bw)
            }
            erek_ir::StaticBinOp::FCmpg => {
                // `fcmpg(a, b)` yields `+1` on `NaN`:
                // - `Eq`, `Lt`, `Le` are `false` on `NaN` -> direct `==`, `<`, `<=`.
                // - `Ne` is `true` on `NaN` -> `a != b` is `true` on `NaN`.
                // - `Gt` (`> 0`) is `true` on `a > b` OR `NaN` -> `!(a <= b)`.
                // - `Ge` (`>= 0`) is `true` on `a >= b` OR `NaN` -> `!(a < b)`.
                match eff_cop {
                    Eq => (CmpOp::Eq, false, None),
                    Ne => (CmpOp::NotEq, false, None),
                    Lt => (CmpOp::Less, false, None),
                    Le => (CmpOp::LessEq, false, None),
                    Gt => (CmpOp::LessEq, true, None),
                    Ge => (CmpOp::Less, true, None),
                }
            }
            erek_ir::StaticBinOp::FCmpl => {
                // `fcmpl(a, b)` yields `-1` on `NaN`:
                // - `Eq`, `Gt`, `Ge` are `false` on `NaN` -> direct `==`, `>`, `>=`.
                // - `Ne` is `true` on `NaN` -> `a != b` is `true` on `NaN`.
                // - `Lt` (`< 0`) is `true` on `a < b` OR `NaN` -> `!(a >= b)`.
                // - `Le` (`<= 0`) is `true` on `a <= b` OR `NaN` -> `!(a > b)`.
                match eff_cop {
                    Eq => (CmpOp::Eq, false, None),
                    Ne => (CmpOp::NotEq, false, None),
                    Gt => (CmpOp::Greater, false, None),
                    Ge => (CmpOp::GreaterEq, false, None),
                    Lt => (CmpOp::GreaterEq, true, None),
                    Le => (CmpOp::Greater, true, None),
                }
            }
            _ => return None,
        };
        Some(PairedThreeWayCmp {
            cmp_op,
            negate_outer,
            unsigned_bit_width,
            lhs: a,
            rhs: b,
        })
    }

    fn push_unsigned_cmp_val_steps(
        &self,
        v: ValueId,
        _other: ValueId,
        bit_width: u8,
        steps: &mut Vec<RecStep>,
    ) {
        let peeled_ty = self.module.value(self.chase_mov_memo(v)).map(|val| &val.ty);
        if bit_width <= 32 {
            let max_const: i64 = match bit_width {
                0..=8 => 255,
                9..=16 => 65_535,
                _ => i32::MAX as i64,
            };
            if self
                .const_int64_of(v)
                .is_some_and(|c| (0..=max_const).contains(&c))
                || matches!(peeled_ty, Some(erek_ir::Ty::Static(erek_ir::StaticTy::U1)))
                || (matches!(bit_width, 9..=32)
                    && matches!(peeled_ty, Some(erek_ir::Ty::Static(erek_ir::StaticTy::U16))))
            {
                steps.push(RecStep::Val(v));
                return;
            }
        }
        let src_is_64 = matches!(
            peeled_ty,
            Some(erek_ir::Ty::Static(
                erek_ir::StaticTy::I64 | erek_ir::StaticTy::U64
            ))
        );
        steps.push(RecStep::BuildUnsignedCmpOperand {
            bit_width,
            src_is_64,
        });
        steps.push(RecStep::Val(v));
    }

    fn match_u1_bool_zero_cmp(
        &self,
        cop: erek_ir::StaticCmpOp,
        ty: erek_ir::StaticCmpTy,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(ValueId, bool)> {
        if !matches!(
            ty,
            erek_ir::StaticCmpTy::I32
                | erek_ir::StaticCmpTy::U32
                | erek_ir::StaticCmpTy::I64
                | erek_ir::StaticCmpTy::U64
        ) {
            return None;
        }
        let is_ne = match cop {
            erek_ir::StaticCmpOp::Ne => true,
            erek_ir::StaticCmpOp::Eq => false,
            _ => return None,
        };
        match (self.const_int64_of(lhs), self.const_int64_of(rhs)) {
            (_, Some(0)) if self.is_u1_bool_value(lhs) => Some((lhs, !is_ne)),
            (Some(0), _) if self.is_u1_bool_value(rhs) => Some((rhs, !is_ne)),
            (_, Some(1)) if self.is_u1_bool_value(lhs) => Some((lhs, is_ne)),
            (Some(1), _) if self.is_u1_bool_value(rhs) => Some((rhs, is_ne)),
            _ => None,
        }
    }

    fn is_u1_bool_value(&self, root: ValueId) -> bool {
        // Iterative worklist proving every operand obligation in `pending` is `U1` / `Boolean`.
        let mut pending: Vec<ValueId> = vec![root];
        let mut visited: HashSet<ValueId> = HashSet::new();
        while let Some(raw_v) = pending.pop() {
            let v = self.chase_mov_memo(raw_v);
            if !visited.insert(v) {
                continue;
            }
            let Some(val) = self.module.value(v) else {
                return false;
            };
            if self.static_is_boolean_ty(&val.ty)
                || self
                    .effective_static_val_ty(v)
                    .as_ref()
                    .is_some_and(|t| self.static_is_boolean_ty(t))
            {
                continue;
            }
            let ValueDef::Inst(iid) = val.def else {
                return false;
            };
            let Some(inst) = self.module.inst(iid) else {
                return false;
            };
            match &inst.op {
                Op::StaticBinary {
                    op:
                        bop @ (erek_ir::StaticBinOp::BitXor
                        | erek_ir::StaticBinOp::BitOr
                        | erek_ir::StaticBinOp::BitAnd),
                    lhs,
                    rhs,
                    ..
                } => {
                    if *bop == erek_ir::StaticBinOp::BitXor
                        && matches!(self.const_int64_of(*rhs), Some(0 | 1))
                    {
                        pending.push(*lhs);
                    } else if *bop == erek_ir::StaticBinOp::BitXor
                        && matches!(self.const_int64_of(*lhs), Some(0 | 1))
                    {
                        pending.push(*rhs);
                    } else {
                        pending.push(*lhs);
                        pending.push(*rhs);
                    }
                }
                Op::StaticCompare { .. }
                | Op::Compare { .. }
                | Op::StaticInstanceOf { .. }
                | Op::EtsEquals { .. }
                | Op::EtsIsTrue { .. }
                | Op::EtsIsNullValue { .. } => {}
                _ => return false,
            }
        }
        true
    }

    fn const_int64_of(&self, v: ValueId) -> Option<i64> {
        match self.lit_value_of(v)? {
            Lit::Int64(x) => Some(x),
            Lit::UInt64(x) => i64::try_from(x).ok(),
            Lit::Number(bits) => {
                let x = f64::from_bits(bits);
                if x.is_finite()
                    && x.fract() == 0.0
                    && x >= (i64::MIN as f64)
                    && x <= (i64::MAX as f64)
                {
                    Some(x as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn is_raw_null_undef_const(&self, v: ValueId) -> bool {
        let cv = self.chase_mov_memo(v);
        matches!(
            const_id_of(self.module, cv).and_then(|cid| self.module.consts.get(cid)),
            Some(erek_ir::ConstView::Null | erek_ir::ConstView::Undefined)
        )
    }

    fn ensure_mutated_ident_names(&mut self) {
        if self.mutated_ident_names.is_none() {
            self.mutated_ident_names = Some(self.collect_mutated_ident_names_in_func());
        }
    }

    fn collect_mutated_ident_names_in_func(&self) -> HashSet<String> {
        let mut out = HashSet::new();
        let Some(fd) = self.module.func(self.func) else {
            return out;
        };
        for &bid in &fd.blocks {
            let Some(bl) = self.module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = self.module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Phi { .. } => {
                        let visible_params =
                            self.param_names.get(self.hidden_params..).unwrap_or(&[]);
                        if let Some(dbg) = &fd.debug
                            && let Some(lname) = local_name_in(self.module, dbg, iid)
                        {
                            let clean = sanitize(&lname);
                            if !self.is_static_dialect || !visible_params.contains(&clean) {
                                out.insert(clean);
                            }
                        }
                        if let Some(res) = inst.result {
                            if let Some(n) = self.temp_names.get(&res) {
                                out.insert(n.clone());
                            }
                            let fallback_v = format!("v{}", res.index());
                            if !self.is_static_dialect || !visible_params.contains(&fallback_v) {
                                out.insert(fallback_v);
                            }
                        }
                    }
                    Op::PutLexVar { .. } => {
                        if let Some(n) = self.scopes.name_of(iid) {
                            out.insert(n.to_string());
                        }
                    }
                    Op::StoreGlobal { name, .. }
                    | Op::StoreGlobalRecord { name, .. }
                    | Op::TryStoreGlobal { name, .. } => {
                        out.insert(sanitize(&sym_str(self.module, *name)));
                    }
                    Op::StoreModuleVar { index, .. } => {
                        out.insert(
                            self.load_module_var_name(*index, erek_ir::ModuleVarKind::Local),
                        );
                    }
                    Op::StoreStaticField { class, field, .. }
                        if crate::static_folds::is_static_global_class(self.module, *class) =>
                    {
                        out.insert(self.static_field_ident(*class, *field));
                    }
                    _ => {}
                }
            }
        }
        out
    }

    pub(super) fn is_this_value(&self, v: ValueId) -> bool {
        if self.this_param_aliases.contains(&v) {
            return true;
        }
        let v = self.chase_mov_memo(v);
        if self.this_param_aliases.contains(&v) {
            return true;
        }
        match self.module.value(v) {
            Some(Value {
                def: ValueDef::Param(idx),
                ..
            }) => self
                .param_names
                .get(*idx as usize)
                .is_some_and(|n| n == "this"),
            _ => false,
        }
    }

    fn current_class_has_explicit_super(&self) -> bool {
        let Some(fd) = self.module.func(self.func) else {
            return false;
        };
        let Some(cls) = self.module.class(fd.class_id) else {
            return false;
        };
        let Some(super_cid) = cls.super_class else {
            return false;
        };
        self.module
            .class(super_cid)
            .is_none_or(|scls| sym_str(self.module, scls.descriptor) != "Lstd/core/Object;")
    }

    fn is_ancestor_class_of_current(&self, target_cid: erek_ir::ClassId) -> bool {
        let Some(fd) = self.module.func(self.func) else {
            return false;
        };
        let my_cid = fd.class_id;
        if target_cid == my_cid {
            return false;
        }
        let mut cur = self.module.class(my_cid).and_then(|c| c.super_class);
        let mut visited = HashSet::new();
        while let Some(scid) = cur {
            if scid == target_cid {
                return true;
            }
            if !visited.insert(scid) {
                break;
            }
            cur = self.module.class(scid).and_then(|c| c.super_class);
        }
        false
    }

    /// Handle paired `NewObject` + `<ctor>`, constructor `super(...)` / `this(...)`
    /// delegation, and statement-level `%%set-*` accessor calls (`#68`).
    fn try_step_static_inst(&mut self, iid: InstId, op: &Op, out: &mut Vec<Stmt>) -> bool {
        if self.paired_new_objects.contains_key(&iid) {
            self.record(op, Outcome::Expressed);
            return true;
        }
        if let Some(&(_, obj_vid, class_id)) = self.paired_ctor_calls.get(&iid)
            && let Op::CallStatic { callee, args } = op
        {
            self.record(op, Outcome::Expressed);
            self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
            let prov_marks =
                self.provenance
                    .as_mut()
                    .zip(self.active_prov_block)
                    .map(|(prov, blk)| {
                        let bp = prov.per_block.entry(blk).or_default();
                        (blk, bp.exprs.len(), bp.ident_exprs.len())
                    });
            let mut arg_exprs: Vec<Expr> = args
                .iter()
                .skip(1)
                .enumerate()
                .map(|(i, &a)| self.expr_of_callee_arg(a, *callee, 1 + i))
                .collect();
            let in_enclosing_lambda_cls = self
                .module
                .func(self.func)
                .and_then(|fd| self.static_lambdas().and_then(|r| r.plan_of(fd.class_id)))
                .is_some();
            let is_foldable_site = self
                .static_lambdas()
                .is_some_and(|r| r.is_foldable_ctor_call(iid));
            if is_foldable_site {
                self.ensure_mutated_ident_names();
            }
            let scalar_param_names: HashSet<String> = if is_foldable_site {
                let mut sp = HashSet::new();
                if let Some(fd) = self.module.func(self.func) {
                    let start = self.hidden_params.min(fd.params.len());
                    for i in start..fd.params.len() {
                        let pty = fd
                            .sig
                            .as_ref()
                            .and_then(|s| s.param_tys.get(i))
                            .or_else(|| self.module.value(fd.params[i]).map(|v| &v.ty));
                        if pty.is_some_and(crate::static_folds::is_scalar_capture_ir_ty)
                            && let Some(pname) = self.param_names.get(i)
                        {
                            sp.insert(pname.clone());
                        }
                    }
                }
                sp
            } else {
                HashSet::new()
            };
            let constructed = if is_foldable_site
                && let Some(mnames) = self.mutated_ident_names.as_ref()
                && let Some((body_func, arrow_kind, captures)) =
                    self.static_lambdas().and_then(|r| {
                        r.build_closure_captures_checked(
                            iid,
                            class_id,
                            arg_exprs.clone(),
                            self.module,
                            &self.mov_roots,
                            mnames,
                            &scalar_param_names,
                            in_enclosing_lambda_cls,
                            |fid| self.static_field_ident(class_id, fid),
                        )
                    }) {
                let active_blk = self.active_prov_block;
                if let Some(prov) = self.provenance.as_mut() {
                    prov.record_closure_origin(
                        active_blk,
                        body_func,
                        crate::anchor::TrackedOrigin::folded(iid),
                    );
                }
                Expr::Closure {
                    body: body_func,
                    name: String::new(),
                    kind: arrow_kind,
                    captures,
                }
            } else if let Some(arity) = self.static_tuple_arity(class_id)
                && arity == arg_exprs.len()
            {
                if let Some((blk, emark, _)) = prov_marks
                    && let Some(prov) = self.provenance.as_mut()
                {
                    let bp = prov.per_block.entry(blk).or_default();
                    let orig = Some(crate::anchor::TrackedOrigin::folded(iid));
                    bp.exprs
                        .insert(emark, (crate::anchor::ExprProvKind::TypeAs, orig));
                    bp.exprs
                        .insert(emark + 1, (crate::anchor::ExprProvKind::ArrayLit, orig));
                }
                let tuple_ty = format!("[{}]", vec!["Any"; arity].join(", "));
                Expr::TypeAs {
                    expr: Box::new(Expr::ArrayBuild {
                        elements: arg_exprs
                            .into_iter()
                            .map(crate::expr::ArrayElem::Item)
                            .collect(),
                    }),
                    ty: tuple_ty,
                }
            } else {
                debug_assert!(
                    !self.static_lambdas().is_some_and(|r| {
                        r.is_suppressed_class(class_id) && r.is_foldable_ctor_call(iid)
                    }),
                    "Recover must never emit `new` of a suppressed foldable lambda carrier class"
                );
                if is_stdlib_error_class(self.module, class_id) {
                    while matches!(arg_exprs.last(), Some(Expr::Lit(Lit::Undefined))) {
                        arg_exprs.pop();
                    }
                } else if self.is_static_varargs_call(*callee, args.len())
                    && let Some(last_arg) = arg_exprs.pop()
                {
                    arg_exprs.push(static_spread_arg(last_arg));
                }
                let cname = self.static_class_ty(class_id);
                if let Some((blk, emark, imark)) = prov_marks
                    && let Some(prov) = self.provenance.as_mut()
                {
                    let bp = prov.per_block.entry(blk).or_default();
                    bp.exprs.insert(
                        emark,
                        (
                            crate::anchor::ExprProvKind::Call,
                            Some(crate::anchor::TrackedOrigin::folded(iid)),
                        ),
                    );
                    bp.ident_exprs.insert(imark, (cname.clone(), None));
                }
                Expr::Call {
                    callee: Box::new(Expr::Ident(cname)),
                    this: None,
                    args: arg_exprs,
                    kind: CallKind::New,
                }
            };
            if let Some(prov) = self.provenance.as_mut() {
                prov.val_origins
                    .insert(obj_vid, crate::anchor::TrackedOrigin::folded(iid));
            }
            if self.paired_ctor_has_outside_users.contains(&iid) {
                let name = self.mint_temp(obj_vid);
                out.push(Stmt::Declare {
                    name,
                    mutable: false,
                    value: constructed,
                    value_id: obj_vid,
                });
            } else {
                out.push(Stmt::Expr(constructed));
            }
            return true;
        }

        // Constructor `super(...)` / `this(...)` delegation when `self.func` is `<ctor>`.
        if let Op::CallStatic { callee, args } = op
            && !args.is_empty()
            && self
                .inst_result(iid)
                .is_none_or(|r| !self.has_live_users(r))
            && self.is_this_value(args[0])
            && let Some(my_fd) = self.module.func(self.func)
            && (my_fd.kind == FunctionKind::Constructor
                || sym_str(self.module, my_fd.name) == "<ctor>")
            && let Some(cfd) = self.module.func(*callee)
            && (cfd.kind == FunctionKind::Constructor || sym_str(self.module, cfd.name) == "<ctor>")
        {
            let my_cid = my_fd.class_id;
            let callee_cid = cfd.class_id;
            self.record(op, Outcome::Expressed);
            let prov_marks =
                self.provenance
                    .as_mut()
                    .zip(self.active_prov_block)
                    .map(|(prov, blk)| {
                        let bp = prov.per_block.entry(blk).or_default();
                        (blk, bp.exprs.len(), bp.ident_exprs.len())
                    });
            if callee_cid == my_cid {
                let mut forwarded: Vec<Expr> = args[1..]
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| self.expr_of_callee_arg(a, *callee, 1 + i))
                    .collect();
                if self.is_static_varargs_call(*callee, args.len())
                    && let Some(last_arg) = forwarded.pop()
                {
                    forwarded.push(static_spread_arg(last_arg));
                }
                if let Some((blk, emark, imark)) = prov_marks
                    && let Some(prov) = self.provenance.as_mut()
                {
                    let bp = prov.per_block.entry(blk).or_default();
                    bp.exprs.insert(
                        emark,
                        (
                            crate::anchor::ExprProvKind::Call,
                            Some(crate::anchor::TrackedOrigin::exact(iid)),
                        ),
                    );
                    bp.ident_exprs.insert(imark, ("this".to_string(), None));
                }
                out.push(Stmt::Expr(Expr::Call {
                    callee: Box::new(Expr::Ident("this".to_string())),
                    this: None,
                    args: forwarded,
                    kind: CallKind::Direct,
                }));
            } else if !self.current_class_has_explicit_super() && args.len() == 1 {
                // Elide synthetic `std.core.Object.<ctor>(this)` on non-derived root classes.
            } else {
                let mut forwarded: Vec<Expr> = args[1..]
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| self.expr_of_callee_arg(a, *callee, 1 + i))
                    .collect();
                if is_stdlib_error_class(self.module, callee_cid) {
                    while matches!(forwarded.last(), Some(Expr::Lit(Lit::Undefined))) {
                        forwarded.pop();
                    }
                } else if self.is_static_varargs_call(*callee, args.len())
                    && let Some(last_arg) = forwarded.pop()
                {
                    forwarded.push(static_spread_arg(last_arg));
                }
                if let Some((blk, emark, _)) = prov_marks
                    && let Some(prov) = self.provenance.as_mut()
                {
                    let bp = prov.per_block.entry(blk).or_default();
                    bp.exprs.insert(
                        emark,
                        (
                            crate::anchor::ExprProvKind::Call,
                            Some(crate::anchor::TrackedOrigin::exact(iid)),
                        ),
                    );
                }
                out.push(Stmt::Expr(Expr::Call {
                    callee: Box::new(Expr::SuperMarker),
                    this: None,
                    args: forwarded,
                    kind: CallKind::Super,
                }));
            }
            return true;
        }

        // Statement-level `%%set-prop(val)` setter invocations -> `receiver.prop = val;`.
        if self
            .inst_result(iid)
            .is_none_or(|r| !self.has_live_users(r))
        {
            match op {
                Op::CallVirt {
                    callee,
                    receiver,
                    args,
                } if args.len() == 1 || args.len() == 2 => {
                    if let Some(cfd) = self.module.func(*callee) {
                        let is_global =
                            crate::static_folds::is_static_global_class(self.module, cfd.class_id);
                        let role = crate::static_folds::StaticMethodRole::classify(
                            self.module,
                            cfd,
                            is_global,
                        );
                        if args.len() == 2
                            && matches!(
                                &role,
                                crate::static_folds::StaticMethodRole::Operator { raw_name }
                                    if raw_name == "$_set"
                            )
                        {
                            self.record(op, Outcome::Expressed);
                            let object = self.expr_of(*receiver);
                            let index = self.expr_of(args[0]);
                            let value = self.expr_of_callee_arg(args[1], *callee, 2);
                            out.push(Stmt::StoreIndex {
                                object,
                                index,
                                value,
                                own: false,
                            });
                            return true;
                        }
                        if args.len() == 1
                            && matches!(
                                &role,
                                crate::static_folds::StaticMethodRole::Setter { raw_prop }
                                    if !raw_prop.is_empty()
                            )
                        {
                            self.record(op, Outcome::Expressed);
                            self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
                            let prop_s = self.static_func_ident(*callee);
                            let object = self.expr_of(*receiver);
                            let value = self.expr_of_callee_arg(args[0], *callee, 1);
                            out.push(Stmt::StoreProp {
                                object,
                                dot_legal: is_legal_ident(&prop_s),
                                name: prop_s,
                                value,
                                own: false,
                            });
                            return true;
                        }
                    }
                }
                Op::EtsCallByName {
                    receiver,
                    method,
                    args,
                } if args.len() == 1 || args.len() == 2 => {
                    let mname = sym_str(self.module, *method);
                    if args.len() == 2 && mname == "$_set" {
                        self.record(op, Outcome::Expressed);
                        let object = self.expr_of(*receiver);
                        let index = self.expr_of(args[0]);
                        let value = self.expr_of(args[1]);
                        out.push(Stmt::StoreIndex {
                            object,
                            index,
                            value,
                            own: false,
                        });
                        return true;
                    }
                    if args.len() == 1
                        && let Some(prop) = mname.strip_prefix("%%set-")
                        && !prop.is_empty()
                    {
                        self.record(op, Outcome::Expressed);
                        self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
                        let sym_prop =
                            crate::names::resolve_prop_str(self.overlay, self.class_id, prop);
                        let prop_s = crate::static_folds::sanitize_static_field_name(&sym_prop);
                        let object = self.expr_of(*receiver);
                        let value = self.expr_of(args[0]);
                        out.push(Stmt::StoreProp {
                            object,
                            dot_legal: is_legal_ident(&prop_s),
                            name: prop_s,
                            value,
                            own: false,
                        });
                        return true;
                    }
                }
                Op::CallStatic { callee, args } => {
                    if let Some(cfd) = self.module.func(*callee) {
                        let is_static = cfd.modifiers.contains(erek_ir::Modifiers::STATIC);
                        let owner_cid = cfd.class_id;
                        let is_global =
                            crate::static_folds::is_static_global_class(self.module, owner_cid);
                        let role = crate::static_folds::StaticMethodRole::classify(
                            self.module,
                            cfd,
                            is_global,
                        );
                        if !is_static
                            && args.len() == 3
                            && matches!(
                                &role,
                                crate::static_folds::StaticMethodRole::Operator { raw_name }
                                    if raw_name == "$_set"
                            )
                        {
                            self.record(op, Outcome::Expressed);
                            let object = self.expr_of(args[0]);
                            let index = self.expr_of(args[1]);
                            let value = self.expr_of_callee_arg(args[2], *callee, 2);
                            out.push(Stmt::StoreIndex {
                                object,
                                index,
                                value,
                                own: false,
                            });
                            return true;
                        }
                        if matches!(
                            &role,
                            crate::static_folds::StaticMethodRole::Setter { raw_prop }
                                if !raw_prop.is_empty()
                        ) {
                            let cfd_arity =
                                crate::static_folds::static_formal_arity(self.module, cfd);
                            let prop_s = self.static_func_ident(*callee);
                            if is_global {
                                if args.len() == 1 && cfd_arity == 1 {
                                    self.active_inst_precision =
                                        crate::anchor::AnchorPrecision::Folded;
                                    self.record(op, Outcome::Expressed);
                                    let value = self.expr_of_callee_arg(args[0], *callee, 0);
                                    out.push(Stmt::GlobalStore {
                                        name: prop_s,
                                        value,
                                        tolerant: false,
                                        lexical_record: false,
                                        is_const: false,
                                    });
                                    return true;
                                } else if args.len() == 2 && cfd_arity == 2 {
                                    self.active_inst_precision =
                                        crate::anchor::AnchorPrecision::Folded;
                                    self.record(op, Outcome::Expressed);
                                    let object = self.expr_of(args[0]);
                                    let value = self.expr_of_callee_arg(args[1], *callee, 1);
                                    out.push(Stmt::StoreProp {
                                        object,
                                        dot_legal: is_legal_ident(&prop_s),
                                        name: prop_s,
                                        value,
                                        own: false,
                                    });
                                    return true;
                                }
                            } else if is_static && args.len() == 1 {
                                self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
                                self.record(op, Outcome::Expressed);
                                let value = self.expr_of_callee_arg(args[0], *callee, 0);
                                let owner = self.static_member_owner_ident(owner_cid);
                                if let Some(prov) = self.provenance.as_mut()
                                    && let Some(blk) = self.active_prov_block
                                {
                                    prov.per_block
                                        .entry(blk)
                                        .or_default()
                                        .ident_exprs
                                        .push((owner.clone(), None));
                                }
                                out.push(Stmt::StoreProp {
                                    object: Expr::Ident(owner),
                                    dot_legal: is_legal_ident(&prop_s),
                                    name: prop_s,
                                    value,
                                    own: false,
                                });
                                return true;
                            } else if !is_static && args.len() == 2 {
                                self.active_inst_precision = crate::anchor::AnchorPrecision::Folded;
                                self.record(op, Outcome::Expressed);
                                if self.is_this_value(args[0])
                                    && self.is_ancestor_class_of_current(owner_cid)
                                {
                                    let value = self.expr_of_callee_arg(args[1], *callee, 1);
                                    out.push(Stmt::StoreSuper {
                                        name: Some(prop_s),
                                        key: None,
                                        value,
                                    });
                                } else {
                                    let object = self.expr_of(args[0]);
                                    let value = self.expr_of_callee_arg(args[1], *callee, 1);
                                    out.push(Stmt::StoreProp {
                                        object,
                                        dot_legal: is_legal_ident(&prop_s),
                                        name: prop_s,
                                        value,
                                        own: false,
                                    });
                                }
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        false
    }

    #[inline]
    pub(super) fn mov_root(&self, start: ValueId) -> ValueId {
        crate::static_folds::mov_root_of(&self.mov_roots, self.module, start)
    }

    #[inline]
    pub(super) fn chase_mov_memo(&self, start: ValueId) -> ValueId {
        self.mov_root(start)
    }

    pub(super) fn can_elide_check_cast_op(
        &self,
        iid: InstId,
        val: ValueId,
        target: erek_ir::ClassId,
        non_null: bool,
    ) -> bool {
        // Elide casts targeting a folded closure-carrier class only when the
        // source value statically has that exact carrier type and nullability.
        if self.can_elide_suppressed_lambda_check_cast(val, target, non_null) {
            return true;
        }
        let peeled_val = self.chase_mov_memo(val);
        if self.index.is_some()
            && let Some(val_d) = self.module.value(peeled_val)
            && let ValueDef::Param(p) = val_d.def
            && let Some(reg) = self.static_lambdas()
            && let Some(&fn_mask) = reg.proven_nonnull_fn_mask.get(&(self.func, p as usize))
            && let Some(refined) = reg.refined_func_param_arrows.get(&(self.func, p as usize))
            && matches!(
                reg.type_index.nominal_role(target),
                Some(erek_ir::module::StaticNominalRole::FunctionalInterface {
                    fixed_arity: Some(m),
                    has_rest: false,
                    throwing: erek_ir::module::StaticFnThrowKind::NonThrowing,
                }) if usize::from(m) <= 16
                    && (fn_mask & (1u32 << usize::from(m))) != 0
                    && refined.min_arity <= usize::from(m)
                    && usize::from(m) <= refined.concrete_param_tys.len()
            )
            && !reg.nullable_params.contains(&(self.func, p as usize))
            && !reg.optional_undef_params.contains(&(self.func, p as usize))
            && !crate::static_folds::param_slot_declared_allows_ets_null(
                self.module,
                &reg.type_index,
                self.func,
                p as usize,
            )
            && !self.is_optional_arity_param_slot(self.func, p as usize)
            && !self.val_may_be_static_undefined(val)
        {
            return true;
        }
        let val_ty = self.module.value(val).map(|v| &v.ty);
        let proven_fresh_alloc = self.is_this_value(peeled_val)
            || matches!(
                self.module.value(peeled_val).map(|v| v.def),
                Some(ValueDef::Inst(diid))
                    if self
                        .module
                        .inst(diid)
                        .is_some_and(|i| matches!(i.op, Op::NewObject { .. } | Op::NewArray { .. }))
            );
        // Only elide in Stage A when `val`'s own SSA `Ty` already covariantly
        // proves `target` (never eliding a narrowing cast on a wider variable
        // such as `x: Object` / erased `Any` where ArkTS `ets2panda` still
        // requires `(x as T)`). In `static_core`, wire `Lstd/core/Object;` is
        // also the erased carrier for `Any` (`Object | null | undefined`), so a
        // non-fresh `ObjectRoot` source value does not prove a narrower union
        // target such as `Object | null`.
        let is_subtype_or_same = match val_ty {
            Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(src_cid))) => {
                *src_cid == target
                    || self.static_lambdas().is_some_and(|r| {
                        r.type_index.is_object_root(target)
                            || ((!r.type_index.is_object_root(*src_cid) || proven_fresh_alloc)
                                && r.type_index.is_class_subtype(
                                    *src_cid,
                                    target,
                                    erek_ir::ty::ArrayVariance::Covariant,
                                ))
                            || r.callable_anc.bridges_unlinked_lambda_to_super(
                                &r.type_index,
                                *src_cid,
                                target,
                            )
                    })
            }
            _ => false,
        };
        if !is_subtype_or_same {
            return false;
        }
        if !non_null || proven_fresh_alloc {
            return true;
        }
        !self.val_may_be_static_undefined(val)
            && (self.dom_casts.is_redundant_check(iid)
                || self
                    .module
                    .inst(iid)
                    .and_then(|i| self.dom_casts.proven_at_block_entry(i.block, val))
                    .is_some_and(|p| p.non_null))
    }

    fn push_check_cast_steps(
        &self,
        iid: InstId,
        val: ValueId,
        target: erek_ir::ClassId,
        non_null: bool,
        steps: &mut Vec<RecStep>,
    ) {
        if self.can_elide_check_cast_op(iid, val, target, non_null) {
            steps.push(RecStep::Val(val));
            return;
        }
        let peeled_val = self.chase_mov_memo(val);

        let mut ty_s = self.static_class_ty(target);
        if !non_null
            && !matches!(ty_s.as_str(), "Any" | "void" | "never")
            && self.val_may_be_static_undefined(val)
        {
            // In `static_core`, `0x0` is `undefined` whereas `null` is the heap
            // singleton `std.core.Null`: `checkcast T` (`non_null == false`)
            // passes `0x0` (`undefined`) ONLY and throws `ClassCastError` on
            // `std.core.Null` unless `Lstd/core/Null;` is already in `T`.
            ty_s = crate::static_folds::join_canonical_static_union(vec![
                ty_s,
                "undefined".to_string(),
            ]);
        }
        let collapse_same_ty = match self.module.value(peeled_val).map(|v| v.def) {
            Some(ValueDef::Inst(diid)) => match self.module.inst(diid).map(|i| &i.op) {
                Some(Op::CheckCast {
                    target: inner_target,
                    non_null: inner_non_null,
                    ..
                }) => *inner_target == target && (*inner_non_null || !non_null),
                _ => !crate::static_folds::is_ambiguous_fixed_array_cast_ty(&ty_s),
            },
            _ => !crate::static_folds::is_ambiguous_fixed_array_cast_ty(&ty_s),
        };
        steps.push(RecStep::BuildTypeAs {
            ty: ty_s,
            collapse_same_ty,
        });
        steps.push(RecStep::Val(val));
    }

    pub(super) fn val_may_be_static_undefined(&self, v: ValueId) -> bool {
        let mut path: Vec<ValueId>;
        let cv = {
            let mut cache = self.static_val_cache.borrow_mut();
            if let Some(&ans) = cache.may_be_undef.get(&v) {
                return ans;
            }
            path = std::mem::take(&mut cache.scratch_path);
            path.clear();
            let mut cur = v;
            let hit_opt = loop {
                if let Some(&ans) = cache.may_be_undef.get(&cur) {
                    break Some(ans);
                }
                let next_opt = self.module.value(cur).and_then(|val| match val.def {
                    ValueDef::Inst(ciid) => match self.module.inst(ciid).map(|i| &i.op) {
                        Some(
                            Op::Mov { src }
                            | Op::CheckCast {
                                val: src,
                                non_null: false,
                                ..
                            },
                        ) if *src != cur => Some(*src),
                        _ => None,
                    },
                    _ => None,
                });
                if let Some(next_v) = next_opt {
                    cache.may_be_undef.insert(cur, false);
                    path.push(cur);
                    cur = next_v;
                } else {
                    break None;
                }
            };
            if let Some(ans) = hit_opt {
                for &p in &path {
                    cache.may_be_undef.insert(p, ans);
                }
                path.clear();
                cache.scratch_path = path;
                cache.may_be_undef.insert(v, ans);
                return ans;
            }
            cur
        };

        let ans = if self.is_raw_null_undef_const(cv) {
            true
        } else if let Some(val) = self.module.value(cv) {
            match val.def {
                ValueDef::Param(p) => {
                    let p_idx = p as usize;
                    self.static_lambdas()
                        .is_some_and(|r| r.optional_undef_params.contains(&(self.func, p_idx)))
                        || self.is_optional_arity_param_slot(self.func, p_idx)
                }
                ValueDef::Inst(diid) => match self.module.inst(diid).map(|i| &i.op) {
                    Some(Op::CallStatic { callee, .. }) => self
                        .static_lambdas()
                        .is_some_and(|r| r.optional_undef_returns.contains(callee)),
                    Some(Op::CallVirt {
                        callee, receiver, ..
                    }) => self.static_lambdas().is_some_and(|r| {
                        if r.optional_undef_returns.contains(callee) {
                            return true;
                        }
                        let rc = self.chase_mov_memo(*receiver);
                        matches!(
                            self.module.value(rc).map(|rv| &rv.ty),
                            Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(rcid)))
                                if r.plan_of(*rcid).is_some_and(|p| {
                                    r.optional_undef_returns.contains(&p.body_func)
                                })
                        )
                    }),
                    Some(
                        Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field },
                    ) => self
                        .static_lambdas()
                        .is_some_and(|r| r.optional_undef_fields.contains(&(*class, *field))),
                    Some(Op::Phi { entries }) => entries
                        .iter()
                        .any(|e| self.is_raw_null_undef_const(e.value)),
                    _ => false,
                },
                _ => false,
            }
        } else {
            false
        };

        let mut cache = self.static_val_cache.borrow_mut();
        cache.may_be_undef.insert(cv, ans);
        for &p in &path {
            cache.may_be_undef.insert(p, ans);
        }
        path.clear();
        cache.scratch_path = path;
        cache.may_be_undef.insert(v, ans);
        ans
    }

    fn push_call_static_steps(
        &self,
        callee: FuncId,
        args: &[ValueId],
        steps: &mut Vec<RecStep>,
        vals: &mut Vec<Expr>,
    ) {
        let Some(cfd) = self.module.func(callee) else {
            steps.push(RecStep::BuildStaticNamedCall {
                callee: Box::new(Expr::Ident(format!("fn_{}", callee.index()))),
                arg_count: args.len(),
            });
            for &a in args.iter().rev() {
                steps.push(RecStep::Val(a));
            }
            return;
        };
        let owner_cid = cfd.class_id;
        let owner_desc = self
            .module
            .class(owner_cid)
            .map(|c| sym_str(self.module, c.descriptor))
            .unwrap_or_default();
        let is_static = cfd.modifiers.contains(erek_ir::Modifiers::STATIC);
        let is_global_owner = crate::static_folds::is_static_global_class(self.module, owner_cid);
        let role =
            crate::static_folds::StaticMethodRole::classify(self.module, cfd, is_global_owner);

        // Constructor calls reaching expression position (`super(...)` / `this(...)`).
        if role == crate::static_folds::StaticMethodRole::Constructor
            && !args.is_empty()
            && self.is_this_value(args[0])
            && let Some(my_fd) = self.module.func(self.func)
            && (my_fd.kind == FunctionKind::Constructor
                || sym_str(self.module, my_fd.name) == "<ctor>")
        {
            let is_err_super =
                owner_cid != my_fd.class_id && is_stdlib_error_class(self.module, owner_cid);
            let mut rest_slice = &args[1..];
            if is_err_super {
                while let Some(&last_a) = rest_slice.last() {
                    if self.is_raw_null_undef_const(last_a) {
                        rest_slice = &rest_slice[..rest_slice.len() - 1];
                    } else {
                        break;
                    }
                }
            }
            let spread_last = !is_err_super
                && !rest_slice.is_empty()
                && self.is_static_varargs_call(callee, args.len());
            if owner_cid == my_fd.class_id {
                steps.push(RecStep::BuildStaticNamedCall {
                    callee: Box::new(Expr::Ident("this".to_string())),
                    arg_count: rest_slice.len(),
                });
            } else {
                steps.push(RecStep::BuildCall {
                    has_this: false,
                    arg_count: rest_slice.len(),
                    kind: CallKind::Super,
                    super_callee: true,
                });
            }
            for (i, &a) in rest_slice.iter().enumerate().rev() {
                if spread_last && i + 1 == rest_slice.len() {
                    steps.push(RecStep::WrapTopAsSpread);
                }
                self.push_val_callee_arg(a, callee, 1 + i, steps);
            }
            return;
        }

        // Static / global / instance getter (`%%get-prop` or `FunctionKind::Getter`).
        if matches!(role, crate::static_folds::StaticMethodRole::Getter { .. }) {
            let prop_s = self.static_func_ident(callee);
            if is_global_owner {
                let cfd_arity = crate::static_folds::static_formal_arity(self.module, cfd);
                if args.is_empty() && cfd_arity == 0 {
                    vals.push(Expr::Ident(prop_s));
                    return;
                }
                if args.len() == 1 && cfd_arity == 1 {
                    steps.push(RecStep::BuildPropName {
                        dot_legal: is_legal_ident(&prop_s),
                        name: prop_s,
                    });
                    steps.push(RecStep::Val(args[0]));
                    return;
                }
            } else if is_static && args.is_empty() {
                let owner = self.static_member_owner_ident(owner_cid);
                vals.push(Expr::PropName {
                    object: Box::new(Expr::Ident(owner)),
                    dot_legal: is_legal_ident(&prop_s),
                    name: prop_s,
                });
                return;
            } else if !is_static && args.len() == 1 {
                if self.is_this_value(args[0]) && self.is_ancestor_class_of_current(owner_cid) {
                    vals.push(Expr::SuperProp {
                        name: Some(prop_s),
                        key: None,
                    });
                } else {
                    steps.push(RecStep::BuildPropName {
                        dot_legal: is_legal_ident(&prop_s),
                        name: prop_s,
                    });
                    steps.push(RecStep::Val(args[0]));
                }
                return;
            }
        }

        let emitted_ident = self.static_func_ident(callee);

        // Top-level `*ETSGLOBAL;` function call -> `funcName(args...)`.
        if is_global_owner {
            let spread_last = self.is_static_varargs_call(callee, args.len());
            steps.push(RecStep::BuildStaticNamedCall {
                callee: Box::new(Expr::Ident(emitted_ident)),
                arg_count: args.len(),
            });
            for (i, &a) in args.iter().enumerate().rev() {
                if spread_last && i + 1 == args.len() {
                    steps.push(RecStep::WrapTopAsSpread);
                    let expected = self.callee_param_ty(callee, i);
                    self.push_val_expected_ty(a, expected.as_ref(), steps);
                } else {
                    self.push_val_callee_arg(a, callee, i, steps);
                }
            }
            return;
        }

        // `Modifiers::STATIC` method on a `ClassRole::Normal` class -> `ClassName.method(args...)`.
        if is_static || args.is_empty() {
            let spread_last = self.is_static_varargs_call(callee, args.len());
            let is_array_create = owner_desc == "Lstd/core/Array;"
                && matches!(
                    &role,
                    crate::static_folds::StaticMethodRole::Regular { raw_base, .. }
                        if raw_base == "create"
                );
            let is_string_array_join = owner_desc == "Lstd/core/String;"
                && args.len() == 2
                && matches!(
                    &role,
                    crate::static_folds::StaticMethodRole::Regular { raw_base, .. }
                        if raw_base == "join"
                )
                && matches!(
                    self.callee_param_ty(callee, 0),
                    Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(p0_cid)))
                        if self.module.class(p0_cid).is_some_and(|c| {
                            matches!(
                                sym_str(self.module, c.descriptor).as_str(),
                                "Lstd/core/Array;" | "Lescompat/Array;"
                            )
                        })
                );
            let is_op_invoke = matches!(
                &role,
                crate::static_folds::StaticMethodRole::Operator { raw_name }
                    if raw_name == "$_invoke"
            );
            let callee_expr = if is_array_create {
                Box::new(Expr::Ident("Array.create<Any>".to_string()))
            } else if is_op_invoke {
                let owner = static_call_owner_name_with_table(
                    self.module,
                    self.active_static_names(),
                    self.static_lambdas(),
                    owner_cid,
                    &owner_desc,
                );
                Box::new(Expr::Ident(owner))
            } else {
                let owner = static_call_owner_name_with_table(
                    self.module,
                    self.active_static_names(),
                    self.static_lambdas(),
                    owner_cid,
                    &owner_desc,
                );
                Box::new(Expr::PropName {
                    object: Box::new(Expr::Ident(owner)),
                    dot_legal: is_legal_ident(&emitted_ident),
                    name: emitted_ident,
                })
            };
            steps.push(RecStep::BuildStaticNamedCall {
                callee: callee_expr,
                arg_count: args.len(),
            });
            for (i, &a) in args.iter().enumerate().rev() {
                if spread_last && i + 1 == args.len() {
                    steps.push(RecStep::WrapTopAsSpread);
                    let expected = self.callee_param_ty(callee, i);
                    self.push_val_expected_ty(a, expected.as_ref(), steps);
                } else if is_string_array_join && i == 0 {
                    let mut unwrapped = a;
                    for _ in 0..=self.module.values.len() {
                        let acv = self.mov_root(unwrapped);
                        if self.inline.contains(&acv)
                            && let Some(aval) = self.module.value(acv)
                            && let ValueDef::Inst(aiid) = aval.def
                            && let Some(ainst) = self.module.inst(aiid)
                            && let Op::CheckCast {
                                val: inner, target, ..
                            } = ainst.op
                            && self.module.class(target).is_some_and(|c| {
                                matches!(
                                    sym_str(self.module, c.descriptor).as_str(),
                                    "Lstd/core/Array;" | "Lescompat/Array;"
                                )
                            })
                        {
                            unwrapped = inner;
                            continue;
                        }
                        break;
                    }
                    steps.push(RecStep::BuildTypeAs {
                        ty: "Array<string>".to_string(),
                        collapse_same_ty: true,
                    });
                    steps.push(RecStep::Val(unwrapped));
                } else {
                    self.push_val_callee_arg(a, callee, i, steps);
                }
            }
            return;
        }

        // Direct non-static call (`args[0]` = receiver).
        let recv = args[0];
        let rest = &args[1..];
        if self.is_this_value(recv) && self.is_ancestor_class_of_current(owner_cid) {
            let spread_last = self.is_static_varargs_call(callee, args.len());
            steps.push(RecStep::BuildStaticNamedCall {
                callee: Box::new(Expr::SuperProp {
                    name: Some(emitted_ident),
                    key: None,
                }),
                arg_count: rest.len(),
            });
            for (i, &a) in rest.iter().enumerate().rev() {
                if spread_last && i + 1 == rest.len() {
                    steps.push(RecStep::WrapTopAsSpread);
                    let expected = self.callee_param_ty(callee, 1 + i);
                    self.push_val_expected_ty(a, expected.as_ref(), steps);
                } else {
                    self.push_val_callee_arg(a, callee, 1 + i, steps);
                }
            }
            return;
        }
        let owner_is_synthetic = self
            .module
            .class(owner_cid)
            .is_some_and(|c| c.is_synthetic())
            || self
                .static_lambdas()
                .is_some_and(|r| r.suppressed_classes.contains(&owner_cid));
        self.push_member_or_invoke_call_steps(
            Some(callee),
            &owner_desc,
            Some(&role),
            &emitted_ident,
            owner_is_synthetic,
            recv,
            rest,
            steps,
        );
    }

    fn push_call_virt_steps(
        &self,
        callee: FuncId,
        receiver: ValueId,
        args: &[ValueId],
        steps: &mut Vec<RecStep>,
    ) {
        let (role, emitted_mname, owner_desc, owner_is_synthetic) = match self.module.func(callee) {
            Some(cfd) => {
                let is_global =
                    crate::static_folds::is_static_global_class(self.module, cfd.class_id);
                let role =
                    crate::static_folds::StaticMethodRole::classify(self.module, cfd, is_global);
                let ident = self.static_func_ident(callee);
                let desc = self
                    .module
                    .class(cfd.class_id)
                    .map(|c| sym_str(self.module, c.descriptor))
                    .unwrap_or_default();
                let syn = self
                    .module
                    .class(cfd.class_id)
                    .is_some_and(|c| c.is_synthetic())
                    || self
                        .static_lambdas()
                        .is_some_and(|r| r.suppressed_classes.contains(&cfd.class_id));
                (Some(role), ident, desc, syn)
            }
            None => (None, format!("fn_{}", callee.index()), String::new(), false),
        };
        self.push_member_or_invoke_call_steps(
            Some(callee),
            &owner_desc,
            role.as_ref(),
            &emitted_mname,
            owner_is_synthetic,
            receiver,
            args,
            steps,
        );
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "member/invoke call recovery threads callee metadata, raw role, emitted ident, owner descriptor, receiver, args, and step stack"
    )]
    fn push_member_or_invoke_call_steps(
        &self,
        callee: Option<FuncId>,
        owner_desc: &str,
        role: Option<&crate::static_folds::StaticMethodRole>,
        emitted_mname: &str,
        owner_is_synthetic: bool,
        receiver: ValueId,
        args: &[ValueId],
        steps: &mut Vec<RecStep>,
    ) {
        if matches!(
            role,
            Some(crate::static_folds::StaticMethodRole::Operator { raw_name })
                if raw_name == "$_get"
        ) && args.len() == 1
        {
            steps.push(RecStep::BuildPropIndex);
            steps.push(RecStep::Val(args[0]));
            steps.push(RecStep::Val(receiver));
            return;
        }
        let raw_regular_base = match role {
            Some(crate::static_folds::StaticMethodRole::Regular { raw_base, .. }) => {
                Some(raw_base.as_str())
            }
            Some(crate::static_folds::StaticMethodRole::Operator { raw_name }) => {
                Some(raw_name.as_str())
            }
            _ => None,
        };
        if owner_desc == "Lstd/core/Promise;"
            && raw_regular_base == Some("awaitResolution")
            && args.is_empty()
            && matches!(
                effective_kind(self.module, self.func),
                FunctionKind::Async | FunctionKind::AsyncArrow
            )
        {
            steps.push(RecStep::BuildAwait(false));
            steps.push(RecStep::Val(receiver));
            return;
        }
        if matches!(
            role,
            Some(crate::static_folds::StaticMethodRole::Getter { .. })
        ) && args.is_empty()
        {
            let prop_s = emitted_mname.to_string();
            steps.push(RecStep::BuildPropName {
                dot_legal: is_legal_ident(&prop_s),
                name: prop_s,
            });
            steps.push(RecStep::Val(receiver));
            return;
        }
        let eff_args = if owner_desc == "Lstd/core/Promise;"
            && raw_regular_base == Some("then")
            && args.len() == 2
            && self.is_raw_null_undef_const(args[1])
        {
            &args[..1]
        } else {
            args
        };
        let is_callable_invoke = match raw_regular_base {
            Some("$_invoke") => true,
            Some(raw_b) if raw_b.starts_with("lambda_invoke") || raw_b == "invoke" => {
                owner_is_synthetic
                    && callee.map_or_else(
                        || self.is_receiver_verified_callable_carrier(receiver),
                        |c| {
                            self.module.func(c).is_some_and(|cfd| {
                                crate::static_folds::is_verified_callable_carrier_class_with_reg(
                                    self.module,
                                    self.static_lambdas(),
                                    cfd.class_id,
                                )
                            })
                        },
                    )
            }
            Some(raw_b) if crate::static_folds::is_ets_function_invoke_name(raw_b) => callee
                .map_or_else(
                    || self.is_receiver_verified_callable_carrier(receiver),
                    |c| {
                        self.module.func(c).is_some_and(|cfd| {
                            crate::static_folds::is_verified_callable_carrier_class_with_reg(
                                self.module,
                                self.static_lambdas(),
                                cfd.class_id,
                            )
                        })
                    },
                ),
            _ => false,
        };
        if is_callable_invoke {
            let spread_last = callee.map_or_else(
                || {
                    raw_regular_base
                        .and_then(crate::static_folds::parse_invoke_r_arity)
                        .is_some_and(|n| {
                            eff_args.len() == n + 1
                                && self.is_receiver_verified_callable_carrier(receiver)
                                && self.module.value(eff_args[n]).is_some_and(|v| {
                                    crate::static_folds::is_static_rest_array_ty(self.module, &v.ty)
                                })
                        })
                },
                |c| self.is_static_varargs_call(c, 1 + eff_args.len()),
            );
            steps.push(RecStep::BuildStaticInvokeReceiverCall {
                arg_count: eff_args.len(),
            });
            for (i, &a) in eff_args.iter().enumerate().rev() {
                if spread_last && i + 1 == eff_args.len() {
                    steps.push(RecStep::WrapTopAsSpread);
                    let expected = callee.and_then(|c| self.callee_param_ty(c, 1 + i));
                    self.push_val_expected_ty(a, expected.as_ref(), steps);
                } else if let Some(c) = callee {
                    self.push_val_callee_arg(a, c, 1 + i, steps);
                } else {
                    steps.push(RecStep::Val(a));
                }
            }
            steps.push(RecStep::Val(receiver));
            return;
        }
        let spread_last =
            callee.is_some_and(|c| self.is_static_varargs_call(c, 1 + eff_args.len()));
        let m_s = emitted_mname.to_string();
        steps.push(RecStep::BuildStaticMemberCall {
            dot_legal: is_legal_ident(&m_s),
            name: m_s,
            arg_count: eff_args.len(),
        });
        for (i, &a) in eff_args.iter().enumerate().rev() {
            if spread_last && i + 1 == eff_args.len() {
                steps.push(RecStep::WrapTopAsSpread);
                let expected = callee.and_then(|c| self.callee_param_ty(c, 1 + i));
                self.push_val_expected_ty(a, expected.as_ref(), steps);
            } else if let Some(c) = callee {
                self.push_val_callee_arg(a, c, 1 + i, steps);
            } else {
                steps.push(RecStep::Val(a));
            }
        }
        if let Some((unwrapped_recv, prom_ty)) =
            (matches!(owner_desc, "Lstd/core/Promise;" | "Lescompat/Promise;")
                && raw_regular_base == Some("then")
                && !eff_args.is_empty())
            .then(|| self.promise_then_concrete_receiver_cast(receiver, eff_args[0]))
            .flatten()
        {
            let collapse_same_ty = !crate::static_folds::is_ambiguous_fixed_array_cast_ty(&prom_ty);
            steps.push(RecStep::BuildTypeAs {
                ty: prom_ty,
                collapse_same_ty,
            });
            steps.push(RecStep::Val(unwrapped_recv));
        } else {
            steps.push(RecStep::Val(receiver));
        }
    }

    fn recover_static_alloc_array(&self, cid: ConstId) -> Expr {
        use erek_ir::consts::{ConstView, TypedArrayTag};
        let (tag, items) = match self.module.consts.get(cid) {
            Some(ConstView::TypedArrayLiteral { tag, items }) => (Some(tag), items),
            Some(ConstView::ArrayLiteral(outer)) => {
                if outer.len() == 1
                    && let Some(ConstView::TypedArrayLiteral { tag, items }) =
                        self.module.consts.get(outer[0])
                {
                    (Some(tag), items)
                } else {
                    (None, outer)
                }
            }
            _ => {
                return Expr::Fallback {
                    op: "AllocArray",
                    note: "shape constant is not an ArrayLiteral",
                    operands: vec![],
                };
            }
        };
        let mut elems = Vec::with_capacity(items.len());
        for &ecid in items {
            let elem_expr = match (tag, self.module.consts.get(ecid)) {
                (Some(TypedArrayTag::U1), Some(c)) => {
                    let b = match c {
                        ConstView::Bool(b) => b,
                        ConstView::Int32(n) => n != 0,
                        ConstView::Int64(n) => n != 0,
                        ConstView::UInt64(n) => n != 0,
                        ConstView::Number(bits) => f64::from_bits(bits) != 0.0,
                        _ => false,
                    };
                    Expr::Lit(Lit::Bool(b))
                }
                (Some(TypedArrayTag::I8), Some(ConstView::Int32(n))) => {
                    build_static_conv_call(Expr::Lit(Lit::Int64(i64::from(n as i8))), "toByte")
                }
                (Some(TypedArrayTag::U8), Some(ConstView::Int32(n))) => {
                    build_static_conv_call(Expr::Lit(Lit::Int64(i64::from(n as u8))), "toByte")
                }
                (Some(TypedArrayTag::I8 | TypedArrayTag::U8), _) => {
                    let base = self
                        .expr_of_static_array_elem_const(ecid)
                        .unwrap_or(Expr::Lit(Lit::Int64(0)));
                    build_static_conv_call(base, "toByte")
                }
                (Some(TypedArrayTag::I16), Some(ConstView::Int32(n))) => {
                    build_static_conv_call(Expr::Lit(Lit::Int64(i64::from(n as i16))), "toShort")
                }
                (Some(TypedArrayTag::I16), _) => {
                    let base = self
                        .expr_of_static_array_elem_const(ecid)
                        .unwrap_or(Expr::Lit(Lit::Int64(0)));
                    build_static_conv_call(base, "toShort")
                }
                (Some(TypedArrayTag::U16), Some(ConstView::Int32(n))) => {
                    build_static_conv_call(Expr::Lit(Lit::Int64(i64::from(n as u16))), "toChar")
                }
                (Some(TypedArrayTag::U16), _) => {
                    let base = self
                        .expr_of_static_array_elem_const(ecid)
                        .unwrap_or(Expr::Lit(Lit::Int64(0)));
                    build_static_conv_call(base, "toChar")
                }
                (Some(TypedArrayTag::I64 | TypedArrayTag::U64), _) => {
                    let base = self
                        .expr_of_static_array_elem_const(ecid)
                        .unwrap_or(Expr::Lit(Lit::Int64(0)));
                    if matches!(base, Expr::Lit(Lit::Int64(v)) if (i32::MIN as i64..=i32::MAX as i64).contains(&v))
                    {
                        build_static_conv_call(base, "toLong")
                    } else {
                        base
                    }
                }
                (Some(TypedArrayTag::F32), Some(ConstView::Number(bits))) => {
                    static_float32_expr((f64::from_bits(bits) as f32).to_bits())
                }
                (Some(TypedArrayTag::F32), Some(ConstView::Int32(n))) => {
                    static_float32_expr(((n as i32) as f32).to_bits())
                }
                (Some(TypedArrayTag::F64), Some(ConstView::Int32(n))) => {
                    Expr::Lit(Lit::Number(f64::from(n as i32).to_bits()))
                }
                _ => self
                    .expr_of_static_array_elem_const(ecid)
                    .unwrap_or(Expr::Lit(Lit::Undefined)),
            };
            elems.push(crate::expr::ArrayElem::Item(elem_expr));
        }
        let arr_expr = Expr::ArrayBuild { elements: elems };
        if tag == Some(TypedArrayTag::String) {
            Expr::TypeAs {
                expr: Box::new(arr_expr),
                ty: "FixedArray<string>".to_string(),
            }
        } else {
            arr_expr
        }
    }

    fn peel_nullable_checkcast_for_undef_pair(
        &self,
        lhs: ValueId,
        rhs: ValueId,
    ) -> (ValueId, ValueId) {
        let peel = |v: ValueId| -> ValueId {
            let cv = self.chase_mov_memo(v);
            if let Some(val) = self.module.value(cv)
                && let ValueDef::Inst(diid) = val.def
                && let Some(dinst) = self.module.inst(diid)
                && let Op::CheckCast {
                    val: inner,
                    non_null: false,
                    ..
                } = dinst.op
            {
                return inner;
            }
            v
        };
        if self.is_raw_null_undef_const(rhs) {
            (peel(lhs), rhs)
        } else if self.is_raw_null_undef_const(lhs) {
            (lhs, peel(rhs))
        } else {
            (lhs, rhs)
        }
    }

    fn is_receiver_verified_callable_carrier(&self, receiver: ValueId) -> bool {
        let mut cur = receiver;
        let mut visited: HashSet<ValueId> = HashSet::new();
        for _ in 0..32 {
            if !visited.insert(cur) {
                break;
            }
            let Some(val) = self.module.value(cur) else {
                break;
            };
            if let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(rcid)) = val.ty
                && crate::static_folds::is_verified_callable_carrier_class_with_reg(
                    self.module,
                    self.static_lambdas(),
                    rcid,
                )
            {
                return true;
            }
            if let ValueDef::Inst(iid) = val.def
                && let Some(inst) = self.module.inst(iid)
            {
                match inst.op {
                    Op::Mov { src }
                    | Op::CheckCast { val: src, .. }
                    | Op::StaticCast { src, .. }
                    | Op::EtsNullCheck { val: src } => {
                        cur = src;
                        continue;
                    }
                    _ => {}
                }
            }
            break;
        }
        false
    }

    fn is_static_varargs_call(&self, callee: FuncId, total_args_with_this: usize) -> bool {
        let Some(cfd) = self.module.func(callee) else {
            return false;
        };
        let is_static = cfd.modifiers.contains(erek_ir::Modifiers::STATIC);
        let visible_args = if is_static {
            total_args_with_this
        } else {
            total_args_with_this.saturating_sub(1)
        };
        if visible_args == 0 {
            return false;
        }
        let mname = sym_str(self.module, cfd.name);
        if let Some(n) = crate::static_folds::parse_invoke_r_arity(&mname)
            && visible_args == n + 1
            && crate::static_folds::is_verified_callable_invoke_r_func_with_reg(
                self.module,
                self.static_lambdas(),
                cfd,
            )
        {
            return true;
        }
        if cfd.modifiers.contains(erek_ir::Modifiers::VARARGS)
            || self
                .static_lambdas()
                .is_some_and(|r| r.rest_body_funcs.contains(&callee))
        {
            let sig_last = cfd.sig.as_ref().and_then(|s| s.param_tys.last());
            let param_last = cfd
                .params
                .last()
                .and_then(|&v| self.module.value(v))
                .map(|val| &val.ty);
            return (sig_last.is_some() || param_last.is_some())
                && sig_last.is_none_or(|t| {
                    crate::static_folds::is_static_varargs_trailing_ty(self.module, t)
                })
                && param_last.is_none_or(|t| {
                    crate::static_folds::is_static_varargs_trailing_ty(self.module, t)
                });
        }
        // External `std.core.Array.<ctor>(this, firstElem: T, ...elems: Array<T>)`
        // (`MethodItem`s on external stdlib classes carry empty `Modifiers` in `.abc`).
        if (cfd.kind == FunctionKind::Constructor || mname == "<ctor>")
            && total_args_with_this == 3
            && let Some(cls) = self.module.class(cfd.class_id)
        {
            let desc = sym_str(self.module, cls.descriptor);
            if matches!(desc.as_str(), "Lstd/core/Array;" | "Lescompat/Array;")
                && let Some(erek_ir::Ty::Static(erek_ir::StaticTy::Reference(p2_cid))) =
                    cfd.sig.as_ref().and_then(|s| s.param_tys.get(2))
                && let Some(p2_cls) = self.module.class(*p2_cid)
            {
                let p2_desc = sym_str(self.module, p2_cls.descriptor);
                if matches!(p2_desc.as_str(), "Lstd/core/Array;" | "Lescompat/Array;")
                    || p2_desc.starts_with('[')
                {
                    return true;
                }
            }
        }
        if !is_static
            && matches!(mname.as_str(), "log" | "info" | "warn" | "error" | "debug")
            && let Some(cls) = self.module.class(cfd.class_id)
            && sym_str(self.module, cls.descriptor) == "Lstd/core/Console;"
            && let Some(last_ty) = cfd.sig.as_ref().and_then(|s| s.param_tys.last())
            && let erek_ir::Ty::Static(erek_ir::StaticTy::Reference(last_cid)) = last_ty
            && let Some(last_cls) = self.module.class(*last_cid)
        {
            let last_desc = sym_str(self.module, last_cls.descriptor);
            if matches!(last_desc.as_str(), "Lstd/core/Array;" | "Lescompat/Array;")
                || last_desc.starts_with('[')
            {
                return true;
            }
        }
        false
    }
}

fn static_spread_arg(src: Expr) -> Expr {
    Expr::ArraySpread {
        dst: Box::new(Expr::SuperMarker),
        index: Box::new(Expr::SuperMarker),
        src: Box::new(src),
    }
}

fn expected_narrow_static_scalar(ty: Option<&erek_ir::Ty>) -> Option<erek_ir::StaticScalarTy> {
    use erek_ir::{DynPrim, StaticScalarTy, StaticTy, Ty};
    match ty? {
        Ty::Static(StaticTy::U1) | Ty::DynPrim(DynPrim::Bool) => Some(StaticScalarTy::U1),
        Ty::Static(StaticTy::I8) => Some(StaticScalarTy::I8),
        Ty::Static(StaticTy::U8) => Some(StaticScalarTy::U8),
        Ty::Static(StaticTy::I16) => Some(StaticScalarTy::I16),
        Ty::Static(StaticTy::U16) => Some(StaticScalarTy::U16),
        _ => None,
    }
}

enum StepProvShape {
    LeafExpr,
    DropChildrenEmpty,
    ConcatChildren,
    Wrap(crate::anchor::ExprProvKind),
    Wrap2(crate::anchor::ExprProvKind, crate::anchor::ExprProvKind),
    PropDynConstKey(crate::anchor::ProvNodeId),
    TestPropNamed(crate::anchor::ProvNodeId),
    CallIdentCallee(&'static str),
    AsyncGenResolve,
    CompareTrailingIdent(CmpOp, String),
    StaticNamedCall(crate::anchor::ProvNodeId),
    ShallowTemplate(Box<(Expr, Vec<crate::anchor::ProvNodeId>)>),
}

fn combine_step_prov_node(
    arena: &mut crate::anchor::ProvArena,
    built_expr: &Expr,
    step_origin: Option<crate::anchor::TrackedOrigin>,
    shape: StepProvShape,
    popped_children: &[crate::anchor::ProvNodeId],
) -> crate::anchor::ProvNodeId {
    use crate::anchor::{ExprProvKind, ProvNodeId, TrackedOrigin, TrackedProvItem};
    let folded = step_origin.map(TrackedOrigin::as_folded);
    match shape {
        StepProvShape::LeafExpr => arena.push_leaf_expr(built_expr, step_origin),
        StepProvShape::DropChildrenEmpty => ProvNodeId::EMPTY,
        StepProvShape::ConcatChildren => arena.list(None, popped_children),
        StepProvShape::Wrap(kind) => arena.list(
            Some(TrackedProvItem::Expr(kind, step_origin)),
            popped_children,
        ),
        StepProvShape::Wrap2(outer, inner) => {
            let inner_nid = arena.list(Some(TrackedProvItem::Expr(inner, folded)), popped_children);
            arena.parent1(TrackedProvItem::Expr(outer, step_origin), inner_nid)
        }
        StepProvShape::PropDynConstKey(key_prov) => {
            let obj_prov = popped_children
                .first()
                .copied()
                .unwrap_or(ProvNodeId::EMPTY);
            arena.parent2(
                TrackedProvItem::Expr(ExprProvKind::PropDyn, step_origin),
                obj_prov,
                key_prov,
            )
        }
        StepProvShape::TestPropNamed(left_prov) => {
            let right_prov = popped_children
                .first()
                .copied()
                .unwrap_or(ProvNodeId::EMPTY);
            arena.parent2(
                TrackedProvItem::Expr(ExprProvKind::Compare(CmpOp::In), step_origin),
                left_prov,
                right_prov,
            )
        }
        StepProvShape::CallIdentCallee(ident) => {
            let callee_nid = arena.leaf(TrackedProvItem::Ident(ident.to_string(), folded));
            let arg_nid = arena.list(None, popped_children);
            arena.parent2(
                TrackedProvItem::Expr(ExprProvKind::Call, step_origin),
                callee_nid,
                arg_nid,
            )
        }
        StepProvShape::AsyncGenResolve => {
            let val_prov = popped_children.get(1).copied().unwrap_or(ProvNodeId::EMPTY);
            arena.parent1(
                TrackedProvItem::Expr(ExprProvKind::AsyncGeneratorResolve, step_origin),
                val_prov,
            )
        }
        StepProvShape::CompareTrailingIdent(op, ty) => {
            let lhs_prov = popped_children
                .first()
                .copied()
                .unwrap_or(ProvNodeId::EMPTY);
            let rhs_prov = arena.leaf(TrackedProvItem::Ident(ty, folded));
            arena.parent2(
                TrackedProvItem::Expr(ExprProvKind::Compare(op), step_origin),
                lhs_prov,
                rhs_prov,
            )
        }
        StepProvShape::StaticNamedCall(callee_prov) => {
            let args_prov = arena.list(None, popped_children);
            arena.parent2(
                TrackedProvItem::Expr(ExprProvKind::Call, step_origin),
                callee_prov,
                args_prov,
            )
        }
        StepProvShape::ShallowTemplate(boxed) => {
            let (tpl, dup_fallbacks) = *boxed;
            arena.push_shallow_template(&tpl, step_origin, popped_children, &dup_fallbacks)
        }
    }
}

#[inline]
fn template_placeholder_expr(slot_idx: u32) -> Expr {
    Expr::Temp {
        value: ValueId::new(slot_idx),
        name: String::new(),
    }
}

fn build_static_three_way_cmp_expr(bop: erek_ir::StaticBinOp, left: Expr, right: Expr) -> Expr {
    let neg_one = || Expr::Unary {
        op: erek_ir::op::UnOp::Minus,
        operand: Box::new(Expr::Lit(Lit::Int64(1))),
    };
    match bop {
        erek_ir::StaticBinOp::FCmpg => Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::Less,
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
            }),
            then_expr: Box::new(neg_one()),
            else_expr: Box::new(Expr::Conditional {
                cond: Box::new(Expr::Compare {
                    op: CmpOp::Eq,
                    left: Box::new(left),
                    right: Box::new(right),
                }),
                then_expr: Box::new(Expr::Lit(Lit::Int64(0))),
                else_expr: Box::new(Expr::Lit(Lit::Int64(1))),
            }),
        },
        erek_ir::StaticBinOp::FCmpl => Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::Greater,
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
            }),
            then_expr: Box::new(Expr::Lit(Lit::Int64(1))),
            else_expr: Box::new(Expr::Conditional {
                cond: Box::new(Expr::Compare {
                    op: CmpOp::Eq,
                    left: Box::new(left),
                    right: Box::new(right),
                }),
                then_expr: Box::new(Expr::Lit(Lit::Int64(0))),
                else_expr: Box::new(neg_one()),
            }),
        },
        _ => Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::Less,
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
            }),
            then_expr: Box::new(neg_one()),
            else_expr: Box::new(Expr::Conditional {
                cond: Box::new(Expr::Compare {
                    op: CmpOp::Greater,
                    left: Box::new(left),
                    right: Box::new(right),
                }),
                then_expr: Box::new(Expr::Lit(Lit::Int64(1))),
                else_expr: Box::new(Expr::Lit(Lit::Int64(0))),
            }),
        },
    }
}

fn coerce_expr_to_static_bool_with_prov(mut e: Expr) -> (Expr, StepProvShape) {
    if matches!(
        e,
        Expr::Lit(Lit::Bool(_))
            | Expr::Compare { .. }
            | Expr::Logical { .. }
            | Expr::Unary {
                op: erek_ir::op::UnOp::LogicalNot
                    | erek_ir::op::UnOp::IsTrue
                    | erek_ir::op::UnOp::IsFalse,
                ..
            }
    ) {
        return (e, StepProvShape::ConcatChildren);
    }
    if let Expr::Conditional {
        cond,
        then_expr,
        else_expr,
    } = &mut e
    {
        match (then_expr.as_ref(), else_expr.as_ref()) {
            (Expr::Lit(Lit::Int64(1)), Expr::Lit(Lit::Int64(0))) => {
                let taken = std::mem::replace(cond.as_mut(), Expr::SuperMarker);
                return (taken, StepProvShape::ConcatChildren);
            }
            (Expr::Lit(Lit::Int64(0)), Expr::Lit(Lit::Int64(1))) => {
                let taken = std::mem::replace(cond.as_mut(), Expr::SuperMarker);
                return (
                    Expr::Unary {
                        op: erek_ir::op::UnOp::LogicalNot,
                        operand: Box::new(taken),
                    },
                    StepProvShape::Wrap(crate::anchor::ExprProvKind::Unary(
                        erek_ir::op::UnOp::LogicalNot,
                    )),
                );
            }
            _ => {}
        }
    }
    (
        Expr::Compare {
            op: CmpOp::NotEq,
            left: Box::new(e),
            right: Box::new(Expr::Lit(Lit::Int64(0))),
        },
        StepProvShape::Wrap(crate::anchor::ExprProvKind::Compare(CmpOp::NotEq)),
    )
}

enum RecStep {
    Val(ValueId),
    ValCoerceBool(ValueId),
    PushExpr(Expr),
    WrapTopAsSpread,
    CoerceTopToBool,
    Inst(InstId, Op),
    PopInline(InstId),
    BuildBinary(erek_ir::op::BinOp),
    BuildUnary(erek_ir::op::UnOp),
    BuildCompare(CmpOp),
    BuildPropName {
        name: String,
        dot_legal: bool,
    },
    BuildPropDynConstKey(Box<Expr>),
    BuildPropIndex,
    BuildPropDyn,
    BuildDeletePropDyn,
    BuildTestPropNamed(Box<Expr>),
    BuildIterResultObj,
    BuildIter {
        op: IterOp,
        status: NodeStatus,
    },
    BuildDynamicImport,
    BuildRequireModule,
    BuildCall {
        has_this: bool,
        arg_count: usize,
        kind: CallKind,
        super_callee: bool,
    },
    BuildSplitRecordStub(usize),
    BuildClosure {
        body: FuncId,
        name: String,
        kind: FunctionKind,
        cap_names: Vec<String>,
    },
    BuildClassWithHeritage {
        ctor: FuncId,
        name: String,
        member_buffer: ConstId,
        members: Vec<crate::expr::ClassMember>,
        sendable: bool,
    },
    BuildPrivate {
        name: String,
        test: bool,
    },
    BuildCreateGenerator,
    BuildYield,
    BuildGenDriver(bool),
    BuildAwait(bool),
    BuildAsyncDriver(bool),
    BuildAsyncGenResolve,
    BuildSuperDyn,
    BuildArraySpread,
    BuildRestObject(usize),
    BuildStaticThreeWayCmp(erek_ir::StaticBinOp),
    BuildStaticCast {
        from: erek_ir::StaticScalarTy,
        to: erek_ir::StaticScalarTy,
    },
    BuildUnsignedCmpOperand {
        bit_width: u8,
        src_is_64: bool,
    },
    BuildTypeAs {
        ty: String,
        collapse_same_ty: bool,
    },
    BuildNonNull,
    BuildStaticInstanceOf(String),
    BuildStaticNewArray {
        elem_ty: String,
        extra_dims: usize,
    },
    BuildStaticMemberCall {
        name: String,
        dot_legal: bool,
        arg_count: usize,
    },
    BuildStaticNamedCall {
        callee: Box<Expr>,
        arg_count: usize,
    },
    BuildStaticInvokeReceiverCall {
        arg_count: usize,
    },
    BuildEtsIsTrue,
    BuildEtsIsNullValue,
    BuildEtsAsync {
        kind: erek_ir::EtsAsyncKind,
        is_null_sentinel: bool,
    },
    BuildFallback {
        op: &'static str,
        note: &'static str,
        count: usize,
    },
}

struct PairedThreeWayCmp {
    cmp_op: CmpOp,
    negate_outer: bool,
    unsigned_bit_width: Option<u8>,
    lhs: ValueId,
    rhs: ValueId,
}

const fn map_static_bin_op(op: erek_ir::StaticBinOp) -> Option<erek_ir::op::BinOp> {
    use erek_ir::StaticBinOp::*;
    use erek_ir::op::BinOp;
    Some(match op {
        Add => BinOp::Add,
        Sub => BinOp::Sub,
        Mul => BinOp::Mul,
        Div | UDiv => BinOp::Div,
        Rem | URem => BinOp::Mod,
        Shl => BinOp::Shl,
        Ashr => BinOp::Ashr,
        Shr => BinOp::Shr,
        BitAnd => BinOp::BitAnd,
        BitOr => BinOp::BitOr,
        BitXor => BinOp::BitXor,
        Cmp | UCmp | FCmpg | FCmpl => return None,
    })
}

const fn map_static_cmp_op(op: erek_ir::StaticCmpOp) -> CmpOp {
    use erek_ir::StaticCmpOp::*;
    match op {
        Eq => CmpOp::Eq,
        Ne => CmpOp::NotEq,
        Lt => CmpOp::Less,
        Le => CmpOp::LessEq,
        Gt => CmpOp::Greater,
        Ge => CmpOp::GreaterEq,
    }
}

const fn swap_static_cmp_op(op: erek_ir::StaticCmpOp) -> erek_ir::StaticCmpOp {
    use erek_ir::StaticCmpOp::*;
    match op {
        Eq => Eq,
        Ne => Ne,
        Lt => Gt,
        Le => Ge,
        Gt => Lt,
        Ge => Le,
    }
}

fn static_conv_method(to: erek_ir::StaticScalarTy) -> &'static str {
    use erek_ir::StaticScalarTy::*;
    match to {
        I8 | U8 => "toByte",
        I16 => "toShort",
        U16 => "toChar",
        I32 | U32 | U1 => "toInt",
        I64 | U64 => "toLong",
        F32 => "toFloat",
        F64 => "toDouble",
    }
}

fn build_static_conv_call(expr: Expr, method: &str) -> Expr {
    Expr::Call {
        callee: Box::new(Expr::PropName {
            object: Box::new(expr),
            name: method.to_string(),
            dot_legal: true,
        }),
        this: None,
        args: Vec::new(),
        kind: CallKind::Direct,
    }
}

pub(crate) fn static_float32_expr(bits: u32) -> Expr {
    let v = f32::from_bits(bits);
    if v.is_finite() && v.is_sign_negative() {
        Expr::Unary {
            op: erek_ir::op::UnOp::Minus,
            operand: Box::new(Expr::Ident(crate::consts::render_static_float32(
                bits & 0x7FFF_FFFF,
            ))),
        }
    } else {
        Expr::Ident(crate::consts::render_static_float32(bits))
    }
}

pub(super) const fn is_multi_ref_static_cast(
    from: erek_ir::StaticScalarTy,
    to: erek_ir::StaticScalarTy,
) -> bool {
    use erek_ir::StaticScalarTy::*;
    matches!((from, to), (U64, F32 | F64) | (F32 | F64, U32 | U64))
}

#[inline]
fn is_i32_range_int_lit_for_u64_cast(src_expr: &Expr) -> bool {
    match src_expr {
        Expr::Lit(Lit::Int64(n)) => (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(n),
        Expr::Lit(Lit::UInt64(u)) => {
            (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&(*u as i64))
        }
        _ => false,
    }
}

fn build_static_cast_expr_ex(
    from: erek_ir::StaticScalarTy,
    to: erek_ir::StaticScalarTy,
    src_expr: Expr,
    widen_i32_lit: bool,
) -> Expr {
    use erek_ir::StaticScalarTy::*;
    if to == U1 {
        let zero = match from {
            F32 => static_float32_expr(0.0_f32.to_bits()),
            F64 => Expr::Lit(Lit::Number(0.0_f64.to_bits())),
            _ => Expr::Lit(Lit::Int64(0)),
        };
        return Expr::Compare {
            op: CmpOp::NotEq,
            left: Box::new(src_expr),
            right: Box::new(zero),
        };
    }
    if from == U1 {
        let base = Expr::Conditional {
            cond: Box::new(src_expr),
            then_expr: Box::new(Expr::Lit(Lit::Int64(1))),
            else_expr: Box::new(Expr::Lit(Lit::Int64(0))),
        };
        return if matches!(to, I32 | U32) {
            base
        } else {
            build_static_conv_call(base, static_conv_method(to))
        };
    }
    if from == U8 && matches!(to, I16 | U16 | I32 | U32 | I64 | U64 | F32 | F64) {
        let masked = Expr::Binary {
            op: erek_ir::op::BinOp::BitAnd,
            left: Box::new(build_static_conv_call(src_expr, "toInt")),
            right: Box::new(Expr::Lit(Lit::Int64(255))),
        };
        return if matches!(to, I32 | U32) {
            masked
        } else {
            build_static_conv_call(masked, static_conv_method(to))
        };
    }
    if from == U32 && matches!(to, I64 | U64 | F32 | F64) {
        let masked = Expr::Binary {
            op: erek_ir::op::BinOp::BitAnd,
            left: Box::new(build_static_conv_call(src_expr, "toLong")),
            right: Box::new(Expr::Lit(Lit::Int64(0xFFFF_FFFF))),
        };
        return if matches!(to, I64 | U64) {
            masked
        } else {
            build_static_conv_call(masked, static_conv_method(to))
        };
    }
    if from == U64 && matches!(to, F32 | F64) {
        // In ArkTS 1.2, `u64` values occupy signed `long` (`i64`) storage. When bit 63
        // is set (`x < 0`), `((x >>> 1) | (x & 1))` shifts into `[2^62, 2^63)` while
        // preserving the exact IEEE-754 sticky bit for round-to-nearest-even before
        // scaling by `2.0`. Ensure `i32`-range integer literals widen to 64-bit `long`
        // before `>>> 1`.
        let src_long = if widen_i32_lit {
            let normalized = match src_expr {
                Expr::Lit(Lit::UInt64(u)) => Expr::Lit(Lit::Int64(u as i64)),
                other => other,
            };
            build_static_conv_call(normalized, "toLong")
        } else {
            src_expr
        };
        let conv = static_conv_method(to);
        let two = if to == F32 {
            static_float32_expr(2.0_f32.to_bits())
        } else {
            Expr::Lit(Lit::Number(2.0_f64.to_bits()))
        };
        let half_sticky = Expr::Binary {
            op: erek_ir::op::BinOp::BitOr,
            left: Box::new(Expr::Binary {
                op: erek_ir::op::BinOp::Shr,
                left: Box::new(src_long.clone()),
                right: Box::new(Expr::Lit(Lit::Int64(1))),
            }),
            right: Box::new(Expr::Binary {
                op: erek_ir::op::BinOp::BitAnd,
                left: Box::new(src_long.clone()),
                right: Box::new(Expr::Lit(Lit::Int64(1))),
            }),
        };
        let high_branch = Expr::Binary {
            op: erek_ir::op::BinOp::Mul,
            left: Box::new(build_static_conv_call(half_sticky, conv)),
            right: Box::new(two),
        };
        return Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::Less,
                left: Box::new(src_long.clone()),
                right: Box::new(Expr::Lit(Lit::Int64(0))),
            }),
            then_expr: Box::new(high_branch),
            else_expr: Box::new(build_static_conv_call(src_long, conv)),
        };
    }
    if matches!(from, F32 | F64) && to == U32 {
        // `static_core` `f32tou32` / `f64tou32` round toward zero, clamp `< 0` and
        // `NaN` to `0`, clamp `>= u32::MAX` (`4294967296.0f` for `f32`, `4294967295.0`
        // for `f64`) to `0xFFFF_FFFF` (`-1` in signed `int` storage), and convert
        // `(0, u32::MAX)` via `.toLong().toInt()` without saturating at `i32::MAX`.
        let (upper, zero) = if from == F32 {
            (
                static_float32_expr(4_294_967_296.0_f32.to_bits()),
                static_float32_expr(0.0_f32.to_bits()),
            )
        } else {
            (
                Expr::Lit(Lit::Number(4_294_967_295.0_f64.to_bits())),
                Expr::Lit(Lit::Number(0.0_f64.to_bits())),
            )
        };
        let in_range =
            build_static_conv_call(build_static_conv_call(src_expr.clone(), "toLong"), "toInt");
        return Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::GreaterEq,
                left: Box::new(src_expr.clone()),
                right: Box::new(upper),
            }),
            then_expr: Box::new(Expr::Lit(Lit::Int64(-1))),
            else_expr: Box::new(Expr::Conditional {
                cond: Box::new(Expr::Compare {
                    op: CmpOp::Greater,
                    left: Box::new(src_expr),
                    right: Box::new(zero),
                }),
                then_expr: Box::new(in_range),
                else_expr: Box::new(Expr::Lit(Lit::Int64(0))),
            }),
        };
    }
    if matches!(from, F32 | F64) && to == U64 {
        // `static_core` `f32tou64` / `f64tou64` round toward zero into 64-bit unsigned
        // range `[0, 2^64 - 1]` (stored in signed `long` bits):
        // - `x >= 2^64` -> `0xFFFF_FFFF_FFFF_FFFF` (`(-1).toLong()`)
        // - `2^63 <= x < 2^64` -> `((x - 2^63).toLong() ^ Long.MIN_VALUE)` (exact by Sterbenz's lemma)
        // - `0 < x < 2^63` -> `x.toLong()`
        // - `x <= 0` or `NaN` -> `(0).toLong()`
        let (two_pow_64, two_pow_63_a, two_pow_63_b, zero) = if from == F32 {
            let p63 = 9_223_372_036_854_775_808.0_f32.to_bits();
            (
                static_float32_expr(18_446_744_073_709_551_616.0_f32.to_bits()),
                static_float32_expr(p63),
                static_float32_expr(p63),
                static_float32_expr(0.0_f32.to_bits()),
            )
        } else {
            let p63 = 9_223_372_036_854_775_808.0_f64.to_bits();
            (
                Expr::Lit(Lit::Number(18_446_744_073_709_551_616.0_f64.to_bits())),
                Expr::Lit(Lit::Number(p63)),
                Expr::Lit(Lit::Number(p63)),
                Expr::Lit(Lit::Number(0.0_f64.to_bits())),
            )
        };
        let cond_ge_2p64 = Expr::Compare {
            op: CmpOp::GreaterEq,
            left: Box::new(src_expr.clone()),
            right: Box::new(two_pow_64),
        };
        let cond_ge_2p63 = Expr::Compare {
            op: CmpOp::GreaterEq,
            left: Box::new(src_expr.clone()),
            right: Box::new(two_pow_63_a),
        };
        let high_half = Expr::Binary {
            op: erek_ir::op::BinOp::BitXor,
            left: Box::new(build_static_conv_call(
                Expr::Binary {
                    op: erek_ir::op::BinOp::Sub,
                    left: Box::new(src_expr.clone()),
                    right: Box::new(two_pow_63_b),
                },
                "toLong",
            )),
            right: Box::new(Expr::Lit(Lit::Int64(i64::MIN))),
        };
        let low_half = Expr::Conditional {
            cond: Box::new(Expr::Compare {
                op: CmpOp::Greater,
                left: Box::new(src_expr.clone()),
                right: Box::new(zero),
            }),
            then_expr: Box::new(build_static_conv_call(src_expr, "toLong")),
            else_expr: Box::new(build_static_conv_call(Expr::Lit(Lit::Int64(0)), "toLong")),
        };
        return Expr::Conditional {
            cond: Box::new(cond_ge_2p64),
            then_expr: Box::new(build_static_conv_call(Expr::Lit(Lit::Int64(-1)), "toLong")),
            else_expr: Box::new(Expr::Conditional {
                cond: Box::new(cond_ge_2p63),
                then_expr: Box::new(high_half),
                else_expr: Box::new(low_half),
            }),
        };
    }
    if matches!(from, F32 | F64) && to == U16 {
        return build_static_conv_call(build_static_conv_call(src_expr, "toInt"), "toChar");
    }
    build_static_conv_call(src_expr, static_conv_method(to))
}

fn build_unsigned_cmp_operand_expr(bit_width: u8, src_is_64: bool, src_expr: Expr) -> Expr {
    match bit_width {
        0..=8 => Expr::Binary {
            op: erek_ir::op::BinOp::BitAnd,
            left: Box::new(build_static_conv_call(src_expr, "toInt")),
            right: Box::new(Expr::Lit(Lit::Int64(255))),
        },
        9..=16 => Expr::Binary {
            op: erek_ir::op::BinOp::BitAnd,
            left: Box::new(build_static_conv_call(src_expr, "toInt")),
            right: Box::new(Expr::Lit(Lit::Int64(65_535))),
        },
        17..=32 => Expr::Binary {
            op: erek_ir::op::BinOp::BitAnd,
            left: Box::new(build_static_conv_call(src_expr, "toLong")),
            right: Box::new(Expr::Lit(Lit::Int64(0xFFFF_FFFF))),
        },
        _ => {
            let base = if src_is_64 {
                src_expr
            } else {
                build_static_conv_call(src_expr, "toLong")
            };
            Expr::Binary {
                op: erek_ir::op::BinOp::BitXor,
                left: Box::new(base),
                right: Box::new(Expr::Lit(Lit::Int64(i64::MIN))),
            }
        }
    }
}

fn is_stdlib_error_class(module: &Module, cid: erek_ir::ClassId) -> bool {
    let Some(cls) = module.class(cid) else {
        return false;
    };
    let desc = sym_str(module, cls.descriptor);
    (desc.starts_with("Lstd/core/") || desc.starts_with("Lescompat/")) && desc.ends_with("Error;")
}

/// Strip generic type arguments (like `<Any>`) when referencing a class as a
/// static-method receiver (`Promise.resolve(...)`, `Array.from(...)`).
pub(super) fn static_call_owner_name_with_table(
    module: &Module,
    static_names: Option<&crate::static_folds::StaticNameTable>,
    static_lambdas: Option<&crate::static_folds::StaticLambdaRegistry>,
    owner_cid: erek_ir::ClassId,
    owner_desc: &str,
) -> String {
    match owner_desc {
        "Lstd/core/Array;" | "Lescompat/Array;" => "Array".to_string(),
        "Lstd/core/Promise;" | "Lescompat/Promise;" => "Promise".to_string(),
        "Lstd/core/Set;" | "Lescompat/Set;" => "Set".to_string(),
        "Lstd/core/Map;" | "Lescompat/Map;" => "Map".to_string(),
        "Lstd/core/String;" => "String".to_string(),
        "Lstd/core/BigInt;" => "BigInt".to_string(),
        _ => {
            let formatted = match static_names {
                Some(t) => t.format_class_ty(module, owner_cid),
                None => crate::static_folds::format_static_class_ty_for_reg(
                    module,
                    static_lambdas,
                    owner_cid,
                ),
            };
            match formatted.find('<') {
                Some(pos) => formatted[..pos].to_string(),
                None => formatted,
            }
        }
    }
}

/// Chase `Mov` passthroughs to the underlying definition (`O(hops)` time, `O(1)` space, cycle-safe).
#[inline]
pub(crate) fn chase_mov(module: &Module, v: ValueId) -> ValueId {
    erek_ir::peel_movs(module, v)
}

/// Resolve a value to the constant it loads, if any.
pub(crate) fn const_id_of(module: &Module, v: ValueId) -> Option<ConstId> {
    match module.value(v)?.def {
        ValueDef::Const(cid) => Some(cid),
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(cid) => Some(*cid),
            _ => None,
        },
        _ => None,
    }
}
