//! Function, class, method, and TypeScript signature emission.

use super::*;

#[derive(Clone, Debug)]
pub(crate) enum TailMethodKey {
    Name(String),
    Computed(Expr),
}

#[derive(Clone, Debug)]
pub(crate) enum ClassTailItem {
    Method {
        is_static: bool,
        key: TailMethodKey,
        kind_override: Option<FunctionKind>,
        func: FuncId,
    },
    StaticBlock(FuncId),
    InstanceInit {
        ctor_callee_name: String,
        func: FuncId,
    },
    PrivateMethodBind {
        var_name: String,
        closure: Expr,
        func: FuncId,
    },
}

impl<'m> Emitter<'m> {
    fn should_emit_use_strict(&self, func: FuncId, rf: &RecoveredFunc) -> bool {
        self.module
            .func(func)
            .is_some_and(|fd| fd.modifiers.contains(erek_ir::Modifiers::STRICT))
            && rf.params[rf.hidden_params.min(rf.params.len())..]
                .iter()
                .all(|p| !p.starts_with("..."))
            && self.default_param_split_index(rf).is_none()
    }

    fn should_emit_use_concurrent(&self, func: FuncId) -> bool {
        self.current_dialect != erek_ir::Dialect::StaticArkTS
            && self
                .module
                .func(func)
                .is_some_and(|fd| fd.modifiers.contains(erek_ir::Modifiers::CONCURRENT))
            && func_has_no_outer_lex_captures(self.module, func)
    }

    fn default_param_split_index(&self, rf: &RecoveredFunc) -> Option<usize> {
        if self.current_dialect == erek_ir::Dialect::StaticArkTS
            || self
                .module
                .func(rf.func)
                .is_some_and(|f| self.module.func_dialect(f) == erek_ir::Dialect::StaticArkTS)
        {
            return None;
        }
        let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
        let expected = match self.index {
            Some(idx) => idx.expected_length_of(rf.func),
            None => lookup_expected_length_unindexed(self.module, rf.func),
        }? as usize;
        if expected < visible.len()
            && !visible[expected].starts_with("...")
            && !func_uses_arguments(self.module, rf.func)
            && func_has_default_guard_for_param(self.module, rf.func, rf.hidden_params + expected)
        {
            Some(expected)
        } else {
            None
        }
    }

    /// Returns the (legalized, minted) emitted name and the raw name.
    pub(crate) fn emit_top_level_function(
        &mut self,
        func: FuncId,
        out: &mut String,
    ) -> TopLevelSugarEmit {
        if self.opts.has_sugar_extension()
            && let Some(ext) = self.opts.extension.clone()
        {
            let start = out.len();
            let mark = self.anchors.len();
            if let Some(sugar) = ext.try_emit_top_level_func(self, func, out) {
                if out.len() > start {
                    self.ensure_extension_header_anchor(out, start, mark, func);
                }
                self.pending_ext_cursor = None;
                self.fn_names.reserve(&sugar.emitted_name);
                return sugar;
            }
        }
        let is_module_init = self.module.func(func).is_some_and(|fd| {
            fd.role.is_module_init() || sym_str(self.module, fd.name) == "func_main_0"
        });
        let (rf, mut body, func_cursor) = self.take_func_nodes_and_cursor(func, true);
        self.pending_ext_cursor = None;
        if is_module_init && (self.opts.ts || self.opts.has_sugar_extension()) {
            self.hoist_module_stored_enums(&mut body, out);
        }
        let dec_plan = if self.opts.ts && !self.opts.has_sugar_extension() {
            let mut plan = crate::decorators::extract_ts_decorators(&body, &[]);
            plan.retain_claimed_in_module_with_index(self.module, self.index, &body);
            if !plan.is_empty() {
                plan.strip_consumed(&mut body);
            }
            plan
        } else {
            crate::decorators::ClassDecoratorPlan::default()
        };
        let mut suppressed_fn_lets = dec_plan.dead_helpers;
        if self.opts.ts || self.opts.has_sugar_extension() {
            suppressed_fn_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                &body,
                &self.ts_enums,
            ));
        }
        let class_tails = if self.current_dialect != erek_ir::Dialect::StaticArkTS
            && !self.opts.has_sugar_extension()
        {
            extract_class_tails(self.module, self.index, &mut body)
        } else {
            BTreeMap::new()
        };
        self.stats.functions += 1;
        self.current_fn_has_fallback = false;
        self.current_kind = rf.kind;
        let raw = rf.name.clone();
        let mint_base = match crate::legalize::unmangle_es2abc_name(&raw) {
            Some("") => "anon",
            Some(s) => s,
            None => &raw,
        };
        let name = self.fn_names.mint(mint_base);
        let EmittedParamsRet {
            params,
            ret_annotation: ret,
        } = self.params_ret(&rf);
        let keyword = fn_decl_keyword(rf.kind);
        if rf.kind == FunctionKind::Constructor {
            out.push_str("/* constructor outside a class context (data shape) */\n");
        }
        self.hoisted = escaped_temps(&body);
        let as_const_expr =
            self.opts.call_entry && is_module_init && !self.opts.has_sugar_extension();
        let hdr_start = out.len();
        if as_const_expr {
            out.push_str(&format!("const {name} = {keyword}({params}){ret} {{\n"));
        } else {
            out.push_str(&format!("{keyword} {name}({params}){ret} {{\n"));
        }
        self.record_anchor_in_buf(
            out,
            hdr_start,
            out.len(),
            crate::anchor::AnchorTarget::Function(func),
            crate::anchor::AnchorPrecision::FunctionHeader,
            true,
        );
        if self.should_emit_use_concurrent(func) {
            out.push_str("  \"use concurrent\";\n");
        } else if self.should_emit_use_strict(func, &rf) {
            out.push_str("  \"use strict\";\n");
        }
        let ldecls = lex_decls(&body, &rf.params);
        for d in &ldecls {
            if !suppressed_fn_lets.contains(d) {
                out.push_str(&format!("  let {d};\n"));
            }
        }
        let extra_lex =
            self.own_child_only_lex_decls(func, &rf.params, &body, &ldecls, &self.prepared);
        for d in extra_lex {
            if !suppressed_fn_lets.contains(&d) {
                out.push_str(&format!("  let {d};\n"));
            }
        }
        for h in self.hoisted.clone() {
            if self.is_hoisted_sugar_component(&body, &h) {
                continue;
            }
            out.push_str(&format!(
                "  var {h}; /* hoisted temp: used outside its def's block */\n"
            ));
        }
        let prev_decorators = std::mem::replace(&mut self.active_ts_decorators, dec_plan.classes);
        let prev_tails = std::mem::replace(&mut self.active_class_tails, class_tails);
        let pushed_cursor = if let Some(cur) = func_cursor {
            self.anchor_cursors.push(cur);
            true
        } else {
            false
        };
        self.emitting_funcs.insert(func);
        self.emit_nodes(&body, 1, out);
        self.emitting_funcs.remove(&func);
        if pushed_cursor {
            self.anchor_cursors.pop();
        }
        self.active_class_tails = prev_tails;
        self.active_ts_decorators = prev_decorators;
        if as_const_expr {
            out.push_str("};\n");
        } else {
            out.push_str("}\n");
        }
        if self.current_fn_has_fallback {
            self.stats.functions_with_fallbacks += 1;
        }
        TopLevelSugarEmit {
            emitted_name: name,
            raw_name: raw,
        }
    }

    fn hoist_module_stored_enums(&self, body: &mut Vec<SNode>, out: &mut String) {
        if self.ts_enums.is_empty() {
            return;
        }
        for node in body.iter_mut() {
            if let SNode::Stmts(leaves) = node {
                leaves.retain(|leaf| {
                    if let Some(fid) = crate::ts_enum::match_enum_marker_leaf(leaf)
                        && let Some(decl) = self.ts_enums.get(&fid)
                        && decl.storage == crate::ts_enum::TsEnumStorage::ModuleStore
                        && stmt::emit_ts_enum_decl(self.module, decl, "", out)
                    {
                        return false;
                    }
                    true
                });
            }
        }
        body.retain(|n| !matches!(n, SNode::Stmts(ls) if ls.is_empty()));
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "inline function entry threads func id, indent, style, inline pool, cursor override, decorator plan, task stack, and output"
    )]
    pub(in crate::emit) fn step_enter_inline_func<'b>(
        &mut self,
        func: FuncId,
        indent: usize,
        style: InlineHeaderStyle,
        inline_pool: &'b BTreeMap<FuncId, PreparedFunc>,
        subst_body: Option<&'b [SNode]>,
        subst_params: Option<&'b [String]>,
        subst_cursor: Option<crate::anchor::FuncAnchorCursor>,
        budget_exceeded_fallback: bool,
        extra_hidden_params: usize,
        prev_inline_instance: u32,
        inline_dec_plan: Option<&'b crate::decorators::ClassDecoratorPlan>,
        dec_scope: &mut stmt::TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        let hdr_start = style
            .header_start
            .or_else(|| self.pending_inline_header_starts.pop())
            .unwrap_or(out.len());
        let body_pad = "  ".repeat(indent);
        if !self.emitting_funcs.insert(func) {
            *self
                .stats
                .fallback_comments
                .entry("DefineFunc(cycle)")
                .or_insert(0) += 1;
            self.current_fn_has_fallback = true;
            let owned_rf;
            let rf_ref = match inline_pool.get(&func) {
                Some(p) => &p.rf,
                None => {
                    owned_rf = crate::recover::recover_func(self.module, func);
                    &owned_rf
                }
            };
            let EmittedParamsRet {
                params,
                ret_annotation: mut ret,
            } = if self.current_dialect == erek_ir::Dialect::StaticArkTS {
                self.format_static_params_ret_ex(rf_ref, style.arrow, false)
            } else {
                self.params_ret(rf_ref)
            };
            if style.drop_ret_ty {
                ret.clear();
            }
            if style.open_paren {
                out.push('(');
            }
            out.push_str(&params);
            out.push(')');
            out.push_str(&ret);
            out.push_str(if style.arrow { " => {\n" } else { " {\n" });
            self.record_anchor_in_buf(
                out,
                hdr_start,
                out.len(),
                crate::anchor::AnchorTarget::Function(func),
                crate::anchor::AnchorPrecision::FunctionHeader,
                true,
            );
            out.push_str(&format!(
                "{body_pad}/* fallback DefineFunc(cycle): cyclic inline function reference fn#{} */\n",
                func.index()
            ));
            out.push_str(&style.closing);
            return;
        }

        let Some(p) = inline_pool.get(&func) else {
            *self
                .stats
                .fallback_comments
                .entry("InlinePoolMiss")
                .or_insert(0) += 1;
            self.current_fn_has_fallback = true;
            let owned_rf = match self.index {
                Some(idx) => crate::recover::recover_func_with_index(self.module, func, idx),
                None => crate::recover::recover_func(self.module, func),
            };
            let EmittedParamsRet {
                params,
                ret_annotation: mut ret,
            } = if self.current_dialect == erek_ir::Dialect::StaticArkTS {
                self.format_static_params_ret_ex(&owned_rf, style.arrow, false)
            } else {
                self.params_ret(&owned_rf)
            };
            if style.drop_ret_ty {
                ret.clear();
            }
            if style.open_paren {
                out.push('(');
            }
            out.push_str(&params);
            out.push(')');
            out.push_str(&ret);
            out.push_str(if style.arrow { " => {\n" } else { " {\n" });
            self.record_anchor_in_buf(
                out,
                hdr_start,
                out.len(),
                crate::anchor::AnchorTarget::Function(func),
                crate::anchor::AnchorPrecision::FunctionHeader,
                true,
            );
            out.push_str(&format!(
                "{body_pad}/* fallback InlinePoolMiss: missing prepared inline function fn#{} */\n",
                func.index()
            ));
            out.push_str(&style.closing);
            self.emitting_funcs.remove(&func);
            return;
        };
        self.stats.function_bodies += 1;
        if budget_exceeded_fallback {
            *self
                .stats
                .fallback_comments
                .entry("StaticClosureSubst(budget)")
                .or_insert(0) += 1;
            self.current_fn_has_fallback = true;
        } else {
            self.stats.structure =
                merge_struct_stats(std::mem::take(&mut self.stats.structure), &p.struct_stats);
            self.stats.folds =
                merge_fold_stats(std::mem::take(&mut self.stats.folds), &p.fold_stats);
        }

        let active_body: &'b [SNode] = subst_body.unwrap_or(&p.body);
        let active_params: &[String] = subst_params.unwrap_or(&p.rf.params);
        let EmittedParamsRet {
            params,
            ret_annotation: mut ret,
        } = if self.current_dialect == erek_ir::Dialect::StaticArkTS {
            let mut rf_clone;
            let need_extra_hidden = self.index.is_none() && extra_hidden_params > 0;
            let rf_ref = if subst_params.is_some() || need_extra_hidden {
                rf_clone = p.rf.clone();
                if let Some(sp) = subst_params {
                    rf_clone.params = sp.to_vec();
                }
                if need_extra_hidden {
                    rf_clone.hidden_params = rf_clone
                        .hidden_params
                        .saturating_add(extra_hidden_params)
                        .min(rf_clone.params.len());
                }
                &rf_clone
            } else {
                &p.rf
            };
            let force_void = style.arrow
                && !matches!(rf_ref.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                && !crate::static_folds::is_static_async_func_with_reg(
                    self.module,
                    self.index.map(|ix| &ix.static_lambdas),
                    func,
                )
                && super::static_arkts::is_static_arrow_declared_ret_erased_object(
                    self.module,
                    func,
                )
                && super::static_arkts::is_static_arrow_body_pure_void(active_body);
            self.format_static_params_ret_ex(rf_ref, style.arrow, force_void)
        } else {
            self.params_ret(&p.rf)
        };
        if style.drop_ret_ty {
            ret.clear();
        }
        if style.open_paren {
            out.push('(');
        }
        out.push_str(&params);
        out.push(')');
        out.push_str(&ret);
        out.push_str(if style.arrow { " => {\n" } else { " {\n" });
        self.record_anchor_in_buf(
            out,
            hdr_start,
            out.len(),
            crate::anchor::AnchorTarget::Function(func),
            crate::anchor::AnchorPrecision::FunctionHeader,
            true,
        );
        if self.sendable_directive_ctors.contains(&func) {
            out.push_str(&format!("{body_pad}\"use sendable\";\n"));
        } else if self.should_emit_use_concurrent(func) {
            out.push_str(&format!("{body_pad}\"use concurrent\";\n"));
        } else if self.class_depth == 0 && self.should_emit_use_strict(func, &p.rf) {
            out.push_str(&format!("{body_pad}\"use strict\";\n"));
        }

        let mut suppressed_fn_lets = inline_dec_plan
            .map(|d| d.dead_helpers.clone())
            .unwrap_or_default();
        if self.opts.ts || self.opts.has_sugar_extension() {
            suppressed_fn_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                active_body,
                &self.ts_enums,
            ));
        }
        let next_dec_scope = stmt::TsDecoratorScope::new(
            inline_dec_plan.map(|d| &d.classes),
            active_body,
            active_params,
        );
        let prev_kind = std::mem::replace(&mut self.current_kind, p.rf.kind);
        let static_hoisted_decls = if self.current_dialect == erek_ir::Dialect::StaticArkTS {
            let esc = escaped_temps(active_body);
            Some(super::static_arkts::collect_static_hoisted_decls(
                self.module,
                self.static_names.as_deref(),
                func,
                active_body,
                &esc,
            ))
        } else {
            None
        };
        let next_hoisted = match &static_hoisted_decls {
            Some((set, _)) => set.clone(),
            None => escaped_temps(active_body),
        };
        let prev_hoisted = std::mem::replace(&mut self.hoisted, next_hoisted);
        let prev_dec_scope = std::mem::replace(dec_scope, next_dec_scope);
        let ldecls = lex_decls(active_body, active_params);
        for d in &ldecls {
            if !suppressed_fn_lets.contains(d) {
                out.push_str(&format!("{body_pad}let {d};\n"));
            }
        }
        if !budget_exceeded_fallback {
            let extra_lex = self.own_child_only_lex_decls(
                func,
                active_params,
                active_body,
                &ldecls,
                inline_pool,
            );
            for d in extra_lex {
                if !suppressed_fn_lets.contains(&d) {
                    out.push_str(&format!("{body_pad}let {d};\n"));
                }
            }
        }
        if let Some((_, decls)) = static_hoisted_decls {
            for (h, ty_opt, init_opt) in decls {
                if self.is_hoisted_sugar_component(active_body, &h) {
                    continue;
                }
                match (ty_opt, init_opt) {
                    (Some(ty_s), Some(init_s)) => {
                        out.push_str(&format!("{body_pad}let {h}: {ty_s} = {init_s};\n"));
                    }
                    (Some(ty_s), None) => {
                        out.push_str(&format!("{body_pad}let {h}: {ty_s};\n"));
                    }
                    (None, _) => {
                        out.push_str(&format!("{body_pad}let {h};\n"));
                    }
                }
            }
        } else {
            for h in &self.hoisted {
                if self.is_hoisted_sugar_component(active_body, h) {
                    continue;
                }
                out.push_str(&format!(
                    "{body_pad}var {h}; /* hoisted temp: used outside its def's block */\n"
                ));
            }
        }
        let pop_cursor = if let Some(cur) = subst_cursor {
            self.anchor_cursors.push(cur);
            true
        } else if subst_body.is_none()
            && let Some(prov) = p.provenance.as_ref()
        {
            self.anchor_cursors.push(prov.cursor());
            true
        } else {
            false
        };
        tasks.push(PrintTask::ExitInlineFunc {
            func,
            prev_kind,
            prev_hoisted,
            prev_dec_scope,
            closing: style.closing,
            pop_cursor,
            prev_inline_instance,
        });
        tasks.push(PrintTask::Nodes {
            slice: active_body,
            indent,
        });
    }

    fn is_hoisted_sugar_component(&self, body: &[SNode], target: &str) -> bool {
        if !self.opts.has_sugar_extension() || self.sugar_components.is_empty() {
            return false;
        }
        let mut saw_sugared = false;
        let mut stack: Vec<&[SNode]> = vec![body];
        while let Some(slice) = stack.pop() {
            for n in slice {
                match n {
                    SNode::Stmts(leaves) => {
                        for l in leaves {
                            if let Leaf::Raw(Stmt::Declare { name, value, .. }) = l
                                && name == target
                            {
                                match value {
                                    Expr::Class {
                                        ctor,
                                        sendable: false,
                                        ..
                                    } if self
                                        .sugar_components
                                        .contains_key(&(*ctor, name.clone())) =>
                                    {
                                        saw_sugared = true;
                                    }
                                    _ => return false,
                                }
                            }
                        }
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        stack.push(otherwise);
                        stack.push(then);
                    }
                    SNode::Block(b)
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. }
                    | SNode::Labeled { body: b, .. }
                    | SNode::ForOf { body: b, .. }
                    | SNode::ForIn { body: b, .. } => stack.push(b),
                    SNode::Try {
                        body: b,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(f) = finally {
                            stack.push(f);
                        }
                        for c in catches {
                            stack.push(&c.body);
                        }
                        stack.push(b);
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases {
                            stack.push(&c.body);
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
        saw_sugared
    }

    // ── Classes & closures ───────────────────────────────────────────

    #[allow(
        clippy::too_many_arguments,
        reason = "class emission threads indent, name, ctor, heritage, members, and task stack"
    )]
    pub(in crate::emit) fn step_start_class<'b>(
        &mut self,
        pad: &str,
        indent: usize,
        name: &str,
        in_expr: bool,
        ctor: FuncId,
        heritage: Option<&'b Expr>,
        member_buffer: erek_ir::ConstId,
        members: &'b [crate::expr::ClassMember],
        sendable: bool,
        cls_decs: Option<&'b crate::decorators::ClassDecorators>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        if self.opts.has_sugar_extension()
            && !sendable
            && let Some(cached) = self
                .sugar_components
                .get(&(ctor, name.to_string()))
                .cloned()
        {
            super::accumulate_decompile_stats(&mut self.stats, &cached.stats);
            if cached.had_fallback {
                self.current_fn_has_fallback = true;
            }
            let splice_start = out.len();
            let mut line_map: Vec<(usize, usize, usize)> = Vec::new();
            let mut orig_offset = 0usize;
            for seg in cached.rendered.split_inclusive('\n') {
                let line = seg.strip_suffix('\n').unwrap_or(seg);
                let line = line.strip_suffix('\r').unwrap_or(line);
                let orig_start = orig_offset;
                let orig_end = orig_offset + line.len();
                orig_offset += seg.len();
                if line.is_empty() {
                    let new_pos = out.len();
                    line_map.push((orig_start, orig_end, new_pos));
                    out.push('\n');
                } else {
                    if !in_expr {
                        out.push_str(pad);
                    }
                    let new_line_start = out.len();
                    out.push_str(line);
                    out.push('\n');
                    line_map.push((orig_start, orig_end, new_line_start));
                }
            }
            if self.capturing_anchors() {
                let mark = self.anchors.len();
                let map_comp_offset = |off: usize| -> usize {
                    let idx = line_map
                        .partition_point(|&(os, _, _)| os <= off)
                        .saturating_sub(1);
                    if let Some(&(os, oe, ns)) = line_map.get(idx) {
                        let clamped = off.min(oe);
                        ns + (clamped - os)
                    } else {
                        splice_start
                    }
                };
                for a in &cached.anchors {
                    let ls = map_comp_offset(a.text_span.start as usize);
                    let le = map_comp_offset(a.text_span.end as usize);
                    self.record_anchor_in_buf(out, ls, le, a.target, a.precision, false);
                }
                self.ensure_extension_header_anchor(out, splice_start, mark, ctor);
            }
            return;
        }
        self.stats.classes += 1;
        if sendable {
            if in_expr {
                out.push_str("/* sendable class (DefineSendableClass — no JS surface syntax) */ ");
            } else {
                out.push_str(&format!(
                    "{pad}/* sendable class (DefineSendableClass — no JS surface syntax) */\n"
                ));
            }
        }
        let has_any_decs = cls_decs.is_some_and(|d| !d.is_empty());
        let has_heritage = !matches!(heritage, Some(Expr::Lit(Lit::Hole)) | None);
        tasks.push(PrintTask::StartClassBody {
            pad: pad.to_string(),
            indent,
            ctor,
            member_buffer,
            members,
            sendable,
            has_heritage,
            decorators: cls_decs,
        });
        match heritage {
            Some(Expr::Lit(Lit::Hole)) | None => {
                tasks.push(PrintTask::Raw(" {\n"));
            }
            Some(h) => {
                tasks.push(PrintTask::Raw(" {\n"));
                tasks.push(PrintTask::Expr { expr: h, prec: 0 });
                tasks.push(PrintTask::Raw(" extends "));
            }
        }
        if in_expr {
            if name.is_empty() {
                tasks.push(PrintTask::Raw("class"));
            } else {
                tasks.push(PrintTask::RawOwned(format!("class {name}")));
            }
        } else if name.is_empty() {
            tasks.push(PrintTask::RawOwned(format!("{pad}class")));
        } else if self.hoisted.contains(name) && !has_any_decs {
            tasks.push(PrintTask::RawOwned(format!("{pad}{name} = class {name}")));
        } else {
            tasks.push(PrintTask::RawOwned(format!("{pad}class {name}")));
        }
        if let Some(decs) = cls_decs {
            for dec_expr in decs.class_decorators.iter().rev() {
                push_decorator_line(pad, dec_expr, tasks);
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "class body step emits constructor, private fields, and member methods iteratively"
    )]
    pub(in crate::emit) fn step_start_class_body<'b>(
        &mut self,
        pad: String,
        indent: usize,
        ctor: FuncId,
        member_buffer: erek_ir::ConstId,
        members: &'b [crate::expr::ClassMember],
        sendable: bool,
        has_heritage: bool,
        decorators: Option<&'b crate::decorators::ClassDecorators>,
        tail_items: Option<&'b [ClassTailItem]>,
        inline_pool: &'b BTreeMap<FuncId, PreparedFunc>,
        tasks: &mut Vec<PrintTask<'b>>,
        _out: &mut String,
    ) {
        self.class_depth += 1;

        if sendable
            && can_emit_sendable_ctor_directive(self.module, ctor, member_buffer, tail_items)
        {
            self.sendable_directive_ctors.insert(ctor);
        }

        let mut priv_names: BTreeSet<String> = BTreeSet::new();
        let mut static_defined_privs: BTreeSet<String> = BTreeSet::new();
        collect_private_names_with_index(self.module, self.index, ctor, &mut priv_names);
        for m in members {
            collect_private_names_with_index(self.module, self.index, m.func, &mut priv_names);
        }
        let member_items = lit_of(self.module, member_buffer).and_then(Lit::into_array);
        if let Some(items) = &member_items {
            for item in items {
                if let Lit::MethodRef(f) = item {
                    collect_private_names_with_index(self.module, self.index, *f, &mut priv_names);
                }
            }
        }
        if let Some(titems) = tail_items {
            for titem in titems {
                match titem {
                    ClassTailItem::Method { func: f, .. } => {
                        collect_private_names_with_index(
                            self.module,
                            self.index,
                            *f,
                            &mut priv_names,
                        );
                    }
                    ClassTailItem::StaticBlock(f) => {
                        collect_private_names_with_index(
                            self.module,
                            self.index,
                            *f,
                            &mut priv_names,
                        );
                        collect_defined_private_names_in_func(
                            self.module,
                            self.index,
                            *f,
                            &mut static_defined_privs,
                        );
                    }
                    ClassTailItem::InstanceInit { func: f, .. }
                    | ClassTailItem::PrivateMethodBind { func: f, .. } => {
                        collect_private_names_with_index(
                            self.module,
                            self.index,
                            *f,
                            &mut priv_names,
                        );
                    }
                }
            }
        }
        let fold = crate::classfold::plan_with_index_and_overlay(
            self.module,
            ctor,
            self.index,
            self.opts.active_overlay(),
        );
        let folded_names: BTreeSet<&str> = fold
            .iter()
            .flat_map(|f| f.fields.iter().map(|(n, _)| n.as_str()))
            .collect();
        let mut priv_text = String::new();
        for pname in &priv_names {
            if folded_names.contains(pname.as_str()) {
                continue;
            }
            let static_kw = if static_defined_privs.contains(pname) {
                "static "
            } else {
                ""
            };
            priv_text.push_str(&format!(
                "{pad}  {static_kw}#{};\n",
                super::expr::format_private_ident(pname)
            ));
        }
        if let Some(fold) = &fold {
            for fld in &fold.all_fields {
                let value = lit_of(self.module, fld.value)
                    .map(|l| self.render_lit_js(&l))
                    .unwrap_or_else(|| "undefined /* non-literal field value */".to_string());
                if fld.is_private {
                    priv_text.push_str(&format!(
                        "{pad}  #{} = {}; /* es2abc instance-initializer fold */\n",
                        super::expr::format_private_ident(&fld.name),
                        value
                    ));
                } else {
                    let key_s = if crate::legalize::is_ident_name(&fld.name) {
                        fld.name.clone()
                    } else {
                        render_pool_string(self.module, &fld.name)
                    };
                    priv_text.push_str(&format!(
                        "{pad}  {key_s} = {value}; /* es2abc instance-initializer fold */\n"
                    ));
                }
            }
        }

        tasks.push(PrintTask::CloseClass { pad: pad.clone() });

        if let Some(titems) = tail_items
            && !titems.is_empty()
        {
            tasks.push(PrintTask::ClassTailItems {
                pad: pad.clone(),
                indent,
                items: titems,
            });
        }

        let mut method_keys: BTreeSet<crate::decorators::DecoratedMemberKey> = BTreeSet::new();
        if !members.is_empty() || member_items.is_some() {
            let skipped = member_items.as_ref().map_or(0, |items| {
                items
                    .iter()
                    .filter(|it| !matches!(it, Lit::String(_) | Lit::MethodRef(_)))
                    .count()
            });
            let mut raw_methods: Vec<(String, FuncId, Option<&'b erek_ir::op::MemberAttrs>)> =
                Vec::with_capacity(members.len());
            if !members.is_empty() {
                for m in members {
                    let attrs = m.attrs.as_ref();
                    method_keys.insert(crate::decorators::DecoratedMemberKey {
                        is_static: attrs.is_some_and(|a| a.is_static),
                        name: m.name.clone(),
                    });
                    raw_methods.push((m.name.clone(), m.func, attrs));
                }
            } else if let Some(items) = member_items {
                let mut pending: Option<String> = None;
                for mut item in items {
                    match &mut item {
                        Lit::String(s) => pending = Some(std::mem::take(s)),
                        Lit::MethodRef(f) => {
                            let mname =
                                pending.take().unwrap_or_else(|| format!("m${}", f.index()));
                            method_keys.insert(crate::decorators::DecoratedMemberKey {
                                is_static: false,
                                name: mname.clone(),
                            });
                            raw_methods.push((mname, *f, None));
                        }
                        _ => {}
                    }
                }
            }
            let mut claimed: HashSet<crate::decorators::DecoratedMemberKey> = HashSet::new();
            let methods: Vec<_> = raw_methods
                .into_iter()
                .map(|(mname, f, attrs)| {
                    let mut mdecs: Vec<&'b Expr> = Vec::new();
                    if let Some(decs) = decorators {
                        let mkey = crate::decorators::DecoratedMemberKey {
                            is_static: attrs.is_some_and(|a| a.is_static),
                            name: mname.clone(),
                        };
                        if claimed.insert(mkey.clone()) {
                            if let Some(ds) = decs.method_decorators.get(&mkey) {
                                mdecs.extend(ds.iter());
                            }
                            if let Some(ds) = decs.field_decorators.get(&mkey) {
                                mdecs.extend(ds.iter());
                            }
                        }
                    }
                    (mname, f, attrs, mdecs)
                })
                .collect();
            tasks.push(PrintTask::ClassMethods {
                pad: pad.clone(),
                indent,
                methods: methods.into_iter(),
                skipped,
            });
        } else {
            tasks.push(PrintTask::RawOwned(format!(
                "{pad}  /* member buffer is not a literal array (data shape) */\n"
            )));
        }

        if !priv_text.is_empty() {
            tasks.push(PrintTask::RawOwned(priv_text));
        }

        if has_heritage
            && !sendable
            && is_default_derived_ctor_prepared(inline_pool.get(&ctor), fold.as_ref())
        {
            if let Some(p) = inline_pool.get(&ctor) {
                self.stats.function_bodies += 1;
                self.stats.structure =
                    merge_struct_stats(std::mem::take(&mut self.stats.structure), &p.struct_stats);
                self.stats.folds =
                    merge_fold_stats(std::mem::take(&mut self.stats.folds), &p.fold_stats);
            }
        } else {
            tasks.push(PrintTask::EnterInlineFunc {
                func: ctor,
                indent: indent + 2,
                closure_key: None,
                has_static_captures: false,
                style: InlineHeaderStyle {
                    open_paren: false,
                    drop_ret_ty: true,
                    arrow: false,
                    closing: format!("{pad}  }}\n"),
                    header_start: None,
                },
            });
            tasks.push(PrintTask::RawOwned(format!("{pad}  constructor(")));
            tasks.push(PrintTask::MarkInlineHeader);
        }

        if let Some(decs) = decorators {
            for (mkey, fdecs) in decs.field_decorators.iter().rev() {
                if method_keys.contains(mkey) {
                    continue;
                }
                let static_pfx = if mkey.is_static { "static " } else { "" };
                let fkey = if is_legal_ident(&mkey.name) {
                    mkey.name.clone()
                } else {
                    render_pool_string(self.module, &mkey.name)
                };
                let field_pad = format!("{pad}  ");
                tasks.push(PrintTask::RawOwned(format!("{pad}  {static_pfx}{fkey};\n")));
                for fdec in fdecs.iter().rev() {
                    push_decorator_line(&field_pad, fdec, tasks);
                }
            }
        }
    }

    /// Emit a single class method declaration (`[static] [async|get|set|*] name(...) { ... }`)
    /// at indentation prefix `pad` (`indent` 2-space levels) into `out`.
    pub fn emit_class_method(
        &mut self,
        pad: &str,
        indent: usize,
        name: &str,
        f: FuncId,
        attrs: Option<&erek_ir::op::MemberAttrs>,
        out: &mut String,
    ) {
        self.run_print_tasks(
            PrintRoot::ClassMethod {
                pad,
                indent,
                name,
                func: f,
                attrs,
            },
            out,
        );
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "class method emission threads indentation, name, func, attrs, and task stack"
    )]
    pub(in crate::emit) fn step_emit_class_method<'b>(
        &mut self,
        pad: &str,
        indent: usize,
        name: &str,
        f: FuncId,
        attrs: Option<&'b erek_ir::op::MemberAttrs>,
        decorators: &[&'b Expr],
        inline_pool: &'b BTreeMap<FuncId, PreparedFunc>,
        tasks: &mut Vec<PrintTask<'b>>,
        _out: &mut String,
    ) {
        self.stats.class_methods += 1;
        let kind = attrs
            .map(|a| a.kind)
            .unwrap_or_else(|| crate::recover::effective_kind(self.module, f));
        let kind = if matches!(kind, FunctionKind::Function) {
            if let Some(p) = inline_pool.get(&f)
                && matches!(
                    p.rf.kind,
                    FunctionKind::Generator | FunctionKind::AsyncGenerator | FunctionKind::Async
                )
            {
                p.rf.kind
            } else {
                match crate::recover::effective_kind(self.module, f) {
                    k @ (FunctionKind::Generator
                    | FunctionKind::AsyncGenerator
                    | FunctionKind::Async) => k,
                    _ => kind,
                }
            }
        } else {
            kind
        };
        let placement = if attrs.is_some_and(|a| a.is_static) {
            "static "
        } else {
            ""
        };
        let prefix = method_prefix(kind);
        let key = if is_legal_ident(name) {
            name.to_string()
        } else {
            render_pool_string(self.module, name)
        };
        tasks.push(PrintTask::EnterInlineFunc {
            func: f,
            indent: indent + 2,
            closure_key: None,
            has_static_captures: false,
            style: InlineHeaderStyle {
                open_paren: false,
                drop_ret_ty: false,
                arrow: false,
                closing: format!("{pad}  }}\n"),
                header_start: None,
            },
        });
        tasks.push(PrintTask::RawOwned(format!(
            "{pad}  {placement}{prefix}{key}("
        )));
        tasks.push(PrintTask::MarkInlineHeader);
        let method_pad = format!("{pad}  ");
        for mdec in decorators.iter().rev() {
            push_decorator_line(&method_pad, mdec, tasks);
        }
    }
}

fn is_bare_decorator_expr(mut cur: &Expr) -> bool {
    loop {
        match cur {
            Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::GlobalThis
            | Expr::SelfFunction(_)
            | Expr::ModuleNamespace { .. } => return true,
            Expr::PropName {
                object,
                dot_legal: true,
                ..
            }
            | Expr::PrivateLoad { object, .. } => {
                cur = object;
            }
            Expr::Call {
                callee,
                this,
                kind: CallKind::Direct | CallKind::Dynamic,
                ..
            } => match this.as_deref() {
                None => cur = callee,
                Some(t) => match callee.as_ref() {
                    Expr::PropName {
                        object,
                        dot_legal: true,
                        ..
                    } if object.as_ref() == t => cur = t,
                    Expr::PropName {
                        dot_legal: false, ..
                    }
                    | Expr::PropIndex { .. }
                    | Expr::PropDyn { .. } => return false,
                    _ => cur = callee,
                },
            },
            _ => return false,
        }
    }
}

fn push_decorator_line<'b>(prefix_pad: &str, dec: &'b Expr, tasks: &mut Vec<PrintTask<'b>>) {
    if is_bare_decorator_expr(dec) {
        tasks.push(PrintTask::Raw("\n"));
        tasks.push(PrintTask::Expr {
            expr: dec,
            prec: 19,
        });
        tasks.push(PrintTask::RawOwned(format!("{prefix_pad}@")));
    } else {
        tasks.push(PrintTask::Raw(")\n"));
        tasks.push(PrintTask::Expr { expr: dec, prec: 0 });
        tasks.push(PrintTask::RawOwned(format!("{prefix_pad}@(")));
    }
}

/// Whether a function's own instructions reference `super`
/// (`LoadSuper`/`StoreSuper`/`super(...)` calls). Nested closures are
/// NOT descended into — their super binds to their own home object.
/// (N74-W4: drives the concise-method choice for object literals —
/// only concise methods carry a [[HomeObject]].)
pub(in crate::emit) fn fn_uses_super(module: &Module, func: FuncId) -> bool {
    let Some(f) = module.func(func) else {
        return false;
    };
    for &b in &f.blocks {
        let Some(block) = module.block(b) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::LoadSuper { .. } | Op::StoreSuper { .. } => return true,
                Op::Call {
                    kind:
                        CallKind::Super
                        | CallKind::SuperArrow
                        | CallKind::SuperSpread
                        | CallKind::SuperForwardAllArgs,
                    ..
                } => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

/// Collect private names referenced by a function's private-name ops
/// (the names are level/slot fallbacks when unresolvable — IR gap,
/// documented; the set makes declarations duplicate-safe).
#[cfg(test)]
pub(in crate::emit) fn collect_private_names(
    module: &Module,
    func: FuncId,
    out: &mut BTreeSet<String>,
) {
    collect_private_names_with_index(module, None, func, out);
}

pub(in crate::emit) fn collect_private_names_with_index(
    module: &Module,
    index: Option<&DecompileIndex>,
    func: FuncId,
    out: &mut BTreeSet<String>,
) {
    let owned_cache;
    let method_refs = match index {
        Some(idx) => &idx.const_method_refs,
        None => {
            owned_cache = crate::consts::ConstMethodRefCache::build(module);
            &owned_cache
        }
    };
    let mut visited: HashSet<FuncId> = HashSet::new();
    let mut stack: Vec<FuncId> = vec![func];

    while let Some(fid) = stack.pop() {
        if !visited.insert(fid) {
            continue;
        }
        let Some(f) = module.func(fid) else {
            continue;
        };
        let scopes = crate::names::NameScopes::build_with_index(module, fid, index);
        for &b in &f.blocks {
            let Some(block) = module.block(b) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::LoadPrivate { level, slot, .. }
                    | Op::StorePrivate { level, slot, .. }
                    | Op::DefinePrivate { level, slot, .. }
                    | Op::TestPrivate { level, slot, .. } => {
                        let name = scopes
                            .name_of(iid)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("p{level}_{slot}"));
                        out.insert(name);
                    }
                    Op::CreatePrivateNames { names, .. } => {
                        if let Some(items) = lit_of(module, *names).and_then(Lit::into_array) {
                            for item in items {
                                if let Some(n) = item.into_string() {
                                    out.insert(n);
                                }
                            }
                        }
                        stack.extend_from_slice(method_refs.get(*names));
                    }
                    Op::DefineFunc { body, .. } => {
                        stack.push(*body);
                    }
                    Op::AllocObject { shape } => {
                        stack.extend_from_slice(method_refs.get(*shape));
                    }
                    _ => {}
                }
            }
        }
    }
}

/// The declaration keyword for a top-level function or closure.
pub(in crate::emit) fn fn_decl_keyword(kind: FunctionKind) -> &'static str {
    match kind {
        FunctionKind::Async => "async function",
        FunctionKind::Generator => "function*",
        FunctionKind::AsyncGenerator => "async function*",
        _ => "function",
    }
}

/// The declaration keyword for a closure expression.
pub(in crate::emit) fn closure_prefix(kind: FunctionKind) -> &'static str {
    fn_decl_keyword(kind)
}

/// A class-member prefix for [`FunctionKind`].
pub(in crate::emit) fn method_prefix(kind: FunctionKind) -> &'static str {
    match kind {
        FunctionKind::Constructor => "",
        FunctionKind::Getter => "get ",
        FunctionKind::Setter => "set ",
        FunctionKind::Async => "async ",
        FunctionKind::Generator => "*",
        FunctionKind::AsyncGenerator => "async *",
        // Arrows never appear in member position (concise methods are
        // `None` at the file level, not NC); degrade to plain syntax.
        FunctionKind::Function | FunctionKind::Arrow | FunctionKind::AsyncArrow => "",
    }
}

/// Render an IR type as a TypeScript annotation (the `--ts` flag).
/// `Reference` types resolve through the module's own class table; `Union`
/// slices walk iteratively over an explicit heap stack.
pub(in crate::emit) fn ty_ts(module: &Module, ty: &Ty) -> String {
    fn leaf_ty_ts(module: &Module, ty: &Ty) -> Option<String> {
        Some(match ty {
            Ty::Any => "any".to_string(),
            Ty::Unknown => "unknown".to_string(),
            Ty::Never => "never".to_string(),
            Ty::DynPrim(p) => match p {
                DynPrim::Undefined => "undefined".to_string(),
                DynPrim::Null => "null".to_string(),
                DynPrim::Bool => "boolean".to_string(),
                DynPrim::Number => "number".to_string(),
                DynPrim::String => "string".to_string(),
                DynPrim::Symbol => "symbol".to_string(),
                DynPrim::BigInt => "bigint".to_string(),
                DynPrim::Object => "object".to_string(),
            },
            Ty::Static(s) => match s {
                StaticTy::Void => "void".to_string(),
                StaticTy::Reference(cid) => {
                    let raw = module
                        .class(*cid)
                        .map(|c| sym_str(module, c.name))
                        .unwrap_or_default();
                    // A descriptor `Lfoo/Bar;` unwraps to its simple name.
                    let simple = raw
                        .strip_prefix('L')
                        .and_then(|r| r.strip_suffix(';'))
                        .and_then(|r| r.rsplit('/').next().map(str::to_string))
                        .unwrap_or(raw);
                    let name = sanitize(&simple);
                    if is_legal_ident(&name) {
                        name
                    } else {
                        "object".to_string()
                    }
                }
                // The ArkTS numeric statics all surface as TS `number`.
                _ => "number".to_string(),
            },
            Ty::Union(_) => return None,
        })
    }
    if let Some(s) = leaf_ty_ts(module, ty) {
        return s;
    }
    let Ty::Union(root) = ty else {
        return "any".to_string();
    };
    let mut stack: Vec<(&[Ty], usize, Vec<String>)> =
        vec![(root, 0, Vec::with_capacity(root.len()))];
    let mut completed: Option<String> = None;
    while let Some((slice, idx, parts)) = stack.last_mut() {
        if let Some(done) = completed.take() {
            parts.push(done);
        }
        if *idx < slice.len() {
            let item = &slice[*idx];
            *idx += 1;
            if let Some(s) = leaf_ty_ts(module, item) {
                parts.push(s);
            } else if let Ty::Union(sub) = item {
                stack.push((sub, 0, Vec::with_capacity(sub.len())));
            }
        } else {
            let joined = parts.join(" | ");
            stack.pop();
            if stack.is_empty() {
                return joined;
            }
            completed = Some(joined);
        }
    }
    String::new()
}

/// The `(params)` text and the TS return annotation for one function.
/// Bare (no annotation) when the flag is off, the function carries no
/// signature (12+/24 files — format fact #A7), or the signature does
/// not align with the IR parameter list (never fabricate).
impl<'m> Emitter<'m> {
    /// Format the visible parameter list and optional TypeScript `: RetTy`
    /// suffix for `rf` under [`Emitter::opts`].
    pub fn params_ret(&self, rf: &RecoveredFunc) -> EmittedParamsRet {
        if self.current_dialect == erek_ir::Dialect::StaticArkTS
            || self
                .module
                .func(rf.func)
                .is_some_and(|f| self.module.func_dialect(f) == erek_ir::Dialect::StaticArkTS)
        {
            return self.format_static_params_ret(rf);
        }
        let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
        let dflt_idx = self.default_param_split_index(rf);
        let fmt_plain = |i: usize, p: &String| -> String {
            if dflt_idx == Some(i) {
                format!("{p} = undefined")
            } else {
                p.clone()
            }
        };
        if !self.opts.ts {
            return EmittedParamsRet {
                params: visible
                    .iter()
                    .enumerate()
                    .map(|(i, p)| fmt_plain(i, p))
                    .collect::<Vec<_>>()
                    .join(", "),
                ret_annotation: String::new(),
            };
        }
        let sig: Option<&Signature> = self.module.func(rf.func).and_then(|f| f.sig.as_ref());
        let Some(sig) = sig else {
            return EmittedParamsRet {
                params: visible
                    .iter()
                    .enumerate()
                    .map(|(i, p)| fmt_plain(i, p))
                    .collect::<Vec<_>>()
                    .join(", "),
                ret_annotation: String::new(),
            };
        };
        if sig.param_tys.len() != rf.params.len() {
            // Misaligned declaration — annotate nothing (honest skip).
            return EmittedParamsRet {
                params: visible
                    .iter()
                    .enumerate()
                    .map(|(i, p)| fmt_plain(i, p))
                    .collect::<Vec<_>>()
                    .join(", "),
                ret_annotation: String::new(),
            };
        }
        let params = visible
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let ty_s = ty_ts(self.module, &sig.param_tys[rf.hidden_params + i]);
                if dflt_idx == Some(i) {
                    format!("{p}: {ty_s} = undefined")
                } else {
                    format!("{p}: {ty_s}")
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let ret_annotation = match (&sig.return_ty, rf.kind) {
            // TS forbids a return annotation on constructors.
            (Some(t), FunctionKind::Constructor) => {
                let _ = t;
                String::new()
            }
            (Some(t), _) => format!(": {}", ty_ts(self.module, t)),
            (None, _) => String::new(),
        };
        EmittedParamsRet {
            params,
            ret_annotation,
        }
    }

    /// Predeclare unnamed lexical slots (`v{seed_len}_{slot}`) allocated by
    /// `func`'s own entry `Op::NewLexEnv` that are never stored/declared inside
    /// `func` itself yet are read or written by transitively-inline child
    /// closures, so concurrent or reentrant invocations of `func` never alias
    /// onto the module-top orphan fallback slot.
    fn own_child_only_lex_decls(
        &self,
        func: FuncId,
        params: &[String],
        body: &[SNode],
        emitted_ldecls: &[String],
        pool: &BTreeMap<FuncId, PreparedFunc>,
    ) -> Vec<String> {
        let Some(fd) = self.module.func(func) else {
            return Vec::new();
        };
        let Some(&entry_bid) = fd.blocks.first() else {
            return Vec::new();
        };
        let Some(entry_block) = self.module.block(entry_bid) else {
            return Vec::new();
        };
        let mut entry_num_vars: Option<u16> = None;
        let mut saw_current_push = false;
        for &iid in &entry_block.insts {
            let Some(inst) = self.module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::NewLexEnv {
                    parent: erek_ir::op::EnvBase::Current,
                    num_vars,
                    ..
                } if !saw_current_push => {
                    if *num_vars > 0 {
                        entry_num_vars = Some(*num_vars);
                    }
                    break;
                }
                Op::NewLexEnv {
                    parent: erek_ir::op::EnvBase::Value(ev),
                    num_vars,
                    ..
                } => {
                    let is_entry_env = self.module.value(*ev).is_some_and(|vd| match vd.def {
                        ValueDef::Inst(eiid) => self.module.inst(eiid).is_some_and(|eins| {
                            matches!(
                                eins.op,
                                Op::GetEnv {
                                    env: erek_ir::op::EnvBase::Current,
                                    level: 0
                                }
                            )
                        }),
                        _ => false,
                    });
                    if is_entry_env && *num_vars > 0 {
                        entry_num_vars = Some(*num_vars);
                        break;
                    }
                }
                Op::NewLexEnvWithName {
                    parent: erek_ir::op::EnvBase::Current,
                    ..
                } => {
                    saw_current_push = true;
                }
                _ => {}
            }
        }
        let Some(num_vars) = entry_num_vars else {
            return Vec::new();
        };

        let owned_cache;
        let method_refs = match self.index {
            Some(idx) => &idx.const_method_refs,
            None => {
                owned_cache = crate::consts::ConstMethodRefCache::build(self.module);
                &owned_cache
            }
        };
        let mut work: Vec<FuncId> = Vec::new();
        super::stmt::scan_nodes_inline_funcs(method_refs, body, &mut work);
        if work.is_empty() {
            return Vec::new();
        }

        let seed_len = self.index.map_or(0, |idx| idx.seed_of(func).len());
        let body_declared = collect_declared_names_in_nodes(body);
        let mut candidates: Vec<String> = Vec::new();
        for slot in 0..num_vars {
            let cand = format!("v{seed_len}_{slot}");
            if params.contains(&cand)
                || emitted_ldecls.contains(&cand)
                || self.hoisted.contains(&cand)
                || body_declared.contains(&cand)
            {
                continue;
            }
            candidates.push(cand);
        }
        if candidates.is_empty() {
            return Vec::new();
        }

        let mut child_refs: HashSet<String> = HashSet::new();
        let mut visited: HashSet<FuncId> = HashSet::new();
        visited.insert(func);
        while let Some(cfid) = work.pop() {
            if !visited.insert(cfid) {
                continue;
            }
            if let Some(cprep) = pool.get(&cfid) {
                collect_referenced_lex_names_in_nodes(&cprep.body, &mut child_refs);
                super::stmt::scan_nodes_inline_funcs(method_refs, &cprep.body, &mut work);
            } else if self.shared_inline_cache.has_summary(cfid) {
                for cand in &candidates {
                    if self.shared_inline_cache.subtree_reads_or_writes(cfid, cand) {
                        child_refs.insert(cand.clone());
                    }
                }
            }
        }

        candidates
            .into_iter()
            .filter(|c| child_refs.contains(c))
            .collect()
    }
}

fn collect_declared_names_in_nodes(nodes: &[SNode]) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, .. }
                            | Leaf::Raw(Stmt::Declare { name, .. } | Stmt::PhiDecl { name, .. }) => {
                                out.insert(name.clone());
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                out.insert(rest.clone());
                                for (_, t) in keys {
                                    out.insert(t.clone());
                                }
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, t) in keys {
                                    out.insert(t.clone());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. } => stack.push(body),
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    out.insert(binding.clone());
                    stack.push(body);
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        if let Some(b) = &c.binding {
                            out.insert(b.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    out
}

fn collect_referenced_lex_names_in_nodes(nodes: &[SNode], out: &mut HashSet<String>) {
    fn collect_expr<'a>(root: &'a Expr, stack: &mut Vec<&'a Expr>, out: &mut HashSet<String>) {
        stack.push(root);
        while let Some(cur) = stack.pop() {
            if let Expr::Ident(n) = cur
                && super::is_fallback_lexenv_name(n)
                && !out.contains(n)
            {
                out.insert(n.clone());
            }
            crate::folds::push_expr_children(cur, stack);
        }
    }
    let mut estack: Vec<&Expr> = Vec::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::LexStore { name, value, .. }) => {
                                let clean = crate::legalize::sanitize_cow(name);
                                if super::is_fallback_lexenv_name(&clean)
                                    && !out.contains(clean.as_ref())
                                {
                                    out.insert(clean.into_owned());
                                }
                                collect_expr(value, &mut estack, out);
                            }
                            Leaf::Assign { target, value } => {
                                if super::is_fallback_lexenv_name(target) && !out.contains(target) {
                                    out.insert(target.clone());
                                }
                                collect_expr(value, &mut estack, out);
                            }
                            _ => {
                                for e in crate::folds::leaf_exprs(l) {
                                    collect_expr(e, &mut estack, out);
                                }
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_expr(cond, &mut estack, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr(c, &mut estack, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr(cond, &mut estack, out);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr(iter, &mut estack, out);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr(obj, &mut estack, out);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr(disc, &mut estack, out);
                    for c in cases {
                        for t in &c.tests {
                            collect_expr(t, &mut estack, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

impl<'m> Emitter<'m> {
    #[allow(
        clippy::too_many_arguments,
        reason = "tail class member emission threads indentation, item, inline pool, static block cache, dec_scope, and task stack"
    )]
    pub(in crate::emit) fn step_emit_class_tail_item<'b>(
        &mut self,
        pad: &str,
        indent: usize,
        item: &'b ClassTailItem,
        inline_pool: &'b BTreeMap<FuncId, PreparedFunc>,
        static_block_bodies: &'b HashMap<FuncId, (Box<[SNode]>, bool)>,
        inline_decorators: &'b BTreeMap<FuncId, crate::decorators::ClassDecoratorPlan>,
        dec_scope: &mut stmt::TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        match item {
            ClassTailItem::Method {
                is_static,
                key,
                kind_override,
                func,
            } => {
                self.stats.class_methods += 1;
                let base_kind = kind_override
                    .unwrap_or_else(|| crate::recover::effective_kind(self.module, *func));
                let kind = if matches!(base_kind, FunctionKind::Function) {
                    if let Some(p) = inline_pool.get(func)
                        && matches!(
                            p.rf.kind,
                            FunctionKind::Generator
                                | FunctionKind::AsyncGenerator
                                | FunctionKind::Async
                        )
                    {
                        p.rf.kind
                    } else {
                        match crate::recover::effective_kind(self.module, *func) {
                            k @ (FunctionKind::Generator
                            | FunctionKind::AsyncGenerator
                            | FunctionKind::Async) => k,
                            _ => base_kind,
                        }
                    }
                } else {
                    base_kind
                };
                let placement = if *is_static { "static " } else { "" };
                let prefix = method_prefix(kind);
                tasks.push(PrintTask::EnterInlineFunc {
                    func: *func,
                    indent: indent + 2,
                    closure_key: None,
                    has_static_captures: false,
                    style: InlineHeaderStyle {
                        open_paren: false,
                        drop_ret_ty: false,
                        arrow: false,
                        closing: format!("{pad}  }}\n"),
                        header_start: None,
                    },
                });
                match key {
                    TailMethodKey::Name(name) => {
                        let fmt_key = if is_legal_ident(name) {
                            name.clone()
                        } else {
                            render_pool_string(self.module, name)
                        };
                        tasks.push(PrintTask::RawOwned(format!(
                            "{pad}  {placement}{prefix}{fmt_key}("
                        )));
                        tasks.push(PrintTask::MarkInlineHeader);
                    }
                    TailMethodKey::Computed(kexpr) => {
                        tasks.push(PrintTask::Raw("]("));
                        tasks.push(PrintTask::Expr {
                            expr: kexpr,
                            prec: 0,
                        });
                        tasks.push(PrintTask::RawOwned(format!("{pad}  {placement}{prefix}[")));
                        tasks.push(PrintTask::MarkInlineHeader);
                    }
                }
            }
            ClassTailItem::StaticBlock(init_fid) => {
                if !self.emitting_funcs.insert(*init_fid) {
                    return;
                }
                let Some(p) = inline_pool.get(init_fid) else {
                    self.emitting_funcs.remove(init_fid);
                    return;
                };
                let Some((boxed_body, wrap_iife)) = static_block_bodies.get(init_fid) else {
                    self.emitting_funcs.remove(init_fid);
                    return;
                };
                if *wrap_iife {
                    self.emitting_funcs.remove(init_fid);
                    out.push_str(&format!("{pad}  static {{\n{pad}    "));
                    let hdr_start = out.len();
                    out.push_str("(function(");
                    tasks.push(PrintTask::EnterInlineFunc {
                        func: *init_fid,
                        indent: indent + 3,
                        closure_key: None,
                        has_static_captures: false,
                        style: InlineHeaderStyle {
                            open_paren: false,
                            drop_ret_ty: true,
                            arrow: false,
                            closing: format!("{pad}    }}).call(this);\n{pad}  }}\n"),
                            header_start: Some(hdr_start),
                        },
                    });
                    return;
                }
                self.stats.function_bodies += 1;
                self.stats.structure =
                    merge_struct_stats(std::mem::take(&mut self.stats.structure), &p.struct_stats);
                self.stats.folds =
                    merge_fold_stats(std::mem::take(&mut self.stats.folds), &p.fold_stats);

                let active_body: &'b [SNode] = boxed_body;
                let body_pad = "  ".repeat(indent + 2);
                let hdr_start = out.len();
                out.push_str(&format!("{pad}  static {{\n"));
                self.record_anchor_in_buf(
                    out,
                    hdr_start,
                    out.len(),
                    crate::anchor::AnchorTarget::Function(*init_fid),
                    crate::anchor::AnchorPrecision::FunctionHeader,
                    true,
                );

                let inline_dec_plan = inline_decorators.get(init_fid);
                let mut suppressed_fn_lets = inline_dec_plan
                    .map(|d| d.dead_helpers.clone())
                    .unwrap_or_default();
                if self.opts.ts || self.opts.has_sugar_extension() {
                    suppressed_fn_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                        active_body,
                        &self.ts_enums,
                    ));
                }
                let next_dec_scope = stmt::TsDecoratorScope::new(
                    inline_dec_plan.map(|d| &d.classes),
                    active_body,
                    &p.rf.params,
                );
                let prev_kind = std::mem::replace(&mut self.current_kind, FunctionKind::Function);
                let next_hoisted = escaped_temps(active_body);
                let prev_hoisted = std::mem::replace(&mut self.hoisted, next_hoisted);
                let prev_dec_scope = std::mem::replace(dec_scope, next_dec_scope);

                let ldecls = lex_decls(active_body, &p.rf.params);
                for d in &ldecls {
                    if !suppressed_fn_lets.contains(d) {
                        out.push_str(&format!("{body_pad}let {d};\n"));
                    }
                }
                let extra_lex = self.own_child_only_lex_decls(
                    *init_fid,
                    &p.rf.params,
                    active_body,
                    &ldecls,
                    inline_pool,
                );
                for d in extra_lex {
                    if !suppressed_fn_lets.contains(&d) {
                        out.push_str(&format!("{body_pad}let {d};\n"));
                    }
                }
                for h in &self.hoisted {
                    if self.is_hoisted_sugar_component(active_body, h) {
                        continue;
                    }
                    out.push_str(&format!(
                        "{body_pad}var {h}; /* hoisted temp: used outside its def's block */\n"
                    ));
                }
                let pop_cursor = if let Some(prov) = p.provenance.as_ref() {
                    self.anchor_cursors.push(prov.cursor());
                    true
                } else {
                    false
                };
                tasks.push(PrintTask::ExitInlineFunc {
                    func: *init_fid,
                    prev_kind,
                    prev_hoisted,
                    prev_dec_scope,
                    closing: format!("{pad}  }}\n"),
                    pop_cursor,
                    prev_inline_instance: 0,
                });
                tasks.push(PrintTask::Nodes {
                    slice: active_body,
                    indent: indent + 2,
                });
            }
            ClassTailItem::InstanceInit { .. } => {}
            ClassTailItem::PrivateMethodBind {
                var_name, closure, ..
            } => {
                out.push_str(&format!("{pad}  static {{\n{pad}    {var_name} = "));
                tasks.push(PrintTask::RawOwned(format!(";\n{pad}  }}\n")));
                tasks.push(PrintTask::Expr {
                    expr: closure,
                    prec: 0,
                });
            }
        }
    }
}

fn lookup_expected_length_unindexed(module: &Module, target: FuncId) -> Option<u16> {
    let mut found = None;
    crate::names::for_each_live_inst(module, |inst| {
        if found.is_some() {
            return;
        }
        match &inst.op {
            Op::DefineFunc { body, length, .. } if *body == target => {
                found = Some(*length);
            }
            Op::DefineMethod { func, length, .. }
                if crate::classfold::peel_closure_body(module, *func) == Some(target) =>
            {
                found = Some(*length);
            }
            Op::DefineClass(cls) | Op::DefineSendableClass(cls) if cls.ctor == target => {
                found = Some(cls.count);
            }
            _ => {}
        }
    });
    found
}

fn func_uses_arguments(module: &Module, func: FuncId) -> bool {
    let Some(fd) = module.func(func) else {
        return false;
    };
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            if let Some(inst) = module.inst(iid)
                && matches!(inst.op, Op::GetUnmappedArgs)
            {
                return true;
            }
        }
    }
    false
}

fn is_undefined_ssa_val(module: &Module, v: erek_ir::ValueId) -> bool {
    let Some(val) = module.value(v) else {
        return false;
    };
    match val.def {
        ValueDef::Const(cid) => {
            matches!(module.consts.get(cid), Some(erek_ir::ConstView::Undefined))
        }
        ValueDef::Inst(iid) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => {
                matches!(module.consts.get(*cid), Some(erek_ir::ConstView::Undefined))
            }
            _ => false,
        },
        _ => false,
    }
}

fn func_has_default_guard_for_param(module: &Module, func: FuncId, param_idx: usize) -> bool {
    let Some(fd) = module.func(func) else {
        return false;
    };
    let Some(&p_vid) = fd.params.get(param_idx) else {
        return false;
    };
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::Compare {
                op: CmpOp::StrictEq | CmpOp::StrictNotEq,
                lhs,
                rhs,
            } = &inst.op
                && ((*lhs == p_vid && is_undefined_ssa_val(module, *rhs))
                    || (*rhs == p_vid && is_undefined_ssa_val(module, *lhs)))
            {
                return true;
            }
        }
    }
    false
}

fn reachable_blocks(module: &Module, fd: &erek_ir::FunctionData) -> HashSet<erek_ir::BlockId> {
    let mut vis = HashSet::new();
    let Some(&entry) = fd.blocks.first() else {
        return vis;
    };
    let mut stack = vec![entry];
    for tr in &fd.try_regions {
        for c in &tr.catches {
            stack.push(c.handler);
        }
    }
    while let Some(bid) = stack.pop() {
        if !vis.insert(bid) {
            continue;
        }
        let Some(block) = module.block(bid) else {
            continue;
        };
        if let Some(&last_iid) = block.insts.last()
            && let Some(inst) = module.inst(last_iid)
        {
            match &inst.op {
                Op::Branch { dest } => stack.push(*dest),
                Op::CondBranch {
                    true_dest,
                    false_dest,
                    ..
                } => {
                    stack.push(*false_dest);
                    stack.push(*true_dest);
                }
                Op::Switch(sw) => {
                    stack.push(sw.default_dest);
                    for case in &sw.cases {
                        stack.push(case.target);
                    }
                }
                _ => {}
            }
        }
    }
    vis
}

fn func_has_no_outer_lex_captures(module: &Module, func: FuncId) -> bool {
    let Some(fd) = module.func(func) else {
        return false;
    };
    let reach = reachable_blocks(module, fd);
    let mut own_frames = 0usize;
    let mut non_tdz_used: HashSet<erek_ir::ValueId> = HashSet::new();
    for &bid in &fd.blocks {
        if !reach.contains(&bid) {
            continue;
        }
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if matches!(
                inst.op,
                Op::NewLexEnv {
                    parent: erek_ir::EnvBase::Current,
                    ..
                }
            ) {
                own_frames += 1;
            }
            if !matches!(
                inst.op,
                Op::ThrowUndefinedIfHole { .. } | Op::ThrowUndefinedIfHoleWithName { .. }
            ) {
                inst.op.for_each_operand(|v| {
                    non_tdz_used.insert(v);
                });
            }
        }
    }
    for &bid in &fd.blocks {
        if !reach.contains(&bid) {
            continue;
        }
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::GetLexVar { env, level, .. } => {
                    if let Some(res) = inst.result
                        && !non_tdz_used.contains(&res)
                    {
                        continue;
                    }
                    let eff = crate::names::effective_env_level(module, *env, *level) as usize;
                    if eff >= own_frames {
                        return false;
                    }
                }
                Op::PutLexVar { env, level, .. } => {
                    let eff = crate::names::effective_env_level(module, *env, *level) as usize;
                    if eff >= own_frames {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

fn func_stores_to_this(module: &Module, func: FuncId) -> bool {
    let Some(fd) = module.func(func) else {
        return false;
    };
    let Some(this_idx) = erek_ir::frame::this_param_index(module, fd) else {
        return false;
    };
    let Some(&this_vid) = fd.params.get(this_idx) else {
        return false;
    };
    let reach = reachable_blocks(module, fd);
    for &bid in &fd.blocks {
        if !reach.contains(&bid) {
            continue;
        }
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::StoreProp { object, .. }
                | Op::StoreOwnPropName { object, .. }
                | Op::StoreOwnPropIdx { object, .. }
                | Op::StoreOwnPropDyn { object, .. }
                | Op::DefineGetterSetterByValue { obj: object, .. }
                    if *object == this_vid =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

fn can_emit_sendable_ctor_directive(
    module: &Module,
    ctor: FuncId,
    members: erek_ir::ConstId,
    tail_items: Option<&[ClassTailItem]>,
) -> bool {
    let Some(items) = lit_of(module, members).and_then(Lit::into_array) else {
        return false;
    };
    let mut method_fids = Vec::new();
    for item in &items {
        match item {
            Lit::Array(sub) if sub.len() > 1 => return false,
            Lit::MethodRef(mf) => method_fids.push(*mf),
            _ => {}
        }
    }
    if func_stores_to_this(module, ctor) || !func_has_no_outer_lex_captures(module, ctor) {
        return false;
    }
    for mf in method_fids {
        if !func_has_no_outer_lex_captures(module, mf) {
            return false;
        }
    }
    if let Some(titems) = tail_items {
        for titem in titems {
            match titem {
                ClassTailItem::Method { func: mf, .. } => {
                    if !func_has_no_outer_lex_captures(module, *mf) {
                        return false;
                    }
                }
                ClassTailItem::StaticBlock(init_fid)
                | ClassTailItem::InstanceInit { func: init_fid, .. } => {
                    if func_stores_to_this(module, *init_fid)
                        || !func_has_no_outer_lex_captures(module, *init_fid)
                    {
                        return false;
                    }
                }
                ClassTailItem::PrivateMethodBind { .. } => return false,
            }
        }
    }
    true
}

fn is_default_derived_ctor_prepared(
    prep: Option<&PreparedFunc>,
    fold: Option<&crate::classfold::ClassFieldFold>,
) -> bool {
    if fold.is_some() {
        return false;
    }
    let Some(prep) = prep else {
        return false;
    };
    let mut kept: Vec<&Leaf> = Vec::new();
    for node in &prep.body {
        match node {
            SNode::Honest(_) => {}
            SNode::Stmts(leaves) => {
                for l in leaves {
                    if !matches!(l, Leaf::Raw(Stmt::Elided { .. })) {
                        kept.push(l);
                    }
                }
            }
            _ => return false,
        }
    }
    match kept.as_slice() {
        [
            Leaf::Raw(Stmt::Declare {
                name,
                value:
                    Expr::Call {
                        kind: CallKind::SuperForwardAllArgs,
                        ..
                    },
                value_id,
                ..
            }),
            Leaf::Raw(Stmt::Return(Some(ret))),
        ] => match ret {
            Expr::Temp { value, name: rname } => *value == *value_id || rname == name,
            Expr::Ident(rname) => rname == name,
            _ => false,
        },
        [
            Leaf::Raw(Stmt::Return(Some(Expr::Call {
                kind: CallKind::SuperForwardAllArgs,
                ..
            }))),
        ] => true,
        _ => false,
    }
}

pub(in crate::emit) fn prepare_static_block_body(body: &[SNode]) -> (Box<[SNode]>, bool) {
    let mut cloned = body.to_vec();
    if let Some(SNode::Stmts(leaves)) = cloned.last_mut()
        && matches!(
            leaves.last(),
            Some(Leaf::Raw(
                Stmt::Return(None) | Stmt::Return(Some(Expr::Lit(Lit::Undefined)))
            ))
        )
    {
        leaves.pop();
        if leaves.is_empty() {
            cloned.pop();
        }
    }
    let mut has_return = false;
    let mut stack: Vec<&[SNode]> = vec![&cloned];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    if leaves
                        .iter()
                        .any(|l| matches!(l, Leaf::Raw(Stmt::Return(_))))
                    {
                        has_return = true;
                        break;
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
        if has_return {
            break;
        }
    }
    if has_return {
        (body.to_vec().into_boxed_slice(), true)
    } else {
        (cloned.into_boxed_slice(), false)
    }
}

fn is_static_initializer_func(module: &Module, fid: FuncId) -> bool {
    let Some(fd) = module.func(fid) else {
        return false;
    };
    let name = sym_str(module, fd.name);
    if !name.ends_with("#static_initializer") {
        return false;
    }
    let hidden = erek_ir::frame::FrameSlots::of(module, fd)
        .implicit_count()
        .min(fd.params.len());
    if fd.params.len() > hidden {
        return false;
    }
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if matches!(
                inst.op,
                Op::GetUnmappedArgs
                    | Op::CopyRestArgs { .. }
                    | Op::LoadNewTarget
                    | Op::LoadSuper { .. }
                    | Op::StoreSuper { .. }
                    | Op::Call {
                        kind: CallKind::Super
                            | CallKind::SuperArrow
                            | CallKind::SuperSpread
                            | CallKind::SuperForwardAllArgs,
                        ..
                    }
            ) {
                return false;
            }
        }
    }
    true
}

fn is_concise_class_method_func(
    module: &Module,
    index: Option<&DecompileIndex>,
    fid: FuncId,
) -> bool {
    if index.is_some_and(|idx| idx.concise_method_funcs.contains(&fid)) {
        return true;
    }
    module.func(fid).is_some_and(|fd| {
        let s = sym_str(module, fd.name);
        s.starts_with("#~")
            && (s.contains(">#") || s.contains("<#"))
            && !s.ends_with("#static_initializer")
            && !s.ends_with("#instance_initializer")
    })
}

fn count_ssa_uses_in_nodes(nodes: &[SNode]) -> BTreeMap<erek_ir::ValueId, usize> {
    fn count_expr(root: &Expr, out: &mut BTreeMap<erek_ir::ValueId, usize>) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::Temp { value, .. } = cur {
                *out.entry(*value).or_insert(0) += 1;
            }
            crate::folds::push_expr_children(cur, &mut stack);
        }
    }
    let mut out = BTreeMap::new();
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in crate::folds::leaf_exprs(l) {
                            count_expr(e, &mut out);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    count_expr(cond, &mut out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        count_expr(c, &mut out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    count_expr(cond, &mut out);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    count_expr(iter, &mut out);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    count_expr(obj, &mut out);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    count_expr(disc, &mut out);
                    for c in cases {
                        for t in &c.tests {
                            count_expr(t, &mut out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    out
}

pub(in crate::emit) fn extract_class_tails(
    module: &Module,
    index: Option<&DecompileIndex>,
    nodes: &mut Vec<SNode>,
) -> BTreeMap<FuncId, Vec<ClassTailItem>> {
    let total_uses = count_ssa_uses_in_nodes(nodes);
    let mut out: BTreeMap<FuncId, Vec<ClassTailItem>> = BTreeMap::new();
    let mut stack: Vec<&mut [SNode]> = vec![nodes.as_mut_slice()];

    while let Some(seq) = stack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    extract_class_tails_in_leaves(module, index, leaves, &total_uses, &mut out);
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&mut c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&mut c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    out
}

fn extract_class_tails_in_leaves(
    module: &Module,
    index: Option<&DecompileIndex>,
    leaves: &mut Vec<Leaf>,
    total_uses: &BTreeMap<erek_ir::ValueId, usize>,
    out: &mut BTreeMap<FuncId, Vec<ClassTailItem>>,
) {
    let is_cls_ref = |e: &Expr, cls_vid: Option<erek_ir::ValueId>, names: &[String]| -> bool {
        match e {
            Expr::Temp { value, name } => {
                cls_vid == Some(*value) || names.iter().any(|n| n == name)
            }
            Expr::Ident(name) => names.iter().any(|n| n == name),
            _ => false,
        }
    };
    let is_proto_ref = |e: &Expr,
                        proto: Option<&(usize, erek_ir::ValueId, String)>,
                        cls_vid: Option<erek_ir::ValueId>,
                        names: &[String]|
     -> Option<bool> {
        if let Some((_, pvid, pname)) = proto {
            match e {
                Expr::Temp { value, name } if *value == *pvid || name == pname => {
                    return Some(true);
                }
                Expr::Ident(name) if name == pname => return Some(true),
                _ => {}
            }
        }
        if let Expr::PropName { object, name, .. } = e
            && name == "prototype"
            && is_cls_ref(object, cls_vid, names)
        {
            return Some(false);
        }
        None
    };

    let mut i = 0usize;
    while i < leaves.len() {
        let head = match &leaves[i] {
            Leaf::Raw(Stmt::Declare {
                name,
                value: Expr::Class { ctor, .. },
                value_id,
                ..
            }) => Some((*ctor, Some(*value_id), name.clone())),
            Leaf::Decl {
                name,
                value: Some(Expr::Class { ctor, .. }),
                ..
            } => Some((*ctor, None, name.clone())),
            Leaf::Raw(
                Stmt::LexStore {
                    name,
                    value: Expr::Class { ctor, .. },
                    ..
                }
                | Stmt::GlobalStore {
                    name,
                    value: Expr::Class { ctor, .. },
                    ..
                }
                | Stmt::ModuleStore {
                    name,
                    value: Expr::Class { ctor, .. },
                    ..
                },
            )
            | Leaf::Assign {
                target: name,
                value: Expr::Class { ctor, .. },
            } => Some((*ctor, None, name.clone())),
            _ => None,
        };
        let Some((ctor, cls_vid, cls_var)) = head else {
            i += 1;
            continue;
        };
        if out.contains_key(&ctor) {
            i += 1;
            continue;
        }

        let mut cls_names = vec![cls_var.clone(), sanitize(&cls_var)];
        let mut proto_decl: Option<(usize, erek_ir::ValueId, String)> = None;
        let mut proto_absorbed_uses = 0usize;
        let mut pending_init: Option<(usize, erek_ir::ValueId, String, FuncId)> = None;
        let mut pre_class_inserts: Vec<Leaf> = Vec::new();
        let mut remove_indices: Vec<usize> = Vec::new();
        let mut items: Vec<ClassTailItem> = Vec::new();

        let mut j = i + 1;
        while j < leaves.len() {
            match &leaves[j] {
                Leaf::Raw(Stmt::Elided { .. } | Stmt::PrivateNames { .. }) => {
                    j += 1;
                }
                Leaf::Raw(Stmt::Expr(Expr::PropName {
                    object, name: prop, ..
                })) if prop == "prototype" && is_cls_ref(object, cls_vid, &cls_names) => {
                    j += 1;
                }
                Leaf::Raw(Stmt::LexStore {
                    name: var_name,
                    slot: outer_slot,
                    value:
                        Expr::Closure {
                            body: ifid,
                            captures,
                            ..
                        },
                    ..
                }) if is_instance_initializer_func(module, *ifid) => {
                    try_absorb_instance_init(
                        module,
                        index,
                        ctor,
                        var_name,
                        Some(*outer_slot),
                        captures,
                        *ifid,
                        j,
                        &mut items,
                        &mut remove_indices,
                    );
                    j += 1;
                }
                Leaf::Raw(Stmt::Declare {
                    name: var_name,
                    value:
                        Expr::Closure {
                            body: ifid,
                            captures,
                            ..
                        },
                    ..
                })
                | Leaf::Assign {
                    target: var_name,
                    value:
                        Expr::Closure {
                            body: ifid,
                            captures,
                            ..
                        },
                }
                | Leaf::Decl {
                    name: var_name,
                    value:
                        Some(Expr::Closure {
                            body: ifid,
                            captures,
                            ..
                        }),
                    ..
                } if is_instance_initializer_func(module, *ifid) => {
                    try_absorb_instance_init(
                        module,
                        index,
                        ctor,
                        var_name,
                        None,
                        captures,
                        *ifid,
                        j,
                        &mut items,
                        &mut remove_indices,
                    );
                    j += 1;
                }
                Leaf::Raw(Stmt::LexStore {
                    level,
                    slot,
                    own,
                    name,
                    value:
                        closure @ Expr::Closure {
                            body: pm_fid,
                            captures,
                            ..
                        },
                }) if captures.is_empty() && is_private_method_func(module, index, *pm_fid) => {
                    if *own {
                        pre_class_inserts.push(Leaf::Raw(Stmt::LexStore {
                            level: *level,
                            slot: *slot,
                            own: true,
                            name: name.clone(),
                            value: Expr::Lit(Lit::Undefined),
                        }));
                    }
                    items.push(ClassTailItem::PrivateMethodBind {
                        var_name: sanitize(name),
                        closure: closure.clone(),
                        func: *pm_fid,
                    });
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Assign {
                    target: name,
                    value:
                        closure @ Expr::Closure {
                            body: pm_fid,
                            captures,
                            ..
                        },
                } if captures.is_empty() && is_private_method_func(module, index, *pm_fid) => {
                    items.push(ClassTailItem::PrivateMethodBind {
                        var_name: sanitize(name),
                        closure: closure.clone(),
                        func: *pm_fid,
                    });
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Decl {
                    name,
                    value:
                        Some(
                            closure @ Expr::Closure {
                                body: pm_fid,
                                captures,
                                ..
                            },
                        ),
                    ..
                }
                | Leaf::Raw(Stmt::Declare {
                    name,
                    value:
                        closure @ Expr::Closure {
                            body: pm_fid,
                            captures,
                            ..
                        },
                    ..
                }) if captures.is_empty() && is_private_method_func(module, index, *pm_fid) => {
                    pre_class_inserts.push(Leaf::Decl {
                        name: sanitize(name),
                        mutable: true,
                        value: None,
                    });
                    items.push(ClassTailItem::PrivateMethodBind {
                        var_name: sanitize(name),
                        closure: closure.clone(),
                        func: *pm_fid,
                    });
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Raw(
                    Stmt::LexStore { name, value, .. }
                    | Stmt::GlobalStore { name, value, .. }
                    | Stmt::ModuleStore { name, value, .. },
                )
                | Leaf::Assign {
                    target: name,
                    value,
                }
                | Leaf::Decl {
                    name,
                    value: Some(value),
                    ..
                } if is_cls_ref(value, cls_vid, &cls_names) => {
                    cls_names.push(name.clone());
                    cls_names.push(sanitize(name));
                    j += 1;
                }
                Leaf::Raw(Stmt::Declare {
                    name,
                    value:
                        Expr::PropName {
                            object, name: prop, ..
                        },
                    value_id,
                    ..
                }) if prop == "prototype"
                    && is_cls_ref(object, cls_vid, &cls_names)
                    && proto_decl.is_none() =>
                {
                    proto_decl = Some((j, *value_id, name.clone()));
                    j += 1;
                }
                Leaf::Raw(Stmt::Declare {
                    name,
                    value:
                        Expr::Closure {
                            body: init_fid,
                            captures,
                            ..
                        },
                    value_id,
                    ..
                }) if captures.is_empty()
                    && is_static_initializer_func(module, *init_fid)
                    && total_uses.get(value_id).copied() == Some(1) =>
                {
                    pending_init = Some((j, *value_id, name.clone(), *init_fid));
                    j += 1;
                }
                Leaf::Raw(Stmt::StoreProp {
                    object,
                    name,
                    value:
                        Expr::Closure {
                            body: m_fid,
                            captures,
                            ..
                        },
                    own: true,
                    ..
                }) if captures.is_empty()
                    && is_concise_class_method_func(module, index, *m_fid) =>
                {
                    let is_static = if let Some(used_pvid) =
                        is_proto_ref(object, proto_decl.as_ref(), cls_vid, &cls_names)
                    {
                        if used_pvid {
                            proto_absorbed_uses += 1;
                        }
                        false
                    } else if is_cls_ref(object, cls_vid, &cls_names) {
                        true
                    } else {
                        break;
                    };
                    items.push(ClassTailItem::Method {
                        is_static,
                        key: TailMethodKey::Name(name.clone()),
                        kind_override: None,
                        func: *m_fid,
                    });
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Raw(
                    Stmt::StoreDyn {
                        object,
                        key,
                        value:
                            Expr::Closure {
                                body: m_fid,
                                captures,
                                ..
                            },
                        own: true,
                    }
                    | Stmt::StoreIndex {
                        object,
                        index: key,
                        value:
                            Expr::Closure {
                                body: m_fid,
                                captures,
                                ..
                            },
                        own: true,
                    },
                ) if captures.is_empty() && is_concise_class_method_func(module, index, *m_fid) => {
                    let is_static = if let Some(used_pvid) =
                        is_proto_ref(object, proto_decl.as_ref(), cls_vid, &cls_names)
                    {
                        if used_pvid {
                            proto_absorbed_uses += 1;
                        }
                        false
                    } else if is_cls_ref(object, cls_vid, &cls_names) {
                        true
                    } else {
                        break;
                    };
                    let mkey = match key {
                        Expr::Lit(Lit::String(s)) => TailMethodKey::Name(s.clone()),
                        _ => TailMethodKey::Computed(key.clone()),
                    };
                    items.push(ClassTailItem::Method {
                        is_static,
                        key: mkey,
                        kind_override: None,
                        func: *m_fid,
                    });
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Raw(Stmt::Expr(Expr::DefineGetterSetter {
                    obj,
                    key,
                    getter,
                    setter,
                })) if matches!(
                    getter.as_ref(),
                    Expr::Closure { captures, .. } if captures.is_empty()
                ) || matches!(getter.as_ref(), Expr::Lit(Lit::Undefined)) =>
                {
                    let setter_ok = matches!(
                        setter.as_ref(),
                        Expr::Closure { captures, .. } if captures.is_empty()
                    ) || matches!(setter.as_ref(), Expr::Lit(Lit::Undefined));
                    if !setter_ok {
                        break;
                    }
                    let is_static = if let Some(used_pvid) =
                        is_proto_ref(obj, proto_decl.as_ref(), cls_vid, &cls_names)
                    {
                        if used_pvid {
                            proto_absorbed_uses += 1;
                        }
                        false
                    } else if is_cls_ref(obj, cls_vid, &cls_names) {
                        true
                    } else {
                        break;
                    };
                    let mkey = match key.as_ref() {
                        Expr::Lit(Lit::String(s)) => TailMethodKey::Name(s.clone()),
                        other => TailMethodKey::Computed(other.clone()),
                    };
                    let mut pushed = false;
                    if let Expr::Closure { body: g_fid, .. } = getter.as_ref() {
                        items.push(ClassTailItem::Method {
                            is_static,
                            key: mkey.clone(),
                            kind_override: Some(FunctionKind::Getter),
                            func: *g_fid,
                        });
                        pushed = true;
                    }
                    if let Expr::Closure { body: s_fid, .. } = setter.as_ref() {
                        items.push(ClassTailItem::Method {
                            is_static,
                            key: mkey,
                            kind_override: Some(FunctionKind::Setter),
                            func: *s_fid,
                        });
                        pushed = true;
                    }
                    if !pushed {
                        break;
                    }
                    remove_indices.push(j);
                    j += 1;
                }
                Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee,
                    this: Some(recv),
                    args,
                    kind: CallKind::Dynamic | CallKind::ClassInit,
                })) if args.is_empty() && is_cls_ref(recv, cls_vid, &cls_names) => {
                    if let Expr::Closure {
                        body: init_fid,
                        captures,
                        ..
                    } = callee.as_ref()
                        && captures.is_empty()
                        && is_static_initializer_func(module, *init_fid)
                    {
                        items.push(ClassTailItem::StaticBlock(*init_fid));
                        remove_indices.push(j);
                        j += 1;
                    } else if let Some((decl_j, init_vid, ref init_name, init_fid)) = pending_init
                        && matches!(
                            callee.as_ref(),
                            Expr::Temp { value, name } if *value == init_vid || name == init_name
                        )
                    {
                        items.push(ClassTailItem::StaticBlock(init_fid));
                        remove_indices.push(decl_j);
                        remove_indices.push(j);
                        pending_init = None;
                        j += 1;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }

        if !items.is_empty() {
            if let Some((p_idx, p_vid, _)) = proto_decl
                && total_uses.get(&p_vid).copied().unwrap_or(0) == proto_absorbed_uses
            {
                remove_indices.push(p_idx);
            }
            remove_indices.sort_unstable_by(|a, b| b.cmp(a));
            remove_indices.dedup();
            for ridx in remove_indices {
                leaves.remove(ridx);
            }
            let ins_count = pre_class_inserts.len();
            for (k, ins) in pre_class_inserts.into_iter().enumerate() {
                leaves.insert(i + k, ins);
            }
            out.insert(ctor, items);
            i += ins_count + 1;
            continue;
        } else if let Some((p_idx, p_vid, _)) = proto_decl
            && total_uses.get(&p_vid).copied() == Some(0)
        {
            // `es2abc` emits a dead `lda cls; ldobjbyname "prototype"; sta v_proto`
            // even on classes without post-buffer prototype methods (`fn-name-class`);
            // leave dead-temp sweeping to `sweep_dead_decls` or drop unused here.
            let _ = p_idx;
        }
        i += 1;
    }
}

fn is_instance_initializer_func(module: &Module, fid: FuncId) -> bool {
    module.func(fid).is_some_and(|fd| {
        let raw = sym_str(module, fd.name);
        raw == "instance_initializer" || raw.ends_with("#instance_initializer")
    })
}

fn is_private_method_func(module: &Module, index: Option<&DecompileIndex>, fid: FuncId) -> bool {
    match index {
        Some(idx) => idx.private_method_funcs.contains(&fid),
        None => {
            let mut found = false;
            crate::names::for_each_live_inst(module, |inst| {
                if let Op::CreatePrivateNames { names, .. } = &inst.op {
                    crate::names::for_each_private_method_in_const(module, *names, |mf| {
                        if mf == fid {
                            found = true;
                        }
                    });
                }
            });
            found
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "instance initializer absorption checks module/index, ctor, outer slot metadata, closure captures, and output vecs"
)]
fn try_absorb_instance_init(
    module: &Module,
    index: Option<&DecompileIndex>,
    ctor: FuncId,
    outer_var_name: &str,
    outer_slot: Option<u16>,
    captures: &[(String, Expr)],
    ifid: FuncId,
    leaf_idx: usize,
    items: &mut Vec<ClassTailItem>,
    remove_indices: &mut Vec<usize>,
) {
    if !captures.is_empty()
        || items
            .iter()
            .any(|it| matches!(it, ClassTailItem::InstanceInit { .. }))
        || crate::classfold::plan_with_index(module, ctor, index).is_some()
        || func_has_value_or_early_return(module, ifid)
    {
        return;
    }
    let Some((ctor_callee_name, ctor_slot)) = ctor_lex_init_callee_info(module, index, ctor) else {
        return;
    };
    if !outer_slot_matches(outer_var_name, outer_slot, ctor_slot) {
        return;
    }
    items.push(ClassTailItem::InstanceInit {
        ctor_callee_name,
        func: ifid,
    });
    remove_indices.push(leaf_idx);
}

fn outer_slot_matches(outer_var_name: &str, outer_slot: Option<u16>, ctor_slot: u16) -> bool {
    if let Some(s) = outer_slot {
        return s == ctor_slot;
    }
    if super::is_fallback_lexenv_name(outer_var_name)
        && let Some((_, s_str)) = outer_var_name.split_once('_')
        && let Ok(s) = s_str.parse::<u16>()
    {
        return s == ctor_slot;
    }
    true
}

fn value_is_undefined_const(module: &Module, v: erek_ir::ValueId) -> bool {
    let chased = crate::recover::chase_mov(module, v);
    let cid = match module.value(chased).map(|vd| vd.def) {
        Some(erek_ir::ValueDef::Const(cid)) => Some(cid),
        Some(erek_ir::ValueDef::Inst(iid)) => match module.inst(iid).map(|i| &i.op) {
            Some(Op::LoadConst(cid)) => Some(*cid),
            _ => None,
        },
        _ => None,
    };
    cid.and_then(|c| lit_of(module, c))
        .is_some_and(|l| matches!(l, Lit::Undefined))
}

fn func_has_value_or_early_return(module: &Module, fid: FuncId) -> bool {
    let Some(fd) = module.func(fid) else {
        return true;
    };
    let last_bid = fd.blocks.last().copied();
    for &bid in &fd.blocks {
        let Some(block) = module.block(bid) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::Return { value } = &inst.op {
                if Some(bid) != last_bid {
                    return true;
                }
                if let Some(v) = value
                    && !value_is_undefined_const(module, *v)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn ctor_lex_init_callee_info(
    module: &Module,
    index: Option<&DecompileIndex>,
    ctor: FuncId,
) -> Option<(String, u16)> {
    let ctor_fd = module.func(ctor)?;
    let mut matched: Option<(erek_ir::InstId, u16, u16)> = None;
    for &bid in &ctor_fd.blocks {
        let block = module.block(bid)?;
        for &iid in &block.insts {
            let inst = module.inst(iid)?;
            let Op::Call {
                callee,
                this: Some(_),
                args,
                kind: CallKind::ClassInit | CallKind::Dynamic,
            } = &inst.op
            else {
                continue;
            };
            if !args.is_empty() {
                continue;
            }
            let chased = crate::recover::chase_mov(module, *callee);
            let erek_ir::ValueDef::Inst(def_iid) = module.value(chased)?.def else {
                continue;
            };
            let Op::GetLexVar {
                env,
                level,
                slot,
                kind: erek_ir::LexEnvKind::Plain | erek_ir::LexEnvKind::Sendable,
            } = &module.inst(def_iid)?.op
            else {
                continue;
            };
            if let Some(res) = inst.result {
                let mut used = false;
                for &bb in &ctor_fd.blocks {
                    for &other in &module.block(bb)?.insts {
                        if module.inst(other)?.op.operands().contains(&res) {
                            used = true;
                            break;
                        }
                    }
                    if used {
                        break;
                    }
                }
                if used {
                    continue;
                }
            }
            let eff_level = crate::names::effective_env_level(module, *env, *level);
            match matched {
                None => matched = Some((def_iid, eff_level, *slot)),
                Some((_, ml, ms)) if ml == eff_level && ms == *slot => {}
                Some(_) => return None,
            }
        }
    }
    let (def_iid, eff_level, slot) = matched?;
    let scopes = crate::names::NameScopes::build_with_index(module, ctor, index);
    let callee_name = scopes
        .name_of(def_iid)
        .map(sanitize)
        .unwrap_or_else(|| format!("v{eff_level}_{slot}"));
    Some((callee_name, slot))
}

fn leaf_exprs_mut_for_this(leaf: &mut Leaf) -> Vec<&mut Expr> {
    match leaf {
        Leaf::Raw(stmt) => match stmt {
            Stmt::Declare { value, .. }
            | Stmt::PhiAssign { value, .. }
            | Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. }
            | Stmt::Expr(value)
            | Stmt::Throw(value)
            | Stmt::ThrowIfNotObject { value, .. }
            | Stmt::Return(Some(value))
            | Stmt::CondBranch { cond: value, .. } => vec![value],
            Stmt::StoreProp { object, value, .. }
            | Stmt::StorePrivate { object, value, .. }
            | Stmt::DefineMethod {
                object,
                func: value,
                ..
            } => vec![object, value],
            Stmt::StoreIndex {
                object,
                index: key,
                value,
                ..
            }
            | Stmt::StoreDyn {
                object, key, value, ..
            } => vec![object, key, value],
            Stmt::StoreSuper { key, value, .. } => key.iter_mut().chain([value]).collect(),
            Stmt::Switch { disc, cases, .. } => [disc]
                .into_iter()
                .chain(cases.iter_mut().map(|(e, _)| e))
                .collect(),
            _ => Vec::new(),
        },
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => vec![obj],
        Leaf::Decl { value: Some(v), .. } | Leaf::Assign { value: v, .. } => vec![v],
        Leaf::Decl { value: None, .. } => Vec::new(),
    }
}

fn rewrite_free_this_in_expr(root: &mut Expr, replacement: &Expr) {
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if matches!(cur, Expr::Ident(s) if s == "this") {
            *cur = replacement.clone();
            continue;
        }
        stack.extend(crate::folds::expr_children_mut(cur));
    }
}

fn rewrite_free_this_in_nodes(nodes: &mut [SNode], replacement: &Expr) {
    if matches!(replacement, Expr::Ident(s) if s == "this") {
        return;
    }
    let mut stack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs_mut_for_this(l) {
                            rewrite_free_this_in_expr(e, replacement);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    rewrite_free_this_in_expr(cond, replacement);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        rewrite_free_this_in_expr(c, replacement);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    rewrite_free_this_in_expr(cond, replacement);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    rewrite_free_this_in_expr(iter, replacement);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    rewrite_free_this_in_expr(obj, replacement);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&mut c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    rewrite_free_this_in_expr(disc, replacement);
                    for c in cases {
                        for t in &mut c.tests {
                            rewrite_free_this_in_expr(t, replacement);
                        }
                        stack.push(&mut c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

pub(in crate::emit) fn inline_instance_init_in_ctor(
    ctor_body: &mut Vec<SNode>,
    callee_name: &str,
    init_body: &[SNode],
) -> bool {
    let mut replaced_any = false;
    let mut stack: Vec<&mut Vec<SNode>> = vec![ctor_body];
    while let Some(seq) = stack.pop() {
        let mut idx = 0usize;
        while idx < seq.len() {
            let split_match = if let SNode::Stmts(leaves) = &seq[idx] {
                let mut aliases: BTreeSet<String> = BTreeSet::from([callee_name.to_string()]);
                let mut found: Option<(usize, Expr)> = None;
                for (li, leaf) in leaves.iter().enumerate() {
                    if let Leaf::Raw(Stmt::Declare {
                        name,
                        value: Expr::Ident(n) | Expr::Temp { name: n, .. },
                        ..
                    }) = leaf
                        && (aliases.contains(n) || sanitize(n) == callee_name)
                    {
                        aliases.insert(name.clone());
                    } else if let Leaf::Raw(Stmt::Expr(Expr::Call {
                        callee,
                        this: Some(recv),
                        args,
                        kind: CallKind::Dynamic | CallKind::ClassInit,
                    })) = leaf
                        && args.is_empty()
                        && matches!(
                            callee.as_ref(),
                            Expr::Ident(n) | Expr::Temp { name: n, .. }
                                if aliases.contains(n) || sanitize(n) == callee_name
                        )
                    {
                        found = Some((li, (**recv).clone()));
                        break;
                    }
                }
                found
            } else {
                None
            };
            if let Some((li, recv)) = split_match {
                let mut leaves = match &mut seq[idx] {
                    SNode::Stmts(inner) => std::mem::take(inner),
                    _ => unreachable!("checked SNode::Stmts above"),
                };
                seq.remove(idx);
                let after = leaves.split_off(li + 1);
                leaves.pop();
                let mut inlined = init_body.to_vec();
                rewrite_free_this_in_nodes(&mut inlined, &recv);
                let mut next_idx = idx;
                if !leaves.is_empty() {
                    seq.insert(next_idx, SNode::Stmts(leaves));
                    next_idx += 1;
                }
                seq.insert(next_idx, SNode::Block(inlined));
                next_idx += 1;
                if !after.is_empty() {
                    seq.insert(next_idx, SNode::Stmts(after));
                }
                replaced_any = true;
                idx = next_idx;
                continue;
            }
            idx += 1;
        }
        for n in seq.iter_mut() {
            match n {
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => stack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        stack.push(f);
                    }
                    for c in catches {
                        stack.push(&mut c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&mut c.body);
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    replaced_any
}

fn collect_defined_private_names_in_func(
    module: &Module,
    index: Option<&DecompileIndex>,
    func: FuncId,
    out: &mut BTreeSet<String>,
) {
    let Some(f) = module.func(func) else {
        return;
    };
    let scopes = crate::names::NameScopes::build_with_index(module, func, index);
    for &b in &f.blocks {
        let Some(block) = module.block(b) else {
            continue;
        };
        for &iid in &block.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if let Op::DefinePrivate { level, slot, .. } = &inst.op {
                let name = scopes
                    .name_of(iid)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("p{level}_{slot}"));
                out.insert(name);
            }
        }
    }
}
