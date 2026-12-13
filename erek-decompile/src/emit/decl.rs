//! Function, class, method, and TypeScript signature emission.

use super::*;

impl<'m> Emitter<'m> {
    fn should_emit_use_strict(&self, func: FuncId, rf: &RecoveredFunc) -> bool {
        self.module
            .func(func)
            .is_some_and(|fd| fd.modifiers.contains(erek_ir::Modifiers::STRICT))
            && rf.params[rf.hidden_params.min(rf.params.len())..]
                .iter()
                .all(|p| !p.starts_with("..."))
    }

    /// Returns the (legalized, minted) emitted name and the raw name.
    pub(crate) fn emit_top_level_function(
        &mut self,
        func: FuncId,
        out: &mut String,
    ) -> (String, String) {
        if self.opts.has_sugar_extension()
            && let Some(ext) = self.opts.extension.clone()
            && let Some((emitted_name, raw_name)) = ext.try_emit_top_level_func(self, func, out)
        {
            self.fn_names.reserve(&emitted_name);
            return (emitted_name, raw_name);
        }
        let is_module_init = self.module.func(func).is_some_and(|fd| {
            fd.role.is_module_init() || sym_str(self.module, fd.name) == "func_main_0"
        });
        let (rf, mut body) = self.func_nodes(func, true);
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
        self.stats.functions += 1;
        self.current_fn_has_fallback = false;
        self.current_kind = rf.kind;
        let raw = rf.name.clone();
        let name = self.fn_names.mint(&raw);
        let (params, ret) = self.params_ret(&rf);
        let keyword = fn_decl_keyword(rf.kind);
        if rf.kind == FunctionKind::Constructor {
            out.push_str("/* constructor outside a class context (data shape) */\n");
        }
        self.hoisted = escaped_temps(&body);
        out.push_str(&format!("{keyword} {name}({params}){ret} {{\n"));
        if self.should_emit_use_strict(func, &rf) {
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
        self.emitting_funcs.insert(func);
        self.emit_nodes(&body, 1, out);
        self.emitting_funcs.remove(&func);
        self.active_ts_decorators = prev_decorators;
        out.push_str("}\n");
        if self.current_fn_has_fallback {
            self.stats.functions_with_fallbacks += 1;
        }
        (name, raw)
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
        reason = "inline function entry threads func id, indent, style, inline pool, decorator plan, task stack, and output"
    )]
    pub(in crate::emit) fn step_enter_inline_func<'b>(
        &mut self,
        func: FuncId,
        indent: usize,
        style: InlineHeaderStyle,
        inline_pool: &'b BTreeMap<FuncId, PreparedFunc>,
        subst_body: Option<&'b [SNode]>,
        subst_params: Option<&'b [String]>,
        inline_dec_plan: Option<&'b crate::decorators::ClassDecoratorPlan>,
        dec_scope: &mut stmt::TsDecoratorScope<'b>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        let body_pad = "  ".repeat(indent);
        if !self.emitting_funcs.insert(func) {
            *self
                .stats
                .fallback_comments
                .entry("DefineFunc(cycle)")
                .or_insert(0) += 1;
            self.current_fn_has_fallback = true;
            let rf = crate::recover::recover_func(self.module, func);
            let (params, mut ret) = self.params_ret(&rf);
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
            out.push_str(&format!(
                "{body_pad}/* fallback DefineFunc(cycle): cyclic inline function reference fn#{} */\n",
                func.index()
            ));
            out.push_str(&style.closing);
            return;
        }

        let Some(p) = inline_pool.get(&func) else {
            self.emitting_funcs.remove(&func);
            return;
        };
        self.stats.function_bodies += 1;
        self.stats.structure =
            merge_struct_stats(std::mem::take(&mut self.stats.structure), &p.struct_stats);
        self.stats.folds = merge_fold_stats(std::mem::take(&mut self.stats.folds), &p.fold_stats);

        let active_body: &'b [SNode] = subst_body.unwrap_or(&p.body);
        let active_params: &[String] = subst_params.unwrap_or(&p.rf.params);
        let (params, mut ret) = if self.current_dialect == erek_ir::Dialect::StaticArkTS {
            let mut rf_clone;
            let rf_ref = if let Some(sp) = subst_params {
                rf_clone = p.rf.clone();
                rf_clone.params = sp.to_vec();
                &rf_clone
            } else {
                &p.rf
            };
            let force_void = style.arrow
                && !matches!(rf_ref.kind, FunctionKind::Async | FunctionKind::AsyncArrow)
                && !crate::static_folds::is_static_async_func(self.module, func)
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
        if self.class_depth == 0 && self.should_emit_use_strict(func, &p.rf) {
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
        let extra_lex =
            self.own_child_only_lex_decls(func, active_params, active_body, &ldecls, inline_pool);
        for d in extra_lex {
            if !suppressed_fn_lets.contains(&d) {
                out.push_str(&format!("{body_pad}let {d};\n"));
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
        tasks.push(PrintTask::ExitInlineFunc {
            func,
            prev_kind,
            prev_hoisted,
            prev_dec_scope,
            closing: style.closing,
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
        reason = "class emission threads indent, name, ctor, heritage, members, attrs, and task stack"
    )]
    pub(in crate::emit) fn step_start_class<'b>(
        &mut self,
        pad: &str,
        indent: usize,
        name: &str,
        ctor: FuncId,
        heritage: Option<&'b Expr>,
        members: erek_ir::ConstId,
        member_attrs: &'b [erek_ir::op::MemberAttrs],
        sendable: bool,
        cls_decs: Option<&'b crate::decorators::ClassDecorators>,
        tasks: &mut Vec<PrintTask<'b>>,
        out: &mut String,
    ) {
        if self.opts.has_sugar_extension()
            && !sendable
            && let Some((rendered, delta_stats, had_fb)) = self
                .sugar_components
                .get(&(ctor, name.to_string()))
                .cloned()
        {
            super::accumulate_decompile_stats(&mut self.stats, &delta_stats);
            if had_fb {
                self.current_fn_has_fallback = true;
            }
            for line in rendered.lines() {
                if line.is_empty() {
                    out.push('\n');
                } else {
                    out.push_str(pad);
                    out.push_str(line);
                    out.push('\n');
                }
            }
            return;
        }
        self.stats.classes += 1;
        if sendable {
            out.push_str(&format!(
                "{pad}/* sendable class (DefineSendableClass — no JS surface syntax) */\n"
            ));
        }
        let has_any_decs = cls_decs.is_some_and(|d| !d.is_empty());
        tasks.push(PrintTask::StartClassBody {
            pad: pad.to_string(),
            indent,
            ctor,
            members,
            member_attrs,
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
        if self.hoisted.contains(name) && !has_any_decs {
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
        members: erek_ir::ConstId,
        member_attrs: &'b [erek_ir::op::MemberAttrs],
        decorators: Option<&'b crate::decorators::ClassDecorators>,
        tasks: &mut Vec<PrintTask<'b>>,
        _out: &mut String,
    ) {
        self.class_depth += 1;

        let mut priv_names: BTreeSet<String> = BTreeSet::new();
        collect_private_names_with_index(self.module, self.index, ctor, &mut priv_names);
        let member_items = lit_of(self.module, members).and_then(Lit::into_array);
        if let Some(items) = &member_items {
            for item in items {
                if let Lit::MethodRef(f) = item {
                    collect_private_names_with_index(self.module, self.index, *f, &mut priv_names);
                }
            }
        }
        let fold = crate::classfold::plan_with_index(self.module, ctor, self.index);
        let folded_names: BTreeSet<&str> = fold
            .iter()
            .flat_map(|f| f.fields.iter().map(|(n, _)| n.as_str()))
            .collect();
        let mut priv_text = String::new();
        for pname in &priv_names {
            if folded_names.contains(pname.as_str()) {
                continue;
            }
            priv_text.push_str(&format!(
                "{pad}  #{};\n",
                super::expr::format_private_ident(pname)
            ));
        }
        if let Some(fold) = &fold {
            for (fname, cid) in &fold.fields {
                let value = lit_of(self.module, *cid)
                    .map(|l| self.render_lit_js(&l))
                    .unwrap_or_else(|| "undefined /* non-literal field value */".to_string());
                priv_text.push_str(&format!(
                    "{pad}  #{} = {}; /* es2abc instance-initializer fold */\n",
                    super::expr::format_private_ident(fname),
                    value
                ));
            }
        }

        tasks.push(PrintTask::CloseClass { pad: pad.clone() });

        let mut method_keys: BTreeSet<crate::decorators::DecoratedMemberKey> = BTreeSet::new();
        if let Some(items) = member_items {
            let mut raw_methods: Vec<(String, FuncId, Option<&'b erek_ir::op::MemberAttrs>)> =
                Vec::new();
            let mut pending: Option<String> = None;
            let mut skipped = 0usize;
            let mut member_idx = 0usize;
            for mut item in items {
                match &mut item {
                    Lit::String(s) => pending = Some(std::mem::take(s)),
                    Lit::MethodRef(f) => {
                        let mname = pending.take().unwrap_or_else(|| format!("m${}", f.index()));
                        let attrs = member_attrs.get(member_idx);
                        member_idx += 1;
                        method_keys.insert(crate::decorators::DecoratedMemberKey {
                            is_static: attrs.is_some_and(|a| a.is_static),
                            name: mname.clone(),
                        });
                        raw_methods.push((mname, *f, attrs));
                    }
                    _ => skipped += 1,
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

        tasks.push(PrintTask::EnterInlineFunc {
            func: ctor,
            indent: indent + 2,
            closure_key: None,
            style: InlineHeaderStyle {
                open_paren: false,
                drop_ret_ty: true,
                arrow: false,
                closing: format!("{pad}  }}\n"),
            },
        });
        tasks.push(PrintTask::RawOwned(format!("{pad}  constructor(")));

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
            style: InlineHeaderStyle {
                open_paren: false,
                drop_ret_ty: false,
                arrow: false,
                closing: format!("{pad}  }}\n"),
            },
        });
        tasks.push(PrintTask::RawOwned(format!(
            "{pad}  {placement}{prefix}{key}("
        )));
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
    pub fn params_ret(&self, rf: &RecoveredFunc) -> (String, String) {
        if self.current_dialect == erek_ir::Dialect::StaticArkTS
            || self
                .module
                .func(rf.func)
                .is_some_and(|f| self.module.func_dialect(f) == erek_ir::Dialect::StaticArkTS)
        {
            return self.format_static_params_ret(rf);
        }
        let visible = &rf.params[rf.hidden_params.min(rf.params.len())..];
        if !self.opts.ts {
            return (visible.join(", "), String::new());
        }
        let sig: Option<&Signature> = self.module.func(rf.func).and_then(|f| f.sig.as_ref());
        let Some(sig) = sig else {
            return (visible.join(", "), String::new());
        };
        if sig.param_tys.len() != rf.params.len() {
            // Misaligned declaration — annotate nothing (honest skip).
            return (visible.join(", "), String::new());
        }
        let params = visible
            .iter()
            .enumerate()
            .map(|(i, p)| {
                format!(
                    "{p}: {}",
                    ty_ts(self.module, &sig.param_tys[rf.hidden_params + i])
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let ret = match (&sig.return_ty, rf.kind) {
            // TS forbids a return annotation on constructors.
            (Some(t), FunctionKind::Constructor) => {
                let _ = t;
                String::new()
            }
            (Some(t), _) => format!(": {}", ty_ts(self.module, t)),
            (None, _) => String::new(),
        };
        (params, ret)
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
    fn collect_expr(root: &Expr, out: &mut HashSet<String>) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::Ident(n) = cur
                && super::is_fallback_lexenv_name(n)
            {
                out.insert(n.clone());
            }
            stack.extend(crate::folds::expr_children(cur));
        }
    }
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::LexStore { name, value, .. }) => {
                                let clean = sanitize(name);
                                if super::is_fallback_lexenv_name(&clean) {
                                    out.insert(clean);
                                }
                                collect_expr(value, out);
                            }
                            Leaf::Assign { target, value } => {
                                if super::is_fallback_lexenv_name(target) {
                                    out.insert(target.clone());
                                }
                                collect_expr(value, out);
                            }
                            _ => {
                                for e in crate::folds::leaf_exprs(l) {
                                    collect_expr(e, out);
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
                    collect_expr(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr(cond, out);
                    stack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    collect_expr(iter, out);
                    stack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    collect_expr(obj, out);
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
                    collect_expr(disc, out);
                    for c in cases {
                        for t in &c.tests {
                            collect_expr(t, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}
