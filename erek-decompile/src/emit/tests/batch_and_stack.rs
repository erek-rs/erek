//! Multi-batch streaming, orphan-lexenv prefiltering, Round-3 ops, and 256 KiB stack tests.

use super::*;

#[test]
fn orphan_lexenv_prefilter_matches_naive_full_module_scan() {
    use erek_ir::function::{Catch, DebugData, LocalName, LocalScope, TryRegion};
    use erek_ir::op::ModuleVarKind;

    let mut m = mk_module();

    // 1. Plain functions without lexvars (majority path skipped by prefilter).
    for k in 0..40 {
        let f = add_fn(&mut m, &format!("plain_{k}"));
        let b = entry_of(&m, f);
        let c = m.consts.push(Const::number(k as f64));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(&mut m, b, Op::Return { value: Some(v) });
    }

    // 2. Function with unnamed `NewLexEnv` + `PutLexVar` / `GetLexVar` (`v0_0`, `v1_2`).
    let f_lex = add_fn(&mut m, "with_lex");
    {
        let b = entry_of(&m, f_lex);
        let _env = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let c = m.consts.push(Const::number(1.0));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: v,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let rd = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 3,
                slot: 2,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(rd) });
    }

    // 3. Function reading a global whose identifier happens to match `v<d>_<d>`.
    let f_glob = add_fn(&mut m, "with_fallback_global");
    {
        let b = entry_of(&m, f_glob);
        let gsym = m.sym.intern("v4_7");
        let g = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: gsym,
                default: None,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(g) });
    }

    // 4. Function whose debug param_names and catch local_names match `v<d>_<d>`.
    let f_dbg = add_fn(&mut m, "with_fallback_debug");
    {
        let _this = add_param(&mut m, f_dbg);
        let p = add_param(&mut m, f_dbg);
        let b0 = entry_of(&m, f_dbg);
        let bh = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f_dbg).unwrap().blocks.push(bh);
        m.block_mut(bh)
            .unwrap()
            .preds
            .push(erek_ir::function::Edge {
                from: b0,
                kind: erek_ir::function::EdgeKind::Exceptional,
            });
        let exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(bh),
            ty: Ty::Any,
        });
        m.func_mut(f_dbg).unwrap().try_regions.push(TryRegion {
            protected: vec![b0],
            catches: vec![Catch {
                handler: bh,
                exception: exc,
                type_class: None,
            }],
        });
        let call_res = emit_val(
            &mut m,
            b0,
            Op::Call {
                callee: p,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m,
            b0,
            Op::Return {
                value: Some(call_res),
            },
        );
        let handler_ret = push_inst(&mut m, bh, Op::Return { value: Some(exc) });

        let psym = m.sym.intern("v5_6");
        let lsym = m.sym.intern("v7_8");
        m.func_mut(f_dbg).unwrap().debug = Some(DebugData {
            param_names: vec![psym],
            local_names: vec![LocalName {
                name: lsym,
                ty: None,
                scope: Some(LocalScope {
                    start: handler_ret,
                    end: handler_ret,
                }),
            }],
            ..DebugData::default()
        });
    }

    // 5. Module slot resolved via TDZ guard to `v9_10`, read in a separate function.
    let f_mod_tdz = add_fn(&mut m, "mod_tdz");
    {
        let b = entry_of(&m, f_mod_tdz);
        let mv = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let msym = m.sym.intern("v9_10");
        push_inst(
            &mut m,
            b,
            Op::ThrowUndefinedIfHoleWithName {
                name: msym,
                value: mv,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(mv) });
    }
    let f_mod_reader = add_fn(&mut m, "mod_reader");
    {
        let b = entry_of(&m, f_mod_reader);
        let mv = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let mv2 = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let sum = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: mv,
                rhs: mv2,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(sum) });
    }

    // 5b. Named `NewLexEnvWithName` + `GetLexVar`/`PutLexVar` MUST be skipped by
    //     `func_may_have_orphan_lexenv` when no fallback `v<d>_<d>` slot exists.
    let f_named_parent = add_fn(&mut m, "named_parent");
    let f_named_child = add_fn(&mut m, "named_child");
    {
        let b_p = entry_of(&m, f_named_parent);
        let s_x = m.sym.intern("namedSlot");
        let cs_x = m.consts.intern(Const::String(s_x));
        let arr = m.consts.push_array(vec![cs_x]);
        let _ = emit_val(
            &mut m,
            b_p,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                scope_names: arr,
            },
        );
        let c = m.consts.push(Const::number(42.0));
        let v = emit_val(&mut m, b_p, Op::LoadConst(c));
        push_inst(
            &mut m,
            b_p,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: v,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let df = emit_val(
            &mut m,
            b_p,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: f_named_child,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(&mut m, b_p, Op::Return { value: Some(df) });

        let b_c = entry_of(&m, f_named_child);
        let rd = emit_val(
            &mut m,
            b_c,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b_c, Op::Return { value: Some(rd) });
    }

    let index = DecompileIndex::build(&m);
    assert!(!func_may_have_orphan_lexenv(
        &m,
        f_named_parent,
        &index,
        false
    ));
    assert!(!func_may_have_orphan_lexenv(
        &m,
        f_named_child,
        &index,
        false
    ));
    assert!(func_may_have_orphan_lexenv(&m, f_lex, &index, false));
    let fast = collect_module_orphan_lexenv_names(&m, &index);
    let consumed = consumed_functions_cached(&m, &index.const_method_refs);
    let scope_table = crate::emit::OrphanScopeTable::build(&m, &index, &consumed, &BTreeSet::new());
    let mut naive = BTreeSet::new();
    for i in 0..m.functions.len() {
        let rf = recover_func_with_index(&m, FuncId::new(i as u32), &index);
        naive.extend(scope_table.orphans_in_recovered_func(&m, &index, &rf));
    }
    assert_eq!(fast, naive);
    assert!(
        !fast.contains("v0_1") && !fast.contains("v5_6"),
        "locally-owned slot v0_1 and param v5_6 must not be module-top orphans: {fast:?}"
    );
    for expected in ["v3_2", "v4_7", "v7_8", "v9_10"] {
        assert!(fast.contains(expected), "missing {expected} in {fast:?}");
    }
}

#[test]
fn decompile_module_to_writer_multi_batch_and_shared_inline_closures_match() {
    let mut m = mk_module();

    // Shared inline closure referenced BOTH twice inside one function (tail-dup
    // simulation) AND across multiple 256-function batches.
    let shared_inline = add_fn(&mut m, "shared_cb");
    {
        let _this = add_param(&mut m, shared_inline);
        let x = add_param(&mut m, shared_inline);
        let b = entry_of(&m, shared_inline);
        push_inst(&mut m, b, Op::Return { value: Some(x) });
    }

    // Span >2 full bounded batches AND attach 25 inline closures to several roots so
    // `next_bounded_top_batch` exercises adaptive transitive batch capping (`<= 512`).
    let total_top = MAX_BATCH_PREPARED_FUNCS + 80;
    for k in 0..total_top {
        let name = if k == total_top - 1 {
            "func_main_0".to_string()
        } else {
            format!("top_fn_{k}")
        };
        let f = add_fn(&mut m, &name);
        let _this = add_param(&mut m, f);
        let b = entry_of(&m, f);
        if k < 30 {
            let mut acc_v = None;
            for j in 0..25 {
                let child = add_fn(&mut m, &format!("inline_{k}_{j}"));
                let _cthis = add_param(&mut m, child);
                let cb = entry_of(&m, child);
                let cc = m.consts.push(Const::number((k * 100 + j) as f64));
                let cv = emit_val(&mut m, cb, Op::LoadConst(cc));
                push_inst(&mut m, cb, Op::Return { value: Some(cv) });
                let df = emit_val(
                    &mut m,
                    b,
                    Op::DefineFunc {
                        env: erek_ir::EnvBase::Current,
                        body: child,
                        captures: vec![],
                        length: 0,
                    },
                );
                let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
                acc_v = Some(match acc_v {
                    None => cl,
                    Some(prev) => emit_val(
                        &mut m,
                        b,
                        Op::BinaryOp {
                            op: BinOp::Add,
                            lhs: prev,
                            rhs: cl,
                        },
                    ),
                });
            }
            push_inst(&mut m, b, Op::Return { value: acc_v });
            continue;
        }
        if k % 100 == 0 {
            // Emit `shared_inline` twice inside the same function AND across batches.
            let df1 = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Current,
                    body: shared_inline,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl1 = emit_val(&mut m, b, Op::AllocClosure { func: df1 });
            let df2 = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    env: erek_ir::EnvBase::Current,
                    body: shared_inline,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl2 = emit_val(&mut m, b, Op::AllocClosure { func: df2 });
            let pair = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: cl1,
                    rhs: cl2,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(pair) });
        } else {
            let c = m.consts.push(Const::number(k as f64));
            let v = emit_val(&mut m, b, Op::LoadConst(c));
            push_inst(&mut m, b, Op::Return { value: Some(v) });
        }
    }

    for opts in [
        EmitOptions::default(),
        EmitOptions {
            ts: true,
            call_entry: true,
            ..EmitOptions::default()
        },
    ] {
        let buffered = decompile_module(&m, &opts);
        let mut raw_out = Vec::new();
        let writer_stats =
            decompile_module_to_writer(&m, &opts, &mut raw_out).expect("stream to Vec");
        let streamed_text = String::from_utf8(raw_out).expect("UTF-8");
        assert_eq!(streamed_text, buffered.text);
        assert_eq!(writer_stats, buffered.stats);
        assert_eq!(writer_stats.functions, total_top);
    }

    // Verify I/O write error propagates cleanly without panicking.
    struct FailAfter {
        rem: usize,
    }
    impl Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.rem == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "simulated sink failure",
                ));
            }
            let n = buf.len().min(self.rem);
            self.rem -= n;
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut failing = FailAfter { rem: 128 };
    let err = decompile_module_to_writer(&m, &EmitOptions::default(), &mut failing)
        .expect_err("must surface BrokenPipe");
    assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
}

#[test]
fn emit_walkers_survive_deep_nesting_and_cycles_on_256k_stack() {
    // Build 5,000-deep trees (a recursive debug-build walker uses >1 MiB of call
    // stack at depth 5,000 and overflows a 256 KiB stack immediately).
    let mut deep_expr = Expr::Ident("v12_34".to_string());
    for _ in 0..5_000 {
        deep_expr = Expr::Unary {
            op: UnOp::LogicalNot,
            operand: Box::new(deep_expr),
        };
    }
    let rf = RecoveredFunc {
        func: FuncId::new(0),
        name: "deep".to_string(),
        kind: FunctionKind::Function,
        params: Vec::new(),
        hidden_params: 0,
        blocks: vec![crate::recover::BlockStmts {
            block: BlockId::new(0),
            preds: Vec::new(),
            stmts: vec![Stmt::Expr(deep_expr)],
        }],
        histogram: BTreeMap::new(),
    };

    let mut deep_nodes = vec![SNode::Stmts(vec![
        Leaf::Raw(Stmt::ScopePush { names: vec![None] }),
        Leaf::Raw(Stmt::LexStore {
            level: 0,
            slot: 0,
            own: true,
            name: "inner_lex".to_string(),
            value: Expr::Temp {
                value: ValueId::new(0),
                name: "esc_tmp".to_string(),
            },
        }),
    ])];
    for step in 0..4_000 {
        deep_nodes = if step % 2 == 0 {
            vec![SNode::If {
                cond: id("c"),
                then: deep_nodes,
                otherwise: Vec::new(),
            }]
        } else {
            vec![SNode::DoWhile {
                label: None,
                body: deep_nodes,
                cond: id("c"),
            }]
        };
    }
    deep_nodes.insert(
        0,
        SNode::If {
            cond: id("c0"),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Declare {
                name: "esc_tmp".to_string(),
                mutable: false,
                value: num(1.0),
                value_id: ValueId::new(0),
            })])],
            otherwise: Vec::new(),
        },
    );

    // Flat 5,000-function DefineFunc chain + cycle (`f_4999 -> f_0`) and a
    // 5,000-deep ConstPool ArrayLiteral chain.
    let mut m = mk_module();
    let mut deep_const_id = m.consts.push(Const::method_ref(FuncId::new(7)));
    for _ in 0..5_000 {
        deep_const_id = m.consts.push_array(vec![deep_const_id]);
    }
    let chain_len = 5_000usize;
    let chain: Vec<FuncId> = (0..chain_len)
        .map(|i| add_fn(&mut m, &format!("f_{i}")))
        .collect();
    for i in 0..chain_len {
        let b = entry_of(&m, chain[i]);
        let next = chain[(i + 1) % chain_len];
        let _ = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: next,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("emit-256k-stack".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let orphans = orphan_lexenv_names_in_func(&rf);
                assert_eq!(orphans, BTreeSet::from(["v12_34".to_string()]));

                let mut mrefs = BTreeSet::new();
                collect_method_refs(&m, deep_const_id, &mut mrefs);
                assert_eq!(mrefs, BTreeSet::from([FuncId::new(7)]));

                assert_eq!(lex_decls(&deep_nodes, &[]), vec!["inner_lex".to_string()]);
                assert_eq!(
                    escaped_temps(&deep_nodes),
                    BTreeSet::from(["esc_tmp".to_string()])
                );

                let batch = collect_batch_funcs(&m, &[chain[0]]);
                assert_eq!(batch.len(), chain_len);
                drop((rf, deep_nodes));
            })
            .expect("spawn 256k scoped thread");
        handle.join().expect("256k thread must not stack-overflow");
    });
}

#[test]
fn round3_jump_nez_and_jump_eqz_conditions_emit_clean_if_and_while() {
    use erek_ir::function::{Edge, EdgeKind};

    let mut m = mk_module();
    let f = add_fn(&mut m, "func_main_0");
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);

    let b0 = entry_of(&m, f);
    let b_then = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_then);
    let b_else = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_else);
    let b_hdr = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_hdr);
    let b_body = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_body);
    let b_exit = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_exit);

    // `if (JumpNez(p1))` -> `if (p1)`; inside else `if (JumpEqz(p2))` -> `if (!p2)`.
    let c_nez = emit_val(
        &mut m,
        b0,
        Op::UnaryOp {
            op: UnOp::JumpNez,
            operand: p1,
        },
    );
    push_inst(
        &mut m,
        b0,
        Op::CondBranch {
            cond: c_nez,
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    push_inst(&mut m, b_then, Op::Return { value: Some(p1) });

    let c_eqz = emit_val(
        &mut m,
        b_else,
        Op::UnaryOp {
            op: UnOp::JumpEqz,
            operand: p2,
        },
    );
    push_inst(
        &mut m,
        b_else,
        Op::CondBranch {
            cond: c_eqz,
            true_dest: b_hdr,
            false_dest: b_exit,
        },
    );

    let w_cond = emit_val(
        &mut m,
        b_hdr,
        Op::UnaryOp {
            op: UnOp::JumpNez,
            operand: p2,
        },
    );
    push_inst(
        &mut m,
        b_hdr,
        Op::CondBranch {
            cond: w_cond,
            true_dest: b_body,
            false_dest: b_exit,
        },
    );
    push_inst(&mut m, b_body, Op::Branch { dest: b_hdr });
    push_inst(&mut m, b_exit, Op::Return { value: Some(p2) });

    for (from, to) in [
        (b0, b_then),
        (b0, b_else),
        (b_else, b_hdr),
        (b_else, b_exit),
        (b_hdr, b_body),
        (b_hdr, b_exit),
        (b_body, b_hdr),
    ] {
        m.block_mut(to).unwrap().preds.push(Edge {
            from,
            kind: EdgeKind::Normal,
        });
    }
    m.classes[0].methods.push(f);

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(
        out.text.contains("if (p1) {"),
        "JumpNez -> if (p1):\n{}",
        out.text
    );
    assert!(
        out.text.contains("if (!p2) {"),
        "JumpEqz -> if (!p2):\n{}",
        out.text
    );
    assert!(
        out.text.contains("while (p2) {"),
        "JumpNez while condition:\n{}",
        out.text
    );
}

#[test]
fn round3_call_kinds_topropertykey_symbol_concurrent_and_patch_lex() {
    let mut m = mk_module();
    let super_arrow = add_fn(&mut m, "arr");
    m.func_mut(super_arrow).unwrap().kind = FunctionKind::Arrow;
    {
        let _this = add_param(&mut m, super_arrow);
        let a0 = add_param(&mut m, super_arrow);
        let b = entry_of(&m, super_arrow);
        let sup = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: a0,
                this: None,
                args: vec![a0],
                kind: CallKind::SuperArrow,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(sup) });
    }
    assert!(fn_uses_super(&m, super_arrow));

    let f = add_fn(&mut m, "func_main_0");
    m.classes[0].methods.push(f);
    let this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let p2 = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let new_sp = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: p1,
            this: None,
            args: vec![p2],
            kind: CallKind::NewSpread,
        },
    );
    let cls_init = emit_val(
        &mut m,
        b,
        Op::Call {
            callee: p1,
            this: Some(this),
            args: vec![],
            kind: CallKind::ClassInit,
        },
    );
    let sym_v = emit_val(&mut m, b, Op::LoadSymbol);
    let tpk_dyn = emit_val(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToPropertyKey,
            operand: sym_v,
        },
    );
    // Rest-destructure key wrapped in `UnOp::ToPropertyKey` over `"a"`:
    let a_sym = m.sym.intern("a");
    let a_cid = m.consts.push(Const::String(a_sym));
    let a_str = emit_val(&mut m, b, Op::LoadConst(a_cid));
    let a_key = emit_val(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToPropertyKey,
            operand: a_str,
        },
    );
    let rest = emit_val(
        &mut m,
        b,
        Op::CreateObjectWithExcludedKeys {
            obj: p1,
            keys: vec![a_key],
        },
    );
    let a_prop = emit_val(
        &mut m,
        b,
        Op::LoadProp {
            object: p1,
            name: a_sym,
        },
    );
    push_inst(&mut m, b, Op::NotifyConcurrentResult { value: new_sp });
    let _env = emit_val(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 3,
            kind: erek_ir::LexEnvKind::Sendable,
        },
    );
    push_inst(
        &mut m,
        b,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 2,
            value: cls_init,
            kind: erek_ir::LexEnvKind::Sendable,
        },
    );
    push_inst(
        &mut m,
        b,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 2,
            value: tpk_dyn,
            kind: erek_ir::LexEnvKind::Patch,
        },
    );
    let rd_patch = emit_val(
        &mut m,
        b,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 2,
            kind: erek_ir::LexEnvKind::Patch,
        },
    );
    let df = emit_val(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: super_arrow,
            captures: vec![],
            length: 1,
        },
    );
    let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
    let sum0 = emit_val(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: rest,
            rhs: a_prop,
        },
    );
    let sum1 = emit_val(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: sum0,
            rhs: rd_patch,
        },
    );
    let sum2 = emit_val(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: sum1,
            rhs: cl,
        },
    );
    push_inst(&mut m, b, Op::Return { value: Some(sum2) });

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(out.text.contains("let v999999_2;"), "{}", out.text);
    assert!(out.text.contains("new p1(...p2)"), "{}", out.text);
    assert!(out.text.contains("p1.call(this)"), "{}", out.text);
    assert!(out.text.contains("super(p1)"), "{}", out.text);
    assert!(
        out.text.contains("Reflect.ownKeys({ [Symbol]: 0 })[0]"),
        "{}",
        out.text
    );
    assert!(out.text.contains("const {a, ..."), "{}", out.text);
    assert!(out.text.contains("NotifyConcurrentResult"), "{}", out.text);
}

#[test]
fn round3_async_generator_ops_full_fold() {
    use erek_ir::function::{Catch, Edge, EdgeKind, TryRegion};

    let mut m = mk_module();
    let f = add_fn(&mut m, "func_main_0");
    m.func_mut(f).unwrap().kind = FunctionKind::AsyncGenerator;
    m.func_mut(f).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    m.classes[0].methods.push(f);
    let func_param = add_param(&mut m, f);
    let _new_target = add_param(&mut m, f);
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);

    let mk_blk = |m: &mut Module| {
        let id = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f).unwrap().blocks.push(id);
        id
    };
    let b_entry = entry_of(&m, f);
    let b_try = mk_blk(&mut m);
    let b_throw1 = mk_blk(&mut m);
    let b_yield = mk_blk(&mut m);
    let b_ret_arm = mk_blk(&mut m);
    let b_ret_throw = mk_blk(&mut m);
    let b_ret_done = mk_blk(&mut m);
    let b_chk_throw = mk_blk(&mut m);
    let b_throw_ry = mk_blk(&mut m);
    let b_next = mk_blk(&mut m);
    let b_catch = mk_blk(&mut m);

    let ld_num = |m: &mut Module, b: BlockId, x: f64| {
        let c = m.consts.push(Const::number(x));
        emit_val(m, b, Op::LoadConst(c))
    };
    let ld_bool = |m: &mut Module, b: BlockId, v: bool| {
        let c = m.consts.push(Const::Bool(v));
        emit_val(m, b, Op::LoadConst(c))
    };

    // Entry: CreateAsyncGenerator + SetGeneratorState + SuspendGenerator(undefined) + dead drivers.
    let genobj = emit_val(
        &mut m,
        b_entry,
        Op::CreateAsyncGenerator { func: func_param },
    );
    push_inst(&mut m, b_entry, Op::SetGeneratorState { genobj, state: 0 });
    let undef_cid = m.consts.push(Const::Undefined);
    let undef = emit_val(&mut m, b_entry, Op::LoadConst(undef_cid));
    let _ = emit_val(
        &mut m,
        b_entry,
        Op::SuspendGenerator {
            genobj,
            value: undef,
        },
    );
    let _ = emit_val(&mut m, b_entry, Op::ResumeGenerator { genobj });
    let _ = emit_val(&mut m, b_entry, Op::GetResumeMode { genobj });
    push_inst(&mut m, b_entry, Op::Branch { dest: b_try });

    // Pre-yield await + JumpEqz mode==1 dispatch.
    let aw1 = emit_val(
        &mut m,
        b_try,
        Op::AwaitUncaught {
            funcobj: genobj,
            value: p1,
        },
    );
    let _ = emit_val(&mut m, b_try, Op::SuspendGenerator { genobj, value: aw1 });
    let r1 = emit_val(&mut m, b_try, Op::ResumeGenerator { genobj });
    let m1 = emit_val(&mut m, b_try, Op::GetResumeMode { genobj });
    let one1 = ld_num(&mut m, b_try, 1.0);
    let cmp1 = emit_val(
        &mut m,
        b_try,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: m1,
            rhs: one1,
        },
    );
    let cond1 = emit_val(
        &mut m,
        b_try,
        Op::UnaryOp {
            op: UnOp::JumpEqz,
            operand: cmp1,
        },
    );
    push_inst(
        &mut m,
        b_try,
        Op::CondBranch {
            cond: cond1,
            true_dest: b_yield,
            false_dest: b_throw1,
        },
    );
    push_inst(&mut m, b_throw1, Op::Throw { value: r1 });

    // Yield point: SetGeneratorState + AsyncGeneratorResolve(genobj, r1, false) + resumption + 3-way.
    push_inst(&mut m, b_yield, Op::SetGeneratorState { genobj, state: 1 });
    let f_bool = ld_bool(&mut m, b_yield, false);
    let _ = emit_val(
        &mut m,
        b_yield,
        Op::AsyncGeneratorResolve {
            genobj,
            value: r1,
            done: f_bool,
        },
    );
    let ry = emit_val(&mut m, b_yield, Op::ResumeGenerator { genobj });
    let my = emit_val(&mut m, b_yield, Op::GetResumeMode { genobj });
    let zero = ld_num(&mut m, b_yield, 0.0);
    let cmp_ret = emit_val(
        &mut m,
        b_yield,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: my,
            rhs: zero,
        },
    );
    let cond_ret = emit_val(
        &mut m,
        b_yield,
        Op::UnaryOp {
            op: UnOp::JumpNez,
            operand: cmp_ret,
        },
    );
    push_inst(
        &mut m,
        b_yield,
        Op::CondBranch {
            cond: cond_ret,
            true_dest: b_ret_arm,
            false_dest: b_chk_throw,
        },
    );

    // RETURN(0) arm.
    let aw_r = emit_val(
        &mut m,
        b_ret_arm,
        Op::AwaitUncaught {
            funcobj: genobj,
            value: ry,
        },
    );
    let _ = emit_val(
        &mut m,
        b_ret_arm,
        Op::SuspendGenerator {
            genobj,
            value: aw_r,
        },
    );
    let r_ret = emit_val(&mut m, b_ret_arm, Op::ResumeGenerator { genobj });
    let m_ret = emit_val(&mut m, b_ret_arm, Op::GetResumeMode { genobj });
    let one_r = ld_num(&mut m, b_ret_arm, 1.0);
    let cmp_rt = emit_val(
        &mut m,
        b_ret_arm,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: m_ret,
            rhs: one_r,
        },
    );
    let cond_rt = emit_val(
        &mut m,
        b_ret_arm,
        Op::UnaryOp {
            op: UnOp::JumpNez,
            operand: cmp_rt,
        },
    );
    push_inst(
        &mut m,
        b_ret_arm,
        Op::CondBranch {
            cond: cond_rt,
            true_dest: b_ret_throw,
            false_dest: b_ret_done,
        },
    );
    push_inst(&mut m, b_ret_throw, Op::Throw { value: r_ret });
    let t_bool_r = ld_bool(&mut m, b_ret_done, true);
    let res_r = emit_val(
        &mut m,
        b_ret_done,
        Op::AsyncGeneratorResolve {
            genobj,
            value: r_ret,
            done: t_bool_r,
        },
    );
    push_inst(&mut m, b_ret_done, Op::Return { value: Some(res_r) });

    // THROW(1) vs NEXT(2).
    let one2 = ld_num(&mut m, b_chk_throw, 1.0);
    let cmp_th = emit_val(
        &mut m,
        b_chk_throw,
        Op::Compare {
            op: CmpOp::Eq,
            lhs: my,
            rhs: one2,
        },
    );
    let cond_th = emit_val(
        &mut m,
        b_chk_throw,
        Op::UnaryOp {
            op: UnOp::JumpNez,
            operand: cmp_th,
        },
    );
    push_inst(
        &mut m,
        b_chk_throw,
        Op::CondBranch {
            cond: cond_th,
            true_dest: b_throw_ry,
            false_dest: b_next,
        },
    );
    push_inst(&mut m, b_throw_ry, Op::Throw { value: ry });

    push_inst(&mut m, b_next, Op::SetGeneratorState { genobj, state: 4 });
    let t_bool = ld_bool(&mut m, b_next, true);
    let fin = emit_val(
        &mut m,
        b_next,
        Op::AsyncGeneratorResolve {
            genobj,
            value: ry,
            done: t_bool,
        },
    );
    push_inst(&mut m, b_next, Op::Return { value: Some(fin) });

    // Catch-all: AsyncGeneratorReject + return.
    let exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: Ty::Any,
    });
    let rej = emit_val(
        &mut m,
        b_catch,
        Op::AsyncGeneratorReject { genobj, value: exc },
    );
    push_inst(&mut m, b_catch, Op::Return { value: Some(rej) });

    for (from, to) in [
        (b_entry, b_try),
        (b_try, b_yield),
        (b_try, b_throw1),
        (b_yield, b_ret_arm),
        (b_yield, b_chk_throw),
        (b_ret_arm, b_ret_throw),
        (b_ret_arm, b_ret_done),
        (b_chk_throw, b_throw_ry),
        (b_chk_throw, b_next),
    ] {
        m.block_mut(to).unwrap().preds.push(Edge {
            from,
            kind: EdgeKind::Normal,
        });
    }
    let protected = vec![
        b_try,
        b_throw1,
        b_yield,
        b_ret_arm,
        b_ret_throw,
        b_chk_throw,
        b_throw_ry,
    ];
    for &p in &protected {
        m.block_mut(b_catch).unwrap().preds.push(Edge {
            from: p,
            kind: EdgeKind::Exceptional,
        });
    }
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected,
        catches: vec![Catch {
            handler: b_catch,
            exception: exc,
            type_class: None,
        }],
    });

    let out = decompile_module(&m, &EmitOptions::default());
    assert!(out.stats.fallback_comments.is_empty(), "{}", out.text);
    assert!(
        out.text.contains("async function* func_main_0(p3) {"),
        "{}",
        out.text
    );
    assert!(out.text.contains("yield p3"), "{}", out.text);
    assert!(!out.text.contains("AsyncGeneratorResolve"), "{}", out.text);
    assert!(!out.text.contains("AsyncGeneratorReject"), "{}", out.text);
    assert!(
        out.text.contains("elided SetGeneratorState"),
        "{}",
        out.text
    );
}

// ── Issue #84 Part 1a: Instruction-weight batching & 256 KiB stack tests ──

#[test]
fn batch_inst_weight_deduplicates_shared_inline_closures_and_rolls_back_cleanly() {
    let mut m = mk_module();

    // Shared inline closure: 1 block with 12 instructions (weight = 12).
    let shared_cb = add_fn(&mut m, "shared_cb");
    {
        let _this = add_param(&mut m, shared_cb);
        let mut cur = add_param(&mut m, shared_cb);
        let b = entry_of(&m, shared_cb);
        for k in 0..11 {
            let c = m.consts.push(Const::number((k + 1) as f64));
            let v = emit_val(&mut m, b, Op::LoadConst(c));
            cur = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: cur,
                    rhs: v,
                },
            );
        }
        push_inst(&mut m, b, Op::Return { value: Some(cur) });
    }
    // 11 * 2 + 1 = 23 instructions in `shared_cb`.
    assert_eq!(func_inst_weight(&m, shared_cb), 23);

    // Multi-block function with an empty block (`max(1)` per block).
    let multi_blk = add_fn(&mut m, "multi_blk");
    {
        let b0 = entry_of(&m, multi_blk);
        let b1 = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(multi_blk).unwrap().blocks.push(b1);
        push_inst(&mut m, b0, Op::Branch { dest: b1 });
        // b1 intentionally left with 0 insts -> counts as weight 1!
    }
    assert_eq!(func_inst_weight(&m, multi_blk), 2);
    assert_eq!(func_inst_weight(&m, FuncId::new(9999)), 0);

    // `root_a` (weight 3) references `shared_cb` (weight 23) -> transitive weight 26.
    let root_a = add_fn(&mut m, "root_a");
    {
        let _this = add_param(&mut m, root_a);
        let b = entry_of(&m, root_a);
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_cb,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        push_inst(&mut m, b, Op::Return { value: Some(cl) });
    }
    assert_eq!(func_inst_weight(&m, root_a), 3);

    // `root_b` (weight 4) ALSO references `shared_cb` via an `AllocObject` shape `MethodRef`.
    // Deduplicated incremental weight when `shared_cb` is already admitted = 4 (NOT 4 + 23 = 27!).
    let root_b = add_fn(&mut m, "root_b");
    {
        let _this = add_param(&mut m, root_b);
        let b = entry_of(&m, root_b);
        let ksym = m.sym.intern("cb");
        let ck = m.consts.intern(Const::String(ksym));
        let cm = m.consts.intern(Const::method_ref(shared_cb));
        let shape = m.consts.push_object([erek_ir::ObjectEntry::new(ck, cm)]);
        let obj = emit_val(&mut m, b, Op::AllocObject { shape });
        let c1 = m.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
        let sum = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: obj,
                rhs: v1,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(sum) });
    }
    assert_eq!(func_inst_weight(&m, root_b), 4);

    // `root_c` (weight 3) defines a class whose method `extra_m` has weight 10 -> +14 incremental.
    let ctor_c = add_ret_fn(&mut m, "CtorC");
    let extra_m = add_fn(&mut m, "extra_m");
    {
        let _this = add_param(&mut m, extra_m);
        let b = entry_of(&m, extra_m);
        let mut last = None;
        for k in 0..9 {
            let c = m.consts.push(Const::number(k as f64));
            last = Some(emit_val(&mut m, b, Op::LoadConst(c)));
        }
        push_inst(&mut m, b, Op::Return { value: last });
    }
    assert_eq!(func_inst_weight(&m, extra_m), 10);
    let root_c = add_fn(&mut m, "root_c");
    {
        let _this = add_param(&mut m, root_c);
        let b = entry_of(&m, root_c);
        let msym = m.sym.intern("run");
        let cm_k = m.consts.intern(Const::String(msym));
        let cm_f = m.consts.intern(Const::method_ref(extra_m));
        let members = m.consts.push_array(vec![cm_k, cm_f]);
        let cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor_c,
                heritage: None,
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(&mut m, b, Op::Return { value: Some(cls) });
    }

    let weights = precompute_func_inst_weights(&m);
    assert_eq!(weights.len(), m.functions.len());

    let limits = BatchLimits {
        max_insts: 32,
        max_funcs: 10,
    };
    let mut visited = BTreeSet::new();
    let mut batch_weight = 0usize;

    assert!(try_extend_batch_funcs(
        &m,
        &weights,
        &[root_a],
        &mut visited,
        &mut batch_weight,
        Some(limits),
    ));
    assert_eq!(visited, BTreeSet::from([shared_cb, root_a]));
    assert_eq!(batch_weight, 26);

    // `root_b` shares `shared_cb`, so total weight becomes 26 + 4 = 30 <= 32!
    assert!(try_extend_batch_funcs(
        &m,
        &weights,
        &[root_b],
        &mut visited,
        &mut batch_weight,
        Some(limits),
    ));
    assert_eq!(visited, BTreeSet::from([shared_cb, root_a, root_b]));
    assert_eq!(batch_weight, 30);

    // `root_c` needs +13 weight (30 + 13 = 43 > 32): must roll back cleanly!
    assert!(!try_extend_batch_funcs(
        &m,
        &weights,
        &[root_c],
        &mut visited,
        &mut batch_weight,
        Some(limits),
    ));
    assert_eq!(visited, BTreeSet::from([shared_cb, root_a, root_b]));
    assert_eq!(batch_weight, 30);

    // Secondary `max_funcs` cap rollback check:
    let tight_func_limits = BatchLimits {
        max_insts: 10_000,
        max_funcs: 3,
    };
    assert!(!try_extend_batch_funcs(
        &m,
        &weights,
        &[root_c],
        &mut visited,
        &mut batch_weight,
        Some(tight_func_limits),
    ));
    assert_eq!(visited, BTreeSet::from([shared_cb, root_a, root_b]));
    assert_eq!(batch_weight, 30);

    // Oversized singleton forward progress: `root_a` + `shared_cb` has weight 26 > max_insts=10,
    // yet `next_bounded_top_batch` admits `take == 1` and stops before `root_b`.
    let (take, fids) = next_bounded_top_batch(
        &m,
        &weights,
        &[root_a, root_b, root_c],
        BatchLimits {
            max_insts: 10,
            max_funcs: 1,
        },
    );
    assert_eq!(take, 1);
    assert_eq!(fids, vec![shared_cb, root_a]);
}

#[test]
fn decompile_module_with_limits_matches_byte_for_byte_across_budgets() {
    use erek_ir::op::{LexEnvKind, ModuleVarKind};

    let mut m = mk_module();
    let req_ext = m.sym.intern("./dep");
    let s_imp = m.sym.intern("depFn");
    let s_exp = m.sym.intern("exportedVal");
    m.module_requests.push(erek_ir::module::ModuleRequest {
        specifier: req_ext,
        lazy: false,
    });
    m.imports.push(ImportDecl::Regular {
        local_name: s_imp,
        import_name: s_imp,
        module_request: req_ext,
    });
    m.exports.push(ExportDecl::Local {
        local_name: s_exp,
        export_name: s_exp,
    });

    // Shared inline closure referenced across multiple roots AND twice inside one root.
    let shared_fn = add_fn(&mut m, "shared_helper");
    {
        let _this = add_param(&mut m, shared_fn);
        let p = add_param(&mut m, shared_fn);
        let b = entry_of(&m, shared_fn);
        let lex = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 2,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sum = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p,
                rhs: lex,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(sum) });
    }

    // Class with constructor, private field, and method.
    let cls_ctor = add_fn(&mut m, "Widget");
    m.func_mut(cls_ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _fn_obj = add_param(&mut m, cls_ctor);
        let _nt = add_param(&mut m, cls_ctor);
        let this = add_param(&mut m, cls_ctor);
        let b = entry_of(&m, cls_ctor);
        let c = m.consts.push(Const::number(7.0));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(
            &mut m,
            b,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: this,
                value: v,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let cls_meth = add_fn(&mut m, "compute");
    {
        let _fn_obj = add_param(&mut m, cls_meth);
        let _nt = add_param(&mut m, cls_meth);
        let this = add_param(&mut m, cls_meth);
        let b = entry_of(&m, cls_meth);
        let pv = emit_val(
            &mut m,
            b,
            Op::LoadPrivate {
                level: 0,
                slot: 0,
                obj: this,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(pv) });
    }

    // Top-level 1: defines class + uses `shared_fn` twice.
    let top_1 = add_fn(&mut m, "build_widget");
    {
        let _this = add_param(&mut m, top_1);
        let b = entry_of(&m, top_1);
        let s_secret = m.sym.intern("secret");
        let cs_secret = m.consts.intern(Const::String(s_secret));
        let pnames = m.consts.push_array(vec![cs_secret]);
        push_inst(
            &mut m,
            b,
            Op::CreatePrivateNames {
                count: 1,
                names: pnames,
            },
        );
        let s_comp = m.sym.intern("compute");
        let cs_comp = m.consts.intern(Const::String(s_comp));
        let cm_comp = m.consts.intern(Const::method_ref(cls_meth));
        let members = m.consts.push_array(vec![cs_comp, cm_comp]);
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: cls_ctor,
                heritage: None,
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        let df1 = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_fn,
                captures: vec![],
                length: 1,
            },
        );
        let cl1 = emit_val(&mut m, b, Op::AllocClosure { func: df1 });
        let df2 = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_fn,
                captures: vec![],
                length: 1,
            },
        );
        let cl2 = emit_val(&mut m, b, Op::AllocClosure { func: df2 });
        let acc = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: cls_v,
                rhs: cl1,
            },
        );
        let res = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: acc,
                rhs: cl2,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(res) });
    }

    // Top-level 2: oversized single function (> 90 instructions, exceeding max_insts = 32).
    let giant_fn = add_fn(&mut m, "oversized_compute");
    {
        let _this = add_param(&mut m, giant_fn);
        let mut acc = add_param(&mut m, giant_fn);
        let b = entry_of(&m, giant_fn);
        for k in 0..45 {
            let c = m.consts.push(Const::number((k + 1) as f64));
            let v = emit_val(&mut m, b, Op::LoadConst(c));
            acc = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: if k % 2 == 0 { BinOp::Add } else { BinOp::Sub },
                    lhs: acc,
                    rhs: v,
                },
            );
        }
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_fn,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        let res = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: acc,
                rhs: cl,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(res) });
    }
    assert!(func_inst_weight(&m, giant_fn) > 90);

    // Top-level 3..7: several small functions + `func_main_0` touching module & global slots.
    for idx in 0..4 {
        let f = add_fn(&mut m, &format!("small_top_{idx}"));
        let _this = add_param(&mut m, f);
        let b = entry_of(&m, f);
        let ext = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let c = m.consts.push(Const::number(idx as f64));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        let call = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: ext,
                this: None,
                args: vec![v],
                kind: CallKind::Dynamic,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(call) });
    }

    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b = entry_of(&m, f_main);
        let df = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_fn,
                captures: vec![],
                length: 1,
            },
        );
        let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cl,
            },
        );
        let gsym = m.sym.intern("globalCounter");
        push_inst(
            &mut m,
            b,
            Op::StoreGlobal {
                name: gsym,
                value: cl,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    for f in [top_1, giant_fn, f_main] {
        m.classes[0].methods.push(f);
    }

    let budgets = [
        BatchLimits {
            max_insts: 1,
            max_funcs: 1,
        },
        BatchLimits {
            max_insts: 32,
            max_funcs: 2,
        },
        BatchLimits {
            max_insts: 64,
            max_funcs: 4,
        },
        BatchLimits::default(),
    ];

    for opts in [
        EmitOptions::default(),
        EmitOptions {
            ts: true,
            call_entry: true,
            ..EmitOptions::default()
        },
        EmitOptions {
            extension: Some(std::sync::Arc::new(MockWidgetExtension)),
            ..EmitOptions::default()
        },
    ] {
        let baseline = decompile_module(&m, &opts);
        for lim in budgets {
            let got = decompile_module_with_limits(&m, &opts, lim);
            assert_eq!(got.text, baseline.text, "text mismatch at {lim:?}");
            assert_eq!(got.stats, baseline.stats, "stats mismatch at {lim:?}");
        }
    }
}

#[derive(Debug)]
struct MockWidgetExtension;

impl DecompileExtension for MockWidgetExtension {
    fn default_split_ext(&self) -> Option<&'static str> {
        Some("ui")
    }

    fn suppress_split_preamble(&self) -> bool {
        true
    }

    fn retain_inline_prepared(&self) -> bool {
        true
    }

    fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for node in pre.body() {
            if let SNode::Stmts(leaves) = node {
                for leaf in leaves {
                    if let Leaf::Raw(Stmt::Declare {
                        name,
                        value:
                            Expr::Class {
                                heritage: Some(h),
                                sendable: false,
                                ..
                            },
                        ..
                    }) = leaf
                        && matches!(h.as_ref(), Expr::Ident(s) | Expr::Temp { name: s, .. } if s.starts_with("BaseWidget"))
                    {
                        let clean = name
                            .split_once('$')
                            .map_or_else(|| name.clone(), |(base, _)| base.to_string());
                        names.insert(clean);
                    }
                }
            }
        }
        names
    }

    fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
        if em.module().func(func).is_none() {
            return;
        }
        let body = em.peek_prepared(func, true).body().to_vec();
        let mut cands = Vec::new();
        for node in &body {
            if let SNode::Stmts(leaves) = node {
                for leaf in leaves {
                    if let Leaf::Raw(Stmt::Declare {
                        name,
                        value:
                            Expr::Class {
                                ctor,
                                heritage: Some(h),
                                member_buffer,
                                sendable: false,
                                ..
                            },
                        ..
                    }) = leaf
                        && matches!(h.as_ref(), Expr::Ident(s) | Expr::Temp { name: s, .. } if s.starts_with("BaseWidget"))
                    {
                        cands.push((name.clone(), *ctor, *member_buffer));
                    }
                }
            }
        }
        for (name, ctor, members) in cands {
            if em.has_sugar_component(ctor, &name) {
                continue;
            }
            let saved_stats = std::mem::take(em.stats_mut());
            let saved_fb = em.current_fn_has_fallback();
            let saved_kind = em.current_kind();
            let saved_depth = em.class_depth();
            let saved_hoisted = std::mem::take(em.hoisted_mut());

            em.stats_mut().classes += 1;
            em.set_class_depth(saved_depth + 1);
            let mut rendered = format!("@Widget\ncomponent {name} {{\n");
            let (_ctor_rf, ctor_body) = em.func_nodes(ctor, false);
            for n in &ctor_body {
                em.emit_node(n, 2, &mut rendered);
            }
            if let Some(items) =
                crate::consts::lit_of(em.module(), members).and_then(Lit::into_array)
            {
                let mut pending = None;
                for item in &items {
                    match item {
                        Lit::String(s) => pending = Some(s.clone()),
                        Lit::MethodRef(mfid) => {
                            let mname = pending.take().unwrap_or_else(|| "method".to_string());
                            em.emit_class_method("  ", 1, &mname, *mfid, None, &mut rendered);
                        }
                        _ => {}
                    }
                }
            }
            rendered.push_str("}\n");

            let delta_stats = std::mem::replace(em.stats_mut(), saved_stats);
            let had_fb = em.current_fn_has_fallback();
            em.set_current_fn_has_fallback(saved_fb);
            em.set_current_kind(saved_kind);
            em.set_class_depth(saved_depth);
            *em.hoisted_mut() = saved_hoisted;

            em.insert_sugar_component(ctor, name, rendered, delta_stats, had_fb);
        }
    }

    fn try_emit_module_init(&self, em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
        let pre = em.peek_prepared(func, true);
        if self.main_suppressed_let_names(&pre).is_empty() {
            return false;
        }
        let (rf, body) = em.func_nodes(func, true);
        em.stats_mut().functions += 1;
        em.set_current_fn_has_fallback(false);
        em.set_current_kind(rf.kind);
        for n in &body {
            em.emit_node(n, 0, out);
        }
        if em.current_fn_has_fallback() {
            em.stats_mut().functions_with_fallbacks += 1;
        }
        true
    }
}

fn mock_widget_strip_desc(raw: &str) -> &str {
    raw.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(raw)
}

fn mock_widget_is_sdk(raw: &str) -> bool {
    raw.starts_with("sdk:")
}

fn mock_widget_peel_path(raw: &str) -> &str {
    raw.strip_prefix("pkg://").unwrap_or(raw)
}

fn mock_widget_extra_keys(_record_name: &str, _out: &mut Vec<String>) {}

fn mock_widget_lookup_keys(raw_spec: &str) -> Option<Vec<String>> {
    let rest = raw_spec.strip_prefix("pkg://")?;
    Some(vec![rest.to_string()])
}

const MOCK_WIDGET_POLICY: crate::split::SplitPathPolicy = crate::split::SplitPathPolicy {
    strip_descriptor: mock_widget_strip_desc,
    is_external_sdk: mock_widget_is_sdk,
    peel_logical_path: mock_widget_peel_path,
    extra_record_keys: mock_widget_extra_keys,
    internal_bundle_lookup_keys: mock_widget_lookup_keys,
};

#[test]
fn decompile_extension_lifecycle_and_batch_sugar_cleanup() {
    let mut m = mk_module();

    let ctor_a = add_fn(&mut m, "CardWidget");
    m.func_mut(ctor_a).unwrap().kind = FunctionKind::Constructor;
    {
        let _fn_obj = add_param(&mut m, ctor_a);
        let _nt = add_param(&mut m, ctor_a);
        let this = add_param(&mut m, ctor_a);
        let b = entry_of(&m, ctor_a);
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let meth_a = add_fn(&mut m, "renderBody");
    {
        let _fn_obj = add_param(&mut m, meth_a);
        let _nt = add_param(&mut m, meth_a);
        let _this = add_param(&mut m, meth_a);
        let b = entry_of(&m, meth_a);
        let c = m.consts.push(Const::number(42.0));
        let v = emit_val(&mut m, b, Op::LoadConst(c));
        push_inst(&mut m, b, Op::Return { value: Some(v) });
    }

    // Top-level 0: `func_main_0` declaring `CardWidget extends BaseWidget`.
    let f_main = add_fn(&mut m, "func_main_0");
    {
        let _this = add_param(&mut m, f_main);
        let b = entry_of(&m, f_main);
        let bw_sym = m.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let msym = m.sym.intern("renderBody");
        let ck = m.consts.intern(Const::String(msym));
        let cm = m.consts.intern(Const::method_ref(meth_a));
        let members = m.consts.push_array(vec![ck, cm]);
        let cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor_a,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(&mut m, b, Op::Return { value: Some(cls) });
    }

    // Top-level 1: plain function declaring a `DefineSendableClass` sharing `ctor_a` —
    // must NOT splice cached widget sugar across batches or onto sendable classes!
    let f_second = add_fn(&mut m, "plain_factory");
    {
        let _this = add_param(&mut m, f_second);
        let b = entry_of(&m, f_second);
        let empty_members = m.consts.push_array(vec![]);
        let scls = emit_val(
            &mut m,
            b,
            Op::DefineSendableClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor_a,
                heritage: None,
                members: empty_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        push_inst(&mut m, b, Op::Return { value: Some(scls) });
    }
    m.classes[0].methods.extend([f_main, f_second]);

    let ext_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        ..EmitOptions::default()
    };
    let single = decompile_module_with_limits(
        &m,
        &ext_opts,
        BatchLimits {
            max_insts: 1,
            max_funcs: 1,
        },
    );
    assert!(
        single.text.contains("@Widget\ncomponent CardWidget {"),
        "extension must splice precomputed widget component:\n{}",
        single.text
    );
    assert!(
        single.text.contains("DefineSendableClass"),
        "sendable class in next batch must stay raw class:\n{}",
        single.text
    );

    // `call_entry: true` bypasses `try_emit_module_init` so script entry executes.
    let call_opts = EmitOptions {
        call_entry: true,
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        ..EmitOptions::default()
    };
    let with_call = decompile_module(&m, &call_opts);
    assert!(
        with_call.text.contains("func_main_0.call(this);"),
        "call_entry must emit entry invocation:\n{}",
        with_call.text
    );
}

#[test]
fn decompile_module_to_writer_and_split_survive_256k_worker_stacks() {
    use erek_ir::function::{Catch, Edge, EdgeKind, TryRegion};
    use erek_ir::module::{EsModule, ModuleRequest};
    use erek_ir::op::ModuleVarKind;

    let mut m = Module::new();

    // Record 0: Deep CFG diamonds + loop + try/catch + 1,000-deep expression + large function.
    let r0_sym = m.sym.intern("Lcom.demo/app/src/DeepCore;");
    let r0_cid = ClassId::new(0);
    m.classes.push(ClassData::new(r0_sym, r0_sym));
    let req_ui = m.sym.intern("pkg://com.demo/app/src/pages/UiPage");
    let s_page = m.sym.intern("UiPage");
    let s_run = m.sym.intern("runDeep");
    let _ = m.add_module_record(erek_ir::ModuleRecord {
        name: r0_sym,
        owner_class: Some(r0_cid),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: req_ui,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                local_name: s_page,
                import_name: s_page,
                module_request: req_ui,
            }],
            exports: vec![ExportDecl::Local {
                local_name: s_run,
                export_name: s_run,
            }],
        }),
    });

    let add_cls_fn = |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind| -> FuncId {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers |= erek_ir::Modifiers::STATIC;
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(fid).unwrap().blocks.push(b);
        for _ in 0..3 {
            add_param(m, fid);
        }
        fid
    };

    // 1. Deeply nested CFG (`350` nested `if` diamonds inside a `try`/`catch`).
    let f_deep_cfg = add_cls_fn(&mut m, r0_cid, "deep_cfg", FunctionKind::Function);
    {
        let p = add_param(&mut m, f_deep_cfg);
        const DEPTH: usize = 350;
        let mut heads = Vec::with_capacity(DEPTH);
        heads.push(entry_of(&m, f_deep_cfg));
        for _ in 1..DEPTH {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_deep_cfg).unwrap().blocks.push(bid);
            heads.push(bid);
        }
        let leaf = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f_deep_cfg).unwrap().blocks.push(leaf);
        let mut merges = Vec::with_capacity(DEPTH);
        for _ in 0..DEPTH {
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(f_deep_cfg).unwrap().blocks.push(bid);
            merges.push(bid);
        }
        let catch_b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f_deep_cfg).unwrap().blocks.push(catch_b);
        let exit_b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(f_deep_cfg).unwrap().blocks.push(exit_b);

        for i in 0..DEPTH - 1 {
            push_inst(
                &mut m,
                heads[i],
                Op::CondBranch {
                    cond: p,
                    true_dest: heads[i + 1],
                    false_dest: merges[i],
                },
            );
            m.block_mut(heads[i + 1]).unwrap().preds.push(Edge {
                from: heads[i],
                kind: EdgeKind::Normal,
            });
            m.block_mut(merges[i]).unwrap().preds.push(Edge {
                from: heads[i],
                kind: EdgeKind::Normal,
            });
        }
        push_inst(
            &mut m,
            heads[DEPTH - 1],
            Op::CondBranch {
                cond: p,
                true_dest: leaf,
                false_dest: merges[DEPTH - 1],
            },
        );
        m.block_mut(leaf).unwrap().preds.push(Edge {
            from: heads[DEPTH - 1],
            kind: EdgeKind::Normal,
        });
        m.block_mut(merges[DEPTH - 1]).unwrap().preds.push(Edge {
            from: heads[DEPTH - 1],
            kind: EdgeKind::Normal,
        });

        let leaf_call = emit_val(
            &mut m,
            leaf,
            Op::Call {
                callee: p,
                this: None,
                args: vec![],
                kind: CallKind::Dynamic,
            },
        );
        let _ = leaf_call;
        push_inst(
            &mut m,
            leaf,
            Op::Branch {
                dest: merges[DEPTH - 1],
            },
        );
        m.block_mut(merges[DEPTH - 1]).unwrap().preds.push(Edge {
            from: leaf,
            kind: EdgeKind::Normal,
        });

        for i in (1..DEPTH).rev() {
            push_inst(
                &mut m,
                merges[i],
                Op::Branch {
                    dest: merges[i - 1],
                },
            );
            m.block_mut(merges[i - 1]).unwrap().preds.push(Edge {
                from: merges[i],
                kind: EdgeKind::Normal,
            });
        }
        push_inst(&mut m, merges[0], Op::Branch { dest: exit_b });
        m.block_mut(exit_b).unwrap().preds.push(Edge {
            from: merges[0],
            kind: EdgeKind::Normal,
        });
        push_inst(&mut m, exit_b, Op::Return { value: Some(p) });

        let exc = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::ExceptionParam(catch_b),
            ty: Ty::Any,
        });
        push_inst(&mut m, catch_b, Op::Return { value: Some(exc) });
        m.block_mut(catch_b).unwrap().preds.push(Edge {
            from: leaf,
            kind: EdgeKind::Exceptional,
        });
        m.func_mut(f_deep_cfg).unwrap().try_regions.push(TryRegion {
            protected: vec![leaf],
            catches: vec![Catch {
                handler: catch_b,
                exception: exc,
                type_class: None,
            }],
        });
    }

    // 2. Deeply nested single-use expression tree (`1,000` levels) + large instruction count.
    let f_deep_expr = add_cls_fn(
        &mut m,
        r0_cid,
        "deep_expr_and_large",
        FunctionKind::Function,
    );
    {
        let mut cur = add_param(&mut m, f_deep_expr);
        let b = entry_of(&m, f_deep_expr);
        for i in 0..1_000 {
            if i % 2 == 0 {
                cur = emit_val(
                    &mut m,
                    b,
                    Op::UnaryOp {
                        op: UnOp::LogicalNot,
                        operand: cur,
                    },
                );
            } else {
                let c = m.consts.push(Const::number((i % 7) as f64));
                let rhs = emit_val(&mut m, b, Op::LoadConst(c));
                // Place `cur` in `lhs` and `rhs` in `rhs` (`#107` left-to-right `lhs + rhs`)
                // so `cur` evaluates before `rhs` without eviction and Stage A materializes
                // a true 1,000-deep `Expr` tree!
                cur = emit_val(
                    &mut m,
                    b,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: cur,
                        rhs,
                    },
                );
            }
        }
        let ext = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let res = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: cur,
                rhs: ext,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: res,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(res) });
    }

    // Record 1: Widget component record to exercise `DecompileExtension` + `SplitPathPolicy` on 256 KiB stack.
    let r1_sym = m.sym.intern("Lcom.demo/app/src/pages/UiPage;");
    let r1_cid = ClassId::new(1);
    m.classes.push(ClassData::new(r1_sym, r1_sym));
    let _ = m.add_module_record(erek_ir::ModuleRecord {
        name: r1_sym,
        owner_class: Some(r1_cid),
        entry_func: None,
        kind: erek_ir::ModuleRecordKind::Esm(EsModule {
            module_requests: vec![],
            imports: vec![],
            exports: vec![ExportDecl::Local {
                local_name: s_page,
                export_name: s_page,
            }],
        }),
    });
    let ui_ctor = add_cls_fn(&mut m, r1_cid, "UiPage", FunctionKind::Constructor);
    {
        let this = m.func(ui_ctor).unwrap().params[2];
        let b = entry_of(&m, ui_ctor);
        let box_sym = m.sym.intern("ReactiveBox");
        let box_cls = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: box_sym,
                default: None,
            },
        );
        let zero_c = m.consts.push(Const::number(0.0));
        let zero = emit_val(&mut m, b, Op::LoadConst(zero_c));
        let n_sym = m.sym.intern("n");
        let n_c = m.consts.push(Const::String(n_sym));
        let n_str = emit_val(&mut m, b, Op::LoadConst(n_c));
        let cell = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: box_cls,
                this: None,
                args: vec![zero, this, n_str],
                kind: CallKind::New,
            },
        );
        let k_n = m.sym.intern("__n");
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: this,
                name: k_n,
                value: cell,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(this) });
    }
    let ui_render = add_cls_fn(&mut m, r1_cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, ui_render);
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let ui_main = add_cls_fn(&mut m, r1_cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, ui_main);
        let bw_sym = m.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let ir_sym = m.sym.intern("initialRender");
        let cs_ir = m.consts.intern(Const::String(ir_sym));
        let cm_ir = m.consts.intern(Const::method_ref(ui_render));
        let members = m.consts.push_array(vec![cs_ir, cm_ir]);
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ui_ctor,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }

    let js_opts = EmitOptions::default();
    let ext_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        split_policy: Some(MOCK_WIDGET_POLICY),
        ..EmitOptions::default()
    };
    let expected_single_js = decompile_module(&m, &js_opts);
    let expected_single_ext = decompile_module(&m, &ext_opts);
    let expected_split_js = crate::split::decompile_module_split(&m, &js_opts);
    let expected_split_ext = crate::split::decompile_module_split(&m, &ext_opts);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .stack_size(256 * 1024)
        .build()
        .expect("build 256 KiB Rayon worker pool");

    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("decompile-full-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                pool.install(|| {
                    for (opts, exp_single, exp_split) in [
                        (&js_opts, &expected_single_js, &expected_split_js),
                        (&ext_opts, &expected_single_ext, &expected_split_ext),
                    ] {
                        let mut buf = Vec::new();
                        let stats = decompile_module_to_writer(&m, opts, &mut buf)
                            .expect("stream on 256 KiB stack");
                        let text = String::from_utf8(buf).expect("UTF-8");
                        assert_eq!(text, exp_single.text);
                        assert_eq!(stats, exp_single.stats);

                        let split = crate::split::decompile_module_split(&m, opts);
                        assert_eq!(split.files, exp_split.files);
                        assert_eq!(split.stats, exp_split.stats);
                    }
                });
            })
            .expect("spawn 256 KiB caller thread");
        handle
            .join()
            .expect("256 KiB caller + Rayon worker threads must not stack-overflow");
    });
}

#[test]
fn single_file_extension_reuses_pre_prepared_module_initializers_once() {
    use erek_ir::module::FuncRole;

    // 1. Single-initializer module with `local_slots` non-empty: `func_main_0`
    //    must be prepared once (not twice) across all batch budgets.
    let mut single_mod = mk_module();
    let ctor = add_fn(&mut single_mod, "CardWidget");
    single_mod.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let _fn_obj = add_param(&mut single_mod, ctor);
        let _nt = add_param(&mut single_mod, ctor);
        let this = add_param(&mut single_mod, ctor);
        let b = entry_of(&single_mod, ctor);
        push_inst(&mut single_mod, b, Op::Return { value: Some(this) });
    }
    let meth = add_fn(&mut single_mod, "renderBody");
    {
        let _fn_obj = add_param(&mut single_mod, meth);
        let _nt = add_param(&mut single_mod, meth);
        let _this = add_param(&mut single_mod, meth);
        let b = entry_of(&single_mod, meth);
        let c = single_mod.consts.push(Const::number(7.0));
        let v = emit_val(&mut single_mod, b, Op::LoadConst(c));
        push_inst(&mut single_mod, b, Op::Return { value: Some(v) });
    }
    let f_main = add_fn(&mut single_mod, "func_main_0");
    {
        let _this = add_param(&mut single_mod, f_main);
        let b = entry_of(&single_mod, f_main);
        let bw_sym = single_mod.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut single_mod,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let msym = single_mod.sym.intern("renderBody");
        let ck = single_mod.consts.intern(Const::String(msym));
        let cm = single_mod.consts.intern(Const::method_ref(meth));
        let members = single_mod.consts.push_array(vec![ck, cm]);
        let cls = emit_val(
            &mut single_mod,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut single_mod,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls,
            },
        );
        let c_extra = single_mod.consts.push(Const::number(99.0));
        let v_extra = emit_val(&mut single_mod, b, Op::LoadConst(c_extra));
        push_inst(
            &mut single_mod,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: v_extra,
            },
        );
        push_inst(&mut single_mod, b, Op::Return { value: None });
    }
    let helper = add_fn(&mut single_mod, "helper_fn");
    {
        let _this = add_param(&mut single_mod, helper);
        let b = entry_of(&single_mod, helper);
        let v = emit_val(
            &mut single_mod,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: erek_ir::ModuleVarKind::Local,
            },
        );
        push_inst(&mut single_mod, b, Op::Return { value: Some(v) });
    }
    single_mod.classes[0].methods.extend([f_main, helper]);
    let exp_widget = single_mod.sym.intern("CardWidget");
    let exp_slot = single_mod.sym.intern("extraVal");
    single_mod.exports.push(ExportDecl::Local {
        local_name: exp_widget,
        export_name: exp_widget,
    });
    single_mod.exports.push(ExportDecl::Local {
        local_name: exp_slot,
        export_name: exp_slot,
    });

    let ext_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        ..EmitOptions::default()
    };
    let (baseline, default_counts) =
        crate::emit::prepare_count_tracker::measure(&single_mod, || {
            decompile_module(&single_mod, &ext_opts)
        });
    assert_eq!(
        default_counts.get(&(f_main, true)),
        Some(&2),
        "func_main_0 must be prepared once in Slim Pass 1 (immediately dropped) and once in Pass 2 emission: {default_counts:?}"
    );
    assert_eq!(default_counts.get(&(helper, true)), Some(&1));
    assert_eq!(
        default_counts.get(&(ctor, false)),
        Some(&1),
        "Slim Pass 1 must skip class ctor with zero unowned orphans: {default_counts:?}"
    );
    assert_eq!(
        default_counts.get(&(meth, false)),
        Some(&1),
        "Slim Pass 1 must skip class method with zero unowned orphans: {default_counts:?}"
    );
    assert!(
        !baseline.text.contains("let CardWidget;"),
        "suppressed widget slot must stay suppressed:\n{}",
        baseline.text
    );
    assert!(
        baseline.text.contains("let extraVal;"),
        "non-widget local module slot must still predeclare:\n{}",
        baseline.text
    );

    let (tight, tight_counts) = crate::emit::prepare_count_tracker::measure(&single_mod, || {
        decompile_module_with_limits(
            &single_mod,
            &ext_opts,
            BatchLimits {
                max_insts: 1,
                max_funcs: 1,
            },
        )
    });
    assert_eq!(tight.text, baseline.text);
    assert_eq!(tight.stats, baseline.stats);
    assert_eq!(
        tight_counts.get(&(f_main, true)),
        Some(&2),
        "func_main_0 must be prepared boundedly twice (Pass 1 + Pass 2) under 1-func batch limits: {tight_counts:?}"
    );

    // 2. Multi-initializer module (`func_main_0` handled by extension + a second
    //    `FuncRole::ModuleInit` initializer where `try_emit_module_init` returns
    //    `false` and falls back to `emit_top_level_function`): both initializers
    //    must be prepared once in Pass 1 (dropped immediately) and once in Pass 2.
    let mut multi_mod = single_mod.clone();
    let plain_init = add_fn(&mut multi_mod, "module_boot");
    multi_mod.func_mut(plain_init).unwrap().role = FuncRole::ModuleInit;
    {
        let _this = add_param(&mut multi_mod, plain_init);
        let b = entry_of(&multi_mod, plain_init);
        let v = emit_val(
            &mut multi_mod,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: erek_ir::ModuleVarKind::Local,
            },
        );
        push_inst(&mut multi_mod, b, Op::Return { value: Some(v) });
    }
    multi_mod.classes[0].methods.push(plain_init);

    let (multi_default, multi_counts) =
        crate::emit::prepare_count_tracker::measure(&multi_mod, || {
            decompile_module(&multi_mod, &ext_opts)
        });
    assert_eq!(
        multi_counts.get(&(f_main, true)),
        Some(&2),
        "handled init must run Two-Pass streaming (Pass 1 + Pass 2): {multi_counts:?}"
    );
    assert_eq!(
        multi_counts.get(&(plain_init, true)),
        Some(&2),
        "fallback ModuleInit must also run Two-Pass streaming (Pass 1 + Pass 2): {multi_counts:?}"
    );
    assert!(
        multi_default.text.contains("function module_boot("),
        "unhandled ModuleInit must emit standard top-level function:\n{}",
        multi_default.text
    );

    let (multi_tight, multi_tight_counts) =
        crate::emit::prepare_count_tracker::measure(&multi_mod, || {
            decompile_module_with_limits(
                &multi_mod,
                &ext_opts,
                BatchLimits {
                    max_insts: 1,
                    max_funcs: 1,
                },
            )
        });
    assert_eq!(multi_tight.text, multi_default.text);
    assert_eq!(multi_tight.stats, multi_default.stats);
    assert_eq!(multi_tight_counts.get(&(f_main, true)), Some(&2));
    assert_eq!(multi_tight_counts.get(&(plain_init, true)), Some(&2));
}

#[test]
fn stack_256k_fold_and_emit_1600_deep_binary_inside_1600_deep_if_chain() {
    let m = mk_module();
    let opts = EmitOptions::default();

    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("fold-emit-1600-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let mut deep_expr = Expr::Ident("x".to_string());
                for _ in 0..1_600 {
                    deep_expr = Expr::Binary {
                        op: BinOp::Add,
                        left: Box::new(deep_expr),
                        right: Box::new(Expr::Lit(Lit::Number(1.0_f64.to_bits()))),
                    };
                }
                let mut body = vec![SNode::Stmts(vec![
                    Leaf::Raw(Stmt::Declare {
                        name: "t_leaf".to_string(),
                        mutable: false,
                        value: deep_expr,
                        value_id: ValueId::new(0),
                    }),
                    Leaf::Raw(Stmt::Return(Some(Expr::Temp {
                        value: ValueId::new(0),
                        name: "t_leaf".to_string(),
                    }))),
                ])];
                for _ in 0..1_600 {
                    body = vec![SNode::If {
                        cond: Expr::Ident("c".to_string()),
                        then: body,
                        otherwise: Vec::new(),
                    }];
                }

                let mut fstats = crate::folds::FoldStats::default();
                crate::folds::fold(&mut body, &mut fstats);
                let mut em = emitter(&m, &opts);
                let mut out = String::new();
                em.run_print_tasks(PrintRoot::Nodes(&body, 1), &mut out);
                assert!(out.contains("if (c) {"));
                assert!(out.contains("return x + 1.0 + 1.0"));
                assert!(!out.contains("const t_leaf ="));
                drop(body);
            })
            .expect("spawn 256k scoped thread");
        handle.join().expect("256k thread must not stack-overflow");
    });
}

#[test]
fn wave2a_guard_pass_through_and_extension_hooks() {
    use erek_ir::function::{Catch, Edge, EdgeKind, TryRegion};
    use std::sync::Arc;

    #[derive(Debug)]
    struct HookExt {
        ctor: FuncId,
    }
    impl DecompileExtension for HookExt {
        fn suppress_elided_comments(&self) -> bool {
            true
        }
        fn precompute_components(&self, em: &mut Emitter<'_>, func: FuncId) {
            let pre = em.peek_prepared(func, true).into_owned();
            for n in &pre.body {
                if let SNode::Try { body, .. } = n {
                    for inner in body {
                        if let SNode::Stmts(leaves) = inner {
                            for l in leaves {
                                if let Leaf::Raw(Stmt::Declare { name, .. }) = l {
                                    let mut st = DecompileStats::default();
                                    st.fallback_comments.insert("sugar-stat", 1);
                                    em.insert_sugar_component(
                                        self.ctor,
                                        name.clone(),
                                        "/* custom-unit */ class Page {}\n".to_string(),
                                        st,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        fn try_emit_top_level_func(
            &self,
            em: &mut Emitter<'_>,
            func: FuncId,
            out: &mut String,
        ) -> Option<TopLevelSugarEmit> {
            let raw = sym_str(em.module(), em.module().func(func)?.name);
            if raw == "myBuilder" {
                let _ = em.peek_prepared(func, true);
                let legal = em.fn_names_mut().mint(&raw);
                out.push_str(&format!("/* custom-fn */ function {legal}() {{}}\n\n"));
                return Some(TopLevelSugarEmit {
                    emitted_name: legal,
                    raw_name: raw,
                });
            }
            None
        }
    }

    let mut m = mk_module();
    let sym_app = m.sym.intern("MyApp");
    let sym_dead = m.sym.intern("DeadSlot");
    let sym_foo = m.sym.intern("foo");
    m.exports.push(ExportDecl::Local {
        local_name: sym_app,
        export_name: sym_app,
    });
    m.exports.push(ExportDecl::Local {
        local_name: sym_dead,
        export_name: sym_dead,
    });

    let ctor = add_ret_fn(&mut m, "__Page");
    let empty_arr = m.consts.push_array(vec![]);
    let builder_fn = add_ret_fn(&mut m, "myBuilder");
    m.classes[0].methods.push(builder_fn);

    let f = add_fn(&mut m, "entryFn");
    m.classes[0].methods.push(f);
    let _this = add_param(&mut m, f);
    let b_try = entry_of(&m, f);
    let b_after = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_after);
    let b_catch = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(f).unwrap().blocks.push(b_catch);

    m.block_mut(b_after).unwrap().preds.push(Edge {
        from: b_try,
        kind: EdgeKind::Normal,
    });
    m.block_mut(b_catch).unwrap().preds.push(Edge {
        from: b_try,
        kind: EdgeKind::Exceptional,
    });
    let exc = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::ExceptionParam(b_catch),
        ty: Ty::Any,
    });
    m.func_mut(f).unwrap().try_regions.push(TryRegion {
        protected: vec![b_try],
        catches: vec![Catch {
            handler: b_catch,
            exception: exc,
            type_class: None,
        }],
    });

    let cls_val = emit_val(
        &mut m,
        b_try,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members: empty_arr,
            member_attrs: vec![],
            count: 0,
        })),
    );
    let app_val = emit_val(
        &mut m,
        b_try,
        Op::LoadModuleVar {
            index: 0,
            kind: erek_ir::ModuleVarKind::Local,
        },
    );
    push_inst(
        &mut m,
        b_try,
        Op::ThrowUndefinedIfHoleWithName {
            name: sym_app,
            value: app_val,
        },
    );
    let dead_val = emit_val(
        &mut m,
        b_try,
        Op::LoadModuleVar {
            index: 1,
            kind: erek_ir::ModuleVarKind::Local,
        },
    );
    push_inst(
        &mut m,
        b_try,
        Op::ThrowUndefinedIfHoleWithName {
            name: sym_dead,
            value: dead_val,
        },
    );
    let prop_val = emit_val(
        &mut m,
        b_try,
        Op::LoadProp {
            object: app_val,
            name: sym_foo,
        },
    );
    push_inst(&mut m, b_try, Op::Branch { dest: b_after });
    let sum = emit_val(
        &mut m,
        b_after,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: cls_val,
            rhs: prop_val,
        },
    );
    push_inst(&mut m, b_after, Op::Return { value: Some(sum) });
    push_inst(&mut m, b_catch, Op::Return { value: None });

    // 1. Default options: `/* elided ... */` present, zero `MyApp$1` or `DeadSlot` temp.
    let raw_dec = decompile_module(&m, &EmitOptions::default());
    assert!(
        raw_dec
            .text
            .contains("/* elided ThrowUndefinedIfHoleWithName"),
        "default options must retain elided comments:\n{}",
        raw_dec.text
    );
    assert!(
        raw_dec.text.contains("MyApp.foo") && !raw_dec.text.contains("MyApp$"),
        "elided guard must not force MyApp$1 temp:\n{}",
        raw_dec.text
    );
    assert!(
        !raw_dec.text.contains("const DeadSlot"),
        "pure load whose only user is an elided guard must become DeadPure:\n{}",
        raw_dec.text
    );
    assert_eq!(
        raw_dec
            .stats
            .elided_comments
            .get("ThrowUndefinedIfHoleWithName"),
        Some(&2)
    );

    // 2. `EmitOptions::suppress_elided_comments`: omits comment text, keeps stats.
    let sup_dec = decompile_module(
        &m,
        &EmitOptions {
            suppress_elided_comments: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        !sup_dec
            .text
            .contains("/* elided ThrowUndefinedIfHoleWithName")
    );
    assert_eq!(sup_dec.stats.elided_comments, raw_dec.stats.elided_comments);

    // 3. `DecompileExtension` hooks: `suppress_elided_comments`, `try_emit_top_level_func`,
    //    and hoisted `sugar_components` splicing without unused `var <cls>;` hoist.
    let ext_dec = decompile_module(
        &m,
        &EmitOptions {
            extension: Some(Arc::new(HookExt { ctor })),
            ..EmitOptions::default()
        },
    );
    assert!(
        !ext_dec
            .text
            .contains("/* elided ThrowUndefinedIfHoleWithName")
    );
    assert_eq!(
        ext_dec
            .stats
            .elided_comments
            .get("ThrowUndefinedIfHoleWithName"),
        Some(&2)
    );
    assert!(
        ext_dec
            .text
            .contains("/* custom-fn */ function myBuilder() {}")
    );
    assert!(!ext_dec.text.contains("\nfunction myBuilder("));
    assert!(ext_dec.text.contains("/* custom-unit */ class Page {}"));
    assert!(
        !ext_dec.text.contains("var __Page;") && !ext_dec.text.contains("var v1;"),
        "hoisted sugar component must suppress unused var hoist:\n{}",
        ext_dec.text
    );
    assert_eq!(ext_dec.stats.fallback_comments.get("sugar-stat"), Some(&1));
}

#[test]
fn wave2a_folds_method_call_bind_super_leftmost_this_arrow_and_orphans() {
    let tmp = |v: u32, s: &str| Expr::Temp {
        value: ValueId::new(v),
        name: s.to_string(),
    };
    let m_ast = mk_module();
    let opts_ast = EmitOptions::default();
    let mut ast_body = vec![SNode::Stmts(vec![
        Leaf::Decl {
            name: "recv".to_string(),
            mutable: false,
            value: Some(id("src_recv")),
        },
        // 4a: method .call with absorbed arg temp + non-dot-legal PropName
        Leaf::Raw(Stmt::Declare {
            name: "m1".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: Box::new(id("recv")),
                name: "a-b".to_string(),
                dot_legal: false,
            },
            value_id: ValueId::new(1),
        }),
        Leaf::Raw(Stmt::Declare {
            name: "arg1".to_string(),
            mutable: false,
            value: Expr::Binary {
                op: BinOp::Add,
                left: bx(id("x")),
                right: bx(num(1.0)),
            },
            value_id: ValueId::new(2),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: Box::new(Expr::PropName {
                object: bx(tmp(1, "m1")),
                name: "call".to_string(),
                dot_legal: true,
            }),
            this: Some(bx(tmp(1, "m1"))),
            args: vec![id("recv"), tmp(2, "arg1")],
            kind: CallKind::Dynamic,
        })),
        // 4a: .bind(recv) + direct call
        Leaf::Raw(Stmt::Declare {
            name: "fn_raw".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("recv")),
                name: "run".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(3),
        }),
        Leaf::Raw(Stmt::Declare {
            name: "fn_bound".to_string(),
            mutable: false,
            value: Expr::Call {
                callee: Box::new(Expr::PropName {
                    object: bx(tmp(3, "fn_raw")),
                    name: "bind".to_string(),
                    dot_legal: true,
                }),
                this: Some(bx(tmp(3, "fn_raw"))),
                args: vec![id("recv")],
                kind: CallKind::Dynamic,
            },
            value_id: ValueId::new(4),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(tmp(4, "fn_bound")),
            this: None,
            args: vec![num(2.0)],
            kind: CallKind::Dynamic,
        })),
        // 4a: super.init.call(this, 7.0) -> super.init(7.0)
        Leaf::Raw(Stmt::Declare {
            name: "sup_m".to_string(),
            mutable: false,
            value: Expr::SuperProp {
                name: Some("init".to_string()),
                key: None,
            },
            value_id: ValueId::new(5),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: Box::new(Expr::PropName {
                object: bx(tmp(5, "sup_m")),
                name: "call".to_string(),
                dot_legal: true,
            }),
            this: Some(bx(tmp(5, "sup_m"))),
            args: vec![id("this"), num(7.0)],
            kind: CallKind::Dynamic,
        })),
        // 4b safety bail: detached `const d = obj.m; d();` must NOT become `obj.m();`
        Leaf::Raw(Stmt::Declare {
            name: "det_m".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("obj")),
                name: "m".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(6),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Call {
            callee: bx(tmp(6, "det_m")),
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        })),
        // 4b safety bail: `const del_k = obj.x; delete del_k;` must NOT delete `obj.x`
        Leaf::Raw(Stmt::Declare {
            name: "del_k".to_string(),
            mutable: false,
            value: Expr::PropName {
                object: bx(id("obj")),
                name: "x".to_string(),
                dot_legal: true,
            },
            value_id: ValueId::new(7),
        }),
        Leaf::Raw(Stmt::Expr(Expr::Delete {
            target: bx(tmp(7, "del_k")),
        })),
    ])];

    let mut fstats = crate::folds::FoldStats::default();
    crate::folds::fold(&mut ast_body, &mut fstats);
    let mut em = emitter(&m_ast, &opts_ast);
    let mut ast_out = String::new();
    em.run_print_tasks(PrintRoot::Nodes(&ast_body, 0), &mut ast_out);
    assert!(ast_out.contains(r#"recv["a-b"](x + 1.0);"#), "{ast_out}");
    assert!(ast_out.contains("recv.run(2.0);"), "{ast_out}");
    assert!(ast_out.contains("super.init(7.0);"), "{ast_out}");
    assert!(
        ast_out.contains("const det_m = obj.m;\ndet_m();"),
        "detached method call must preserve undefined receiver:\n{ast_out}"
    );
    assert!(
        ast_out.contains("const del_k = obj.x;\ndelete del_k;"),
        "delete target must not turn value read into property deletion:\n{ast_out}"
    );

    // Part B: End-to-end IR derived ctor `super(p1)` + dead `new.target` + lexical-`this`
    // arrow upgrade + tightened `G1` orphan lexenv hygiene.
    let mut m = mk_module();
    let sym_ready = m.sym.intern("ready");
    let sym_cb = m.sym.intern("cb");
    let base_cls = add_ret_fn(&mut m, "BaseView");
    m.classes[0].methods.push(base_cls);

    let arrow_cb = add_fn(&mut m, "");
    {
        let _cb_this = add_param(&mut m, arrow_cb);
        let b = entry_of(&m, arrow_cb);
        let lex_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let rdy = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: lex_this,
                name: sym_ready,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(rdy) });
    }

    let ctor = add_fn(&mut m, "DerivedView");
    {
        let this_p = add_param(&mut m, ctor);
        let p1 = add_param(&mut m, ctor);
        let b = entry_of(&m, ctor);
        let _env = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 2,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let nt = emit_val(&mut m, b, Op::LoadNewTarget);
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: nt,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: this_p,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let sup_res = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: this_p,
                this: None,
                args: vec![p1],
                kind: CallKind::Super,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                value: sup_res,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: arrow_cb,
                captures: vec![],
                length: 0,
            },
        );
        let self_v = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreProp {
                object: self_v,
                name: sym_cb,
                value: clos,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(self_v),
            },
        );
    }

    let f_main = add_fn(&mut m, "func_main_0");
    m.classes[0].methods.push(f_main);
    {
        let _this = add_param(&mut m, f_main);
        let b = entry_of(&m, f_main);
        let base_ref = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: base_cls,
                captures: vec![],
                length: 0,
            },
        );
        let empty_arr = m.consts.push_array(vec![]);
        let cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor,
                heritage: Some(base_ref),
                members: empty_arr,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let patch_v = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Patch,
            },
        );
        let res = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: cls,
                rhs: patch_v,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(res) });
    }

    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(
        dec.text.contains("super(p1);"),
        "derived super folded:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("new.target"),
        "dead new.target removed:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("this.cb = () => {"),
        "arrow upgraded:\n{}",
        dec.text
    );
    assert!(
        dec.text.contains("return this.ready;"),
        "this recovered:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("let v0_0;"),
        "no spurious v0_0 G1:\n{}",
        dec.text
    );
    assert!(
        !dec.text.contains("let v0_1;"),
        "no spurious v0_1 G1:\n{}",
        dec.text
    );
    assert!(
        dec.text
            .contains("let v999999_0; /* orphan lexenv slot (G1) */")
    );
}

#[test]
fn stack_256k_1600_deep_logical_conditional_and_optional_chain_trees() {
    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("desugar-expr-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let mut logical = id("x0");
                let mut cond_tree = id("c0");
                let mut opt_nested = id("root");
                let mut opt_steps = Vec::with_capacity(1_600);

                for i in 0..1_600usize {
                    let op = match i % 3 {
                        0 => crate::expr::LogicalOp::And,
                        1 => crate::expr::LogicalOp::Or,
                        _ => crate::expr::LogicalOp::Nullish,
                    };
                    logical = Expr::Logical {
                        op,
                        left: Box::new(logical),
                        right: Box::new(num(i as f64)),
                    };
                    cond_tree = Expr::Conditional {
                        cond: Box::new(id("flag")),
                        then_expr: Box::new(num(i as f64)),
                        else_expr: Box::new(cond_tree),
                    };
                    opt_nested = Expr::OptionalChain {
                        base: Box::new(opt_nested),
                        steps: vec![crate::expr::OptionalStep::PropName {
                            optional: true,
                            name: "p".to_string(),
                            dot_legal: true,
                        }],
                    };
                    opt_steps.push(if i % 3 == 0 {
                        crate::expr::OptionalStep::PropName {
                            optional: i == 0,
                            name: "m".to_string(),
                            dot_legal: true,
                        }
                    } else if i % 3 == 1 {
                        crate::expr::OptionalStep::PropDyn {
                            optional: true,
                            key: Box::new(num(i as f64)),
                        }
                    } else {
                        crate::expr::OptionalStep::Call {
                            optional: true,
                            args: vec![num(1.0)],
                        }
                    });
                }
                let opt_flat = Expr::OptionalChain {
                    base: Box::new(id("base")),
                    steps: opt_steps,
                };

                for e in [&logical, &cond_tree, &opt_nested, &opt_flat] {
                    let cloned = e.clone();
                    assert_eq!(&cloned, e);
                    let dbg = format!("{cloned:?}");
                    assert!(!dbg.is_empty());
                    drop(cloned);
                }

                let mut nodes = vec![SNode::Stmts(vec![
                    Leaf::Raw(Stmt::Expr(logical)),
                    Leaf::Raw(Stmt::Expr(cond_tree)),
                    Leaf::Raw(Stmt::Expr(opt_nested)),
                    Leaf::Raw(Stmt::Return(Some(opt_flat))),
                ])];
                let mut fstats = crate::folds::FoldStats::default();
                crate::folds::fold(&mut nodes, &mut fstats);
                crate::folds::fold_obj_destructure(&mut nodes);
                let plan = crate::decorators::extract_ts_decorators(&nodes, &[]);
                assert!(plan.is_empty());

                let m = mk_module();
                let opts = EmitOptions::default();
                let mut em = emitter(&m, &opts);
                let mut text = String::new();
                em.emit_nodes(&nodes, 1, &mut text);
                assert!(
                    text.contains("??") && text.contains("?.p") && text.contains("return base?.m")
                );
                drop(nodes);
            })
            .expect("spawn 256 KiB thread");
        handle
            .join()
            .expect("1,600-deep trees must fit 256 KiB stack");
    });
}

#[test]
fn two_pass_connected_init_streaming_parity_across_enums_shared_helpers_extensions_orphans_and_anchors()
 {
    use erek_ir::module::{ClassRole, FuncRole};
    use erek_ir::op::ModuleVarKind;

    let small_limits = BatchLimits {
        max_insts: 8,
        max_funcs: 2,
    };
    let unb_limits = BatchLimits {
        max_insts: usize::MAX,
        max_funcs: usize::MAX,
    };

    let add_cls_with_role = |m: &mut Module, desc: &str, role: ClassRole| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = role;
        m.classes.push(cls);
        cid
    };
    let add_fn_on_cls = |m: &mut Module, cid: ClassId, name: &str, role: FuncRole| -> FuncId {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, FunctionKind::Function);
        fd.role = role;
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(fid).unwrap().blocks.push(b);
        fid
    };
    let add_numeric_enum_closure =
        |m: &mut Module, cid: ClassId, fn_name: &str, members: &[(&str, f64)]| -> FuncId {
            let ef = add_fn_on_cls(m, cid, fn_name, FuncRole::Normal);
            let _this = add_param(m, ef);
            let p_enum = add_param(m, ef);
            let b = entry_of(m, ef);
            for &(mname, mval) in members {
                let msym = m.sym.intern(mname);
                let c_num = m.consts.push(Const::number(mval));
                let v_num = emit_val(m, b, Op::LoadConst(c_num));
                push_inst(
                    m,
                    b,
                    Op::StoreProp {
                        object: p_enum,
                        name: msym,
                        value: v_num,
                    },
                );
                let c_str = m.consts.push(Const::String(msym));
                let v_str = emit_val(m, b, Op::LoadConst(c_str));
                let c_idx = m.consts.push(Const::number(mval));
                let v_idx = emit_val(m, b, Op::LoadConst(c_idx));
                push_inst(
                    m,
                    b,
                    Op::StorePropIdx {
                        object: p_enum,
                        index: v_idx,
                        value: v_str,
                    },
                );
            }
            push_inst(m, b, Op::Return { value: None });
            ef
        };
    let add_string_enum_closure =
        |m: &mut Module, cid: ClassId, fn_name: &str, members: &[(&str, &str)]| -> FuncId {
            let ef = add_fn_on_cls(m, cid, fn_name, FuncRole::Normal);
            let _this = add_param(m, ef);
            let p_enum = add_param(m, ef);
            let b = entry_of(m, ef);
            for &(mname, sval) in members {
                let msym = m.sym.intern(mname);
                let vsym = m.sym.intern(sval);
                let c_val = m.consts.push(Const::String(vsym));
                let v_val = emit_val(m, b, Op::LoadConst(c_val));
                push_inst(
                    m,
                    b,
                    Op::StoreProp {
                        object: p_enum,
                        name: msym,
                        value: v_val,
                    },
                );
            }
            push_inst(m, b, Op::Return { value: None });
            ef
        };

    // ── Case 1: Multi-record `func_main_0` with `ts: true` `enum`s (`ModuleStore` & `LocalDecl`) ──
    let mut m_enums = Module::new();
    let rec_a = add_cls_with_role(&mut m_enums, "Lpkg/rec_a;", ClassRole::ModuleRecord);
    let rec_b = add_cls_with_role(&mut m_enums, "Lpkg/rec_b;", ClassRole::ModuleRecord);
    let empty_shape = m_enums.consts.push_object(vec![]);
    for ename in ["StatusMode", "PriorityKind", "extraSlot"] {
        let esym = m_enums.sym.intern(ename);
        m_enums.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }

    let status_helper = add_numeric_enum_closure(
        &mut m_enums,
        rec_a,
        "status_iife",
        &[("Idle", 0.0), ("Busy", 1.0)],
    );
    let local_flag_helper = add_string_enum_closure(
        &mut m_enums,
        rec_a,
        "flag_iife",
        &[("Off", "off"), ("On", "on")],
    );
    let init_a = add_fn_on_cls(&mut m_enums, rec_a, "func_main_0", FuncRole::ModuleInit);
    {
        let _this = add_param(&mut m_enums, init_a);
        let b = entry_of(&m_enums, init_a);
        // `ModuleStore`-backed enum `StatusMode` on module slot 0:
        let obj_s = emit_val(&mut m_enums, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_enums,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: obj_s,
            },
        );
        let clos_s = emit_val(
            &mut m_enums,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: status_helper,
                captures: vec![],
                length: 1,
            },
        );
        let arg_s = emit_val(
            &mut m_enums,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_val(
            &mut m_enums,
            b,
            Op::Call {
                callee: clos_s,
                this: None,
                args: vec![arg_s],
                kind: CallKind::Direct,
            },
        );

        // `LocalDecl`-backed enum `LocalFlag` in own named lexical frame:
        let sym_lf = m_enums.sym.intern("LocalFlag");
        let c_lf = m_enums.consts.intern(Const::String(sym_lf));
        let scope_arr = m_enums.consts.push_array(vec![c_lf]);
        let _ = emit_val(
            &mut m_enums,
            b,
            Op::NewLexEnvWithName {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                scope_names: scope_arr,
            },
        );
        let obj_lf = emit_val(&mut m_enums, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_enums,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: obj_lf,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let clos_lf = emit_val(
            &mut m_enums,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: local_flag_helper,
                captures: vec![],
                length: 1,
            },
        );
        let arg_lf = emit_val(
            &mut m_enums,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m_enums,
            b,
            Op::Call {
                callee: clos_lf,
                this: None,
                args: vec![arg_lf],
                kind: CallKind::Direct,
            },
        );
        let rd_lf = emit_val(
            &mut m_enums,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        push_inst(&mut m_enums, b, Op::Return { value: Some(rd_lf) });
    }

    // Interleave non-init top-level functions between `init_a` and `init_b`.
    for k in 0..4 {
        let f_mid = add_fn_on_cls(
            &mut m_enums,
            rec_a,
            &format!("helper_between_{k}"),
            FuncRole::Normal,
        );
        let _this = add_param(&mut m_enums, f_mid);
        let b = entry_of(&m_enums, f_mid);
        let c = m_enums.consts.push(Const::number((k + 1) as f64));
        let v = emit_val(&mut m_enums, b, Op::LoadConst(c));
        push_inst(&mut m_enums, b, Op::Return { value: Some(v) });
    }

    let prio_helper = add_numeric_enum_closure(
        &mut m_enums,
        rec_b,
        "prio_iife",
        &[("Low", 10.0), ("High", 20.0)],
    );
    let init_b = add_fn_on_cls(&mut m_enums, rec_b, "func_main_0", FuncRole::ModuleInit);
    {
        let _this = add_param(&mut m_enums, init_b);
        let b = entry_of(&m_enums, init_b);
        let obj_p = emit_val(&mut m_enums, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_enums,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: obj_p,
            },
        );
        let clos_p = emit_val(
            &mut m_enums,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: prio_helper,
                captures: vec![],
                length: 1,
            },
        );
        let arg_p = emit_val(
            &mut m_enums,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_val(
            &mut m_enums,
            b,
            Op::Call {
                callee: clos_p,
                this: None,
                args: vec![arg_p],
                kind: CallKind::Direct,
            },
        );
        let c_extra = m_enums.consts.push(Const::number(77.0));
        let v_extra = emit_val(&mut m_enums, b, Op::LoadConst(c_extra));
        push_inst(
            &mut m_enums,
            b,
            Op::StoreModuleVar {
                index: 2,
                value: v_extra,
            },
        );
        let rd_p = emit_val(
            &mut m_enums,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(&mut m_enums, b, Op::Return { value: Some(rd_p) });
    }

    let ts_anchor_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let enums_small = decompile_module_with_limits(&m_enums, &ts_anchor_opts, small_limits);
    let enums_unb = decompile_module_with_limits(&m_enums, &ts_anchor_opts, unb_limits);
    assert_eq!(enums_small.text, enums_unb.text);
    assert_eq!(enums_small.stats, enums_unb.stats);
    assert_eq!(enums_small.anchors, enums_unb.anchors);
    assert!(!enums_small.anchors.is_empty());
    assert!(
        enums_small.text.contains("enum StatusMode {")
            && enums_small.text.contains("enum LocalFlag {")
            && enums_small.text.contains("enum PriorityKind {"),
        "expected recovered ModuleStore + LocalDecl enums:\n{}",
        enums_small.text
    );
    assert!(
        !enums_small.text.contains("let StatusMode;")
            && !enums_small.text.contains("let PriorityKind;")
            && enums_small.text.contains("let extraSlot;"),
        "expected ModuleStore enum predecl suppression while keeping extraSlot:\n{}",
        enums_small.text
    );

    // ── Case 2: Two `func_main_0` initializers sharing an enum-shaped helper closure ──
    let mut m_shared = Module::new();
    let srec_a = add_cls_with_role(&mut m_shared, "Lpkg/shared_a;", ClassRole::ModuleRecord);
    let srec_b = add_cls_with_role(&mut m_shared, "Lpkg/shared_b;", ClassRole::ModuleRecord);
    let empty_obj = m_shared.consts.push_object(vec![]);
    for sname in ["SharedOne", "SharedTwo"] {
        let ssym = m_shared.sym.intern(sname);
        m_shared.exports.push(ExportDecl::Local {
            local_name: ssym,
            export_name: ssym,
        });
    }
    let shared_helper = add_numeric_enum_closure(
        &mut m_shared,
        srec_a,
        "shared_enum_like",
        &[("Alpha", 0.0), ("Beta", 1.0)],
    );

    for (idx, (rcid, slot_idx)) in [(srec_a, 0u32), (srec_b, 1u32)].into_iter().enumerate() {
        if idx == 1 {
            for k in 0..3 {
                let spacer = add_fn_on_cls(
                    &mut m_shared,
                    srec_a,
                    &format!("spacer_{k}"),
                    FuncRole::Normal,
                );
                let _this = add_param(&mut m_shared, spacer);
                let sb = entry_of(&m_shared, spacer);
                let c = m_shared.consts.push(Const::number(k as f64));
                let v = emit_val(&mut m_shared, sb, Op::LoadConst(c));
                push_inst(&mut m_shared, sb, Op::Return { value: Some(v) });
            }
        }
        let f_init = add_fn_on_cls(&mut m_shared, rcid, "func_main_0", FuncRole::ModuleInit);
        let _this = add_param(&mut m_shared, f_init);
        let b = entry_of(&m_shared, f_init);
        let obj = emit_val(&mut m_shared, b, Op::AllocObject { shape: empty_obj });
        push_inst(
            &mut m_shared,
            b,
            Op::StoreModuleVar {
                index: slot_idx,
                value: obj,
            },
        );
        let clos = emit_val(
            &mut m_shared,
            b,
            Op::DefineFunc {
                env: erek_ir::EnvBase::Current,
                body: shared_helper,
                captures: vec![],
                length: 1,
            },
        );
        let arg = emit_val(
            &mut m_shared,
            b,
            Op::LoadModuleVar {
                index: slot_idx,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_val(
            &mut m_shared,
            b,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![arg],
                kind: CallKind::Direct,
            },
        );
        let rd = emit_val(
            &mut m_shared,
            b,
            Op::LoadModuleVar {
                index: slot_idx,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(&mut m_shared, b, Op::Return { value: Some(rd) });
    }

    let shared_small = decompile_module_with_limits(&m_shared, &ts_anchor_opts, small_limits);
    let shared_unb = decompile_module_with_limits(&m_shared, &ts_anchor_opts, unb_limits);
    assert_eq!(shared_small.text, shared_unb.text);
    assert_eq!(shared_small.stats, shared_unb.stats);
    assert_eq!(shared_small.anchors, shared_unb.anchors);
    assert!(
        !shared_small.text.contains("enum SharedOne")
            && !shared_small.text.contains("enum SharedTwo"),
        "shared helper closure must NEVER be misclassified as a single-use enum under small BatchLimits:\n{}",
        shared_small.text
    );
    assert!(
        shared_small.text.contains("let SharedOne;")
            && shared_small.text.contains("let SharedTwo;"),
        "non-enum module slots must remain predeclared:\n{}",
        shared_small.text
    );

    // ── Case 3: Custom `DecompileExtension` unwrapping `func_main_0` + orphans + anchors ──
    let mut m_ext = Module::new();
    let erec_a = add_cls_with_role(&mut m_ext, "Lpkg/widget_a;", ClassRole::ModuleRecord);
    let erec_b = add_cls_with_role(&mut m_ext, "Lpkg/widget_b;", ClassRole::ModuleRecord);
    for wname in ["AlphaWidget", "BetaWidget", "extraWidgetSlot"] {
        let wsym = m_ext.sym.intern(wname);
        m_ext.exports.push(ExportDecl::Local {
            local_name: wsym,
            export_name: wsym,
        });
    }

    for (idx, (rcid, wname, slot_idx)) in
        [(erec_a, "AlphaWidget", 0u32), (erec_b, "BetaWidget", 1u32)]
            .into_iter()
            .enumerate()
    {
        let ctor = add_fn_on_cls(&mut m_ext, rcid, wname, FuncRole::Normal);
        m_ext.func_mut(ctor).unwrap().kind = FunctionKind::Constructor;
        {
            let this = add_param(&mut m_ext, ctor);
            let b = entry_of(&m_ext, ctor);
            push_inst(&mut m_ext, b, Op::Return { value: Some(this) });
        }
        let meth = add_fn_on_cls(&mut m_ext, rcid, "renderBody", FuncRole::Normal);
        {
            let _this = add_param(&mut m_ext, meth);
            let b = entry_of(&m_ext, meth);
            let orphan_v = emit_val(
                &mut m_ext,
                b,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 3,
                    slot: (idx + 1) as u16,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m_ext,
                b,
                Op::Return {
                    value: Some(orphan_v),
                },
            );
        }
        let f_main = add_fn_on_cls(&mut m_ext, rcid, "func_main_0", FuncRole::ModuleInit);
        {
            let _this = add_param(&mut m_ext, f_main);
            let b = entry_of(&m_ext, f_main);
            let bw_sym = m_ext.sym.intern("BaseWidget");
            let bw = emit_val(
                &mut m_ext,
                b,
                Op::TryGetGlobal {
                    name: bw_sym,
                    default: None,
                },
            );
            let msym = m_ext.sym.intern("renderBody");
            let ck = m_ext.consts.intern(Const::String(msym));
            let cm = m_ext.consts.intern(Const::method_ref(meth));
            let members = m_ext.consts.push_array(vec![ck, cm]);
            let cls = emit_val(
                &mut m_ext,
                b,
                Op::DefineClass(Box::new(erek_ir::DefineClassData {
                    ctor,
                    heritage: Some(bw),
                    members,
                    member_attrs: vec![],
                    count: 1,
                })),
            );
            push_inst(
                &mut m_ext,
                b,
                Op::StoreModuleVar {
                    index: slot_idx,
                    value: cls,
                },
            );
            if idx == 1 {
                let c_ex = m_ext.consts.push(Const::number(42.0));
                let v_ex = emit_val(&mut m_ext, b, Op::LoadConst(c_ex));
                push_inst(
                    &mut m_ext,
                    b,
                    Op::StoreModuleVar {
                        index: 2,
                        value: v_ex,
                    },
                );
            }
            push_inst(&mut m_ext, b, Op::Return { value: None });
        }

        let f_non_init = add_fn_on_cls(
            &mut m_ext,
            rcid,
            &format!("non_init_worker_{idx}"),
            FuncRole::Normal,
        );
        {
            for _ in 0..3 {
                add_param(&mut m_ext, f_non_init);
            }
            let b = entry_of(&m_ext, f_non_init);
            let orphan_ext = emit_val(
                &mut m_ext,
                b,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 4,
                    slot: idx as u16,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m_ext,
                b,
                Op::Return {
                    value: Some(orphan_ext),
                },
            );
        }
    }

    let ext_anchor_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let ext_small = decompile_module_with_limits(&m_ext, &ext_anchor_opts, small_limits);
    let ext_unb = decompile_module_with_limits(&m_ext, &ext_anchor_opts, unb_limits);
    assert_eq!(ext_small.text, ext_unb.text);
    assert_eq!(ext_small.stats, ext_unb.stats);
    assert_eq!(ext_small.anchors, ext_unb.anchors);
    assert!(!ext_small.anchors.is_empty());
    assert!(
        ext_small.text.contains("@Widget\ncomponent AlphaWidget")
            && ext_small.text.contains("@Widget\ncomponent BetaWidget")
            && !ext_small.text.contains("let AlphaWidget;")
            && !ext_small.text.contains("let BetaWidget;")
            && ext_small.text.contains("let extraWidgetSlot;")
            && ext_small.text.contains("/* orphan lexenv slot (G1) */"),
        "unexpected extension + orphan output:\n{}",
        ext_small.text
    );
}

#[test]
fn two_phase_extension_hooks_forensic_forwarding_prepared_decompile_and_decorator_skip_overlay() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use erek_ir::SymbolOverlay;
    use erek_ir::module::{ClassRole, FuncRole};
    use erek_ir::op::ModuleVarKind;
    use erek_ir::symbol::SymbolOverlayParts;

    // 1. Non-cloning `ClassDecoratorPlan` skip overlay queries and mutations.
    let mut skip_plan = crate::decorators::ClassDecoratorPlan::default();
    assert!(!skip_plan.is_consumed_node_at(&[], 2));
    assert!(!skip_plan.is_consumed_leaf_at(&[1, 0], 3));
    assert!(!skip_plan.is_dead_helper("__decorate"));

    skip_plan.mark_consumed_node(Vec::new(), 2);
    skip_plan.mark_consumed_node(vec![0, 0], 1);
    skip_plan.mark_consumed_leaf(vec![0], 1);
    skip_plan.mark_consumed_leaf(vec![1, 0], 0);
    skip_plan.mark_dead_helper("__decorate".to_string());
    skip_plan.mark_dead_helper("class_".to_string());

    assert!(skip_plan.is_consumed_root_node(2));
    assert!(skip_plan.is_consumed_node_at(&[], 2));
    assert!(skip_plan.is_consumed_node_at(&[0, 0], 1));
    assert!(!skip_plan.is_consumed_node_at(&[0, 0], 0));
    assert!(skip_plan.is_consumed_root_leaf(0, 1));
    assert!(skip_plan.is_consumed_leaf_at(&[0], 1));
    assert!(skip_plan.is_consumed_leaf_at(&[1, 0], 0));
    assert!(!skip_plan.is_consumed_leaf_at(&[1, 0], 2));
    assert!(skip_plan.is_dead_helper("__decorate"));
    assert!(skip_plan.is_dead_helper("class"));
    assert!(skip_plan.is_dead_helper("class_"));
    assert!(!skip_plan.is_dead_helper("otherHelper"));

    let mut overlay_nodes = vec![
        SNode::Stmts(vec![
            Leaf::Decl {
                name: "__decorate".to_string(),
                mutable: false,
                value: Some(num(1.0)),
            },
            Leaf::Raw(Stmt::Expr(id("plumbing_leaf"))),
            Leaf::Raw(Stmt::Expr(id("keep_leaf"))),
        ]),
        SNode::Try {
            body: vec![SNode::Stmts(vec![
                Leaf::Raw(Stmt::Expr(id("try_plumbing"))),
                Leaf::Raw(Stmt::Expr(id("try_keep"))),
            ])],
            catches: Vec::new(),
            finally: None,
            note: None,
        },
        SNode::If {
            cond: id("r"),
            then: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(id("dead_if")))])],
            otherwise: Vec::new(),
        },
    ];
    skip_plan.strip_consumed(&mut overlay_nodes);
    assert_eq!(overlay_nodes.len(), 2);
    assert_eq!(
        overlay_nodes[0],
        SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(id("keep_leaf")))])
    );

    // 2. Two-phase `DecompileExtension` discovery (`scan_module`), parallel batch
    //    `analyze_func` + `plan_func`, `planned_suppressed_let_names`, and
    //    `ForensicExtensionWrapper` forwarding.
    #[derive(Debug)]
    struct MockScanPayload {
        fn_count: usize,
        has_overlay: bool,
    }

    #[derive(Debug)]
    struct MockInitPlan {
        widget_names: BTreeSet<String>,
        saw_sibling_ctor_in_batch: bool,
        scan_fn_count: usize,
    }

    #[derive(Debug, Default)]
    struct TwoPhaseMockExtension {
        scan_calls: AtomicUsize,
        analyze_calls: AtomicUsize,
        plan_calls: AtomicUsize,
        planned_let_calls: AtomicUsize,
        fallback_let_calls: AtomicUsize,
    }

    impl DecompileExtension for TwoPhaseMockExtension {
        fn scan_module(
            &self,
            module: &Module,
            overlay: Option<&SymbolOverlay>,
        ) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
            self.scan_calls.fetch_add(1, Ordering::Relaxed);
            Some(Arc::new(MockScanPayload {
                fn_count: module.functions.len(),
                has_overlay: overlay.is_some(),
            }))
        }

        fn scan_approx_heap_bytes(&self, scan: &(dyn std::any::Any + Send + Sync)) -> u64 {
            if let Some(payload) = scan.downcast_ref::<MockScanPayload>() {
                4096 + (payload.fn_count as u64) * 64 + u64::from(payload.has_overlay) * 128
            } else {
                0
            }
        }

        fn analyze_func(
            &self,
            module: &Module,
            scan: Option<&(dyn std::any::Any + Send + Sync)>,
            func: FuncId,
            _pre: &PreparedFunc,
        ) -> u8 {
            self.analyze_calls.fetch_add(1, Ordering::Relaxed);
            assert!(
                scan.and_then(|s| s.downcast_ref::<MockScanPayload>())
                    .is_some()
            );
            let is_init = module.func(func).is_some_and(|fd| {
                fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
            });
            if is_init { 0x2A } else { 0x11 }
        }

        fn plan_func<'a>(
            &self,
            module: &'a Module,
            scan: Option<&'a (dyn std::any::Any + Send + Sync)>,
            func: FuncId,
            pre: &'a PreparedFunc,
            lookup_prepared: &dyn Fn(FuncId) -> Option<&'a PreparedFunc>,
        ) -> Option<Box<dyn std::any::Any + Send + Sync>> {
            let is_init = module.func(func).is_some_and(|fd| {
                fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
            });
            if !is_init {
                return None;
            }
            self.plan_calls.fetch_add(1, Ordering::Relaxed);
            let scan_fn_count = scan
                .and_then(|s| s.downcast_ref::<MockScanPayload>())
                .map_or(0, |p| p.fn_count);
            let mut widget_names = BTreeSet::new();
            let mut saw_sibling_ctor_in_batch = false;
            for node in pre.body() {
                if let SNode::Stmts(leaves) = node {
                    for leaf in leaves {
                        if let Leaf::Raw(Stmt::Declare {
                            name,
                            value:
                                Expr::Class {
                                    name: cname, ctor, ..
                                },
                            ..
                        }) = leaf
                        {
                            let key = if cname.is_empty() { name } else { cname };
                            widget_names.insert(key.clone());
                            if lookup_prepared(*ctor).is_some() {
                                saw_sibling_ctor_in_batch = true;
                            }
                        }
                    }
                }
            }
            if widget_names.is_empty() {
                return None;
            }
            Some(Box::new(MockInitPlan {
                widget_names,
                saw_sibling_ctor_in_batch,
                scan_fn_count,
            }))
        }

        fn main_suppressed_let_names(&self, pre: &PreparedFunc) -> BTreeSet<String> {
            self.fallback_let_calls.fetch_add(1, Ordering::Relaxed);
            let mut out = BTreeSet::new();
            for node in pre.body() {
                if let SNode::Stmts(leaves) = node {
                    for leaf in leaves {
                        if let Leaf::Raw(Stmt::Declare {
                            name,
                            value: Expr::Class { name: cname, .. },
                            ..
                        }) = leaf
                        {
                            let key = if cname.is_empty() { name } else { cname };
                            out.insert(key.clone());
                        }
                    }
                }
            }
            out
        }

        fn planned_suppressed_let_names(
            &self,
            plan: &(dyn std::any::Any + Send + Sync),
            _pre: &PreparedFunc,
        ) -> BTreeSet<String> {
            self.planned_let_calls.fetch_add(1, Ordering::Relaxed);
            plan.downcast_ref::<MockInitPlan>()
                .map(|p| p.widget_names.clone())
                .unwrap_or_default()
        }

        fn try_emit_module_init(
            &self,
            em: &mut Emitter<'_>,
            func: FuncId,
            out: &mut String,
        ) -> bool {
            assert_eq!(em.ext_func_memo(func), 0x2A);
            let scan_fns = em
                .extension_module_scan()
                .and_then(|s| s.downcast_ref::<MockScanPayload>())
                .map_or(0, |p| p.fn_count);
            assert!(scan_fns >= 4);
            assert!(em.peek_ext_plan(func).is_some());
            let Some(boxed) = em.take_ext_plan(func) else {
                return false;
            };
            assert!(em.peek_ext_plan(func).is_none());
            let Some(plan) = boxed.downcast_ref::<MockInitPlan>() else {
                return false;
            };
            assert!(plan.saw_sibling_ctor_in_batch);
            assert_eq!(plan.scan_fn_count, scan_fns);

            let (rf, _body) = em.func_nodes(func, true);
            em.stats_mut().functions += 1;
            em.set_current_fn_has_fallback(false);
            em.set_current_kind(rf.kind);
            for w in &plan.widget_names {
                out.push_str(&format!("panel {w} {{}}\n"));
            }
            true
        }
    }

    let mut m = Module::new();
    for (ri, (desc, wname)) in [("Lapp/one;", "OnePanel"), ("Lapp/two;", "TwoPanel")]
        .into_iter()
        .enumerate()
    {
        let cid = ClassId::new(m.classes.len() as u32);
        let dsym = m.sym.intern(desc);
        let mut cls = ClassData::new(dsym, dsym);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);

        let add_f = |m: &mut Module, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let fsym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, fsym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(bid);
            for _ in 0..3 {
                add_param(m, fid);
            }
            fid
        };

        let ctor = add_f(&mut m, wname, FunctionKind::Constructor, FuncRole::Normal);
        {
            let b = entry_of(&m, ctor);
            let this_v = m.func(ctor).unwrap().params[2];
            push_inst(
                &mut m,
                b,
                Op::Return {
                    value: Some(this_v),
                },
            );
        }
        let f_main = add_f(
            &mut m,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
        );
        {
            let b = entry_of(&m, f_main);
            let empty_members = m.consts.push_array(vec![]);
            let cls_v = emit_val(
                &mut m,
                b,
                Op::DefineClass(Box::new(erek_ir::DefineClassData {
                    ctor,
                    heritage: None,
                    members: empty_members,
                    member_attrs: vec![],
                    count: 0,
                })),
            );
            push_inst(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: ri as u32,
                    value: cls_v,
                },
            );
            let rd = emit_val(
                &mut m,
                b,
                Op::LoadModuleVar {
                    index: ri as u32,
                    kind: ModuleVarKind::Local,
                },
            );
            let wsym = m.sym.intern(wname);
            push_inst(
                &mut m,
                b,
                Op::ThrowUndefinedIfHoleWithName {
                    name: wsym,
                    value: rd,
                },
            );
            push_inst(&mut m, b, Op::Return { value: None });
        }
    }

    let ext = Arc::new(TwoPhaseMockExtension::default());
    let opts = EmitOptions {
        extension: Some(ext.clone()),
        ..EmitOptions::default()
    };

    // Single-file decompilation: `scan_module` runs ONCE; Slim Pass 1 calls
    // `main_suppressed_let_names` on `func_main_0` without running `analyze_func` /
    // `plan_func` twice across the module (`analyze_calls == 4`, `plan_calls == 2`).
    let single_out = decompile_module(&m, &opts);
    assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ext.fallback_let_calls.load(Ordering::Relaxed), 2);
    assert_eq!(ext.planned_let_calls.load(Ordering::Relaxed), 0);
    assert_eq!(ext.analyze_calls.load(Ordering::Relaxed), 4);
    assert_eq!(ext.plan_calls.load(Ordering::Relaxed), 2);
    assert!(
        single_out.text.contains("panel OnePanel {}")
            && single_out.text.contains("panel TwoPanel {}")
            && !single_out.text.contains("let OnePanel;")
            && !single_out.text.contains("let TwoPanel;"),
        "unexpected single output:\n{}",
        single_out.text
    );

    // Multi-file `--split-modules`: `scan_module` runs ONCE across all split files
    // and uses `planned_suppressed_let_names` (`0` calls to `main_suppressed_let_names`)!
    ext.scan_calls.store(0, Ordering::Relaxed);
    ext.fallback_let_calls.store(0, Ordering::Relaxed);
    ext.planned_let_calls.store(0, Ordering::Relaxed);
    let split_out = crate::split::decompile_module_split(&m, &opts);
    assert_eq!(split_out.files.len(), 2);
    assert_eq!(
        ext.scan_calls.load(Ordering::Relaxed),
        1,
        "scan_module must execute once across multi-file decompile_module_split"
    );
    assert_eq!(ext.fallback_let_calls.load(Ordering::Relaxed), 0);
    assert_eq!(ext.planned_let_calls.load(Ordering::Relaxed), 2);
    assert!(
        split_out.files[0].text.contains("panel OnePanel {}")
            && !split_out.files[0].text.contains("let OnePanel;")
            && split_out.files[1].text.contains("panel TwoPanel {}")
            && !split_out.files[1].text.contains("let TwoPanel;")
    );

    // `ForensicExtensionWrapper` (`with_forensic(true)`) forwards all 5 new hooks.
    ext.scan_calls.store(0, Ordering::Relaxed);
    ext.fallback_let_calls.store(0, Ordering::Relaxed);
    ext.planned_let_calls.store(0, Ordering::Relaxed);
    let forensic_opts = opts.clone().with_forensic(true);
    let forensic_out = decompile_module(&m, &forensic_opts);
    assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ext.fallback_let_calls.load(Ordering::Relaxed), 2);
    assert_eq!(forensic_out.text, single_out.text);
    ext.scan_calls.store(0, Ordering::Relaxed);
    ext.fallback_let_calls.store(0, Ordering::Relaxed);
    let forensic_split_out = crate::split::decompile_module_split(&m, &forensic_opts);
    assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ext.fallback_let_calls.load(Ordering::Relaxed), 0);
    assert_eq!(ext.planned_let_calls.load(Ordering::Relaxed), 2);
    assert_eq!(forensic_split_out.files, split_out.files);

    // `PreparedDecompile` caches `scan_module`, accounts `scan_approx_heap_bytes`,
    // shares scan across same-overlay `replan_split` and forensic toggles, and
    // re-scans once when `SymbolOverlay` changes.
    ext.scan_calls.store(0, Ordering::Relaxed);
    let base_no_ext = crate::PreparedDecompile::new(&m, &EmitOptions::default());
    let prep = crate::PreparedDecompile::new(&m, &opts);
    assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
    assert!(
        prep.approx_heap_bytes() >= base_no_ext.approx_heap_bytes() + 4096,
        "approx_heap_bytes must include scan_approx_heap_bytes ({} vs {})",
        prep.approx_heap_bytes(),
        base_no_ext.approx_heap_bytes()
    );

    // All queries against `prep` with `&opts` or `&forensic_opts` reuse cached scan (`0` new scans):
    let fn_res = prep.decompile_function(&m, FuncId::new(1), &opts).unwrap();
    assert!(fn_res.text.contains("panel OnePanel {}"));
    let entry_res = prep.decompile_split_entry(&m, 0, &opts).unwrap().unwrap();
    assert_eq!(entry_res, split_out.files[0]);
    let mod_res = prep.try_decompile_module(&m, &forensic_opts).unwrap();
    assert_eq!(mod_res.text, single_out.text);
    let sp_res = prep.try_decompile_split(&m, &opts).unwrap();
    assert_eq!(sp_res.files, split_out.files);
    assert_eq!(
        ext.scan_calls.load(Ordering::Relaxed),
        1,
        "PreparedDecompile queries must reuse cached scan_module payload"
    );

    // Same-overlay `replan_split` reuses cached scan without double-charging it
    // in `split_plan_approx_heap_bytes()`; new-overlay `replan_split` scans once:
    let same_replan = prep.replan_split(&m, &forensic_opts);
    assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
    assert_eq!(same_replan.approx_heap_bytes(), prep.approx_heap_bytes());
    assert!(
        prep.split_plan_approx_heap_bytes() >= same_replan.split_plan_approx_heap_bytes() + 4096,
        "replan_split reusing ext_module_scan must not double-charge shared scan bytes ({} vs {})",
        prep.split_plan_approx_heap_bytes(),
        same_replan.split_plan_approx_heap_bytes()
    );

    let ov = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, true],
        record_segment_fallbacks: BTreeMap::from([("one".to_owned(), "Home".to_owned())]),
        ..SymbolOverlayParts::default()
    }));
    let ov_opts = EmitOptions {
        symbol_overlay: Some(ov),
        ..opts.clone()
    };
    let ov_replan = prep.replan_split(&m, &ov_opts);
    assert_eq!(
        ext.scan_calls.load(Ordering::Relaxed),
        2,
        "replan_split with distinct SymbolOverlay must re-scan once"
    );
    assert_eq!(
        prep.approx_heap_bytes() - prep.split_plan_approx_heap_bytes(),
        ov_replan.approx_heap_bytes() - ov_replan.split_plan_approx_heap_bytes(),
        "shared DecompileIndex footprint must remain invariant across overlay replan"
    );
}

#[test]
fn pass1_slim_pruning_matches_unpruned_pass1_and_prepares_class_methods_once() {
    use erek_ir::function::{Edge, EdgeKind};
    use erek_ir::module::{ClassRole, FuncRole};
    use erek_ir::op::{EnvBase, LexEnvKind, ModuleVarKind};

    let tight_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let default_limits = BatchLimits::default();

    let add_record_cls = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        cid
    };
    let add_fn_on_cls =
        |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(b);
            fid
        };
    let add_block = |m: &mut Module, fid: FuncId| -> BlockId {
        let b = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(fid).unwrap().blocks.push(b);
        b
    };

    let ext_opts = EmitOptions {
        extension: Some(std::sync::Arc::new(MockWidgetExtension)),
        capture_anchors: true,
        ..EmitOptions::default()
    };

    // ── 1. Unwrapped `func_main_0` declaring root `let v0_0 = "TAG"` captured by
    //       10 class methods, each with method-entry `let v1_0 = this` captured by
    //       a nested arrow closure: Slim Pass 1 must skip ALL 10 methods, ALL 10
    //       arrows, and the constructor (`prepare_count == 1`), matching unpruned! ──
    let mut m_slim = Module::new();
    let cid1 = add_record_cls(&mut m_slim, "Lpkg/slim_ten;");
    for ename in ["TenWidget", "extraTenSlot"] {
        let esym = m_slim.sym.intern(ename);
        m_slim.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor1 = add_fn_on_cls(
        &mut m_slim,
        cid1,
        "TenWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_slim, ctor1);
        let b = entry_of(&m_slim, ctor1);
        push_inst(
            &mut m_slim,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let mut methods1 = Vec::with_capacity(10);
    let mut arrows1 = Vec::with_capacity(10);
    let mut member_cids = Vec::with_capacity(20);
    let prop_sym = m_slim.sym.intern("label");
    for k in 0..10 {
        let arrow_f = add_fn_on_cls(
            &mut m_slim,
            cid1,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let _this = add_param(&mut m_slim, arrow_f);
            let ab = entry_of(&m_slim, arrow_f);
            let lex_this = emit_val(
                &mut m_slim,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let prop_v = emit_val(
                &mut m_slim,
                ab,
                Op::LoadProp {
                    object: lex_this,
                    name: prop_sym,
                },
            );
            let root_tag = emit_val(
                &mut m_slim,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 1,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let sum = emit_val(
                &mut m_slim,
                ab,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: prop_v,
                    rhs: root_tag,
                },
            );
            push_inst(&mut m_slim, ab, Op::Return { value: Some(sum) });
        }
        arrows1.push(arrow_f);

        let mname = format!("renderPart{k}");
        let meth_f = add_fn_on_cls(
            &mut m_slim,
            cid1,
            &mname,
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let this_p = add_param(&mut m_slim, meth_f);
            let mb = entry_of(&m_slim, meth_f);
            let _ = emit_val(
                &mut m_slim,
                mb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m_slim,
                mb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: this_p,
                    kind: LexEnvKind::Plain,
                },
            );
            let clos = emit_val(
                &mut m_slim,
                mb,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: arrow_f,
                    captures: vec![],
                    length: 0,
                },
            );
            let res = emit_val(
                &mut m_slim,
                mb,
                Op::Call {
                    callee: clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m_slim, mb, Op::Return { value: Some(res) });
        }
        methods1.push(meth_f);
        let msym = m_slim.sym.intern(&mname);
        member_cids.push(m_slim.consts.intern(Const::String(msym)));
        member_cids.push(m_slim.consts.intern(Const::method_ref(meth_f)));
    }

    let f_main1 = add_fn_on_cls(
        &mut m_slim,
        cid1,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_slim, f_main1);
        let b = entry_of(&m_slim, f_main1);
        let _ = emit_val(
            &mut m_slim,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let tag_sym = m_slim.sym.intern("TAG");
        let tag_c = m_slim.consts.push(Const::String(tag_sym));
        let tag_v = emit_val(&mut m_slim, b, Op::LoadConst(tag_c));
        push_inst(
            &mut m_slim,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: tag_v,
                kind: LexEnvKind::Plain,
            },
        );
        let bw_sym = m_slim.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_slim,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let members_arr = m_slim.consts.push_array(member_cids);
        let cls_v = emit_val(
            &mut m_slim,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor1,
                heritage: Some(bw),
                members: members_arr,
                member_attrs: vec![],
                count: 10,
            })),
        );
        push_inst(
            &mut m_slim,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        let extra_c = m_slim.consts.push(Const::number(5.0));
        let extra_v = emit_val(&mut m_slim, b, Op::LoadConst(extra_c));
        push_inst(
            &mut m_slim,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: extra_v,
            },
        );
        push_inst(&mut m_slim, b, Op::Return { value: None });
    }

    let (pruned1, counts1) = crate::emit::prepare_count_tracker::measure(&m_slim, || {
        decompile_module_with_limits(&m_slim, &ext_opts, default_limits)
    });
    let unpruned1 = crate::emit::decompile_module_unpruned_pass1_with_limits(
        &m_slim,
        &ext_opts,
        default_limits,
    );
    let pruned1_tight = decompile_module_with_limits(&m_slim, &ext_opts, tight_limits);
    assert_eq!(pruned1.text, unpruned1.text);
    assert_eq!(pruned1.stats, unpruned1.stats);
    assert_eq!(pruned1.anchors, unpruned1.anchors);
    assert_eq!(pruned1_tight.text, unpruned1.text);
    assert_eq!(pruned1_tight.stats, unpruned1.stats);
    assert_eq!(pruned1_tight.anchors, unpruned1.anchors);
    assert!(
        !pruned1.text.contains("/* orphan lexenv slot (G1) */")
            && !pruned1.text.contains("let TenWidget;")
            && pruned1.text.contains("let extraTenSlot;")
            && pruned1.text.contains("() =>"),
        "unexpected Slim Pass-1 widget output:\n{}",
        pruned1.text
    );
    assert_eq!(
        counts1.get(&(f_main1, true)),
        Some(&2),
        "func_main_0 must be prepared once in Slim Pass 1 and once in Pass 2: {counts1:?}"
    );
    assert_eq!(
        counts1.get(&(ctor1, false)),
        Some(&1),
        "class constructor must be prepared ONLY ONCE across the entire run: {counts1:?}"
    );
    for (k, (&mf, &af)) in methods1.iter().zip(arrows1.iter()).enumerate() {
        assert_eq!(
            counts1.get(&(mf, false)),
            Some(&1),
            "class method {k} must be skipped in Slim Pass 1 and prepared ONLY ONCE: {counts1:?}"
        );
        assert_eq!(
            counts1.get(&(af, false)),
            Some(&1),
            "nested arrow {k} must be skipped in Slim Pass 1 and prepared ONLY ONCE: {counts1:?}"
        );
    }

    // ── 2. Nested loop `NewLexEnv` writing `v1_2` only from an inner closure:
    //       Stage 1B must escalate the component and emit `let v1_2; /* orphan lexenv slot (G1) */`! ──
    let mut m_loop = Module::new();
    let cid2 = add_record_cls(&mut m_loop, "Lpkg/loop_orphan;");
    {
        let esym = m_loop.sym.intern("LoopWidget");
        m_loop.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor2 = add_fn_on_cls(
        &mut m_loop,
        cid2,
        "LoopWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_loop, ctor2);
        let b = entry_of(&m_loop, ctor2);
        push_inst(
            &mut m_loop,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let inner_writer = add_fn_on_cls(
        &mut m_loop,
        cid2,
        "loop_inner_writer",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_loop, inner_writer);
        let ib = entry_of(&m_loop, inner_writer);
        let c42 = m_loop.consts.push(Const::number(42.0));
        let v42 = emit_val(&mut m_loop, ib, Op::LoadConst(c42));
        push_inst(
            &mut m_loop,
            ib,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: v42,
                kind: LexEnvKind::Plain,
            },
        );
        let rd = emit_val(
            &mut m_loop,
            ib,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(&mut m_loop, ib, Op::Return { value: Some(rd) });
    }
    let loop_meth = add_fn_on_cls(
        &mut m_loop,
        cid2,
        "runLoop",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_loop, loop_meth);
        let cond_p = add_param(&mut m_loop, loop_meth);
        let b_entry = entry_of(&m_loop, loop_meth);
        let b_loop = add_block(&mut m_loop, loop_meth);
        let b_exit = add_block(&mut m_loop, loop_meth);
        push_inst(&mut m_loop, b_entry, Op::Branch { dest: b_loop });
        m_loop.block_mut(b_loop).unwrap().preds.push(Edge {
            from: b_entry,
            kind: EdgeKind::Normal,
        });

        let _ = emit_val(
            &mut m_loop,
            b_loop,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_loop,
            b_loop,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: inner_writer,
                captures: vec![],
                length: 0,
            },
        );
        let _ = emit_val(
            &mut m_loop,
            b_loop,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_loop, b_loop, Op::PopLexEnv);
        push_inst(
            &mut m_loop,
            b_loop,
            Op::CondBranch {
                cond: cond_p,
                true_dest: b_loop,
                false_dest: b_exit,
            },
        );
        m_loop.block_mut(b_loop).unwrap().preds.push(Edge {
            from: b_loop,
            kind: EdgeKind::Normal,
        });
        m_loop.block_mut(b_exit).unwrap().preds.push(Edge {
            from: b_loop,
            kind: EdgeKind::Normal,
        });
        push_inst(&mut m_loop, b_exit, Op::Return { value: None });
    }
    let f_main2 = add_fn_on_cls(
        &mut m_loop,
        cid2,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_loop, f_main2);
        let b = entry_of(&m_loop, f_main2);
        let _ = emit_val(
            &mut m_loop,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let c0 = m_loop.consts.push(Const::number(1.0));
        let v0 = emit_val(&mut m_loop, b, Op::LoadConst(c0));
        push_inst(
            &mut m_loop,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v0,
                kind: LexEnvKind::Plain,
            },
        );
        let bw_sym = m_loop.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_loop,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let msym = m_loop.sym.intern("runLoop");
        let ck = m_loop.consts.intern(Const::String(msym));
        let cm = m_loop.consts.intern(Const::method_ref(loop_meth));
        let members = m_loop.consts.push_array(vec![ck, cm]);
        let cls_v = emit_val(
            &mut m_loop,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor2,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m_loop,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m_loop, b, Op::Return { value: None });
    }

    let (pruned2, counts2) = crate::emit::prepare_count_tracker::measure(&m_loop, || {
        decompile_module_with_limits(&m_loop, &ext_opts, default_limits)
    });
    let unpruned2 = crate::emit::decompile_module_unpruned_pass1_with_limits(
        &m_loop,
        &ext_opts,
        default_limits,
    );
    assert_eq!(pruned2.text, unpruned2.text);
    assert_eq!(pruned2.stats, unpruned2.stats);
    assert_eq!(pruned2.anchors, unpruned2.anchors);
    assert!(
        pruned2
            .text
            .contains("let v1_2; /* orphan lexenv slot (G1) */"),
        "expected Stage-1B escalation to recover loop orphan v1_2:\n{}",
        pruned2.text
    );
    assert_eq!(
        counts2.get(&(inner_writer, false)),
        Some(&2),
        "Stage 1B must escalate loop-orphan component to Full Pass 1: {counts2:?}"
    );

    // ── 3. Inner non-entry `NewLexEnv` storing `let v1_0 = this` read by an arrow
    //       closure: Stage 1B must escalate the component so `desugar_lexical_this_and_new_target`
    //       eliminates `v1_0` and does NOT emit a spurious `let v1_0; /* orphan lexenv slot (G1) */`! ──
    let mut m_inner_this = Module::new();
    let cid3 = add_record_cls(&mut m_inner_this, "Lpkg/inner_this;");
    {
        let esym = m_inner_this.sym.intern("BranchWidget");
        m_inner_this.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor3 = add_fn_on_cls(
        &mut m_inner_this,
        cid3,
        "BranchWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_inner_this, ctor3);
        let b = entry_of(&m_inner_this, ctor3);
        push_inst(
            &mut m_inner_this,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let inner_arrow = add_fn_on_cls(
        &mut m_inner_this,
        cid3,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_inner_this, inner_arrow);
        let ab = entry_of(&m_inner_this, inner_arrow);
        let lex_this = emit_val(
            &mut m_inner_this,
            ab,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let val_sym = m_inner_this.sym.intern("val");
        let prop_v = emit_val(
            &mut m_inner_this,
            ab,
            Op::LoadProp {
                object: lex_this,
                name: val_sym,
            },
        );
        push_inst(
            &mut m_inner_this,
            ab,
            Op::Return {
                value: Some(prop_v),
            },
        );
    }
    let branch_meth = add_fn_on_cls(
        &mut m_inner_this,
        cid3,
        "branchRead",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let this_p = add_param(&mut m_inner_this, branch_meth);
        let b_entry = entry_of(&m_inner_this, branch_meth);
        let _ = emit_val(
            &mut m_inner_this,
            b_entry,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_inner_this,
            b_entry,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_inner_this,
            b_entry,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: inner_arrow,
                captures: vec![],
                length: 0,
            },
        );
        let res = emit_val(
            &mut m_inner_this,
            b_entry,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_inner_this, b_entry, Op::PopLexEnv);
        push_inst(&mut m_inner_this, b_entry, Op::Return { value: Some(res) });
    }
    let f_main3 = add_fn_on_cls(
        &mut m_inner_this,
        cid3,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_inner_this, f_main3);
        let b = entry_of(&m_inner_this, f_main3);
        let _ = emit_val(
            &mut m_inner_this,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let c0 = m_inner_this.consts.push(Const::number(0.0));
        let v0 = emit_val(&mut m_inner_this, b, Op::LoadConst(c0));
        push_inst(
            &mut m_inner_this,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v0,
                kind: LexEnvKind::Plain,
            },
        );
        let bw_sym = m_inner_this.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_inner_this,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let msym = m_inner_this.sym.intern("branchRead");
        let ck = m_inner_this.consts.intern(Const::String(msym));
        let cm = m_inner_this.consts.intern(Const::method_ref(branch_meth));
        let members = m_inner_this.consts.push_array(vec![ck, cm]);
        let cls_v = emit_val(
            &mut m_inner_this,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor3,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m_inner_this,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m_inner_this, b, Op::Return { value: None });
    }

    let (pruned3, counts3) = crate::emit::prepare_count_tracker::measure(&m_inner_this, || {
        decompile_module_with_limits(&m_inner_this, &ext_opts, default_limits)
    });
    let unpruned3 = crate::emit::decompile_module_unpruned_pass1_with_limits(
        &m_inner_this,
        &ext_opts,
        default_limits,
    );
    assert_eq!(pruned3.text, unpruned3.text);
    assert_eq!(pruned3.stats, unpruned3.stats);
    assert_eq!(pruned3.anchors, unpruned3.anchors);
    assert!(
        !pruned3.text.contains("v1_0")
            && !pruned3.text.contains("/* orphan lexenv slot (G1) */")
            && pruned3.text.contains("() =>")
            && pruned3.text.contains("this.val"),
        "escalated inner-this slot must be eliminated without spurious orphan predecl:\n{}",
        pruned3.text
    );
    assert_eq!(
        counts3.get(&(inner_arrow, false)),
        Some(&2),
        "Stage 1B must escalate non-entry lexical-this component to Full Pass 1: {counts3:?}"
    );

    // ── 4. Root TS `enum` inside `func_main_0` under `BatchLimits { max_funcs: 1, max_insts: 1 }`
    //       vs default `BatchLimits` vs unpruned Full Pass 1 (while skipping sibling class methods)! ──
    let mut m_enum_slim = Module::new();
    let cid4 = add_record_cls(&mut m_enum_slim, "Lpkg/enum_slim;");
    for ename in ["RenderKind", "EnumWidget", "extraMode"] {
        let esym = m_enum_slim.sym.intern(ename);
        m_enum_slim.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let enum_helper = add_fn_on_cls(
        &mut m_enum_slim,
        cid4,
        "render_kind_iife",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_enum_slim, enum_helper);
        let p_enum = add_param(&mut m_enum_slim, enum_helper);
        let eb = entry_of(&m_enum_slim, enum_helper);
        for (mname, mval) in [("Fast", 0.0), ("Accurate", 1.0)] {
            let msym = m_enum_slim.sym.intern(mname);
            let c_num = m_enum_slim.consts.push(Const::number(mval));
            let v_num = emit_val(&mut m_enum_slim, eb, Op::LoadConst(c_num));
            push_inst(
                &mut m_enum_slim,
                eb,
                Op::StoreProp {
                    object: p_enum,
                    name: msym,
                    value: v_num,
                },
            );
            let c_str = m_enum_slim.consts.push(Const::String(msym));
            let v_str = emit_val(&mut m_enum_slim, eb, Op::LoadConst(c_str));
            let c_idx = m_enum_slim.consts.push(Const::number(mval));
            let v_idx = emit_val(&mut m_enum_slim, eb, Op::LoadConst(c_idx));
            push_inst(
                &mut m_enum_slim,
                eb,
                Op::StorePropIdx {
                    object: p_enum,
                    index: v_idx,
                    value: v_str,
                },
            );
        }
        push_inst(&mut m_enum_slim, eb, Op::Return { value: None });
    }
    let ctor4 = add_fn_on_cls(
        &mut m_enum_slim,
        cid4,
        "EnumWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_enum_slim, ctor4);
        let b = entry_of(&m_enum_slim, ctor4);
        push_inst(
            &mut m_enum_slim,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let meth4 = add_fn_on_cls(
        &mut m_enum_slim,
        cid4,
        "draw",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_enum_slim, meth4);
        let b = entry_of(&m_enum_slim, meth4);
        let rd = emit_val(
            &mut m_enum_slim,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(&mut m_enum_slim, b, Op::Return { value: Some(rd) });
    }
    let f_main4 = add_fn_on_cls(
        &mut m_enum_slim,
        cid4,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_enum_slim, f_main4);
        let b = entry_of(&m_enum_slim, f_main4);
        let empty_shape = m_enum_slim.consts.push_object(vec![]);
        let obj_e = emit_val(&mut m_enum_slim, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_enum_slim,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: obj_e,
            },
        );
        let clos_e = emit_val(
            &mut m_enum_slim,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: enum_helper,
                captures: vec![],
                length: 1,
            },
        );
        let arg_e = emit_val(
            &mut m_enum_slim,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_val(
            &mut m_enum_slim,
            b,
            Op::Call {
                callee: clos_e,
                this: None,
                args: vec![arg_e],
                kind: CallKind::Direct,
            },
        );

        let bw_sym = m_enum_slim.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_enum_slim,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let msym = m_enum_slim.sym.intern("draw");
        let ck = m_enum_slim.consts.intern(Const::String(msym));
        let cm = m_enum_slim.consts.intern(Const::method_ref(meth4));
        let members = m_enum_slim.consts.push_array(vec![ck, cm]);
        let cls_v = emit_val(
            &mut m_enum_slim,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor4,
                heritage: Some(bw),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m_enum_slim,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: cls_v,
            },
        );
        let ex_c = m_enum_slim.consts.push(Const::number(9.0));
        let ex_v = emit_val(&mut m_enum_slim, b, Op::LoadConst(ex_c));
        push_inst(
            &mut m_enum_slim,
            b,
            Op::StoreModuleVar {
                index: 2,
                value: ex_v,
            },
        );
        push_inst(&mut m_enum_slim, b, Op::Return { value: None });
    }

    let ts_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };
    for opts in [&ts_opts, &ext_opts] {
        let (pruned_def, counts4) =
            crate::emit::prepare_count_tracker::measure(&m_enum_slim, || {
                decompile_module_with_limits(&m_enum_slim, opts, default_limits)
            });
        let pruned_tight = decompile_module_with_limits(&m_enum_slim, opts, tight_limits);
        let unpruned_def = crate::emit::decompile_module_unpruned_pass1_with_limits(
            &m_enum_slim,
            opts,
            default_limits,
        );
        assert_eq!(pruned_def.text, unpruned_def.text);
        assert_eq!(pruned_def.stats, unpruned_def.stats);
        assert_eq!(pruned_def.anchors, unpruned_def.anchors);
        assert_eq!(pruned_tight.text, unpruned_def.text);
        assert_eq!(pruned_tight.stats, unpruned_def.stats);
        assert_eq!(pruned_tight.anchors, unpruned_def.anchors);
        assert!(
            pruned_def.text.contains("enum RenderKind {")
                && !pruned_def.text.contains("let RenderKind;")
                && pruned_def.text.contains("let extraMode;"),
            "expected recovered RenderKind enum with suppressed duplicate let:\n{}",
            pruned_def.text
        );
        assert_eq!(
            counts4.get(&(meth4, false)),
            Some(&1),
            "class method in enum+class initializer must still be prepared ONLY ONCE: {counts4:?}"
        );
        assert_eq!(
            counts4.get(&(ctor4, false)),
            Some(&1),
            "class ctor in enum+class initializer must still be prepared ONLY ONCE: {counts4:?}"
        );
    }

    // ── 5. Non-called builder-style `DefineFunc` closure (with nested `DefineFunc` child)
    //       + route-registration callback `registerRoute(() => new RouteWidget())` + `async`
    //       class methods starting with `Op::AsyncFunctionEnter` + `let v1_0 = this`:
    //       `try_build_slim_init_set` must succeed (`Some`) and ALL 10 sibling class methods,
    //       the builder closure, its nested callback, and the route closure must have `prepare_count == 1`! ──
    let mut m_builder_route = Module::new();
    let cid5 = add_record_cls(&mut m_builder_route, "Lpkg/builder_route;");
    for ename in ["RouteWidget", "myBuilder"] {
        let esym = m_builder_route.sym.intern(ename);
        m_builder_route.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let builder_leaf_cb = add_fn_on_cls(
        &mut m_builder_route,
        cid5,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_builder_route, builder_leaf_cb);
        let b = entry_of(&m_builder_route, builder_leaf_cb);
        let c1 = m_builder_route.consts.push(Const::number(11.0));
        let v1 = emit_val(&mut m_builder_route, b, Op::LoadConst(c1));
        push_inst(&mut m_builder_route, b, Op::Return { value: Some(v1) });
    }
    let builder_fn = add_fn_on_cls(
        &mut m_builder_route,
        cid5,
        "myBuilder",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let this_p = add_param(&mut m_builder_route, builder_fn);
        let b = entry_of(&m_builder_route, builder_fn);
        let cb = emit_val(
            &mut m_builder_route,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: builder_leaf_cb,
                captures: vec![],
                length: 0,
            },
        );
        let hs = m_builder_route.sym.intern("mountPart");
        let callee = emit_val(
            &mut m_builder_route,
            b,
            Op::LoadProp {
                object: this_p,
                name: hs,
            },
        );
        let _ = emit_val(
            &mut m_builder_route,
            b,
            Op::Call {
                callee,
                this: Some(this_p),
                args: vec![cb],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_builder_route, b, Op::Return { value: None });
    }
    let route_cb = add_fn_on_cls(
        &mut m_builder_route,
        cid5,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_builder_route, route_cb);
        let b = entry_of(&m_builder_route, route_cb);
        let rw = emit_val(
            &mut m_builder_route,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let inst_v = emit_val(
            &mut m_builder_route,
            b,
            Op::Call {
                callee: rw,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        push_inst(
            &mut m_builder_route,
            b,
            Op::Return {
                value: Some(inst_v),
            },
        );
    }
    let ctor5 = add_fn_on_cls(
        &mut m_builder_route,
        cid5,
        "RouteWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_builder_route, ctor5);
        let b = entry_of(&m_builder_route, ctor5);
        push_inst(
            &mut m_builder_route,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let mut methods5 = Vec::with_capacity(10);
    let mut arrows5 = Vec::with_capacity(10);
    let mut members5 = Vec::with_capacity(20);
    let label5_sym = m_builder_route.sym.intern("title");
    for k in 0..10 {
        let af = add_fn_on_cls(
            &mut m_builder_route,
            cid5,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let _this = add_param(&mut m_builder_route, af);
            let ab = entry_of(&m_builder_route, af);
            let lex_this = emit_val(
                &mut m_builder_route,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let pv = emit_val(
                &mut m_builder_route,
                ab,
                Op::LoadProp {
                    object: lex_this,
                    name: label5_sym,
                },
            );
            push_inst(&mut m_builder_route, ab, Op::Return { value: Some(pv) });
        }
        arrows5.push(af);

        let mname = format!("actionPart{k}");
        let is_async = k % 2 == 0;
        let mf = add_fn_on_cls(
            &mut m_builder_route,
            cid5,
            &mname,
            if is_async {
                FunctionKind::Async
            } else {
                FunctionKind::Function
            },
            FuncRole::Normal,
        );
        {
            let this_p = add_param(&mut m_builder_route, mf);
            let mb = entry_of(&m_builder_route, mf);
            if is_async {
                let _ = emit_val(&mut m_builder_route, mb, Op::AsyncFunctionEnter);
            }
            let _ = emit_val(
                &mut m_builder_route,
                mb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m_builder_route,
                mb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: this_p,
                    kind: LexEnvKind::Plain,
                },
            );
            let clos = emit_val(
                &mut m_builder_route,
                mb,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: af,
                    captures: vec![],
                    length: 0,
                },
            );
            let res = emit_val(
                &mut m_builder_route,
                mb,
                Op::Call {
                    callee: clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m_builder_route, mb, Op::Return { value: Some(res) });
        }
        methods5.push(mf);
        let msym = m_builder_route.sym.intern(&mname);
        members5.push(m_builder_route.consts.intern(Const::String(msym)));
        members5.push(m_builder_route.consts.intern(Const::method_ref(mf)));
    }
    let f_main5 = add_fn_on_cls(
        &mut m_builder_route,
        cid5,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_builder_route, f_main5);
        let b = entry_of(&m_builder_route, f_main5);
        let bclos = emit_val(
            &mut m_builder_route,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: builder_fn,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_builder_route,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: bclos,
            },
        );
        let bw_sym = m_builder_route.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_builder_route,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let mem_arr = m_builder_route.consts.push_array(members5);
        let cls_v = emit_val(
            &mut m_builder_route,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor5,
                heritage: Some(bw),
                members: mem_arr,
                member_attrs: vec![],
                count: 10,
            })),
        );
        push_inst(
            &mut m_builder_route,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        let reg_sym = m_builder_route.sym.intern("registerRoute");
        let reg_fn = emit_val(
            &mut m_builder_route,
            b,
            Op::TryGetGlobal {
                name: reg_sym,
                default: None,
            },
        );
        let rclos = emit_val(
            &mut m_builder_route,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: route_cb,
                captures: vec![],
                length: 0,
            },
        );
        let _ = emit_val(
            &mut m_builder_route,
            b,
            Op::Call {
                callee: reg_fn,
                this: None,
                args: vec![rclos],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_builder_route, b, Op::Return { value: None });
    }

    let (pruned5, counts5) = crate::emit::prepare_count_tracker::measure(&m_builder_route, || {
        decompile_module_with_limits(&m_builder_route, &ext_opts, default_limits)
    });
    let unpruned5 = crate::emit::decompile_module_unpruned_pass1_with_limits(
        &m_builder_route,
        &ext_opts,
        default_limits,
    );
    assert_eq!(pruned5.text, unpruned5.text);
    assert_eq!(pruned5.stats, unpruned5.stats);
    assert_eq!(pruned5.anchors, unpruned5.anchors);
    assert_eq!(counts5.get(&(f_main5, true)), Some(&2));
    assert_eq!(
        counts5.get(&(builder_fn, false)),
        Some(&1),
        "non-called builder closure in func_main_0 must NOT trigger Full Pass 1: {counts5:?}"
    );
    assert_eq!(counts5.get(&(builder_leaf_cb, false)), Some(&1));
    assert_eq!(
        counts5.get(&(route_cb, false)),
        Some(&1),
        "route callback passed as Call arg must NOT trigger Full Pass 1: {counts5:?}"
    );
    assert_eq!(counts5.get(&(ctor5, false)), Some(&1));
    for (k, (&mf, &af)) in methods5.iter().zip(arrows5.iter()).enumerate() {
        assert_eq!(
            counts5.get(&(mf, false)),
            Some(&1),
            "sibling method {k} (async={}) must be prepared ONLY ONCE: {counts5:?}",
            k % 2 == 0
        );
        assert_eq!(counts5.get(&(af, false)), Some(&1));
    }

    // ── 6. Subtree-scoped Stage 1B fallback: 1 sibling class method has a loop
    //       `NewLexEnv` orphan `v1_2` while 9 other sibling class methods have
    //       normal `let v1_0 = this`: `let v1_2; /* orphan lexenv slot (G1) */`
    //       must be emitted AND the 9 clean sibling methods must STILL have
    //       `prepare_count == Some(&1)`! ──
    let mut m_sub_esc = Module::new();
    let cid6 = add_record_cls(&mut m_sub_esc, "Lpkg/subtree_esc;");
    {
        let esym = m_sub_esc.sym.intern("SubtreeWidget");
        m_sub_esc.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor6 = add_fn_on_cls(
        &mut m_sub_esc,
        cid6,
        "SubtreeWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_sub_esc, ctor6);
        let b = entry_of(&m_sub_esc, ctor6);
        push_inst(
            &mut m_sub_esc,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let mut clean_methods6 = Vec::with_capacity(9);
    let mut clean_arrows6 = Vec::with_capacity(9);
    let mut members6 = Vec::with_capacity(20);
    let prop6_sym = m_sub_esc.sym.intern("item");
    for k in 0..9 {
        let af = add_fn_on_cls(
            &mut m_sub_esc,
            cid6,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let _this = add_param(&mut m_sub_esc, af);
            let ab = entry_of(&m_sub_esc, af);
            let lex_this = emit_val(
                &mut m_sub_esc,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let pv = emit_val(
                &mut m_sub_esc,
                ab,
                Op::LoadProp {
                    object: lex_this,
                    name: prop6_sym,
                },
            );
            let root_tag = emit_val(
                &mut m_sub_esc,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 1,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let sum = emit_val(
                &mut m_sub_esc,
                ab,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: pv,
                    rhs: root_tag,
                },
            );
            push_inst(&mut m_sub_esc, ab, Op::Return { value: Some(sum) });
        }
        clean_arrows6.push(af);

        let mname = format!("cleanStep{k}");
        let mf = add_fn_on_cls(
            &mut m_sub_esc,
            cid6,
            &mname,
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let this_p = add_param(&mut m_sub_esc, mf);
            let mb = entry_of(&m_sub_esc, mf);
            let _ = emit_val(
                &mut m_sub_esc,
                mb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m_sub_esc,
                mb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: this_p,
                    kind: LexEnvKind::Plain,
                },
            );
            let clos = emit_val(
                &mut m_sub_esc,
                mb,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: af,
                    captures: vec![],
                    length: 0,
                },
            );
            let res = emit_val(
                &mut m_sub_esc,
                mb,
                Op::Call {
                    callee: clos,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m_sub_esc, mb, Op::Return { value: Some(res) });
        }
        clean_methods6.push(mf);
        let msym = m_sub_esc.sym.intern(&mname);
        members6.push(m_sub_esc.consts.intern(Const::String(msym)));
        members6.push(m_sub_esc.consts.intern(Const::method_ref(mf)));
    }

    let orphan_inner6 = add_fn_on_cls(
        &mut m_sub_esc,
        cid6,
        "orphan_loop_cb",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_sub_esc, orphan_inner6);
        let ib = entry_of(&m_sub_esc, orphan_inner6);
        let c7 = m_sub_esc.consts.push(Const::number(7.0));
        let v7 = emit_val(&mut m_sub_esc, ib, Op::LoadConst(c7));
        push_inst(
            &mut m_sub_esc,
            ib,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: v7,
                kind: LexEnvKind::Plain,
            },
        );
        let root_tag = emit_val(
            &mut m_sub_esc,
            ib,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 1,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_sub_esc,
            ib,
            Op::Return {
                value: Some(root_tag),
            },
        );
    }
    let dirty_meth6 = add_fn_on_cls(
        &mut m_sub_esc,
        cid6,
        "dirtyLoopStep",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_sub_esc, dirty_meth6);
        let cond_p = add_param(&mut m_sub_esc, dirty_meth6);
        let b_entry = entry_of(&m_sub_esc, dirty_meth6);
        let b_loop = add_block(&mut m_sub_esc, dirty_meth6);
        let b_exit = add_block(&mut m_sub_esc, dirty_meth6);
        push_inst(&mut m_sub_esc, b_entry, Op::Branch { dest: b_loop });
        m_sub_esc.block_mut(b_loop).unwrap().preds.push(Edge {
            from: b_entry,
            kind: EdgeKind::Normal,
        });
        let _ = emit_val(
            &mut m_sub_esc,
            b_loop,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_sub_esc,
            b_loop,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: orphan_inner6,
                captures: vec![],
                length: 0,
            },
        );
        let _ = emit_val(
            &mut m_sub_esc,
            b_loop,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_sub_esc, b_loop, Op::PopLexEnv);
        push_inst(
            &mut m_sub_esc,
            b_loop,
            Op::CondBranch {
                cond: cond_p,
                true_dest: b_loop,
                false_dest: b_exit,
            },
        );
        m_sub_esc.block_mut(b_loop).unwrap().preds.push(Edge {
            from: b_loop,
            kind: EdgeKind::Normal,
        });
        m_sub_esc.block_mut(b_exit).unwrap().preds.push(Edge {
            from: b_loop,
            kind: EdgeKind::Normal,
        });
        push_inst(&mut m_sub_esc, b_exit, Op::Return { value: None });
    }
    let dsym = m_sub_esc.sym.intern("dirtyLoopStep");
    members6.push(m_sub_esc.consts.intern(Const::String(dsym)));
    members6.push(m_sub_esc.consts.intern(Const::method_ref(dirty_meth6)));

    let f_main6 = add_fn_on_cls(
        &mut m_sub_esc,
        cid6,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_sub_esc, f_main6);
        let b = entry_of(&m_sub_esc, f_main6);
        let _ = emit_val(
            &mut m_sub_esc,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let tsym = m_sub_esc.sym.intern("TAG6");
        let tc = m_sub_esc.consts.push(Const::String(tsym));
        let tv = emit_val(&mut m_sub_esc, b, Op::LoadConst(tc));
        push_inst(
            &mut m_sub_esc,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: tv,
                kind: LexEnvKind::Plain,
            },
        );
        let bw_sym = m_sub_esc.sym.intern("BaseWidget");
        let bw = emit_val(
            &mut m_sub_esc,
            b,
            Op::TryGetGlobal {
                name: bw_sym,
                default: None,
            },
        );
        let mem_arr = m_sub_esc.consts.push_array(members6);
        let cls_v = emit_val(
            &mut m_sub_esc,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor6,
                heritage: Some(bw),
                members: mem_arr,
                member_attrs: vec![],
                count: 10,
            })),
        );
        push_inst(
            &mut m_sub_esc,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m_sub_esc, b, Op::Return { value: None });
    }

    let (pruned6, counts6) = crate::emit::prepare_count_tracker::measure(&m_sub_esc, || {
        decompile_module_with_limits(&m_sub_esc, &ext_opts, default_limits)
    });
    let unpruned6 = crate::emit::decompile_module_unpruned_pass1_with_limits(
        &m_sub_esc,
        &ext_opts,
        default_limits,
    );
    assert_eq!(pruned6.text, unpruned6.text);
    assert_eq!(pruned6.stats, unpruned6.stats);
    assert_eq!(pruned6.anchors, unpruned6.anchors);
    assert!(
        pruned6
            .text
            .contains("let v1_2; /* orphan lexenv slot (G1) */")
            && !pruned6
                .text
                .contains("let v0_0; /* orphan lexenv slot (G1) */"),
        "expected subtree escalation to emit v1_2 without spurious v0_0 orphan:\n{}",
        pruned6.text
    );
    assert_eq!(counts6.get(&(dirty_meth6, false)), Some(&2));
    assert_eq!(counts6.get(&(orphan_inner6, false)), Some(&2));
    assert_eq!(counts6.get(&(ctor6, false)), Some(&1));
    for (k, (&mf, &af)) in clean_methods6.iter().zip(clean_arrows6.iter()).enumerate() {
        assert_eq!(
            counts6.get(&(mf, false)),
            Some(&1),
            "clean sibling method {k} must NOT be escalated by dirty sibling method: {counts6:?}"
        );
        assert_eq!(
            counts6.get(&(af, false)),
            Some(&1),
            "clean sibling arrow {k} must NOT be escalated by dirty sibling method: {counts6:?}"
        );
    }
}

#[test]
fn pass1_and_pass2_batch_invariance_across_65_mov_enums_nested_arrows_ctors_and_shared_helpers() {
    use erek_ir::module::{ClassRole, FuncRole};
    use erek_ir::op::{EnvBase, LexEnvKind, ModuleVarKind};

    let tight_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let default_limits = BatchLimits::default();
    let ts_anchor_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let add_record_cls = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        cid
    };
    let add_fn_on_cls =
        |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(b);
            fid
        };
    let add_numeric_enum_closure =
        |m: &mut Module, cid: ClassId, fn_name: &str, members: &[(&str, f64)]| -> FuncId {
            let ef = add_fn_on_cls(m, cid, fn_name, FunctionKind::Function, FuncRole::Normal);
            let _this = add_param(m, ef);
            let p_enum = add_param(m, ef);
            let b = entry_of(m, ef);
            for &(mname, mval) in members {
                let msym = m.sym.intern(mname);
                let c_num = m.consts.push(Const::number(mval));
                let v_num = emit_val(m, b, Op::LoadConst(c_num));
                push_inst(
                    m,
                    b,
                    Op::StoreProp {
                        object: p_enum,
                        name: msym,
                        value: v_num,
                    },
                );
                let c_str = m.consts.push(Const::String(msym));
                let v_str = emit_val(m, b, Op::LoadConst(c_str));
                let c_idx = m.consts.push(Const::number(mval));
                let v_idx = emit_val(m, b, Op::LoadConst(c_idx));
                push_inst(
                    m,
                    b,
                    Op::StorePropIdx {
                        object: p_enum,
                        index: v_idx,
                        value: v_str,
                    },
                );
            }
            push_inst(m, b, Op::Return { value: None });
            ef
        };

    // ── 1. 65-hop `Op::Mov` chain between `DefineFunc(enum_helper)` and `Call` ──
    let mut m_mov65 = Module::new();
    let cid_mov = add_record_cls(&mut m_mov65, "Lpkg/mov65;");
    let empty_obj_mov = m_mov65.consts.push_object(vec![]);
    for ename in ["PriorityKind", "otherSlot"] {
        let esym = m_mov65.sym.intern(ename);
        m_mov65.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let prio_helper = add_numeric_enum_closure(
        &mut m_mov65,
        cid_mov,
        "prio_helper_65",
        &[("Low", 0.0), ("High", 1.0)],
    );
    let init_mov = add_fn_on_cls(
        &mut m_mov65,
        cid_mov,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_mov65, init_mov);
        let b = entry_of(&m_mov65, init_mov);
        let obj = emit_val(
            &mut m_mov65,
            b,
            Op::AllocObject {
                shape: empty_obj_mov,
            },
        );
        push_inst(
            &mut m_mov65,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: obj,
            },
        );
        let mut cur_callee = emit_val(
            &mut m_mov65,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: prio_helper,
                captures: vec![],
                length: 1,
            },
        );
        for _ in 0..65 {
            cur_callee = emit_val(&mut m_mov65, b, Op::Mov { src: cur_callee });
        }
        let arg = emit_val(
            &mut m_mov65,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let _ = emit_val(
            &mut m_mov65,
            b,
            Op::Call {
                callee: cur_callee,
                this: None,
                args: vec![arg],
                kind: CallKind::Direct,
            },
        );
        let c_other = m_mov65.consts.push(Const::number(9.0));
        let v_other = emit_val(&mut m_mov65, b, Op::LoadConst(c_other));
        push_inst(
            &mut m_mov65,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: v_other,
            },
        );
        let rd = emit_val(
            &mut m_mov65,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(&mut m_mov65, b, Op::Return { value: Some(rd) });
    }
    let mov65_tight = decompile_module_with_limits(&m_mov65, &ts_anchor_opts, tight_limits);
    let mov65_def = decompile_module_with_limits(&m_mov65, &ts_anchor_opts, default_limits);
    assert_eq!(mov65_tight.text, mov65_def.text);
    assert_eq!(mov65_tight.stats, mov65_def.stats);
    assert_eq!(mov65_tight.anchors, mov65_def.anchors);
    assert!(
        mov65_def.text.contains("enum PriorityKind {")
            && !mov65_def.text.contains("let PriorityKind;")
            && mov65_def.text.contains("let otherSlot;"),
        "65-Mov enum helper must suppress `let PriorityKind;` while keeping `let otherSlot;`:\n{}",
        mov65_def.text
    );

    // ── 2. Nested re-captured `this` (`read() { const s0 = this; return () => { const s1 = s0; return () => s1.value; }; }`) ──
    let build_nested_this_module = |with_extra_top: bool| -> Module {
        let mut m = Module::new();
        let cid = add_record_cls(&mut m, "Lpkg/nested_this;");
        let esym = m.sym.intern("Boxed");
        m.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
        let ctor = add_fn_on_cls(
            &mut m,
            cid,
            "Boxed",
            FunctionKind::Constructor,
            FuncRole::Normal,
        );
        {
            let this_v = add_param(&mut m, ctor);
            let b = entry_of(&m, ctor);
            push_inst(
                &mut m,
                b,
                Op::Return {
                    value: Some(this_v),
                },
            );
        }
        let inner_arrow = add_fn_on_cls(&mut m, cid, "", FunctionKind::Function, FuncRole::Normal);
        {
            let _this = add_param(&mut m, inner_arrow);
            let b = entry_of(&m, inner_arrow);
            let s1 = emit_val(
                &mut m,
                b,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let val_sym = m.sym.intern("value");
            let prop = emit_val(
                &mut m,
                b,
                Op::LoadProp {
                    object: s1,
                    name: val_sym,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(prop) });
        }
        let outer_arrow = add_fn_on_cls(&mut m, cid, "", FunctionKind::Function, FuncRole::Normal);
        {
            let _this = add_param(&mut m, outer_arrow);
            let b = entry_of(&m, outer_arrow);
            let s0 = emit_val(
                &mut m,
                b,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let _ = emit_val(
                &mut m,
                b,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: s0,
                    kind: LexEnvKind::Plain,
                },
            );
            let inner_c = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: inner_arrow,
                    captures: vec![],
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                b,
                Op::Return {
                    value: Some(inner_c),
                },
            );
        }
        let read_meth = add_fn_on_cls(
            &mut m,
            cid,
            "read",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        {
            let this_p = add_param(&mut m, read_meth);
            let b = entry_of(&m, read_meth);
            let _ = emit_val(
                &mut m,
                b,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m,
                b,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: this_p,
                    kind: LexEnvKind::Plain,
                },
            );
            let outer_c = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: outer_arrow,
                    captures: vec![],
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                b,
                Op::Return {
                    value: Some(outer_c),
                },
            );
        }
        let rsym = m.sym.intern("read");
        let mc0 = m.consts.intern(Const::String(rsym));
        let mc1 = m.consts.intern(Const::method_ref(read_meth));
        let mem_arr = m.consts.push_array(vec![mc0, mc1]);
        let init_f = add_fn_on_cls(
            &mut m,
            cid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
        );
        {
            let _this = add_param(&mut m, init_f);
            let b = entry_of(&m, init_f);
            let cls_v = emit_val(
                &mut m,
                b,
                Op::DefineClass(Box::new(erek_ir::DefineClassData {
                    ctor,
                    heritage: None,
                    members: mem_arr,
                    member_attrs: vec![],
                    count: 1,
                })),
            );
            push_inst(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: 0,
                    value: cls_v,
                },
            );
            push_inst(&mut m, b, Op::Return { value: None });
        }
        if with_extra_top {
            let extra = add_fn_on_cls(
                &mut m,
                cid,
                "extraTopHelper",
                FunctionKind::Function,
                FuncRole::Normal,
            );
            let _this = add_param(&mut m, extra);
            let b = entry_of(&m, extra);
            let c1 = m.consts.push(Const::number(1.0));
            let v1 = emit_val(&mut m, b, Op::LoadConst(c1));
            push_inst(&mut m, b, Op::Return { value: Some(v1) });
        }
        m
    };

    let m_nested_all_init = build_nested_this_module(false);
    let m_nested_mixed = build_nested_this_module(true);
    let nested_all_def =
        decompile_module_with_limits(&m_nested_all_init, &ts_anchor_opts, default_limits);
    let nested_all_tight =
        decompile_module_with_limits(&m_nested_all_init, &ts_anchor_opts, tight_limits);
    let nested_mix_def =
        decompile_module_with_limits(&m_nested_mixed, &ts_anchor_opts, default_limits);
    let nested_mix_tight =
        decompile_module_with_limits(&m_nested_mixed, &ts_anchor_opts, tight_limits);
    assert_eq!(nested_all_def.text, nested_all_tight.text);
    assert_eq!(nested_mix_def.text, nested_mix_tight.text);
    assert!(
        nested_all_def.text.contains("this.value")
            && !nested_all_def.text.contains("v0_0")
            && !nested_all_def.text.contains("v1_0")
            && nested_all_def.text.matches("=>").count() >= 2,
        "all-init batch must fully fold nested re-captured `this` arrows:\n{}",
        nested_all_def.text
    );
    let all_init_prefix = nested_all_def
        .text
        .strip_suffix("export { Boxed };\n")
        .expect("expected trailing export footer");
    assert!(
        nested_mix_def.text.starts_with(all_init_prefix),
        "all-init and mixed batches must emit identical nested-arrow class body:\n--- all-init ---\n{}\n--- mixed ---\n{}",
        nested_all_def.text,
        nested_mix_def.text
    );

    // ── 3. Cross-initializer constructed module binding `F` vs unrelated local `new tmp()` ──
    let mut m_ctor = Module::new();
    let c_rec_a = add_record_cls(&mut m_ctor, "Lpkg/ctor_a;");
    let c_rec_b = add_record_cls(&mut m_ctor, "Lpkg/ctor_b;");
    for ename in ["F", "resA", "resB"] {
        let esym = m_ctor.sym.intern(ename);
        m_ctor.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let fn_f_body = add_fn_on_cls(
        &mut m_ctor,
        c_rec_a,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_ctor, fn_f_body);
        let b = entry_of(&m_ctor, fn_f_body);
        let captured = emit_val(
            &mut m_ctor,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let ready_sym = m_ctor.sym.intern("ready");
        let prop = emit_val(
            &mut m_ctor,
            b,
            Op::LoadProp {
                object: captured,
                name: ready_sym,
            },
        );
        push_inst(&mut m_ctor, b, Op::Return { value: Some(prop) });
    }
    let fn_local_tmp = add_fn_on_cls(
        &mut m_ctor,
        c_rec_a,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_ctor, fn_local_tmp);
        let b = entry_of(&m_ctor, fn_local_tmp);
        let captured = emit_val(
            &mut m_ctor,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let lv_sym = m_ctor.sym.intern("localVal");
        let prop = emit_val(
            &mut m_ctor,
            b,
            Op::LoadProp {
                object: captured,
                name: lv_sym,
            },
        );
        push_inst(&mut m_ctor, b, Op::Return { value: Some(prop) });
    }
    let ctor_init_a = add_fn_on_cls(
        &mut m_ctor,
        c_rec_a,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let this_p = add_param(&mut m_ctor, ctor_init_a);
        let b = entry_of(&m_ctor, ctor_init_a);
        let s_self = m_ctor.sym.intern("selfRef");
        let s_tmp = m_ctor.sym.intern("tmp");
        let c_self = m_ctor.consts.intern(Const::String(s_self));
        let c_tmp = m_ctor.consts.intern(Const::String(s_tmp));
        let scope_a = m_ctor.consts.push_array(vec![c_self, c_tmp]);
        let _ = emit_val(
            &mut m_ctor,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: scope_a,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let f_clos = emit_val(
            &mut m_ctor,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_f_body,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: f_clos,
            },
        );
        let tmp_clos = emit_val(
            &mut m_ctor,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_local_tmp,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: tmp_clos,
                kind: LexEnvKind::Plain,
            },
        );
        let rd_tmp = emit_val(
            &mut m_ctor,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let call_tmp = emit_val(
            &mut m_ctor,
            b,
            Op::Call {
                callee: rd_tmp,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: call_tmp,
            },
        );
        push_inst(&mut m_ctor, b, Op::Return { value: None });
    }
    let ctor_init_b = add_fn_on_cls(
        &mut m_ctor,
        c_rec_b,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_ctor, ctor_init_b);
        let b = entry_of(&m_ctor, ctor_init_b);
        let s_tmp = m_ctor.sym.intern("tmp");
        let c_tmp = m_ctor.consts.intern(Const::String(s_tmp));
        let scope_b = m_ctor.consts.push_array(vec![c_tmp]);
        let _ = emit_val(
            &mut m_ctor,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_b,
            },
        );
        let ext_sym = m_ctor.sym.intern("ExtCtor");
        let ext_v = emit_val(
            &mut m_ctor,
            b,
            Op::TryGetGlobal {
                name: ext_sym,
                default: None,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: ext_v,
                kind: LexEnvKind::Plain,
            },
        );
        let rd_f = emit_val(
            &mut m_ctor,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let new_f = emit_val(
            &mut m_ctor,
            b,
            Op::Call {
                callee: rd_f,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let rd_tmp_b = emit_val(
            &mut m_ctor,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let new_tmp_b = emit_val(
            &mut m_ctor,
            b,
            Op::Call {
                callee: rd_tmp_b,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let sum = emit_val(
            &mut m_ctor,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: new_f,
                rhs: new_tmp_b,
            },
        );
        push_inst(
            &mut m_ctor,
            b,
            Op::StoreModuleVar {
                index: 2,
                value: sum,
            },
        );
        push_inst(&mut m_ctor, b, Op::Return { value: None });
    }
    let ctor_def = decompile_module_with_limits(&m_ctor, &ts_anchor_opts, default_limits);
    let ctor_tight = decompile_module_with_limits(&m_ctor, &ts_anchor_opts, tight_limits);
    assert_eq!(ctor_def.text, ctor_tight.text);
    assert_eq!(ctor_def.stats, ctor_tight.stats);
    assert_eq!(ctor_def.anchors, ctor_tight.anchors);
    assert!(
        ctor_def.text.contains("_ = function ()")
            && ctor_def.text.contains("return selfRef.ready;")
            && ctor_def.text.contains("tmp = () =>")
            && ctor_def.text.contains("this.localVal")
            && ctor_def.text.contains("new _()")
            && ctor_def.text.contains("export { _ as F };"),
        "cross-init constructed anonymous module closure (`F`) must stay `function ()` while Init A's unrelated local `tmp` recovers to an arrow (`this.localVal`):\n{}",
        ctor_def.text
    );

    // ── 4. Two `func_main_0` initializers sharing inline helper `h` with dead `LoadNewTarget` + internal TS `enum InnerMode` ──
    let mut m_shared_h = Module::new();
    let sh_rec_a = add_record_cls(&mut m_shared_h, "Lpkg/sh_a;");
    let sh_rec_b = add_record_cls(&mut m_shared_h, "Lpkg/sh_b;");
    let empty_sh_obj = m_shared_h.consts.push_object(vec![]);
    for ename in ["outShA", "outShB"] {
        let esym = m_shared_h.sym.intern(ename);
        m_shared_h.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let inner_enum_fn = add_numeric_enum_closure(
        &mut m_shared_h,
        sh_rec_a,
        "inner_mode_iife",
        &[("Fast", 0.0), ("Safe", 1.0)],
    );
    let shared_h = add_fn_on_cls(
        &mut m_shared_h,
        sh_rec_a,
        "sharedHelperWithEnum",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_shared_h, shared_h);
        let b = entry_of(&m_shared_h, shared_h);
        // Dead `new.target` lexical store + local `InnerMode` enum slot:
        let s_nt = m_shared_h.sym.intern("deadNt");
        let s_im = m_shared_h.sym.intern("InnerMode");
        let c_nt = m_shared_h.consts.intern(Const::String(s_nt));
        let c_im = m_shared_h.consts.intern(Const::String(s_im));
        let scope_h = m_shared_h.consts.push_array(vec![c_nt, c_im]);
        let _ = emit_val(
            &mut m_shared_h,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: scope_h,
            },
        );
        let nt_v = emit_val(&mut m_shared_h, b, Op::LoadNewTarget);
        push_inst(
            &mut m_shared_h,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: nt_v,
                kind: LexEnvKind::Plain,
            },
        );
        let obj_im = emit_val(
            &mut m_shared_h,
            b,
            Op::AllocObject {
                shape: empty_sh_obj,
            },
        );
        push_inst(
            &mut m_shared_h,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: obj_im,
                kind: LexEnvKind::Plain,
            },
        );
        let clos_im = emit_val(
            &mut m_shared_h,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: inner_enum_fn,
                captures: vec![],
                length: 1,
            },
        );
        let arg_im = emit_val(
            &mut m_shared_h,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m_shared_h,
            b,
            Op::Call {
                callee: clos_im,
                this: None,
                args: vec![arg_im],
                kind: CallKind::Direct,
            },
        );
        let ret_im = emit_val(
            &mut m_shared_h,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_shared_h,
            b,
            Op::Return {
                value: Some(ret_im),
            },
        );
    }
    for (idx, (rcid, slot_idx)) in [(sh_rec_a, 0u32), (sh_rec_b, 1u32)].into_iter().enumerate() {
        if idx == 1 {
            for k in 0..3 {
                let sp = add_fn_on_cls(
                    &mut m_shared_h,
                    sh_rec_a,
                    &format!("mid_spacer_{k}"),
                    FunctionKind::Function,
                    FuncRole::Normal,
                );
                let _this = add_param(&mut m_shared_h, sp);
                let sb = entry_of(&m_shared_h, sp);
                let c = m_shared_h.consts.push(Const::number(k as f64));
                let v = emit_val(&mut m_shared_h, sb, Op::LoadConst(c));
                push_inst(&mut m_shared_h, sb, Op::Return { value: Some(v) });
            }
        }
        let finit = add_fn_on_cls(
            &mut m_shared_h,
            rcid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
        );
        let _this = add_param(&mut m_shared_h, finit);
        let b = entry_of(&m_shared_h, finit);
        let h_clos = emit_val(
            &mut m_shared_h,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: shared_h,
                captures: vec![],
                length: 0,
            },
        );
        let h_res = emit_val(
            &mut m_shared_h,
            b,
            Op::Call {
                callee: h_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_shared_h,
            b,
            Op::StoreModuleVar {
                index: slot_idx,
                value: h_res,
            },
        );
        push_inst(&mut m_shared_h, b, Op::Return { value: None });
    }
    let sh_def = decompile_module_with_limits(&m_shared_h, &ts_anchor_opts, default_limits);
    let sh_tight = decompile_module_with_limits(&m_shared_h, &ts_anchor_opts, tight_limits);
    assert_eq!(sh_def.text, sh_tight.text);
    assert_eq!(sh_def.stats, sh_tight.stats);
    assert_eq!(sh_def.anchors, sh_tight.anchors);
    assert_eq!(
        sh_tight.text.matches("enum InnerMode {").count(),
        2,
        "both initializers sharing `h` must emit valid `enum InnerMode` inside `h` under tight BatchLimits:\n{}",
        sh_tight.text
    );
    assert!(
        !sh_tight.text.contains("new.target")
            && !sh_tight.text.contains("deadNt")
            && !sh_tight
                .stats
                .fallback_comments
                .contains_key("InlinePoolMiss"),
        "dead `new.target` slot must be pruned and zero `InlinePoolMiss` fallbacks emitted:\n{}",
        sh_tight.text
    );

    // ── 5. Defensive counted `InlinePoolMiss` fallback when `inline_pool` lacks an inline closure ──
    let mut m_miss = mk_module();
    let _f_root = add_fn(&mut m_miss, "root_fn");
    let f_missing = add_fn(&mut m_miss, "missing_child");
    {
        let _this = add_param(&mut m_miss, f_missing);
        let p0 = add_param(&mut m_miss, f_missing);
        let b = entry_of(&m_miss, f_missing);
        push_inst(&mut m_miss, b, Op::Return { value: Some(p0) });
    }
    let miss_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let mut em = Emitter::new_internal(&m_miss, None, &miss_opts, m_miss.dialect);
    // Registering `f_missing` in `ts_enums` makes `scan_expr_inline_funcs` omit it
    // from `inline_pool`, exercising `step_enter_inline_func`'s defensive miss path.
    em.ts_enums.insert(
        f_missing,
        crate::ts_enum::TsEnumDecl {
            name: "GhostEnum".to_string(),
            members: Vec::new(),
            storage: crate::ts_enum::TsEnumStorage::LocalDecl,
        },
    );
    let mut miss_buf = String::new();
    em.expr(
        &Expr::Closure {
            body: f_missing,
            name: String::new(),
            kind: FunctionKind::Function,
            captures: Vec::new(),
        },
        0,
        &mut miss_buf,
    );
    assert_eq!(
        miss_buf,
        format!(
            "function (p1) {{\n  /* fallback InlinePoolMiss: missing prepared inline function fn#{} */\n}}",
            f_missing.index()
        )
    );
    assert_eq!(em.stats.fallback_comments.get("InlinePoolMiss"), Some(&1));
    assert!(!em.emitting_funcs.contains(&f_missing));
}

#[test]
fn cross_init_ctor_alias_dyn_proto_multi_parent_shared_arrow_and_deep_this_chains() {
    use erek_ir::module::{ClassRole, FuncRole};
    use erek_ir::op::{EnvBase, LexEnvKind, ModuleVarKind};

    let tight_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let default_limits = BatchLimits::default();
    let ts_anchor_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let add_record_cls = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        cid
    };
    let add_fn_on_cls =
        |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(b);
            fid
        };

    // ── 1. Cross-init alias chain (`F = anon; G = F; new G()`), dynamic
    //       `P["prototype"].x = 1`, and multi-parent shared helper `h() { return new Foo(); }` ──
    let mut m_alias = Module::new();
    let rec_a = add_record_cls(&mut m_alias, "Lpkg/alias_a;");
    let rec_b = add_record_cls(&mut m_alias, "Lpkg/alias_b;");
    for ename in ["slotF", "slotG", "slotP", "outAliasA", "outAliasB"] {
        let esym = m_alias.sym.intern(ename);
        m_alias.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }

    let make_self_reader_closure = |m: &mut Module, cid: ClassId, prop_name: &str| -> FuncId {
        let cf = add_fn_on_cls(m, cid, "", FunctionKind::Function, FuncRole::Normal);
        let _this = add_param(m, cf);
        let b = entry_of(m, cf);
        let cap = emit_val(
            m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let psym = m.sym.intern(prop_name);
        let prop = emit_val(
            m,
            b,
            Op::LoadProp {
                object: cap,
                name: psym,
            },
        );
        push_inst(m, b, Op::Return { value: Some(prop) });
        cf
    };

    let fn_f_body = make_self_reader_closure(&mut m_alias, rec_a, "ready");
    let fn_p_body = make_self_reader_closure(&mut m_alias, rec_a, "protoTag");
    let fn_dyn_local = make_self_reader_closure(&mut m_alias, rec_a, "dynLocalTag");
    let fn_foo_body = make_self_reader_closure(&mut m_alias, rec_a, "fooTag");

    // Multi-parent shared helper `shared_ctor_h` defined in BOTH Init A and Init B:
    // reads captured lexical slot 1 (`Foo`) and runs `return new Foo();`.
    let shared_ctor_h = add_fn_on_cls(
        &mut m_alias,
        rec_a,
        "sharedCtorHelper",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_alias, shared_ctor_h);
        let b = entry_of(&m_alias, shared_ctor_h);
        let foo_v = emit_val(
            &mut m_alias,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let inst_v = emit_val(
            &mut m_alias,
            b,
            Op::Call {
                callee: foo_v,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::Return {
                value: Some(inst_v),
            },
        );
    }

    let alias_init_a = add_fn_on_cls(
        &mut m_alias,
        rec_a,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let this_p = add_param(&mut m_alias, alias_init_a);
        let b = entry_of(&m_alias, alias_init_a);
        let s_self = m_alias.sym.intern("selfRef");
        let s_foo = m_alias.sym.intern("Foo");
        let s_dyn = m_alias.sym.intern("DynCtor");
        let c0 = m_alias.consts.intern(Const::String(s_self));
        let c1 = m_alias.consts.intern(Const::String(s_foo));
        let c2 = m_alias.consts.intern(Const::String(s_dyn));
        let scope_arr = m_alias.consts.push_array(vec![c0, c1, c2]);
        let _ = emit_val(
            &mut m_alias,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 3,
                scope_names: scope_arr,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        // `slotF = function () { return selfRef.ready; }`
        let f_clos = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_f_body,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: f_clos,
            },
        );
        // `slotP = function () { return selfRef.protoTag; }` (mutated in Init B via `slotP["prototype"]`)
        let p_clos = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_p_body,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::StoreModuleVar {
                index: 2,
                value: p_clos,
            },
        );
        // Local `DynCtor["prototype"] = {}` via `Op::StorePropDyn`:
        let dyn_clos = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_dyn_local,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: dyn_clos,
                kind: LexEnvKind::Plain,
            },
        );
        let rd_dyn = emit_val(
            &mut m_alias,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let proto_sym = m_alias.sym.intern("prototype");
        let proto_cid = m_alias.consts.push(Const::String(proto_sym));
        let proto_key_v = emit_val(&mut m_alias, b, Op::LoadConst(proto_cid));
        let empty_shape = m_alias.consts.push_object(vec![]);
        let empty_obj_v = emit_val(&mut m_alias, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_alias,
            b,
            Op::StorePropDyn {
                object: rd_dyn,
                key: proto_key_v,
                value: empty_obj_v,
            },
        );
        // Local `Foo = function () { return selfRef.fooTag; }` constructed inside `shared_ctor_h`:
        let foo_clos = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: fn_foo_body,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: foo_clos,
                kind: LexEnvKind::Plain,
            },
        );
        let h_clos_a = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: shared_ctor_h,
                captures: vec![],
                length: 0,
            },
        );
        let h_call_a = emit_val(
            &mut m_alias,
            b,
            Op::Call {
                callee: h_clos_a,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::StoreModuleVar {
                index: 3,
                value: h_call_a,
            },
        );
        push_inst(&mut m_alias, b, Op::Return { value: None });
    }

    for k in 0..2 {
        let sp = add_fn_on_cls(
            &mut m_alias,
            rec_a,
            &format!("alias_spacer_{k}"),
            FunctionKind::Function,
            FuncRole::Normal,
        );
        let _this = add_param(&mut m_alias, sp);
        let sb = entry_of(&m_alias, sp);
        let c = m_alias.consts.push(Const::number(k as f64));
        let v = emit_val(&mut m_alias, sb, Op::LoadConst(c));
        push_inst(&mut m_alias, sb, Op::Return { value: Some(v) });
    }

    let alias_init_b = add_fn_on_cls(
        &mut m_alias,
        rec_b,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_alias, alias_init_b);
        let b = entry_of(&m_alias, alias_init_b);
        let s_dummy = m_alias.sym.intern("dummySlot0");
        let s_foo_b = m_alias.sym.intern("Foo");
        let cd0 = m_alias.consts.intern(Const::String(s_dummy));
        let cd1 = m_alias.consts.intern(Const::String(s_foo_b));
        let scope_b = m_alias.consts.push_array(vec![cd0, cd1]);
        let _ = emit_val(
            &mut m_alias,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: scope_b,
            },
        );
        let ext_foo_sym = m_alias.sym.intern("ExternalFoo");
        let ext_foo = emit_val(
            &mut m_alias,
            b,
            Op::TryGetGlobal {
                name: ext_foo_sym,
                default: None,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: ext_foo,
                kind: LexEnvKind::Plain,
            },
        );
        // `slotG = slotF; const instG = new slotG();`
        let rd_f = emit_val(
            &mut m_alias,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: rd_f,
            },
        );
        let rd_g = emit_val(
            &mut m_alias,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::Local,
            },
        );
        let inst_g = emit_val(
            &mut m_alias,
            b,
            Op::Call {
                callee: rd_g,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        // Computed `slotP["prototype"].x = 1` via `Op::LoadPropDyn`:
        let rd_p = emit_val(
            &mut m_alias,
            b,
            Op::LoadModuleVar {
                index: 2,
                kind: ModuleVarKind::Local,
            },
        );
        let proto_sym = m_alias.sym.intern("prototype");
        let proto_cid = m_alias.consts.push(Const::String(proto_sym));
        let proto_key = emit_val(&mut m_alias, b, Op::LoadConst(proto_cid));
        let proto_obj = emit_val(
            &mut m_alias,
            b,
            Op::LoadPropDyn {
                object: rd_p,
                key: proto_key,
            },
        );
        let x_sym = m_alias.sym.intern("x");
        let c1 = m_alias.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m_alias, b, Op::LoadConst(c1));
        push_inst(
            &mut m_alias,
            b,
            Op::StoreProp {
                object: proto_obj,
                name: x_sym,
                value: v1,
            },
        );
        // Second parent reference to `shared_ctor_h`:
        let h_clos_b = emit_val(
            &mut m_alias,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: shared_ctor_h,
                captures: vec![],
                length: 0,
            },
        );
        let h_call_b = emit_val(
            &mut m_alias,
            b,
            Op::Call {
                callee: h_clos_b,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        let sum = emit_val(
            &mut m_alias,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: inst_g,
                rhs: h_call_b,
            },
        );
        push_inst(
            &mut m_alias,
            b,
            Op::StoreModuleVar {
                index: 4,
                value: sum,
            },
        );
        push_inst(&mut m_alias, b, Op::Return { value: None });
    }

    let alias_def = decompile_module_with_limits(&m_alias, &ts_anchor_opts, default_limits);
    let alias_tight = decompile_module_with_limits(&m_alias, &ts_anchor_opts, tight_limits);
    assert_eq!(alias_def.text, alias_tight.text);
    assert_eq!(alias_def.stats, alias_tight.stats);
    assert_eq!(alias_def.anchors, alias_tight.anchors);
    assert!(
        !alias_def.text.contains("=>"),
        "none of the constructed/prototype-mutated closures (`F`, `P`, `DynCtor`, `Foo`) may become an arrow:\n{}",
        alias_def.text
    );
    assert!(
        alias_def.text.contains("return selfRef.ready;")
            && alias_def.text.contains("return selfRef.protoTag;")
            && alias_def.text.contains("return selfRef.dynLocalTag;")
            && alias_def.text.contains("return selfRef.fooTag;"),
        "all 4 constructor closures must retain `function` bodies:\n{}",
        alias_def.text
    );

    // ── 2. Shared `FunctionKind::Arrow` body captured by Init A (`self = this`)
    //       and Init B (`self = otherReceiver`) must NEVER rewrite `self.x` to `this.x`! ──
    let mut m_sh_arrow = Module::new();
    let ar_rec_a = add_record_cls(&mut m_sh_arrow, "Lpkg/sh_arrow_a;");
    let ar_rec_b = add_record_cls(&mut m_sh_arrow, "Lpkg/sh_arrow_b;");
    for ename in ["arrowResA", "arrowResB"] {
        let esym = m_sh_arrow.sym.intern(ename);
        m_sh_arrow.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let shared_arrow_body = add_fn_on_cls(
        &mut m_sh_arrow,
        ar_rec_a,
        "",
        FunctionKind::Arrow,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_sh_arrow, shared_arrow_body);
        let b = entry_of(&m_sh_arrow, shared_arrow_body);
        let cap_self = emit_val(
            &mut m_sh_arrow,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let x_sym = m_sh_arrow.sym.intern("x");
        let prop = emit_val(
            &mut m_sh_arrow,
            b,
            Op::LoadProp {
                object: cap_self,
                name: x_sym,
            },
        );
        push_inst(&mut m_sh_arrow, b, Op::Return { value: Some(prop) });
    }
    for (rcid, slot_idx, use_this) in [(ar_rec_a, 0u32, true), (ar_rec_b, 1u32, false)] {
        let finit = add_fn_on_cls(
            &mut m_sh_arrow,
            rcid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
        );
        let this_p = add_param(&mut m_sh_arrow, finit);
        let b = entry_of(&m_sh_arrow, finit);
        let s_self = m_sh_arrow.sym.intern("self");
        let c_self = m_sh_arrow.consts.intern(Const::String(s_self));
        let scope_arr = m_sh_arrow.consts.push_array(vec![c_self]);
        let _ = emit_val(
            &mut m_sh_arrow,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_arr,
            },
        );
        let rhs = if use_this {
            this_p
        } else {
            let osym = m_sh_arrow.sym.intern("otherReceiver");
            emit_val(
                &mut m_sh_arrow,
                b,
                Op::TryGetGlobal {
                    name: osym,
                    default: None,
                },
            )
        };
        push_inst(
            &mut m_sh_arrow,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: rhs,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_sh_arrow,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: shared_arrow_body,
                captures: vec![],
                length: 0,
            },
        );
        let call_v = emit_val(
            &mut m_sh_arrow,
            b,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m_sh_arrow,
            b,
            Op::StoreModuleVar {
                index: slot_idx,
                value: call_v,
            },
        );
        push_inst(&mut m_sh_arrow, b, Op::Return { value: None });
    }
    let sh_ar_def = decompile_module_with_limits(&m_sh_arrow, &ts_anchor_opts, default_limits);
    let sh_ar_tight = decompile_module_with_limits(&m_sh_arrow, &ts_anchor_opts, tight_limits);
    assert_eq!(sh_ar_def.text, sh_ar_tight.text);
    assert_eq!(sh_ar_def.stats, sh_ar_tight.stats);
    assert_eq!(sh_ar_def.anchors, sh_ar_tight.anchors);
    assert_eq!(
        sh_ar_def.text.matches("return self.x;").count(),
        2,
        "shared Arrow body must preserve `self.x` in both Init A and Init B:\n{}",
        sh_ar_def.text
    );
    assert!(
        !sh_ar_def.text.contains("this.x"),
        "shared Arrow body must NEVER rewrite `self.x` to `this.x`:\n{}",
        sh_ar_def.text
    );

    // ── 3. 24-level nested `this` recapture chain (exceeding old 16-round cap) ──
    let mut m_deep24 = Module::new();
    let cid24 = add_record_cls(&mut m_deep24, "Lpkg/deep24;");
    {
        let esym = m_deep24.sym.intern("DeepHolder");
        m_deep24.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor24 = add_fn_on_cls(
        &mut m_deep24,
        cid24,
        "DeepHolder",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_deep24, ctor24);
        let b = entry_of(&m_deep24, ctor24);
        push_inst(
            &mut m_deep24,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let leaf24 = add_fn_on_cls(
        &mut m_deep24,
        cid24,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_deep24, leaf24);
        let b = entry_of(&m_deep24, leaf24);
        let cap = emit_val(
            &mut m_deep24,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let psym = m_deep24.sym.intern("leafPayload");
        let prop = emit_val(
            &mut m_deep24,
            b,
            Op::LoadProp {
                object: cap,
                name: psym,
            },
        );
        push_inst(&mut m_deep24, b, Op::Return { value: Some(prop) });
    }
    let mut next_child = leaf24;
    for _ in 1..24 {
        let mid_f = add_fn_on_cls(
            &mut m_deep24,
            cid24,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        let _this = add_param(&mut m_deep24, mid_f);
        let b = entry_of(&m_deep24, mid_f);
        let prev = emit_val(
            &mut m_deep24,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m_deep24,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_deep24,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: prev,
                kind: LexEnvKind::Plain,
            },
        );
        let child_clos = emit_val(
            &mut m_deep24,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: next_child,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_deep24,
            b,
            Op::Return {
                value: Some(child_clos),
            },
        );
        next_child = mid_f;
    }
    let meth24 = add_fn_on_cls(
        &mut m_deep24,
        cid24,
        "deepRead",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let this_p = add_param(&mut m_deep24, meth24);
        let b = entry_of(&m_deep24, meth24);
        let _ = emit_val(
            &mut m_deep24,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_deep24,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let top_clos = emit_val(
            &mut m_deep24,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: next_child,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_deep24,
            b,
            Op::Return {
                value: Some(top_clos),
            },
        );
    }
    let m24_sym = m_deep24.sym.intern("deepRead");
    let mc0 = m_deep24.consts.intern(Const::String(m24_sym));
    let mc1 = m_deep24.consts.intern(Const::method_ref(meth24));
    let mem24 = m_deep24.consts.push_array(vec![mc0, mc1]);
    let init24 = add_fn_on_cls(
        &mut m_deep24,
        cid24,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_deep24, init24);
        let b = entry_of(&m_deep24, init24);
        let cls_v = emit_val(
            &mut m_deep24,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor24,
                heritage: None,
                members: mem24,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m_deep24,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m_deep24, b, Op::Return { value: None });
    }
    // Add a second top-level function so `tight_limits` exercises `single_oversized` in `--split-modules` too!
    let extra24 = add_fn_on_cls(
        &mut m_deep24,
        cid24,
        "afterDeepRead",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_deep24, extra24);
        let b = entry_of(&m_deep24, extra24);
        let c = m_deep24.consts.push(Const::number(24.0));
        let v = emit_val(&mut m_deep24, b, Op::LoadConst(c));
        push_inst(&mut m_deep24, b, Op::Return { value: Some(v) });
    }

    let deep24_def = decompile_module_with_limits(&m_deep24, &ts_anchor_opts, default_limits);
    let deep24_tight = decompile_module_with_limits(&m_deep24, &ts_anchor_opts, tight_limits);
    assert_eq!(deep24_def.text, deep24_tight.text);
    assert_eq!(deep24_def.stats, deep24_tight.stats);
    assert_eq!(deep24_def.anchors, deep24_tight.anchors);
    assert_eq!(
        deep24_def.text.matches("=>").count(),
        24,
        "all 24 nested `this` recapture levels must fold to arrows:\n{}",
        deep24_def.text
    );
    assert!(
        deep24_def.text.contains("return this.leafPayload;")
            && !deep24_def.text.contains("v0_0")
            && !deep24_def.text.contains("v1_0"),
        "24-level nested `this` recapture must eliminate all intermediate lexical aliases:\n{}",
        deep24_def.text
    );

    let mut split24_def = Vec::new();
    let mut split24_tight = Vec::new();
    crate::split::decompile_module_split_each_with_limits(
        &m_deep24,
        &ts_anchor_opts,
        default_limits,
        |f| {
            split24_def.push(f);
            Ok::<(), std::convert::Infallible>(())
        },
    )
    .unwrap();
    crate::split::decompile_module_split_each_with_limits(
        &m_deep24,
        &ts_anchor_opts,
        tight_limits,
        |f| {
            split24_tight.push(f);
            Ok::<(), std::convert::Infallible>(())
        },
    )
    .unwrap();
    assert_eq!(split24_def, split24_tight);

    // ── 4. 300-deep capture-free inline closure chain on a 256 KiB stack ──
    let mut m_chain300 = Module::new();
    let cid300 = add_record_cls(&mut m_chain300, "Lpkg/chain300;");
    let leaf300 = add_fn_on_cls(
        &mut m_chain300,
        cid300,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_chain300, leaf300);
        let b = entry_of(&m_chain300, leaf300);
        let c = m_chain300.consts.push(Const::number(300.0));
        let v = emit_val(&mut m_chain300, b, Op::LoadConst(c));
        push_inst(&mut m_chain300, b, Op::Return { value: Some(v) });
    }
    let mut cur300 = leaf300;
    for _ in 0..300 {
        let wrap_f = add_fn_on_cls(
            &mut m_chain300,
            cid300,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        let _this = add_param(&mut m_chain300, wrap_f);
        let b = entry_of(&m_chain300, wrap_f);
        let clos = emit_val(
            &mut m_chain300,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: cur300,
                captures: vec![],
                length: 0,
            },
        );
        let res = emit_val(
            &mut m_chain300,
            b,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_chain300, b, Op::Return { value: Some(res) });
        cur300 = wrap_f;
    }
    let root300 = add_fn_on_cls(
        &mut m_chain300,
        cid300,
        "runChain300",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_chain300, root300);
        let b = entry_of(&m_chain300, root300);
        let clos = emit_val(
            &mut m_chain300,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: cur300,
                captures: vec![],
                length: 0,
            },
        );
        let res = emit_val(
            &mut m_chain300,
            b,
            Op::Call {
                callee: clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m_chain300, b, Op::Return { value: Some(res) });
    }

    let handle = std::thread::Builder::new()
        .name("chain300-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let out_def =
                decompile_module_with_limits(&m_chain300, &ts_anchor_opts, default_limits);
            let out_tight =
                decompile_module_with_limits(&m_chain300, &ts_anchor_opts, tight_limits);
            assert_eq!(out_def.text, out_tight.text);
            assert!(out_def.text.contains("return 300.0;"));
        })
        .expect("spawn 256k thread");
    handle
        .join()
        .expect("300-deep capture-free chain on 256k stack");
}

#[test]
fn const_val_proto_indirect_reexports_and_128_deep_this_recapture_on_256k_stack() {
    use erek_ir::function::Value;
    use erek_ir::id::ModuleRecordId;
    use erek_ir::module::{
        ClassRole, EsModule, FuncRole, ImportDecl, ModuleRecord, ModuleRecordKind, ModuleRequest,
    };
    use erek_ir::op::{EnvBase, LexEnvKind, ModuleVarKind};

    let tight_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let default_limits = BatchLimits::default();
    let ts_anchor_opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let add_record_cls = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        cid
    };
    let attach_esm = |m: &mut Module, cid: ClassId, name: &str, entry: FuncId, esm: EsModule| {
        let nsym = m.sym.intern(name);
        let mrid = ModuleRecordId::new(m.module_records.len() as u32);
        m.module_records.push(ModuleRecord {
            name: nsym,
            owner_class: Some(cid),
            entry_func: Some(entry),
            kind: ModuleRecordKind::Esm(esm),
        });
        m.classes[cid.index()].module_record = Some(mrid);
    };
    let add_fn_on_cls =
        |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(b);
            fid
        };
    let push_direct_const_val = |m: &mut Module, cid: erek_ir::ConstId| -> ValueId {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Const(cid),
            ty: erek_ir::Ty::Any,
        });
        vid
    };

    // ── 1. Direct `ValueDef::Const` `"prototype"` keys (`LoadPropDyn` & `StorePropDyn`)
    //       + 3-record `A (export F, NsCtor) -> B (export { F as G, NsCtor as RenamedNs })
    //         -> C (import { G }, import * as nsB; new G(), new nsB.RenamedNs())` ──
    let mut m_esm = Module::new();
    let rec_a = add_record_cls(&mut m_esm, "Lpkg/rec_a;");
    let rec_b = add_record_cls(&mut m_esm, "Lpkg/rec_b;");
    let rec_c = add_record_cls(&mut m_esm, "Lpkg/rec_c;");

    let make_capturing_closure = |m: &mut Module, cid: ClassId, prop: &str| -> FuncId {
        let cf = add_fn_on_cls(m, cid, "", FunctionKind::Function, FuncRole::Normal);
        let _this = add_param(m, cf);
        let b = entry_of(m, cf);
        let cap = emit_val(
            m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let psym = m.sym.intern(prop);
        let pv = emit_val(
            m,
            b,
            Op::LoadProp {
                object: cap,
                name: psym,
            },
        );
        push_inst(m, b, Op::Return { value: Some(pv) });
        cf
    };

    let fn_f = make_capturing_closure(&mut m_esm, rec_a, "fromF");
    let fn_ns_ctor = make_capturing_closure(&mut m_esm, rec_a, "fromNs");
    let fn_const_load = make_capturing_closure(&mut m_esm, rec_a, "fromConstLoad");
    let fn_const_store = make_capturing_closure(&mut m_esm, rec_a, "fromConstStore");

    let init_a = add_fn_on_cls(
        &mut m_esm,
        rec_a,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let this_p = add_param(&mut m_esm, init_a);
        let b = entry_of(&m_esm, init_a);
        let s_self = m_esm.sym.intern("selfRef");
        let c_self = m_esm.consts.intern(Const::String(s_self));
        let scope_a = m_esm.consts.push_array(vec![c_self]);
        let _ = emit_val(
            &mut m_esm,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_a,
            },
        );
        push_inst(
            &mut m_esm,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        for (slot_idx, body_fid) in [
            (0u32, fn_f),
            (1u32, fn_ns_ctor),
            (2u32, fn_const_load),
            (3u32, fn_const_store),
        ] {
            let clos = emit_val(
                &mut m_esm,
                b,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: body_fid,
                    captures: vec![],
                    length: 0,
                },
            );
            push_inst(
                &mut m_esm,
                b,
                Op::StoreModuleVar {
                    index: slot_idx,
                    value: clos,
                },
            );
        }
        push_inst(&mut m_esm, b, Op::Return { value: None });
    }
    {
        let sym_f = m_esm.sym.intern("F");
        let sym_ns = m_esm.sym.intern("NsCtor");
        let sym_cl = m_esm.sym.intern("ConstLoadCtor");
        let sym_cs = m_esm.sym.intern("ConstStoreCtor");
        attach_esm(
            &mut m_esm,
            rec_a,
            "pkg/rec_a",
            init_a,
            EsModule {
                imports: vec![],
                exports: vec![
                    ExportDecl::Local {
                        local_name: sym_f,
                        export_name: sym_f,
                    },
                    ExportDecl::Local {
                        local_name: sym_ns,
                        export_name: sym_ns,
                    },
                    ExportDecl::Local {
                        local_name: sym_cl,
                        export_name: sym_cl,
                    },
                    ExportDecl::Local {
                        local_name: sym_cs,
                        export_name: sym_cs,
                    },
                ],
                module_requests: vec![],
            },
        );
    }

    let init_b = add_fn_on_cls(
        &mut m_esm,
        rec_b,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_esm, init_b);
        let b = entry_of(&m_esm, init_b);
        // Direct `ValueDef::Const` `"prototype"` key (WITHOUT `Op::LoadConst`)!
        let proto_sym = m_esm.sym.intern("prototype");
        let proto_cid = m_esm.consts.push(Const::String(proto_sym));
        let direct_proto_key = push_direct_const_val(&mut m_esm, proto_cid);
        let moved_proto_key = emit_val(
            &mut m_esm,
            b,
            Op::Mov {
                src: direct_proto_key,
            },
        );

        // `ConstLoadCtor["prototype"].tag = 1` via `Op::LoadPropDyn` with direct `ValueDef::Const`:
        let imp_cl = emit_val(
            &mut m_esm,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let cl_proto = emit_val(
            &mut m_esm,
            b,
            Op::LoadPropDyn {
                object: imp_cl,
                key: direct_proto_key,
            },
        );
        let tag_sym = m_esm.sym.intern("tag");
        let c1 = m_esm.consts.push(Const::number(1.0));
        let v1 = emit_val(&mut m_esm, b, Op::LoadConst(c1));
        push_inst(
            &mut m_esm,
            b,
            Op::StoreProp {
                object: cl_proto,
                name: tag_sym,
                value: v1,
            },
        );

        // `ConstStoreCtor["prototype"] = {}` via `Op::StorePropDyn` with `Mov(ValueDef::Const)`:
        let imp_cs = emit_val(
            &mut m_esm,
            b,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let empty_shape = m_esm.consts.push_object(vec![]);
        let empty_obj = emit_val(&mut m_esm, b, Op::AllocObject { shape: empty_shape });
        push_inst(
            &mut m_esm,
            b,
            Op::StorePropDyn {
                object: imp_cs,
                key: moved_proto_key,
                value: empty_obj,
            },
        );
        push_inst(&mut m_esm, b, Op::Return { value: None });
    }
    {
        let req_a = m_esm.sym.intern("./rec_a");
        let sym_f = m_esm.sym.intern("F");
        let sym_g = m_esm.sym.intern("G");
        let sym_ns = m_esm.sym.intern("NsCtor");
        let sym_rns = m_esm.sym.intern("RenamedNs");
        let sym_cl = m_esm.sym.intern("ConstLoadCtor");
        let sym_cs = m_esm.sym.intern("ConstStoreCtor");
        attach_esm(
            &mut m_esm,
            rec_b,
            "pkg/rec_b",
            init_b,
            EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: sym_cl,
                        import_name: sym_cl,
                        module_request: req_a,
                    },
                    ImportDecl::Regular {
                        local_name: sym_cs,
                        import_name: sym_cs,
                        module_request: req_a,
                    },
                ],
                exports: vec![
                    ExportDecl::Indirect {
                        export_name: sym_g,
                        import_name: sym_f,
                        module_request: req_a,
                    },
                    ExportDecl::Indirect {
                        export_name: sym_rns,
                        import_name: sym_ns,
                        module_request: req_a,
                    },
                ],
                module_requests: vec![ModuleRequest {
                    specifier: req_a,
                    lazy: false,
                }],
            },
        );
    }

    let init_c = add_fn_on_cls(
        &mut m_esm,
        rec_c,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_esm, init_c);
        let b = entry_of(&m_esm, init_c);
        let imp_g = emit_val(
            &mut m_esm,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let inst_g = emit_val(
            &mut m_esm,
            b,
            Op::Call {
                callee: imp_g,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let ns_b = emit_val(&mut m_esm, b, Op::GetModuleNamespace { index: 0 });
        let sym_rns = m_esm.sym.intern("RenamedNs");
        let ns_ctor = emit_val(
            &mut m_esm,
            b,
            Op::LoadProp {
                object: ns_b,
                name: sym_rns,
            },
        );
        let inst_ns = emit_val(
            &mut m_esm,
            b,
            Op::Call {
                callee: ns_ctor,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let sum = emit_val(
            &mut m_esm,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: inst_g,
                rhs: inst_ns,
            },
        );
        push_inst(
            &mut m_esm,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: sum,
            },
        );
        push_inst(&mut m_esm, b, Op::Return { value: None });
    }
    {
        let req_b = m_esm.sym.intern("./rec_b");
        let sym_g = m_esm.sym.intern("G");
        let sym_ns_b = m_esm.sym.intern("nsB");
        let sym_out_c = m_esm.sym.intern("outC");
        attach_esm(
            &mut m_esm,
            rec_c,
            "pkg/rec_c",
            init_c,
            EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: sym_g,
                        import_name: sym_g,
                        module_request: req_b,
                    },
                    ImportDecl::Namespace {
                        local_name: sym_ns_b,
                        module_request: req_b,
                    },
                ],
                exports: vec![ExportDecl::Local {
                    local_name: sym_out_c,
                    export_name: sym_out_c,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: req_b,
                    lazy: false,
                }],
            },
        );
    }

    let esm_def = decompile_module_with_limits(&m_esm, &ts_anchor_opts, default_limits);
    let esm_tight = decompile_module_with_limits(&m_esm, &ts_anchor_opts, tight_limits);
    assert_eq!(esm_def.text, esm_tight.text);
    assert_eq!(esm_def.stats, esm_tight.stats);
    assert_eq!(esm_def.anchors, esm_tight.anchors);
    assert!(
        !esm_def.text.contains("=>"),
        "indirectly re-exported and `ValueDef::Const`-prototype closures must never turn into arrows:\n{}",
        esm_def.text
    );
    assert!(
        esm_def.text.contains("return selfRef.fromF;")
            && esm_def.text.contains("return selfRef.fromNs;")
            && esm_def.text.contains("return selfRef.fromConstLoad;")
            && esm_def.text.contains("return selfRef.fromConstStore;"),
        "all 4 Record-A closures must remain `function`:\n{}",
        esm_def.text
    );

    let mut esm_split_def = Vec::new();
    let mut esm_split_tight = Vec::new();
    crate::split::decompile_module_split_each_with_limits(
        &m_esm,
        &ts_anchor_opts,
        default_limits,
        |f| {
            esm_split_def.push(f);
            Ok::<(), std::convert::Infallible>(())
        },
    )
    .unwrap();
    crate::split::decompile_module_split_each_with_limits(
        &m_esm,
        &ts_anchor_opts,
        tight_limits,
        |f| {
            esm_split_tight.push(f);
            Ok::<(), std::convert::Infallible>(())
        },
    )
    .unwrap();
    assert_eq!(esm_split_def, esm_split_tight);
    assert!(
        esm_split_def.iter().all(|f| !f.text.contains("=>")),
        "split-modules emission must also preserve `function` across all 3 records: {esm_split_def:#?}"
    );

    // ── 2. 128-level nested `this` recapture chain on a 256 KiB stack ──
    let mut m_deep128 = Module::new();
    let cid128 = add_record_cls(&mut m_deep128, "Lpkg/deep128;");
    {
        let esym = m_deep128.sym.intern("Deep128");
        m_deep128.exports.push(ExportDecl::Local {
            local_name: esym,
            export_name: esym,
        });
    }
    let ctor128 = add_fn_on_cls(
        &mut m_deep128,
        cid128,
        "Deep128",
        FunctionKind::Constructor,
        FuncRole::Normal,
    );
    {
        let this_v = add_param(&mut m_deep128, ctor128);
        let b = entry_of(&m_deep128, ctor128);
        push_inst(
            &mut m_deep128,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let leaf128 = add_fn_on_cls(
        &mut m_deep128,
        cid128,
        "",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m_deep128, leaf128);
        let b = entry_of(&m_deep128, leaf128);
        let cap = emit_val(
            &mut m_deep128,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let psym = m_deep128.sym.intern("leaf128");
        let prop = emit_val(
            &mut m_deep128,
            b,
            Op::LoadProp {
                object: cap,
                name: psym,
            },
        );
        push_inst(&mut m_deep128, b, Op::Return { value: Some(prop) });
    }
    let mut next128 = leaf128;
    for _ in 1..128 {
        let mid_f = add_fn_on_cls(
            &mut m_deep128,
            cid128,
            "",
            FunctionKind::Function,
            FuncRole::Normal,
        );
        let _this = add_param(&mut m_deep128, mid_f);
        let b = entry_of(&m_deep128, mid_f);
        let prev = emit_val(
            &mut m_deep128,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m_deep128,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_deep128,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: prev,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_deep128,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: next128,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(&mut m_deep128, b, Op::Return { value: Some(clos) });
        next128 = mid_f;
    }
    let probe128 = add_fn_on_cls(
        &mut m_deep128,
        cid128,
        "probe128",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let this_p = add_param(&mut m_deep128, probe128);
        let b = entry_of(&m_deep128, probe128);
        let _ = emit_val(
            &mut m_deep128,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m_deep128,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = emit_val(
            &mut m_deep128,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: next128,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(&mut m_deep128, b, Op::Return { value: Some(clos) });
    }
    let p128_sym = m_deep128.sym.intern("probe128");
    let mc0 = m_deep128.consts.intern(Const::String(p128_sym));
    let mc1 = m_deep128.consts.intern(Const::method_ref(probe128));
    let mem128 = m_deep128.consts.push_array(vec![mc0, mc1]);
    let init128 = add_fn_on_cls(
        &mut m_deep128,
        cid128,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m_deep128, init128);
        let b = entry_of(&m_deep128, init128);
        let cls_v = emit_val(
            &mut m_deep128,
            b,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: ctor128,
                heritage: None,
                members: mem128,
                member_attrs: vec![],
                count: 1,
            })),
        );
        push_inst(
            &mut m_deep128,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: cls_v,
            },
        );
        push_inst(&mut m_deep128, b, Op::Return { value: None });
    }

    let handle128 = std::thread::Builder::new()
        .name("deep128-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let out_def =
                decompile_module_with_limits(&m_deep128, &ts_anchor_opts, default_limits);
            let out_tight =
                decompile_module_with_limits(&m_deep128, &ts_anchor_opts, tight_limits);
            assert_eq!(out_def.text, out_tight.text);
            assert_eq!(out_def.stats, out_tight.stats);
            assert_eq!(out_def.anchors, out_tight.anchors);
            assert_eq!(out_def.text.matches("=>").count(), 128);
            assert!(
                out_def.text.contains("return this.leaf128;")
                    && !out_def.text.contains("v0_0")
                    && !out_def.text.contains("v1_0")
                    && !out_def.text.contains("scope-push"),
                "128-level nested `this` recapture must fold cleanly with zero leftover aliases or dead scope markers:\n{}",
                out_def.text
            );
        })
        .expect("spawn 256k thread for 128-deep recapture");
    handle128
        .join()
        .expect("128-deep `this` recapture chain on 256k stack");
}

#[test]
fn namespace_slot_relays_preserve_indirect_reexport_constructors_across_batches() {
    use erek_ir::id::ModuleRecordId;
    use erek_ir::module::{
        ClassRole, EsModule, FuncRole, ImportDecl, ModuleRecord, ModuleRecordKind, ModuleRequest,
    };
    use erek_ir::op::{EnvBase, LexEnvKind, ModuleVarKind};

    let tight_limits = BatchLimits {
        max_insts: 1,
        max_funcs: 1,
    };
    let default_limits = BatchLimits::default();
    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let mut m = Module::new();
    let mk_rec = |m: &mut Module, desc: &str| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let s = m.sym.intern(desc);
        let mut cls = ClassData::new(s, s);
        cls.role = ClassRole::ModuleRecord;
        m.classes.push(cls);
        cid
    };
    let add_rec_fn =
        |m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind, role: FuncRole| -> FuncId {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.role = role;
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.func_mut(fid).unwrap().blocks.push(b);
            fid
        };
    let bind_esm = |m: &mut Module, cid: ClassId, name: &str, entry: FuncId, esm: EsModule| {
        let nsym = m.sym.intern(name);
        let mrid = ModuleRecordId::new(m.module_records.len() as u32);
        m.module_records.push(ModuleRecord {
            name: nsym,
            owner_class: Some(cid),
            entry_func: Some(entry),
            kind: ModuleRecordKind::Esm(esm),
        });
        m.classes[cid.index()].module_record = Some(mrid);
    };

    let rec_a = mk_rec(&mut m, "Lpkg/ns_relay_a;");
    let rec_b = mk_rec(&mut m, "Lpkg/ns_relay_b;");
    let rec_c = mk_rec(&mut m, "Lpkg/ns_relay_c;");

    let mk_cap_ctor = |m: &mut Module, cid: ClassId, tag: &str| -> FuncId {
        let cf = add_rec_fn(m, cid, "", FunctionKind::Function, FuncRole::Normal);
        let _this = add_param(m, cf);
        let b = entry_of(m, cf);
        let cap = emit_val(
            m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let psym = m.sym.intern(tag);
        let pv = emit_val(
            m,
            b,
            Op::LoadProp {
                object: cap,
                name: psym,
            },
        );
        push_inst(m, b, Op::Return { value: Some(pv) });
        cf
    };

    // Record A defines two anonymous capturing constructors (`ModSlotCtor`, `LexSlotCtor`).
    let fn_mod_ctor = mk_cap_ctor(&mut m, rec_a, "viaModSlot");
    let fn_lex_ctor = mk_cap_ctor(&mut m, rec_a, "viaLexSlot");
    let init_a = add_rec_fn(
        &mut m,
        rec_a,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let this_p = add_param(&mut m, init_a);
        let b = entry_of(&m, init_a);
        let s_self = m.sym.intern("holderA");
        let c_self = m.consts.intern(Const::String(s_self));
        let scope_a = m.consts.push_array(vec![c_self]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_a,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        for (sidx, body) in [(0u32, fn_mod_ctor), (1u32, fn_lex_ctor)] {
            let clos = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body,
                    captures: vec![],
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: sidx,
                    value: clos,
                },
            );
        }
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let s_mod_orig = m.sym.intern("ModOrig");
    let s_lex_orig = m.sym.intern("LexOrig");
    bind_esm(
        &mut m,
        rec_a,
        "pkg/ns_relay_a",
        init_a,
        EsModule {
            imports: vec![],
            exports: vec![
                ExportDecl::Local {
                    local_name: s_mod_orig,
                    export_name: s_mod_orig,
                },
                ExportDecl::Local {
                    local_name: s_lex_orig,
                    export_name: s_lex_orig,
                },
            ],
            module_requests: vec![],
        },
    );

    // Record B indirectly re-exports both as `RenamedModNs` and `RenamedLexNs`.
    let init_b = add_rec_fn(
        &mut m,
        rec_b,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m, init_b);
        let b = entry_of(&m, init_b);
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let req_a = m.sym.intern("./ns_relay_a");
    let s_ren_mod = m.sym.intern("RenamedModNs");
    let s_ren_lex = m.sym.intern("RenamedLexNs");
    bind_esm(
        &mut m,
        rec_b,
        "pkg/ns_relay_b",
        init_b,
        EsModule {
            imports: vec![],
            exports: vec![
                ExportDecl::Indirect {
                    export_name: s_ren_mod,
                    import_name: s_mod_orig,
                    module_request: req_a,
                },
                ExportDecl::Indirect {
                    export_name: s_ren_lex,
                    import_name: s_lex_orig,
                    module_request: req_a,
                },
            ],
            module_requests: vec![ModuleRequest {
                specifier: req_a,
                lazy: false,
            }],
        },
    );

    // Record C stores `GetModuleNamespace(0)` into BOTH a local module slot
    // (`StoreModuleVar -> LoadModuleVar(Local)`) AND a lexical slot
    // (`PutLexVar -> GetLexVar` read inside `helper_c` at `level: 1`), then
    // constructs `new modAlias.RenamedModNs()` and `new lexAlias["RenamedLexNs"]()`.
    let helper_c = add_rec_fn(
        &mut m,
        rec_c,
        "makeFromRelays",
        FunctionKind::Function,
        FuncRole::Normal,
    );
    {
        let _this = add_param(&mut m, helper_c);
        let b = entry_of(&m, helper_c);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let mod_alias = emit_val(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let ctor_m = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: mod_alias,
                name: s_ren_mod,
            },
        );
        let inst_m = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: ctor_m,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let lex_alias = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 1,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let k_cid = m.consts.intern(Const::String(s_ren_lex));
        let k_val = emit_val(&mut m, b, Op::LoadConst(k_cid));
        let ctor_l = emit_val(
            &mut m,
            b,
            Op::LoadPropDyn {
                object: lex_alias,
                key: k_val,
            },
        );
        let inst_l = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: ctor_l,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let sum = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: inst_m,
                rhs: inst_l,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(sum) });
    }
    let init_c = add_rec_fn(
        &mut m,
        rec_c,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
    );
    {
        let _this = add_param(&mut m, init_c);
        let b = entry_of(&m, init_c);
        let s_lex_ns = m.sym.intern("lexAlias");
        let c_lex_ns = m.consts.intern(Const::String(s_lex_ns));
        let scope_c = m.consts.push_array(vec![c_lex_ns]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: scope_c,
            },
        );
        let ns_b = emit_val(&mut m, b, Op::GetModuleNamespace { index: 0 });
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 0,
                value: ns_b,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: ns_b,
                kind: LexEnvKind::Plain,
            },
        );
        let h_clos = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: helper_c,
                captures: vec![],
                length: 0,
            },
        );
        let res = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: h_clos,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::StoreModuleVar {
                index: 1,
                value: res,
            },
        );
        push_inst(&mut m, b, Op::Return { value: None });
    }
    let req_b = m.sym.intern("./ns_relay_b");
    let s_ns_b = m.sym.intern("nsB");
    let s_mod_alias = m.sym.intern("modAlias");
    let s_out_c = m.sym.intern("outRelay");
    bind_esm(
        &mut m,
        rec_c,
        "pkg/ns_relay_c",
        init_c,
        EsModule {
            imports: vec![ImportDecl::Namespace {
                local_name: s_ns_b,
                module_request: req_b,
            }],
            exports: vec![
                ExportDecl::Local {
                    local_name: s_mod_alias,
                    export_name: s_mod_alias,
                },
                ExportDecl::Local {
                    local_name: s_out_c,
                    export_name: s_out_c,
                },
            ],
            module_requests: vec![ModuleRequest {
                specifier: req_b,
                lazy: false,
            }],
        },
    );

    let out_def = decompile_module_with_limits(&m, &opts, default_limits);
    let out_tight = decompile_module_with_limits(&m, &opts, tight_limits);
    assert_eq!(out_def.text, out_tight.text);
    assert_eq!(out_def.stats, out_tight.stats);
    assert!(
        !out_def.text.contains("=>")
            && out_def.text.contains("return holderA.viaModSlot;")
            && out_def.text.contains("return holderA.viaLexSlot;"),
        "relayed namespace constructors must remain constructible `function`, never `=>`:\n{}",
        out_def.text
    );
}

#[test]
fn deep_256_closure_binding_chain_and_512_parent_shared_closure_scale_linearly() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    // 1. 256-deep closure chain with one retained closure binding + `new` call per level.
    let mut m_chain = mk_module();
    let depth = 256usize;
    let mut chain_fids = Vec::with_capacity(depth + 1);
    let mut ctor_fids = Vec::with_capacity(depth);
    for k in 0..=depth {
        let fid = add_fn(&mut m_chain, if k == 0 { "func_main_0" } else { "" });
        chain_fids.push(fid);
    }
    for k in 0..depth {
        let cfid = add_fn(&mut m_chain, "");
        let _this = add_param(&mut m_chain, cfid);
        let b = entry_of(&m_chain, cfid);
        let cap = emit_val(
            &mut m_chain,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let c = m_chain.consts.push(Const::number(k as f64));
        let cv = emit_val(&mut m_chain, b, Op::LoadConst(c));
        let sum = emit_val(
            &mut m_chain,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: cap,
                rhs: cv,
            },
        );
        push_inst(&mut m_chain, b, Op::Return { value: Some(sum) });
        ctor_fids.push(cfid);
    }
    for k in 0..depth {
        let fid = chain_fids[k];
        let this_p = add_param(&mut m_chain, fid);
        let b = entry_of(&m_chain, fid);
        let s_self = m_chain.sym.intern(&format!("self_{k}"));
        let s_ctor = m_chain.sym.intern(&format!("Ctor_{k}"));
        let c0 = m_chain.consts.intern(Const::String(s_self));
        let c1 = m_chain.consts.intern(Const::String(s_ctor));
        let sarr = m_chain.consts.push_array(vec![c0, c1]);
        let _ = emit_val(
            &mut m_chain,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: sarr,
            },
        );
        push_inst(
            &mut m_chain,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let ctor_clos = emit_val(
            &mut m_chain,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: ctor_fids[k],
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m_chain,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: ctor_clos,
                kind: LexEnvKind::Plain,
            },
        );
        let rd_ctor = emit_val(
            &mut m_chain,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let inst = emit_val(
            &mut m_chain,
            b,
            Op::Call {
                callee: rd_ctor,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let next_clos = emit_val(
            &mut m_chain,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: chain_fids[k + 1],
                captures: vec![],
                length: 0,
            },
        );
        let comb = emit_val(
            &mut m_chain,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: inst,
                rhs: next_clos,
            },
        );
        push_inst(&mut m_chain, b, Op::Return { value: Some(comb) });
    }
    {
        let leaf = chain_fids[depth];
        let _this = add_param(&mut m_chain, leaf);
        let b = entry_of(&m_chain, leaf);
        let c = m_chain.consts.push(Const::number(1.0));
        let v = emit_val(&mut m_chain, b, Op::LoadConst(c));
        push_inst(&mut m_chain, b, Op::Return { value: Some(v) });
    }

    // 2. 512-parent shared closure body.
    let mut m_shared = mk_module();
    let shared_body = add_fn(&mut m_shared, "sharedLeaf");
    {
        let _this = add_param(&mut m_shared, shared_body);
        let b = entry_of(&m_shared, shared_body);
        let c = m_shared.consts.push(Const::number(7.0));
        let v = emit_val(&mut m_shared, b, Op::LoadConst(c));
        push_inst(&mut m_shared, b, Op::Return { value: Some(v) });
    }
    for p in 0..512usize {
        let pfid = add_fn(&mut m_shared, &format!("holder_{p}"));
        m_shared.classes[0].methods.push(pfid);
        let _this = add_param(&mut m_shared, pfid);
        let b = entry_of(&m_shared, pfid);
        let clos = emit_val(
            &mut m_shared,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: shared_body,
                captures: vec![],
                length: 0,
            },
        );
        push_inst(&mut m_shared, b, Op::Return { value: Some(clos) });
    }

    std::thread::Builder::new()
        .name("closure-chain-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let idx_chain = DecompileIndex::build(&m_chain);
            let consumed = consumed_functions_cached(&m_chain, &idx_chain.const_method_refs);
            let mut batch_some: BTreeMap<FuncId, PreparedFunc> = (0..m_chain.functions.len())
                .map(|i| {
                    let fid = FuncId::new(i as u32);
                    (
                        fid,
                        prepare_func_only(
                            &m_chain,
                            Some(&idx_chain),
                            fid,
                            !consumed.contains(&fid),
                        ),
                    )
                })
                .collect();
            let mut batch_none = batch_some.clone();
            folds::desugar_lexical_this_and_new_target(
                &m_chain,
                Some(&idx_chain),
                &idx_chain.const_method_refs,
                &mut batch_some,
            );
            folds::desugar_lexical_this_and_new_target(
                &m_chain,
                None,
                &idx_chain.const_method_refs,
                &mut batch_none,
            );
            for &cfid in &ctor_fids {
                assert_eq!(batch_some[&cfid].rf.kind, FunctionKind::Function);
                assert_eq!(batch_none[&cfid].rf.kind, FunctionKind::Function);
            }

            let idx_shared = DecompileIndex::build(&m_shared);
            assert!(
                idx_shared
                    .desugar_summary
                    .is_multi_parent_inline(shared_body)
            );
            let dec_shared = decompile_module(&m_shared, &EmitOptions::default());
            assert_eq!(dec_shared.stats.functions, 512);
            assert_eq!(dec_shared.stats.closures, 512);
            assert!(!dec_shared.text.contains("=>"));
        })
        .expect("spawn 256k thread")
        .join()
        .expect("256-deep closure chain & 512-parent shared closure on 256k stack");
}

#[test]
fn deep_512_nested_if_conditions_scope_fold_and_escaped_temps_on_256k_stack() {
    use crate::structure::CatchClause;

    std::thread::Builder::new()
        .name("nested-if-scope-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(|| {
            let depth = 512usize;
            // Innermost `then` declares `esc_inner` (read outside) and a `DoWhile`
            // body temp `dw_escape` read in `DoWhile.cond`, plus a `Try` catch param.
            let mut cur: Vec<SNode> = vec![
                SNode::Stmts(vec![Leaf::Raw(Stmt::Declare {
                    name: "esc_inner".to_string(),
                    mutable: false,
                    value: num(1.0),
                    value_id: ValueId::new(1),
                })]),
                SNode::DoWhile {
                    label: None,
                    body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Declare {
                        name: "dw_escape".to_string(),
                        mutable: false,
                        value: id("vis_root"),
                        value_id: ValueId::new(2),
                    })])],
                    cond: Expr::Binary {
                        op: BinOp::Add,
                        left: bx(Expr::Temp {
                            value: ValueId::new(2),
                            name: "dw_escape".to_string(),
                        }),
                        right: bx(id("lex_scoped")),
                    },
                },
                SNode::Try {
                    body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Return(None))])],
                    catches: vec![CatchClause {
                        binding: Some("caught_e".to_string()),
                        type_classes: Vec::new(),
                        body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(id("caught_e")))])],
                    }],
                    finally: None,
                    note: None,
                },
            ];
            for k in (0..depth).rev() {
                let cond = Expr::Binary {
                    op: BinOp::Add,
                    left: bx(Expr::Temp {
                        value: ValueId::new(100),
                        name: "vis_root".to_string(),
                    }),
                    right: bx(Expr::Binary {
                        op: BinOp::Add,
                        left: bx(id("lex_scoped")),
                        right: bx(num(k as f64)),
                    }),
                };
                let otherwise = if k == depth - 1 {
                    vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(Expr::Temp {
                        value: ValueId::new(1),
                        name: "esc_inner".to_string(),
                    }))])]
                } else {
                    Vec::new()
                };
                cur = vec![SNode::If {
                    cond,
                    then: cur,
                    otherwise,
                }];
            }

            let mut nodes = vec![
                SNode::Stmts(vec![
                    Leaf::Raw(Stmt::Declare {
                        name: "vis_root".to_string(),
                        mutable: false,
                        value: num(0.0),
                        value_id: ValueId::new(100),
                    }),
                    Leaf::Raw(Stmt::ScopePush {
                        names: vec![Some("lex_scoped".to_string())],
                    }),
                    Leaf::Raw(Stmt::LexStore {
                        level: 0,
                        slot: 0,
                        name: "lex_scoped".to_string(),
                        value: num(42.0),
                        own: true,
                    }),
                ]),
                cur.pop().unwrap(),
            ];

            let mut stats = FoldStats::default();
            folds::scope_fold(&mut nodes, &[], &mut stats);
            assert_eq!(stats.scope_fold, 1);

            let esc = escaped_temps(&nodes);
            assert!(!esc.contains("vis_root"));
            assert!(!esc.contains("caught_e"));
            assert!(esc.contains("esc_inner"));
            assert!(esc.contains("dw_escape"));
        })
        .expect("spawn 256k thread")
        .join()
        .expect("512-deep nested If scope_fold + escaped_temps on 256k stack");
}

#[test]
fn multi_parent_256_ladder_with_ctor_closure_in_leaf_scales_linearly() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let depth = 256usize;
    let root = add_fn(&mut m, "func_main_0");
    m.classes[0].methods.push(root);

    let mut ladder = Vec::with_capacity(depth);
    for i in 0..depth {
        ladder.push(add_fn(&mut m, &format!("step_{}", i + 1)));
    }

    // Three single-parent closures in `root` capturing `self_root = this`:
    // - `ir_ctor_fn`: `new`-constructed via IR `GetLexVar` inside `F_256`
    // - `ast_ctor_fn`: `new`-constructed via AST binding `AstOnlyCtor` inside `F_256`
    // - `arrow_ok_fn`: never `new`-constructed (must still promote to `FunctionKind::Arrow`)
    let mut make_this_reader = |name: &str| -> FuncId {
        let cfid = add_fn(&mut m, name);
        let _this = add_param(&mut m, cfid);
        let b = entry_of(&m, cfid);
        let cap = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, b, Op::Return { value: Some(cap) });
        cfid
    };
    let ir_ctor_fn = make_this_reader("");
    let ast_ctor_fn = make_this_reader("");
    let arrow_ok_fn = make_this_reader("");

    {
        let this_p = add_param(&mut m, root);
        let rb = entry_of(&m, root);
        let s0 = m.sym.intern("self_root");
        let s1 = m.sym.intern("IrCtorInRoot");
        let s2 = m.sym.intern("AstOnlyCtor");
        let s3 = m.sym.intern("ArrowInRoot");
        let c0 = m.consts.intern(Const::String(s0));
        let c1 = m.consts.intern(Const::String(s1));
        let c2 = m.consts.intern(Const::String(s2));
        let c3 = m.consts.intern(Const::String(s3));
        let sarr = m.consts.push_array(vec![c0, c1, c2, c3]);
        let _ = emit_val(
            &mut m,
            rb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 4,
                scope_names: sarr,
            },
        );
        push_inst(
            &mut m,
            rb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        for (slot, target_fn) in [(1u16, ir_ctor_fn), (2u16, ast_ctor_fn), (3u16, arrow_ok_fn)] {
            let clos = emit_val(
                &mut m,
                rb,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: target_fn,
                    captures: vec![],
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                rb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot,
                    value: clos,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        // `root` defines every `F_1 .. F_256` directly.
        for &f_step in &ladder {
            let _ = emit_val(
                &mut m,
                rb,
                Op::DefineFunc {
                    env: EnvBase::Current,
                    body: f_step,
                    captures: vec![],
                    length: 0,
                },
            );
        }
        push_inst(&mut m, rb, Op::Return { value: None });
    }

    // Each `F_i` (`i < 255`) also defines `F_{i+1}`, giving `F_2 .. F_256` two parents (`root` and `F_{i-1}`).
    for i in 0..(depth - 1) {
        let fid = ladder[i];
        let _this = add_param(&mut m, fid);
        let b = entry_of(&m, fid);
        let next_clos = emit_val(
            &mut m,
            b,
            Op::DefineFunc {
                env: EnvBase::Current,
                body: ladder[i + 1],
                captures: vec![],
                length: 0,
            },
        );
        push_inst(
            &mut m,
            b,
            Op::Return {
                value: Some(next_clos),
            },
        );
    }

    let leaf_fn = ladder[depth - 1];
    {
        let _this = add_param(&mut m, leaf_fn);
        let lb = entry_of(&m, leaf_fn);
        let rd_ir_ctor = emit_val(
            &mut m,
            lb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let constructed = emit_val(
            &mut m,
            lb,
            Op::Call {
                callee: rd_ir_ctor,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let unrelated_sym = m.sym.intern("UnrelatedGlobalCtor");
        let unrelated_g = emit_val(
            &mut m,
            lb,
            Op::TryGetGlobal {
                name: unrelated_sym,
                default: None,
            },
        );
        let _ = emit_val(
            &mut m,
            lb,
            Op::Call {
                callee: unrelated_g,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        push_inst(
            &mut m,
            lb,
            Op::Return {
                value: Some(constructed),
            },
        );
    }

    std::thread::Builder::new()
        .name("multi-parent-ladder-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(move || {
            let idx = DecompileIndex::build(&m);
            for &f_multi in &ladder[1..] {
                assert!(idx.desugar_summary.is_multi_parent_inline(f_multi));
            }
            let consumed = consumed_functions_cached(&m, &idx.const_method_refs);
            let mut batch_some: BTreeMap<FuncId, PreparedFunc> = (0..m.functions.len())
                .map(|i| {
                    let fid = FuncId::new(i as u32);
                    (
                        fid,
                        prepare_func_only(&m, Some(&idx), fid, !consumed.contains(&fid)),
                    )
                })
                .collect();
            // Inject an AST-level `new AstOnlyCtor()` in `F_256` so 1-hop `ctor_var_work`
            // propagation across `F_256 -> ... -> root` is exercised even when `Some(&idx)`
            // did not pre-mark `AstOnlyCtor` in `ModuleDesugarSummary`.
            batch_some.get_mut(&leaf_fn).unwrap().body.insert(
                0,
                SNode::Stmts(vec![Leaf::Raw(Stmt::Expr(Expr::Call {
                    callee: bx(id("AstOnlyCtor")),
                    this: None,
                    args: vec![],
                    kind: CallKind::New,
                }))]),
            );
            let mut batch_none = batch_some.clone();

            folds::desugar_lexical_this_and_new_target(
                &m,
                Some(&idx),
                &idx.const_method_refs,
                &mut batch_some,
            );
            folds::desugar_lexical_this_and_new_target(
                &m,
                None,
                &idx.const_method_refs,
                &mut batch_none,
            );

            for batch in [&batch_some, &batch_none] {
                assert_eq!(batch[&ir_ctor_fn].rf.kind, FunctionKind::Function);
                assert_eq!(batch[&ast_ctor_fn].rf.kind, FunctionKind::Function);
                assert_eq!(batch[&arrow_ok_fn].rf.kind, FunctionKind::Arrow);
            }
        })
        .expect("spawn 256k thread")
        .join()
        .expect("256-node multi-parent ladder on 256k stack");
}

#[test]
fn deep_512_nested_blocks_non_decorator_stmts_extract_ts_decorators_on_256k_stack() {
    std::thread::Builder::new()
        .name("nested-block-decorators-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(|| {
            let depth = 512usize;
            let mk_plain_stmts = |k: usize| -> SNode {
                SNode::Stmts(vec![
                    Leaf::Decl {
                        name: format!("local_{k}"),
                        mutable: false,
                        value: Some(num(k as f64)),
                    },
                    Leaf::Raw(Stmt::Expr(Expr::Call {
                        callee: bx(id("ordinaryHelper")),
                        this: None,
                        args: vec![id(&format!("local_{k}"))],
                        kind: CallKind::Direct,
                    })),
                ])
            };

            let mut cur_plain: Vec<SNode> = vec![mk_plain_stmts(depth)];
            for k in (0..depth).rev() {
                cur_plain = vec![mk_plain_stmts(k), SNode::Block(cur_plain)];
            }
            let empty_plan = crate::decorators::extract_ts_decorators(&cur_plain, &[]);
            assert!(empty_plan.is_empty());

            // Also verify lazy `mk_stmts_path` records the exact deep path when a real
            // decorator sits below 512 nested non-decorator `Block` + `Stmts` levels.
            let mut cur_dec: Vec<SNode> = vec![SNode::Stmts(vec![
                Leaf::Decl {
                    name: "DeepWidget".to_string(),
                    mutable: true,
                    value: Some(Expr::Class {
                        name: "DeepWidget".to_string(),
                        ctor: FuncId::new(0),
                        heritage: None,
                        member_buffer: erek_ir::ConstId::new(0),
                        members: Vec::new(),
                        sendable: false,
                    }),
                },
                Leaf::Assign {
                    target: "DeepWidget".to_string(),
                    value: Expr::Logical {
                        op: crate::expr::LogicalOp::Or,
                        left: bx(Expr::Call {
                            callee: bx(id("ComponentDec")),
                            this: None,
                            args: vec![id("DeepWidget")],
                            kind: CallKind::Direct,
                        }),
                        right: bx(id("DeepWidget")),
                    },
                },
            ])];
            for k in (0..depth).rev() {
                cur_dec = vec![mk_plain_stmts(k), SNode::Block(cur_dec)];
            }
            let mut expected_path = vec![1usize; depth];
            expected_path.push(0);

            let deep_plan = crate::decorators::extract_ts_decorators(&cur_dec, &[]);
            assert_eq!(
                deep_plan
                    .get("DeepWidget")
                    .map(|d| d.class_decorators.as_slice()),
                Some([id("ComponentDec")].as_slice())
            );
            assert!(deep_plan.is_consumed_leaf_at(&expected_path, 1));
            assert!(!deep_plan.is_consumed_leaf_at(&expected_path, 0));
        })
        .expect("spawn 256k thread")
        .join()
        .expect("512-deep nested non-decorator Stmts decorator scan on 256k stack");
}

#[test]
fn shared_512x512_distinct_bare_globals_and_ctors_decompile_in_linear_memory() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let count = 512usize;

    let mut parents = Vec::with_capacity(count);
    let mut ctor_closures = Vec::with_capacity(count);
    let mut methods = Vec::with_capacity(count);
    for i in 0..count {
        let p = add_fn(&mut m, &format!("parent_{i}"));
        m.classes[0].methods.push(p);
        parents.push(p);
    }
    let arrow_closure = add_fn(&mut m, "");
    {
        let _this = add_param(&mut m, arrow_closure);
        let ab = entry_of(&m, arrow_closure);
        let cap = emit_val(
            &mut m,
            ab,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(&mut m, ab, Op::Return { value: Some(cap) });
    }
    for i in 0..count {
        let cf = add_fn(&mut m, "");
        let _this = add_param(&mut m, cf);
        let cb = entry_of(&m, cf);
        if i + 1 < count {
            let cap = emit_val(
                &mut m,
                cb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(&mut m, cb, Op::Return { value: Some(cap) });
        } else {
            push_inst(&mut m, cb, Op::Return { value: None });
        }
        ctor_closures.push(cf);
    }
    for j in 0..count {
        let mf = add_fn(&mut m, &format!("method_{j}"));
        let _this = add_param(&mut m, mf);
        let mb = entry_of(&m, mf);
        let g_sym = m.sym.intern(&format!("g_{j}"));
        let gv = emit_val(
            &mut m,
            mb,
            Op::TryGetGlobal {
                name: g_sym,
                default: None,
            },
        );
        let s_ctor_j = m.sym.intern(&format!("Ctor_{j}"));
        let c_ctor_j = m.consts.intern(Const::String(s_ctor_j));
        let m_scope = m.consts.push_array(vec![c_ctor_j]);
        let _ = emit_val(
            &mut m,
            mb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: m_scope,
            },
        );
        let ctor_v = emit_val(
            &mut m,
            mb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m,
            mb,
            Op::Call {
                callee: ctor_v,
                this: None,
                args: vec![gv],
                kind: CallKind::New,
            },
        );
        push_inst(&mut m, mb, Op::Return { value: None });
        methods.push(mf);
    }

    let mut obj_entries = Vec::with_capacity(count);
    for (j, &mf) in methods.iter().enumerate() {
        let ksym = m.sym.intern(&format!("m{j}"));
        let kcid = m.consts.intern(Const::String(ksym));
        let mcid = m.consts.intern(Const::method_ref(mf));
        obj_entries.push(erek_ir::ObjectEntry::new(kcid, mcid));
    }
    let shared_obj_cid = m.consts.push_object(obj_entries);

    let g511_prop_sym = m.sym.intern("g_511");
    let self_p_sym = m.sym.intern("self_p");
    let c_self_p = m.consts.intern(Const::String(self_p_sym));
    let arrow_slot_sym = m.sym.intern("arrowSlot");
    let c_arrow_slot = m.consts.intern(Const::String(arrow_slot_sym));

    for (i, &p) in parents.iter().enumerate() {
        let this_p = add_param(&mut m, p);
        let arg = add_param(&mut m, p);
        let pb = entry_of(&m, p);
        let s_ctor_i = m.sym.intern(&format!("Ctor_{i}"));
        let c_ctor_i = m.consts.intern(Const::String(s_ctor_i));
        let scope_names = if i + 1 == count {
            m.consts.push_array(vec![c_self_p, c_ctor_i, c_arrow_slot])
        } else {
            m.consts.push_array(vec![c_self_p, c_ctor_i])
        };
        let _ = emit_val(
            &mut m,
            pb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: if i + 1 == count { 3 } else { 2 },
                scope_names,
            },
        );
        push_inst(
            &mut m,
            pb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_p,
                kind: LexEnvKind::Plain,
            },
        );
        let def_ctor = emit_val(
            &mut m,
            pb,
            Op::DefineFunc {
                body: ctor_closures[i],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            pb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: def_ctor,
                kind: LexEnvKind::Plain,
            },
        );
        if i == 0 {
            // Multi-use `LoadProp` with hint `"g_511"` must disambiguate to `g_511$1`
            // via `Legalizer::reserve_ident_trie` without copying 512 strings per parent.
            let prop_v = emit_val(
                &mut m,
                pb,
                Op::LoadProp {
                    object: arg,
                    name: g511_prop_sym,
                },
            );
            let _ = emit_val(
                &mut m,
                pb,
                Op::BinaryOp {
                    op: erek_ir::BinOp::Add,
                    lhs: prop_v,
                    rhs: prop_v,
                },
            );
        } else if i + 1 == count {
            let def_arrow = emit_val(
                &mut m,
                pb,
                Op::DefineFunc {
                    body: arrow_closure,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(
                &mut m,
                pb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 2,
                    value: def_arrow,
                    kind: LexEnvKind::Plain,
                },
            );
        }
        let obj = emit_val(
            &mut m,
            pb,
            Op::AllocObject {
                shape: shared_obj_cid,
            },
        );
        push_inst(&mut m, pb, Op::Return { value: Some(obj) });
    }

    let prep = crate::PreparedDecompile::new(&m, &EmitOptions::default());
    assert!(
        prep.approx_heap_bytes() < 4 * 1024 * 1024,
        "PreparedDecompile heap must stay O(N) (< 4 MiB), got {} bytes",
        prep.approx_heap_bytes()
    );
    let t0 = std::time::Instant::now();
    let out = decompile_module(&m, &EmitOptions::default());
    let elapsed = t0.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(30),
        "512x512 shared-constant decompile_module took {elapsed:?} (>= 30s)"
    );
    assert!(
        out.text.contains("const g_511$1 = p1.g_511;"),
        "parent_0 temp must avoid descendant bare global g_511:\n{}",
        &out.text[..out.text.len().min(600)]
    );
    assert!(
        out.text.contains("Ctor_0 = function ()")
            && out.text.contains("Ctor_511 = function ()")
            && out.text.contains("arrowSlot = () =>"),
        "constructed Ctor_i must stay non-arrow `function` while arrowSlot becomes `() =>`"
    );
}

#[test]
fn shared_single_method_literal_with_extra_closure_preserves_new_target_across_batches() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let build_probe_module = |share_nt_closure: bool| -> Module {
        let mut m = mk_module();
        let p1 = add_fn(&mut m, "batchParent1");
        let p2 = add_fn(&mut m, "batchParent2");
        m.classes[0].methods.push(p1);
        m.classes[0].methods.push(p2);

        // Shared 1-method literal `{ m: M }`.
        let lit_method = add_fn(&mut m, "sharedLitMethod");
        {
            let _this = add_param(&mut m, lit_method);
            let mb = entry_of(&m, lit_method);
            let c1 = m.consts.push(Const::number(42.0));
            let v1 = emit_val(&mut m, mb, Op::LoadConst(c1));
            push_inst(&mut m, mb, Op::Return { value: Some(v1) });
        }
        let k_sym = m.sym.intern("m");
        let k_cid = m.consts.intern(Const::String(k_sym));
        let m_cid = m.consts.intern(Const::method_ref(lit_method));
        let shared_lit_cid = m
            .consts
            .push_object(vec![erek_ir::ObjectEntry::new(k_cid, m_cid)]);

        let make_nt_reader = |m: &mut Module, fn_name: &str| -> FuncId {
            let f = add_fn(m, fn_name);
            let _this = add_param(m, f);
            let fb = entry_of(m, f);
            let nt_read = emit_val(
                m,
                fb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                m,
                fb,
                Op::Return {
                    value: Some(nt_read),
                },
            );
            f
        };

        let clos_1 = make_nt_reader(&mut m, "readNtClosure1");
        let clos_2 = if share_nt_closure {
            clos_1
        } else {
            make_nt_reader(&mut m, "readNtClosure2")
        };

        let nt_sym = m.sym.intern("nt");
        let nt_cid = m.consts.intern(Const::String(nt_sym));
        let scope_names = m.consts.push_array(vec![nt_cid]);
        let sink_sym = m.sym.intern("publishPair");

        for (p, clos) in [(p1, clos_1), (p2, clos_2)] {
            let _this = add_param(&mut m, p);
            let pb = entry_of(&m, p);
            let _ = emit_val(
                &mut m,
                pb,
                Op::NewLexEnvWithName {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    scope_names,
                },
            );
            let nt_val = emit_val(&mut m, pb, Op::LoadNewTarget);
            push_inst(
                &mut m,
                pb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: nt_val,
                    kind: LexEnvKind::Plain,
                },
            );
            let obj = emit_val(
                &mut m,
                pb,
                Op::AllocObject {
                    shape: shared_lit_cid,
                },
            );
            let fn_v = emit_val(
                &mut m,
                pb,
                Op::DefineFunc {
                    body: clos,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let sink = emit_val(
                &mut m,
                pb,
                Op::TryGetGlobal {
                    name: sink_sym,
                    default: None,
                },
            );
            let res = emit_val(
                &mut m,
                pb,
                Op::Call {
                    callee: sink,
                    this: None,
                    args: vec![obj, fn_v],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m, pb, Op::Return { value: Some(res) });
        }

        m
    };

    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    for share_nt_closure in [true, false] {
        let m = build_probe_module(share_nt_closure);
        let unb = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());
        // `max_funcs: 1, max_insts: 1024` keeps both `{ m: M }` and `clos_1` resident in
        // `SharedMultiRefCache` during Batch 2 (`covered_consts.len() == 1` and
        // `ext_ch.len() == 1 == method_refs.get(covered_consts[0]).len()`), directly
        // exercising the single-const / single-external-child cardinality case!
        let one_fn_cached = decompile_module_with_limits(
            &m,
            &opts,
            BatchLimits {
                max_funcs: 1,
                max_insts: 1024,
            },
        );
        let one_fn_tiny = decompile_module_with_limits(
            &m,
            &opts,
            BatchLimits {
                max_funcs: 1,
                max_insts: 1,
            },
        );

        assert_eq!(
            unb.text.matches("new.target").count(),
            2,
            "both batchParent1 and batchParent2 must preserve live `new.target` (share={share_nt_closure}):\n{}",
            unb.text
        );
        assert_eq!(one_fn_cached.text, unb.text);
        assert_eq!(one_fn_cached.stats, unb.stats);
        assert_eq!(one_fn_cached.anchors, unb.anchors);
        assert_eq!(one_fn_tiny.text, unb.text);
        assert_eq!(one_fn_tiny.stats, unb.stats);
        assert_eq!(one_fn_tiny.anchors, unb.anchors);
    }
}

#[test]
fn shared_cache_bounds_resident_prepared_asts_within_batch_limits_with_unbounded_parity() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let pairs = 64usize;

    let mut roots_a = Vec::with_capacity(pairs);
    let mut roots_b = Vec::with_capacity(pairs);
    // Order top-level roots strictly `A_0..A_63, B_0..B_63` so every `F_i`'s last
    // use is `B_i` across the midpoint (`A_63 -> B_0`).
    for i in 0..pairs {
        let a = add_fn(&mut m, &format!("rootA_{i}"));
        m.classes[0].methods.push(a);
        roots_a.push(a);
    }
    for i in 0..pairs {
        let b = add_fn(&mut m, &format!("rootB_{i}"));
        m.classes[0].methods.push(b);
        roots_b.push(b);
    }

    let nt_sym = m.sym.intern("ntSlot");
    let nt_cid = m.consts.intern(Const::String(nt_sym));
    let parent_scope = m.consts.push_array(vec![nt_cid]);

    let self_sym = m.sym.intern("selfSlot");
    let self_cid = m.consts.intern(Const::String(self_sym));
    let child_scope = m.consts.push_array(vec![self_cid]);
    let step_sym = m.sym.intern("observeStep");
    let tag_sym = m.sym.intern("tag");

    for i in 0..pairs {
        // Single-parent inner arrow candidate inside `F_i` reading `F_i`'s lexical `this`.
        let inner_arrow = add_fn(&mut m, "");
        {
            let _this = add_param(&mut m, inner_arrow);
            let ab = entry_of(&m, inner_arrow);
            let captured_this = emit_val(
                &mut m,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let prop = emit_val(
                &mut m,
                ab,
                Op::LoadProp {
                    object: captured_this,
                    name: tag_sym,
                },
            );
            push_inst(&mut m, ab, Op::Return { value: Some(prop) });
        }

        // Large multi-statement shared child `F_i` (~20 statements > 128 / 8, so 64
        // copies would exceed 1,280 AST statements if retained without eviction).
        let shared_f = add_fn(&mut m, &format!("sharedHeavy_{i}"));
        {
            let f_this = add_param(&mut m, shared_f);
            let f_arg = add_param(&mut m, shared_f);
            let fb = entry_of(&m, shared_f);
            let _ = emit_val(
                &mut m,
                fb,
                Op::NewLexEnvWithName {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    scope_names: child_scope,
                },
            );
            push_inst(
                &mut m,
                fb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: f_this,
                    kind: LexEnvKind::Plain,
                },
            );
            let outer_nt = emit_val(
                &mut m,
                fb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 1,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            let mut acc = f_arg;
            for step in 0..16 {
                let step_fn = emit_val(
                    &mut m,
                    fb,
                    Op::TryGetGlobal {
                        name: step_sym,
                        default: None,
                    },
                );
                let k_cid = m.consts.push(Const::number((i * 16 + step) as f64));
                let k_val = emit_val(&mut m, fb, Op::LoadConst(k_cid));
                acc = emit_val(
                    &mut m,
                    fb,
                    Op::Call {
                        callee: step_fn,
                        this: None,
                        args: vec![acc, k_val, outer_nt],
                        kind: CallKind::Direct,
                    },
                );
            }
            let arrow_v = emit_val(
                &mut m,
                fb,
                Op::DefineFunc {
                    body: inner_arrow,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let step_fn = emit_val(
                &mut m,
                fb,
                Op::TryGetGlobal {
                    name: step_sym,
                    default: None,
                },
            );
            let tail = emit_val(
                &mut m,
                fb,
                Op::Call {
                    callee: step_fn,
                    this: None,
                    args: vec![acc, arrow_v],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m, fb, Op::Return { value: Some(tail) });
        }

        for root in [roots_a[i], roots_b[i]] {
            let _this = add_param(&mut m, root);
            let rb = entry_of(&m, root);
            let _ = emit_val(
                &mut m,
                rb,
                Op::NewLexEnvWithName {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    scope_names: parent_scope,
                },
            );
            let nt_val = emit_val(&mut m, rb, Op::LoadNewTarget);
            push_inst(
                &mut m,
                rb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: nt_val,
                    kind: LexEnvKind::Plain,
                },
            );
            let clos = emit_val(
                &mut m,
                rb,
                Op::DefineFunc {
                    body: shared_f,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 1,
                },
            );
            push_inst(&mut m, rb, Op::Return { value: Some(clos) });
        }
    }

    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let bounded_limits = BatchLimits {
        max_funcs: 2,
        max_insts: 128,
    };

    let (out_bounded, peak_ast_stmts) =
        crate::emit::decompile_module_with_limits_and_cache_peak(&m, &opts, bounded_limits);
    let out_unbounded = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());

    assert!(
        peak_ast_stmts > 0 && peak_ast_stmts <= 128,
        "peak cached AST statement weight must stay within max_insts=128 (got {peak_ast_stmts})"
    );
    assert_eq!(
        out_unbounded.text.matches("new.target").count(),
        pairs * 2,
        "every A_i and B_i must preserve `new.target` read by sharedHeavy_i"
    );
    assert_eq!(
        out_unbounded.text.matches("() =>").count(),
        pairs * 2,
        "every inline emission of sharedHeavy_i (cached or re-prepared) must fold its inner arrow"
    );
    assert_eq!(out_bounded.text, out_unbounded.text);
    assert_eq!(out_bounded.stats, out_unbounded.stats);
    assert_eq!(out_bounded.anchors, out_unbounded.anchors);
}

fn reference_expanded_consumed_functions(module: &Module) -> BTreeSet<FuncId> {
    let method_refs = ConstMethodRefCache::build(module);
    let n = module.functions.len();
    if n == 0 {
        return BTreeSet::new();
    }
    let mut edges: Vec<BTreeSet<FuncId>> = vec![BTreeSet::new(); n];
    for (fi, fd) in module.functions.iter().enumerate() {
        let own = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(blk) = module.block(bid) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::DefineFunc { body, .. } => {
                        if *body != own && body.index() < n {
                            edges[own.index()].insert(*body);
                        }
                    }
                    Op::DefineClass(cls) | Op::DefineSendableClass(cls) => {
                        if cls.ctor != own && cls.ctor.index() < n {
                            edges[own.index()].insert(cls.ctor);
                        }
                        for &target in method_refs.get(cls.members) {
                            if target != own && target.index() < n {
                                edges[own.index()].insert(target);
                            }
                        }
                    }
                    Op::AllocObject { shape } => {
                        for &target in method_refs.get(*shape) {
                            if target != own && target.index() < n {
                                edges[own.index()].insert(target);
                            }
                        }
                    }
                    Op::CreatePrivateNames { names, .. } => {
                        crate::names::for_each_private_method_in_const(module, *names, |target| {
                            if target != own && target.index() < n {
                                edges[own.index()].insert(target);
                            }
                        });
                    }
                    _ => {}
                }
            }
        }
    }

    let mut in_degree = vec![0usize; n];
    for children in &edges {
        for &c in children {
            in_degree[c.index()] += 1;
        }
    }
    let mut consumed = BTreeSet::new();
    let mut visited = vec![false; n];
    let mut stack: Vec<FuncId> = Vec::new();
    for (fi, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            visited[fi] = true;
            stack.push(FuncId::new(fi as u32));
        }
    }
    while let Some(cur) = stack.pop() {
        for &child in &edges[cur.index()] {
            if !visited[child.index()] {
                visited[child.index()] = true;
                consumed.insert(child);
                stack.push(child);
            }
        }
    }
    for fi in 0..n {
        if !visited[fi] {
            visited[fi] = true;
            stack.push(FuncId::new(fi as u32));
            while let Some(cur) = stack.pop() {
                for &child in &edges[cur.index()] {
                    if !visited[child.index()] {
                        visited[child.index()] = true;
                        consumed.insert(child);
                        stack.push(child);
                    }
                }
            }
        }
    }
    consumed
}

#[test]
fn consumed_functions_bipartite_tarjan_matches_expanded_reference_and_scales_linearly() {
    let mk_obj_const = |m: &mut Module, targets: &[FuncId]| -> erek_ir::ConstId {
        let mut entries = Vec::with_capacity(targets.len());
        for (idx, &t) in targets.iter().enumerate() {
            let ksym = m.sym.intern(&format!("k_{idx}"));
            let kcid = m.consts.intern(Const::String(ksym));
            let mcid = m.consts.intern(Const::method_ref(t));
            entries.push(erek_ir::ObjectEntry::new(kcid, mcid));
        }
        m.consts.push_object(entries)
    };

    // 1. Self-loop (`f` referencing a const containing `[f]`, and `g` with `DefineFunc(g)`),
    //    2-function unreachable mutual cycle (`u0` and `u1` both referencing a const
    //    containing `[u0, u1]`), and reachable mutual cycle (`main -> r0`, where `r0` and
    //    `r1` both reference a const containing `[r0, r1]`).
    {
        let mut m = mk_module();
        let self_const_fn = add_fn(&mut m, "selfConstFn");
        let self_def_fn = add_fn(&mut m, "selfDefFn");
        let unreach_a = add_fn(&mut m, "unreachCycleA");
        let unreach_b = add_fn(&mut m, "unreachCycleB");
        let reach_root = add_fn(&mut m, "reachRoot");
        let reach_a = add_fn(&mut m, "reachCycleA");
        let reach_b = add_fn(&mut m, "reachCycleB");

        let cid_self = mk_obj_const(&mut m, &[self_const_fn]);
        {
            let b = entry_of(&m, self_const_fn);
            let obj = emit_val(&mut m, b, Op::AllocObject { shape: cid_self });
            push_inst(&mut m, b, Op::Return { value: Some(obj) });
        }
        {
            let b = entry_of(&m, self_def_fn);
            let clos = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    body: self_def_fn,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(clos) });
        }

        let cid_unreach = mk_obj_const(&mut m, &[unreach_a, unreach_b]);
        for f in [unreach_a, unreach_b] {
            let b = entry_of(&m, f);
            let obj = emit_val(&mut m, b, Op::AllocObject { shape: cid_unreach });
            push_inst(&mut m, b, Op::Return { value: Some(obj) });
        }

        let cid_reach = mk_obj_const(&mut m, &[reach_a, reach_b]);
        {
            let b = entry_of(&m, reach_root);
            let clos = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    body: reach_a,
                    env: erek_ir::EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m, b, Op::Return { value: Some(clos) });
        }
        for f in [reach_a, reach_b] {
            let b = entry_of(&m, f);
            let obj = emit_val(&mut m, b, Op::AllocObject { shape: cid_reach });
            push_inst(&mut m, b, Op::Return { value: Some(obj) });
        }

        let expected = reference_expanded_consumed_functions(&m);
        let actual = consumed_functions(&m);
        assert_eq!(actual, expected);
        assert!(!actual.contains(&self_const_fn));
        assert!(!actual.contains(&self_def_fn));
        assert!(!actual.contains(&unreach_a));
        assert!(actual.contains(&unreach_b));
        assert!(!actual.contains(&reach_root));
        assert!(actual.contains(&reach_a));
        assert!(actual.contains(&reach_b));
    }

    // 2. Scaling & linear bipartite edge count gate: 512 parents sharing one
    //    512-method `Const::ObjectLiteral` (~1,024 edges instead of 262,144, < 10ms).
    {
        let mut m = mk_module();
        let count = 512usize;
        let mut parents = Vec::with_capacity(count);
        let mut methods = Vec::with_capacity(count);
        for i in 0..count {
            parents.push(add_ret_fn(&mut m, &format!("p_{i}")));
        }
        for j in 0..count {
            methods.push(add_ret_fn(&mut m, &format!("m_{j}")));
        }
        let shared_cid = mk_obj_const(&mut m, &methods);
        for &p in &parents {
            let b = entry_of(&m, p);
            m.func_mut(p).unwrap().blocks[0] = b;
            m.block_mut(b).unwrap().insts.clear();
            let obj = emit_val(&mut m, b, Op::AllocObject { shape: shared_cid });
            push_inst(&mut m, b, Op::Return { value: Some(obj) });
        }

        let method_refs = ConstMethodRefCache::build(&m);
        let t0 = std::time::Instant::now();
        let stats = crate::emit::consumed_functions_with_graph_stats(&m, &method_refs);
        let elapsed = t0.elapsed();

        assert_eq!(stats.total_vertices, count * 2 + 1);
        assert_eq!(
            stats.total_edges,
            count * 2,
            "bipartite hub graph must have exact 2*N = 1,024 edges instead of N^2 = 262,144"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "512x512 bipartite consumed_functions_cached took {elapsed:?} (>= 10s)"
        );
        let expected = reference_expanded_consumed_functions(&m);
        assert_eq!(stats.consumed, expected);
        assert_eq!(stats.consumed.len(), count);
    }
}

#[test]
fn shared_cache_bottom_up_tarjan_chain_bounds_patricia_nodes_and_matches_unbounded() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let depth = 512usize;

    let root_a = add_fn(&mut m, "topRootA");
    let root_b = add_fn(&mut m, "topRootB");
    m.classes[0].methods.push(root_a);
    m.classes[0].methods.push(root_b);

    let chain_fns: Vec<FuncId> = (0..depth)
        .map(|i| add_fn(&mut m, &format!("chainFn_{i}")))
        .collect();

    let live_nt_sym = m.sym.intern("liveNt");
    let dead_nt_sym = m.sym.intern("deadNt");
    let slot_prop_sym = m.sym.intern("seen");
    let live_nt_cid = m.consts.intern(Const::String(live_nt_sym));
    let dead_nt_cid = m.consts.intern(Const::String(dead_nt_sym));
    let root_scope = m.consts.push_array(vec![live_nt_cid, dead_nt_cid]);

    for i in 0..depth {
        let f = chain_fns[i];
        let this_p = add_param(&mut m, f);
        let fb = entry_of(&m, f);
        let id_sym = m.sym.intern(&format!("id_{i}"));
        let id_val = emit_val(
            &mut m,
            fb,
            Op::TryGetGlobal {
                name: id_sym,
                default: None,
            },
        );
        push_inst(
            &mut m,
            fb,
            Op::StoreProp {
                object: this_p,
                name: slot_prop_sym,
                value: id_val,
            },
        );
        let ret_val = if i + 1 < depth {
            emit_val(
                &mut m,
                fb,
                Op::DefineFunc {
                    body: chain_fns[i + 1],
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            )
        } else {
            emit_val(
                &mut m,
                fb,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            )
        };
        push_inst(
            &mut m,
            fb,
            Op::Return {
                value: Some(ret_val),
            },
        );
    }

    for root in [root_a, root_b] {
        let _this = add_param(&mut m, root);
        let rb = entry_of(&m, root);
        let _ = emit_val(
            &mut m,
            rb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: root_scope,
            },
        );
        let nt_live = emit_val(&mut m, rb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            rb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: nt_live,
                kind: LexEnvKind::Plain,
            },
        );
        let nt_dead = emit_val(&mut m, rb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            rb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: nt_dead,
                kind: LexEnvKind::Plain,
            },
        );
        let head_clos = emit_val(
            &mut m,
            rb,
            Op::DefineFunc {
                body: chain_fns[0],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            rb,
            Op::Return {
                value: Some(head_clos),
            },
        );
    }

    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let index_audit = DecompileIndex::build(&m);
    let bare_nodes = index_audit.bare_globals_dag_node_count();
    assert!(
        bare_nodes > 0 && bare_nodes < 4_096,
        "512-deep parent-first chain bare_globals_dag must stay linear (< 4,096 Patricia nodes), got {bare_nodes}"
    );
    assert!(index_audit.has_descendant_bare_global(root_a, "id_0"));
    assert!(index_audit.has_descendant_bare_global(root_a, "id_511"));
    assert!(index_audit.has_descendant_bare_global(chain_fns[0], "id_511"));
    assert!(!index_audit.has_descendant_bare_global(chain_fns[0], "id_0"));
    assert!(!index_audit.has_descendant_bare_global(chain_fns[depth - 1], "id_511"));

    // Verify cyclic function SCCs and self-referential `Const` method-exclusion rules
    // under condensed SCC evaluation.
    {
        let mut m_cyc = mk_module();
        let cyc_a = add_fn(&mut m_cyc, "cycA");
        let cyc_b = add_fn(&mut m_cyc, "cycB");
        let self_const_owner = add_fn(&mut m_cyc, "selfConstOwner");
        let sibling_meth = add_fn(&mut m_cyc, "siblingMeth");
        for (fid, gname) in [
            (cyc_a, "gCycA"),
            (cyc_b, "gCycB"),
            (self_const_owner, "gSelfOwn"),
            (sibling_meth, "gSibling"),
        ] {
            let _this = add_param(&mut m_cyc, fid);
            let b = entry_of(&m_cyc, fid);
            let gsym = m_cyc.sym.intern(gname);
            let _ = emit_val(
                &mut m_cyc,
                b,
                Op::TryGetGlobal {
                    name: gsym,
                    default: None,
                },
            );
        }
        {
            let ba = entry_of(&m_cyc, cyc_a);
            let cb = emit_val(
                &mut m_cyc,
                ba,
                Op::DefineFunc {
                    body: cyc_b,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m_cyc, ba, Op::Return { value: Some(cb) });

            let bb = entry_of(&m_cyc, cyc_b);
            let ca = emit_val(
                &mut m_cyc,
                bb,
                Op::DefineFunc {
                    body: cyc_a,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            push_inst(&mut m_cyc, bb, Op::Return { value: Some(ca) });
        }
        {
            let k1 = m_cyc.sym.intern("selfRef");
            let k2 = m_cyc.sym.intern("sibRef");
            let ck1 = m_cyc.consts.intern(Const::String(k1));
            let cm1 = m_cyc.consts.intern(Const::method_ref(self_const_owner));
            let ck2 = m_cyc.consts.intern(Const::String(k2));
            let cm2 = m_cyc.consts.intern(Const::method_ref(sibling_meth));
            let self_shape = m_cyc.consts.push_array(vec![ck1, cm1, ck2, cm2]);

            let bo = entry_of(&m_cyc, self_const_owner);
            let obj = emit_val(&mut m_cyc, bo, Op::AllocObject { shape: self_shape });
            push_inst(&mut m_cyc, bo, Op::Return { value: Some(obj) });

            let bs = entry_of(&m_cyc, sibling_meth);
            push_inst(&mut m_cyc, bs, Op::Return { value: None });
        }
        let idx_cyc = DecompileIndex::build(&m_cyc);
        assert!(idx_cyc.has_descendant_bare_global(cyc_a, "gCycA"));
        assert!(idx_cyc.has_descendant_bare_global(cyc_a, "gCycB"));
        assert!(idx_cyc.has_descendant_bare_global(cyc_b, "gCycA"));
        assert!(idx_cyc.has_descendant_bare_global(cyc_b, "gCycB"));
        assert!(idx_cyc.has_descendant_bare_global(self_const_owner, "gSibling"));
        assert!(
            !idx_cyc.has_descendant_bare_global(self_const_owner, "gSelfOwn"),
            "self-referential Const must exclude owner's own bare global unless reached via another child"
        );
    }

    let (out_cached, audit_cached) = crate::emit::decompile_module_with_limits_and_cache_audit(
        &m,
        &opts,
        BatchLimits {
            max_funcs: 1,
            max_insts: 8_192,
        },
    );
    let (out_evicted, audit_evicted) = crate::emit::decompile_module_with_limits_and_cache_audit(
        &m,
        &opts,
        BatchLimits {
            max_funcs: 1,
            max_insts: 1,
        },
    );
    let out_unbounded = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());

    assert!(
        audit_cached.peak_usage_dag_nodes >= depth && audit_cached.peak_usage_dag_nodes < 4_096,
        "512-deep bottom-up Tarjan chain must stay O(N log N) (< 4,096 Patricia nodes), got {}",
        audit_cached.peak_usage_dag_nodes
    );
    assert!(
        audit_evicted.peak_usage_dag_nodes >= depth && audit_evicted.peak_usage_dag_nodes < 4_096,
        "evicted-AST mode must also stay < 4,096 Patricia nodes, got {}",
        audit_evicted.peak_usage_dag_nodes
    );
    assert_eq!(
        out_unbounded.text.matches("new.target").count(),
        2,
        "liveNt read 512 levels deep must survive in both roots while deadNt is pruned"
    );
    assert!(!out_unbounded.text.contains("deadNt"));
    for probe in ["id_0", "id_255", "id_511"] {
        assert_eq!(
            out_unbounded.text.matches(probe).count(),
            2,
            "identifier {probe} must appear in both top-level roots"
        );
    }
    assert_eq!(out_cached.text, out_unbounded.text);
    assert_eq!(out_cached.stats, out_unbounded.stats);
    assert_eq!(out_cached.anchors, out_unbounded.anchors);
    assert_eq!(out_evicted.text, out_unbounded.text);
    assert_eq!(out_evicted.stats, out_unbounded.stats);
    assert_eq!(out_evicted.anchors, out_unbounded.anchors);
}

#[test]
fn shared_cache_pinned_leaf_victim_queues_stay_tombstone_free_with_unbounded_parity() {
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let count = 512usize;

    let mut parents = Vec::with_capacity(count);
    for i in 0..count {
        let p = add_fn(&mut m, &format!("topParent_{i}"));
        m.classes[0].methods.push(p);
        parents.push(p);
    }
    let final_parent = add_fn(&mut m, "topParentFinal");
    m.classes[0].methods.push(final_parent);

    let leaf_fn = add_fn(&mut m, "sharedLeaf");
    {
        let _this = add_param(&mut m, leaf_fn);
        let lb = entry_of(&m, leaf_fn);
        let live_nt = emit_val(
            &mut m,
            lb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let one_cid = m.consts.push(Const::number(1.0));
        let one_val = emit_val(&mut m, lb, Op::LoadConst(one_cid));
        let res = emit_val(
            &mut m,
            lb,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: live_nt,
                rhs: one_val,
            },
        );
        push_inst(&mut m, lb, Op::Return { value: Some(res) });
    }

    let mut wrappers = Vec::with_capacity(count);
    for i in 0..count {
        let wrap_fn = add_fn(&mut m, &format!("sharedWrap_{i}"));
        let _this = add_param(&mut m, wrap_fn);
        let wb = entry_of(&m, wrap_fn);
        let k_cid = m.consts.push(Const::number((i + 1) as f64));
        let k_val = emit_val(&mut m, wb, Op::LoadConst(k_cid));
        let leaf_clos = emit_val(
            &mut m,
            wb,
            Op::DefineFunc {
                body: leaf_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let sum = emit_val(
            &mut m,
            wb,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: k_val,
                rhs: leaf_clos,
            },
        );
        push_inst(&mut m, wb, Op::Return { value: Some(sum) });
        wrappers.push(wrap_fn);
    }

    let live_nt_sym = m.sym.intern("liveNt");
    let dead_nt_sym = m.sym.intern("deadNt");
    let live_nt_cid = m.consts.intern(Const::String(live_nt_sym));
    let dead_nt_cid = m.consts.intern(Const::String(dead_nt_sym));
    let parent_scope = m.consts.push_array(vec![live_nt_cid, dead_nt_cid]);

    for (i, &p) in parents.iter().enumerate() {
        let _this = add_param(&mut m, p);
        let pb = entry_of(&m, p);
        let _ = emit_val(
            &mut m,
            pb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: parent_scope,
            },
        );
        let nt_live = emit_val(&mut m, pb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            pb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: nt_live,
                kind: LexEnvKind::Plain,
            },
        );
        let nt_dead = emit_val(&mut m, pb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            pb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: nt_dead,
                kind: LexEnvKind::Plain,
            },
        );
        let wrap_clos = emit_val(
            &mut m,
            pb,
            Op::DefineFunc {
                body: wrappers[i],
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            pb,
            Op::Return {
                value: Some(wrap_clos),
            },
        );
    }

    let publish_sym = m.sym.intern("publishChunk");
    {
        let _this = add_param(&mut m, final_parent);
        let fb = entry_of(&m, final_parent);
        let _ = emit_val(
            &mut m,
            fb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: parent_scope,
            },
        );
        let nt_live = emit_val(&mut m, fb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            fb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: nt_live,
                kind: LexEnvKind::Plain,
            },
        );
        let nt_dead = emit_val(&mut m, fb, Op::LoadNewTarget);
        push_inst(
            &mut m,
            fb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: nt_dead,
                kind: LexEnvKind::Plain,
            },
        );
        for chunk in wrappers.chunks(16) {
            let mut args = Vec::with_capacity(chunk.len());
            for &wrap_fn in chunk {
                args.push(emit_val(
                    &mut m,
                    fb,
                    Op::DefineFunc {
                        body: wrap_fn,
                        env: EnvBase::Current,
                        captures: Vec::new(),
                        length: 0,
                    },
                ));
            }
            let callee = emit_val(
                &mut m,
                fb,
                Op::TryGetGlobal {
                    name: publish_sym,
                    default: None,
                },
            );
            let _ = emit_val(
                &mut m,
                fb,
                Op::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct,
                },
            );
        }
        let leaf_clos = emit_val(
            &mut m,
            fb,
            Op::DefineFunc {
                body: leaf_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            fb,
            Op::Return {
                value: Some(leaf_clos),
            },
        );
    }

    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    // Measure exact AST statement weights `weight(L) + weight(W_i)` so `SharedMultiRefCache`
    // holds `L` plus at most one `W_i` at a time across all 512 batches.
    let index = DecompileIndex::build(&m);
    let consumed = consumed_functions_cached(&m, &index.const_method_refs);
    let mut sample_batch = prepare_func_batch_map(
        &m,
        &index,
        &consumed,
        &opts,
        None,
        vec![parents[0], wrappers[0], leaf_fn],
    );
    folds::desugar_lexical_this_and_new_target(
        &m,
        Some(&index),
        &index.const_method_refs,
        &mut sample_batch,
    );
    let weight_leaf = crate::folds::prepared_ast_stmt_weight_for_test(&sample_batch[&leaf_fn]);
    let weight_wrap = crate::folds::prepared_ast_stmt_weight_for_test(&sample_batch[&wrappers[0]]);
    let exact_cap = weight_leaf + weight_wrap;

    let (out_bounded, audit) = crate::emit::decompile_module_with_limits_and_cache_audit(
        &m,
        &opts,
        BatchLimits {
            max_funcs: 1,
            max_insts: exact_cap,
        },
    );
    let out_unbounded = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());

    assert_eq!(
        audit.peak_resident_ast_stmts, exact_cap,
        "resident AST weight must saturate exact capacity weight(L) + weight(W_i)"
    );
    assert_eq!(
        audit.peak_prepared_funcs_len, 2,
        "at most L and one W_i may reside simultaneously under weight(L) + weight(W_i)"
    );
    assert_eq!(
        audit.peak_all_resident_fifo_len, audit.peak_prepared_funcs_len,
        "victim queue must never accumulate evicted tombstones behind pinned leaf L"
    );
    assert_eq!(
        out_unbounded.text.matches("new.target").count(),
        count + 1,
        "all 513 parents must preserve liveNt via transitive external leaf L while dropping deadNt"
    );
    assert!(!out_unbounded.text.contains("deadNt"));
    assert_eq!(out_bounded.text, out_unbounded.text);
    assert_eq!(out_bounded.stats, out_unbounded.stats);
    assert_eq!(out_bounded.anchors, out_unbounded.anchors);
}

#[test]
fn extension_retain_inline_prepared_preserves_desugared_this_across_repeated_func_nodes() {
    use erek_ir::op::{EnvBase, LexEnvKind};
    use std::sync::{Arc, Mutex};

    #[derive(Debug)]
    struct RepeatedClosureLookupExtension {
        single_closure: FuncId,
        shared_outer: FuncId,
        shared_inner_closure: FuncId,
        observed_calls: Arc<Mutex<Vec<(FuncId, String, String)>>>,
    }

    impl DecompileExtension for RepeatedClosureLookupExtension {
        fn retain_inline_prepared(&self) -> bool {
            true
        }

        fn try_emit_top_level_func(
            &self,
            em: &mut Emitter<'_>,
            func: FuncId,
            out: &mut String,
        ) -> Option<TopLevelSugarEmit> {
            let fn_name = em
                .module()
                .func(func)
                .map(|fd| sym_str(em.module(), fd.name))
                .unwrap_or_default();
            let (outer_target, target_closure) = match fn_name.as_str() {
                "renderPrimary" => (func, self.single_closure),
                "renderSharedA" | "renderSharedB" => (self.shared_outer, self.shared_inner_closure),
                _ => return None,
            };

            let (rf, top_body) = em.func_nodes(func, true);
            em.stats_mut().functions += 1;
            em.set_current_fn_has_fallback(false);
            em.set_current_kind(rf.kind);

            let mut outer_rendered = String::new();
            if outer_target == func {
                for n in &top_body {
                    em.emit_node(n, 2, &mut outer_rendered);
                }
            } else {
                let (_orf, obody) = em.func_nodes(outer_target, false);
                for n in &obody {
                    em.emit_node(n, 2, &mut outer_rendered);
                }
            }

            let (_crf1, cbody1) = em.func_nodes(target_closure, false);
            let mut first_rendered = String::new();
            for n in &cbody1 {
                em.emit_node(n, 2, &mut first_rendered);
            }

            let (_crf2, cbody2) = em.func_nodes(target_closure, false);
            let mut second_rendered = String::new();
            for n in &cbody2 {
                em.emit_node(n, 2, &mut second_rendered);
            }

            self.observed_calls.lock().unwrap().push((
                func,
                first_rendered.clone(),
                second_rendered.clone(),
            ));

            out.push_str(&format!(
                "function {fn_name}() {{\n{outer_rendered}  /* arm1 */\n{first_rendered}  /* arm2 */\n{second_rendered}}}\n"
            ));
            if em.current_fn_has_fallback() {
                em.stats_mut().functions_with_fallbacks += 1;
            }
            Some(TopLevelSugarEmit {
                emitted_name: fn_name.clone(),
                raw_name: fn_name,
            })
        }
    }

    let mut m = mk_module();
    let sym_w = m.sym.intern("w");
    let sym_pair = m.sym.intern("pair");

    let render_primary = add_fn(&mut m, "renderPrimary");
    m.classes[0].methods.push(render_primary);
    let render_shared_a = add_fn(&mut m, "renderSharedA");
    m.classes[0].methods.push(render_shared_a);
    let render_shared_b = add_fn(&mut m, "renderSharedB");
    m.classes[0].methods.push(render_shared_b);

    // Compiler-anonymous single-ref closure `#~@0>@1*#` reading captured `this` from
    // unnamed depth-0 slot 1 (`v0_1` before lexical-`this` desugaring).
    let single_closure = add_fn(&mut m, "#~@0>@1*#");
    m.classes[0].methods.push(single_closure);
    {
        let _c_this = add_param(&mut m, single_closure);
        let cb = entry_of(&m, single_closure);
        let captured_this = emit_val(
            &mut m,
            cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let prop_w = emit_val(
            &mut m,
            cb,
            Op::LoadProp {
                object: captured_this,
                name: sym_w,
            },
        );
        push_inst(
            &mut m,
            cb,
            Op::Return {
                value: Some(prop_w),
            },
        );
    }

    // Multi-ref inline parent `sharedOuter` owning its single-parent inner
    // compiler-anonymous closure `#~@0>@2*#` so cross-batch `shared_inline_cache`
    // retention of extension-visited inline closures is exercised too.
    let shared_inner_closure = add_fn(&mut m, "#~@0>@2*#");
    m.classes[0].methods.push(shared_inner_closure);
    {
        let _c_this = add_param(&mut m, shared_inner_closure);
        let cb = entry_of(&m, shared_inner_closure);
        let captured_this = emit_val(
            &mut m,
            cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let prop_w = emit_val(
            &mut m,
            cb,
            Op::LoadProp {
                object: captured_this,
                name: sym_w,
            },
        );
        push_inst(
            &mut m,
            cb,
            Op::Return {
                value: Some(prop_w),
            },
        );
    }

    let shared_outer = add_fn(&mut m, "sharedOuter");
    m.classes[0].methods.push(shared_outer);

    for (outer_fn, clos_fn) in [
        (render_primary, single_closure),
        (shared_outer, shared_inner_closure),
    ] {
        let raw_this = add_param(&mut m, outer_fn);
        let ob = entry_of(&m, outer_fn);
        let _env = emit_val(
            &mut m,
            ob,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 2,
                kind: LexEnvKind::Plain,
            },
        );
        push_inst(
            &mut m,
            ob,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: raw_this,
                kind: LexEnvKind::Plain,
            },
        );
        let fn_a = emit_val(
            &mut m,
            ob,
            Op::DefineFunc {
                body: clos_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let pair_callee = emit_val(
            &mut m,
            ob,
            Op::TryGetGlobal {
                name: sym_pair,
                default: None,
            },
        );
        let res = emit_val(
            &mut m,
            ob,
            Op::Call {
                callee: pair_callee,
                this: None,
                args: vec![fn_a],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, ob, Op::Return { value: Some(res) });
    }

    for holder in [render_shared_a, render_shared_b] {
        let _this = add_param(&mut m, holder);
        let hb = entry_of(&m, holder);
        let outer_ref = emit_val(
            &mut m,
            hb,
            Op::DefineFunc {
                body: shared_outer,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            hb,
            Op::Return {
                value: Some(outer_ref),
            },
        );
    }

    for limits in [
        BatchLimits::unbounded(),
        BatchLimits {
            max_funcs: 1,
            max_insts: 1024,
        },
    ] {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let ext = RepeatedClosureLookupExtension {
            single_closure,
            shared_outer,
            shared_inner_closure,
            observed_calls: Arc::clone(&observed),
        };
        let opts = EmitOptions {
            ts: true,
            capture_anchors: true,
            extension: Some(Arc::new(ext)),
            ..EmitOptions::default()
        };

        let out = decompile_module_with_limits(&m, &opts, limits);
        let calls = observed.lock().unwrap().clone();
        assert_eq!(calls.len(), 3);
        for (fid, first_arm, second_arm) in &calls {
            assert_eq!(
                first_arm, second_arm,
                "second func_nodes({fid:?}, false) lookup must match first desugared AST"
            );
            assert!(
                first_arm.contains("this.w"),
                "desugared closure body must emit `this.w`, got:\n{first_arm}"
            );
            assert!(
                !first_arm.contains("v0_1"),
                "closure body must never regress to raw `v0_1.w`, got:\n{first_arm}"
            );
        }
        assert!(
            !out.text.contains("v0_1"),
            "outer `let v0_1 = this;` declaration and raw `v0_1` references must be eliminated:\n{}",
            out.text
        );
        assert!(
            !out.text.contains("= this;"),
            "outer lexical-`this` capture declaration must be eliminated:\n{}",
            out.text
        );
    }
}

#[test]
fn shared_cache_skips_incomplete_array_and_const_method_ref_summaries_across_batches() {
    use erek_ir::consts::LitMethodKind;
    use erek_ir::op::{EnvBase, LexEnvKind};

    for use_load_const in [false, true] {
        let mut m = mk_module();
        let sink_sym = m.sym.intern("sink");

        // Top-level order: `[parent_early, arr_method, parent_late]`.
        // Under `max_funcs: 1`, Batch 1 prepares `parent_early + shared_mid` BEFORE
        // `arr_method` is summarized in Batch 2, and Batch 3 prepares `parent_late`.
        let parent_early = add_fn(&mut m, "parentEarly");
        m.classes[0].methods.push(parent_early);
        let arr_method = add_fn(&mut m, "arrReader");
        m.classes[0].methods.push(arr_method);
        let parent_late = add_fn(&mut m, "parentLate");
        m.classes[0].methods.push(parent_late);

        {
            let _this = add_param(&mut m, arr_method);
            let ab = entry_of(&m, arr_method);
            let nt_read = emit_val(
                &mut m,
                ab,
                Op::GetLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    kind: LexEnvKind::Plain,
                },
            );
            push_inst(
                &mut m,
                ab,
                Op::Return {
                    value: Some(nt_read),
                },
            );
        }

        let mref_cid = m.consts.push(Const::MethodRef {
            func: arr_method,
            kind: LitMethodKind::Method,
        });
        let arr_lit_cid = m.consts.push_array(vec![mref_cid]);

        let shared_mid = add_fn(&mut m, "sharedMid");
        m.classes[0].methods.push(shared_mid);
        {
            let _this = add_param(&mut m, shared_mid);
            let sb = entry_of(&m, shared_mid);
            let arr_val = if use_load_const {
                emit_val(&mut m, sb, Op::LoadConst(arr_lit_cid))
            } else {
                emit_val(
                    &mut m,
                    sb,
                    Op::AllocArray {
                        shape: Some(arr_lit_cid),
                    },
                )
            };
            push_inst(
                &mut m,
                sb,
                Op::Return {
                    value: Some(arr_val),
                },
            );
        }

        for parent in [parent_early, parent_late] {
            let _this = add_param(&mut m, parent);
            let pb = entry_of(&m, parent);
            let _env = emit_val(
                &mut m,
                pb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let nt_val = emit_val(&mut m, pb, Op::LoadNewTarget);
            push_inst(
                &mut m,
                pb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: nt_val,
                    kind: LexEnvKind::Plain,
                },
            );
            let clos = emit_val(
                &mut m,
                pb,
                Op::DefineFunc {
                    body: shared_mid,
                    env: EnvBase::Current,
                    captures: Vec::new(),
                    length: 0,
                },
            );
            let sink = emit_val(
                &mut m,
                pb,
                Op::TryGetGlobal {
                    name: sink_sym,
                    default: None,
                },
            );
            let res = emit_val(
                &mut m,
                pb,
                Op::Call {
                    callee: sink,
                    this: None,
                    args: vec![clos],
                    kind: CallKind::Direct,
                },
            );
            push_inst(&mut m, pb, Op::Return { value: Some(res) });
        }

        let opts = EmitOptions {
            ts: true,
            capture_anchors: true,
            ..EmitOptions::default()
        };

        let unb = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());
        let cached_one = decompile_module_with_limits(
            &m,
            &opts,
            BatchLimits {
                max_funcs: 1,
                max_insts: 1024,
            },
        );
        let tiny_one = decompile_module_with_limits(
            &m,
            &opts,
            BatchLimits {
                max_funcs: 1,
                max_insts: 1,
            },
        );

        assert_eq!(
            unb.text.matches("new.target").count(),
            2,
            "both parentEarly and parentLate must preserve live `new.target` (load_const={use_load_const}):\n{}",
            unb.text
        );
        assert_eq!(cached_one.text, unb.text);
        assert_eq!(cached_one.stats, unb.stats);
        assert_eq!(cached_one.anchors, unb.anchors);
        assert_eq!(tiny_one.text, unb.text);
        assert_eq!(tiny_one.stats, unb.stats);
        assert_eq!(tiny_one.anchors, unb.anchors);
    }
}

#[test]
fn shared_cache_skips_partial_atomic_closure_and_enum_groups_when_parent_lacks_summary() {
    use erek_ir::consts::LitMethodKind;
    use erek_ir::op::{EnvBase, LexEnvKind};

    let mut m = mk_module();
    let sym_w = m.sym.intern("w");
    let sym_x = m.sym.intern("x");
    let sym_a = m.sym.intern("A");
    let sym_sink = m.sym.intern("sink");
    let empty_obj_cid = m.consts.push_object(Vec::new());

    // Top-level order: `[renderSharedA, privGetter, renderSharedB]`.
    // `privGetter` (`get #x()`) is referenced via `CreatePrivateNames` `LitMethodKind::Getter`
    // inside `sharedOuter`, so in Batch 1 (`max_funcs: 1`), `sharedOuter` lacks a cached
    // summary while its single-ref inner arrow candidate and TS enum IIFE closure ARE
    // summarized. `store_prepared_batch` must skip the entire atomic group in Batch 1.
    let render_shared_a = add_fn(&mut m, "renderSharedA");
    m.classes[0].methods.push(render_shared_a);

    let priv_getter = add_fn(&mut m, "getX");
    m.func_mut(priv_getter).unwrap().kind = FunctionKind::Getter;
    m.classes[0].methods.push(priv_getter);
    {
        let _this = add_param(&mut m, priv_getter);
        let gb = entry_of(&m, priv_getter);
        let c42 = m.consts.push(Const::number(42.0));
        let v42 = emit_val(&mut m, gb, Op::LoadConst(c42));
        push_inst(&mut m, gb, Op::Return { value: Some(v42) });
    }

    let render_shared_b = add_fn(&mut m, "renderSharedB");
    m.classes[0].methods.push(render_shared_b);

    // Class constructor for the inner class owning private getter `#x`.
    let inner_cls_ctor = add_fn(&mut m, "BoxWithPriv");
    m.func_mut(inner_cls_ctor).unwrap().kind = FunctionKind::Constructor;
    m.classes[0].methods.push(inner_cls_ctor);
    {
        let this_v = add_param(&mut m, inner_cls_ctor);
        let cb = entry_of(&m, inner_cls_ctor);
        let c_undef = m.consts.intern(Const::Undefined);
        let v_undef = emit_val(&mut m, cb, Op::LoadConst(c_undef));
        push_inst(
            &mut m,
            cb,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: this_v,
                value: v_undef,
            },
        );
        push_inst(
            &mut m,
            cb,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // (a) Plain-`Function` compiler-anonymous closure `#~@0>@2*#` capturing
    //     `let selfSlot = this; return selfSlot.w;`.
    let inner_this_closure = add_fn(&mut m, "#~@0>@2*#");
    m.classes[0].methods.push(inner_this_closure);
    {
        let _this = add_param(&mut m, inner_this_closure);
        let cb = entry_of(&m, inner_this_closure);
        let cap_this = emit_val(
            &mut m,
            cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let prop_w = emit_val(
            &mut m,
            cb,
            Op::LoadProp {
                object: cap_this,
                name: sym_w,
            },
        );
        push_inst(
            &mut m,
            cb,
            Op::Return {
                value: Some(prop_w),
            },
        );
    }

    // (b) Single-ref TS enum IIFE closure `(function (E) { E[E["A"] = 0] = "A"; })(E)`.
    let enum_iife = add_fn(&mut m, "enum_e_iife");
    m.classes[0].methods.push(enum_iife);
    {
        let _this = add_param(&mut m, enum_iife);
        let p_enum = add_param(&mut m, enum_iife);
        let eb = entry_of(&m, enum_iife);
        let c_zero_a = m.consts.push(Const::number(0.0));
        let v_zero_a = emit_val(&mut m, eb, Op::LoadConst(c_zero_a));
        push_inst(
            &mut m,
            eb,
            Op::StoreProp {
                object: p_enum,
                name: sym_a,
                value: v_zero_a,
            },
        );
        let c_str_a = m.consts.push(Const::String(sym_a));
        let v_str_a = emit_val(&mut m, eb, Op::LoadConst(c_str_a));
        let c_zero_b = m.consts.push(Const::number(0.0));
        let v_zero_b = emit_val(&mut m, eb, Op::LoadConst(c_zero_b));
        push_inst(
            &mut m,
            eb,
            Op::StorePropIdx {
                object: p_enum,
                index: v_zero_b,
                value: v_str_a,
            },
        );
        push_inst(&mut m, eb, Op::Return { value: None });
    }

    let cs_self = {
        let s = m.sym.intern("selfSlot");
        m.consts.intern(Const::String(s))
    };
    let cs_e = {
        let s = m.sym.intern("E");
        m.consts.intern(Const::String(s))
    };
    let outer_scope = m.consts.push_array(vec![cs_self, cs_e]);

    let cs_x = m.consts.intern(Const::String(sym_x));
    let mref_priv_get = m.consts.push(Const::MethodRef {
        func: priv_getter,
        kind: LitMethodKind::Getter,
    });
    let priv_names_cid = m.consts.push_array(vec![cs_x, mref_priv_get]);
    let empty_members_cid = m.consts.push_array(Vec::new());

    let shared_outer = add_fn(&mut m, "sharedOuter");
    m.classes[0].methods.push(shared_outer);
    {
        let raw_this = add_param(&mut m, shared_outer);
        let sb = entry_of(&m, shared_outer);
        let _env = emit_val(
            &mut m,
            sb,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: outer_scope,
            },
        );
        push_inst(
            &mut m,
            sb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: raw_this,
                kind: LexEnvKind::Plain,
            },
        );
        let obj_e = emit_val(
            &mut m,
            sb,
            Op::AllocObject {
                shape: empty_obj_cid,
            },
        );
        push_inst(
            &mut m,
            sb,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: obj_e,
                kind: LexEnvKind::Plain,
            },
        );
        let clos_e = emit_val(
            &mut m,
            sb,
            Op::DefineFunc {
                body: enum_iife,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let arg_e = emit_val(
            &mut m,
            sb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m,
            sb,
            Op::Call {
                callee: clos_e,
                this: None,
                args: vec![arg_e],
                kind: CallKind::Direct,
            },
        );
        push_inst(
            &mut m,
            sb,
            Op::CreatePrivateNames {
                count: 1,
                names: priv_names_cid,
            },
        );
        let cls_v = emit_val(
            &mut m,
            sb,
            Op::DefineClass(Box::new(erek_ir::DefineClassData {
                ctor: inner_cls_ctor,
                heritage: None,
                members: empty_members_cid,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let arrow_v = emit_val(
            &mut m,
            sb,
            Op::DefineFunc {
                body: inner_this_closure,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let e_final = emit_val(
            &mut m,
            sb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let sink_v = emit_val(
            &mut m,
            sb,
            Op::TryGetGlobal {
                name: sym_sink,
                default: None,
            },
        );
        let ret_v = emit_val(
            &mut m,
            sb,
            Op::Call {
                callee: sink_v,
                this: None,
                args: vec![cls_v, arrow_v, e_final],
                kind: CallKind::Direct,
            },
        );
        push_inst(&mut m, sb, Op::Return { value: Some(ret_v) });
    }

    for holder in [render_shared_a, render_shared_b] {
        let _this = add_param(&mut m, holder);
        let hb = entry_of(&m, holder);
        let outer_v = emit_val(
            &mut m,
            hb,
            Op::DefineFunc {
                body: shared_outer,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        push_inst(
            &mut m,
            hb,
            Op::Return {
                value: Some(outer_v),
            },
        );
    }

    let opts = EmitOptions {
        ts: true,
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let unb = decompile_module_with_limits(&m, &opts, BatchLimits::unbounded());
    let cached_one = decompile_module_with_limits(
        &m,
        &opts,
        BatchLimits {
            max_funcs: 1,
            max_insts: 4_096,
        },
    );
    let tiny_one = decompile_module_with_limits(
        &m,
        &opts,
        BatchLimits {
            max_funcs: 1,
            max_insts: 1,
        },
    );

    assert!(
        !unb.text.contains("function ___"),
        "compiler-anonymous closure must upgrade to arrow `() => this.w`:\n{}",
        unb.text
    );
    assert!(
        !unb.text.contains("selfSlot"),
        "`let selfSlot = this;` capture must be eliminated:\n{}",
        unb.text
    );
    assert!(
        !unb.text.contains("InlinePoolMiss") && unb.stats.fallback_comments.is_empty(),
        "must emit zero fallback/InlinePoolMiss comments:\n{}",
        unb.text
    );
    assert_eq!(
        unb.text.matches("enum E {").count(),
        2,
        "both renderSharedA and renderSharedB must emit recovered `enum E`:\n{}",
        unb.text
    );
    assert_eq!(
        unb.text.matches("this.w").count(),
        2,
        "both renderSharedA and renderSharedB must emit `this.w`:\n{}",
        unb.text
    );
    assert_eq!(cached_one.text, unb.text);
    assert_eq!(cached_one.stats, unb.stats);
    assert_eq!(cached_one.anchors, unb.anchors);
    assert_eq!(tiny_one.text, unb.text);
    assert_eq!(tiny_one.stats, unb.stats);
    assert_eq!(tiny_one.anchors, unb.anchors);
}

#[test]
fn bare_globals_dag_512_ring_with_self_referencing_const_stays_linear_zero_rounds() {
    use erek_ir::op::EnvBase;

    let mut m = mk_module();
    let ring_len = 512usize;
    let sym_pair = m.sym.intern("pairRing");

    let ring: Vec<FuncId> = (0..ring_len)
        .map(|i| {
            let f = add_fn(&mut m, &format!("ringFn_{i}"));
            m.classes[0].methods.push(f);
            f
        })
        .collect();

    // Isolated acyclic self-referential `AllocObject` probe (`soloOwner` in `[soloOwner, leafA, leafB]`)
    // verifying prefix + suffix exclusion (`idx == 0`, middle `idx == 1`, tail `idx == 2`) alongside the
    // 512-function cyclic ring!
    let leaf_a = add_fn(&mut m, "soloLeafA");
    let leaf_b = add_fn(&mut m, "soloLeafB");
    let solo_mid = add_fn(&mut m, "soloMidOwner");
    for (fid, gname) in [
        (leaf_a, "gLeafA"),
        (leaf_b, "gLeafB"),
        (solo_mid, "gSoloMid"),
    ] {
        m.classes[0].methods.push(fid);
        let _this = add_param(&mut m, fid);
        let b = entry_of(&m, fid);
        let gs = m.sym.intern(gname);
        let gv = emit_val(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: gs,
                default: None,
            },
        );
        if fid != solo_mid {
            push_inst(&mut m, b, Op::Return { value: Some(gv) });
        }
    }
    {
        let ka = m.sym.intern("a");
        let km = m.sym.intern("mid");
        let kb = m.sym.intern("b");
        let cka = m.consts.intern(Const::String(ka));
        let cma = m.consts.intern(Const::method_ref(leaf_a));
        let ckm = m.consts.intern(Const::String(km));
        let cmm = m.consts.intern(Const::method_ref(solo_mid));
        let ckb = m.consts.intern(Const::String(kb));
        let cmb = m.consts.intern(Const::method_ref(leaf_b));
        let solo_shape = m.consts.push_array(vec![cka, cma, ckm, cmm, ckb, cmb]);
        let b_mid = entry_of(&m, solo_mid);
        let obj = emit_val(&mut m, b_mid, Op::AllocObject { shape: solo_shape });
        push_inst(&mut m, b_mid, Op::Return { value: Some(obj) });
    }

    // Self-referencing `AllocObject` constant in `F_0` referencing `{ self0: F_0, next1: F_1 }`.
    let k_self = m.sym.intern("self0");
    let k_next = m.sym.intern("next1");
    let ck_self = m.consts.intern(Const::String(k_self));
    let cm_f0 = m.consts.intern(Const::method_ref(ring[0]));
    let ck_next = m.consts.intern(Const::String(k_next));
    let cm_f1 = m.consts.intern(Const::method_ref(ring[1]));
    let f0_self_shape = m.consts.push_array(vec![ck_self, cm_f0, ck_next, cm_f1]);

    for i in 0..ring_len {
        let f = ring[i];
        let next = ring[(i + 1) % ring_len];
        let _this = add_param(&mut m, f);
        let fb = entry_of(&m, f);
        let gsym = m.sym.intern(&format!("g_{i}"));
        let gval = emit_val(
            &mut m,
            fb,
            Op::TryGetGlobal {
                name: gsym,
                default: None,
            },
        );
        let next_clos = emit_val(
            &mut m,
            fb,
            Op::DefineFunc {
                body: next,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let ret_val = if i == 0 {
            let self_obj = emit_val(
                &mut m,
                fb,
                Op::AllocObject {
                    shape: f0_self_shape,
                },
            );
            let callee = emit_val(
                &mut m,
                fb,
                Op::TryGetGlobal {
                    name: sym_pair,
                    default: None,
                },
            );
            emit_val(
                &mut m,
                fb,
                Op::Call {
                    callee,
                    this: None,
                    args: vec![gval, next_clos, self_obj],
                    kind: CallKind::Direct,
                },
            )
        } else {
            let callee = emit_val(
                &mut m,
                fb,
                Op::TryGetGlobal {
                    name: sym_pair,
                    default: None,
                },
            );
            emit_val(
                &mut m,
                fb,
                Op::Call {
                    callee,
                    this: None,
                    args: vec![gval, next_clos],
                    kind: CallKind::Direct,
                },
            )
        };
        push_inst(
            &mut m,
            fb,
            Op::Return {
                value: Some(ret_val),
            },
        );
    }

    let index = DecompileIndex::build(&m);
    let node_count = index.bare_globals_dag_node_count();
    assert!(
        node_count > 0 && node_count < 4_096,
        "512-function ring with self-referencing AllocObject must stay O(N + E) (< 4,096 Patricia nodes), got {node_count}"
    );

    // Every ring member genuinely reaches every ring member (including itself via the
    // 512-cycle) as a strict descendant, while cannot leak `soloMidOwner`'s globals.
    for &probe_idx in &[0usize, 1, 255, 511] {
        let f = ring[probe_idx];
        assert!(index.has_descendant_bare_global(f, "g_0"));
        assert!(index.has_descendant_bare_global(f, "g_1"));
        assert!(index.has_descendant_bare_global(f, "g_255"));
        assert!(index.has_descendant_bare_global(f, "g_511"));
        assert!(index.has_descendant_bare_global(f, "pairRing"));
        assert!(!index.has_descendant_bare_global(f, "gSoloMid"));
    }

    // `soloMidOwner` is the middle `MethodRef` in `[leaf_a, solo_mid, leaf_b]`: must
    // inherit both prefix (`gLeafA`) and suffix (`gLeafB`) while excluding `gSoloMid`.
    assert!(index.has_descendant_bare_global(solo_mid, "gLeafA"));
    assert!(index.has_descendant_bare_global(solo_mid, "gLeafB"));
    assert!(!index.has_descendant_bare_global(solo_mid, "gSoloMid"));
}
